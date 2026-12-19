"""One optimizer for the PyTorch models, distinct likelihoods and sampling rules."""

import os
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.attention import SDPBackend, sdpa_kernel

from core.config import learning_rate
from core.data import normalize
from core.weights import check_weights

from . import insertion_mlm
from .lehmer import fisher_yates, lehmer
from .lehmer.losses import code_loss
from .lehmer.masking import training_inputs
from .lehmer.model import CodeModel
from .lehmer.sampling import predict as code_sample
from .precision import check_precision, network_precision, training_kernels
from .softrank.bridge import training_state
from .softrank.cgpl import nll
from .softrank.model import SoftRank
from .softrank.sampling import predict as pointer_sample


def network(c):
    if c.method == "insertion_mlm":
        return insertion_mlm.InsertionMLM(c)
    return SoftRank(c) if c.method == "softrank" else CodeModel(c)


def count_parameters(c):
    with torch.device("meta"):
        return sum(p.numel() for p in network(c).parameters() if p.requires_grad)


class Engine:
    def __init__(self, c, seed, train):
        self.c = c
        self.seed = seed
        self.world = int(os.environ.get("WORLD_SIZE", 1)) if train else 1
        self.rank = int(os.environ.get("RANK", 0)) if train else 0
        self.device_count = self.world
        if c.train.batch_size % self.world:
            raise ValueError("Global batch must be divisible by process count")
        self.platform = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = (
            torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
            if self.platform == "cuda"
            else torch.device("cpu")
        )
        if self.platform == "cuda":
            torch.cuda.set_device(self.device)
        if self.world > 1 and not dist.is_initialized():
            dist.init_process_group(
                "nccl" if self.platform == "cuda" else "gloo", timeout=timedelta(hours=1)
            )
        check_precision(self.device, c.bf16)
        torch.manual_seed(seed)
        if c.bf16:
            torch.backends.mha.set_fastpath_enabled(False)
        m = network(c).to(self.device)
        if sum(p.numel() for p in m.parameters() if p.requires_grad) != c.parameters:
            raise ValueError("PyTorch parameter mismatch")
        if self.world > 1 and c.cnn:
            if self.platform != "cuda":
                raise ValueError("SyncBatchNorm needs CUDA with multiple PyTorch ranks")
            m = torch.nn.SyncBatchNorm.convert_sync_batchnorm(m)
        self.model = m
        self.opt = None
        self.ema = None
        self.averaged = None

    def start(self):
        if self.world > 1:
            self.net = DistributedDataParallel(
                self.model,
                device_ids=[self.device.index] if self.platform == "cuda" else None,
                gradient_as_bucket_view=True,
            )
        else:
            self.net = self.model
        t = self.c.train
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=t.lr,
            betas=(t.beta1, t.beta2),
            eps=t.eps,
            weight_decay=t.weight_decay,
        )
        self.ema = {k: p.detach().clone() for k, p in self.model.named_parameters()}

    def train_step(self, x, y, i):
        c, t = self.c, self.c.train
        self.training_mode()
        # Separate streams for masks, bridge noise, dropout and evaluation.
        key = self.seed + (i + 1) * 1000003 + self.rank
        torch.manual_seed(key)
        x = torch.from_numpy(normalize(x)).to(self.device)
        order = torch.as_tensor(y, device=self.device, dtype=torch.long)
        self.opt.param_groups[0]["lr"] = learning_rate(t, i)
        self.opt.zero_grad(set_to_none=True)
        with training_kernels(self.device, c.bf16):
            if c.method == "softrank":
                current, time, local = training_state(order, c.steps, c.eta, c.reference)
                with network_precision(self.device, c.bf16):
                    logits = self.net(x, current, time, local)
                loss = nll(logits, local)
            elif c.method == "insertion_mlm":
                # Train on random subsets of the labels. The evaluation prefix
                # must never give away a slot masked by the training objective.
                code = insertion_mlm.encode(order)
                tokens, mask = insertion_mlm.training_inputs(code)
                with network_precision(self.device, c.bf16), sdpa_kernel(SDPBackend.MATH):
                    logits = self.net(x[..., 0].long(), tokens)
                loss = code_loss(logits, code, mask)
            else:
                codec = lehmer if c.coding == "lehmer" else fisher_yates
                code = codec.encode(order.argsort(1) if c.inverse else order, check=False)
                tokens, mask = training_inputs(code, c.mode)
                with network_precision(self.device, c.bf16), sdpa_kernel(SDPBackend.MATH):
                    logits = self.net(x, tokens)
                loss = code_loss(logits, code, mask)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.clip, error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.ema.values()),
                list(self.model.parameters()),
                max(1.0 - t.ema, 1.0 / (i + 1)),
            )
        value = loss.detach()
        if self.world > 1:
            dist.all_reduce(value)
        return value.item() / self.world

    def training_mode(self):
        self.net.train()

    @torch.no_grad()
    def evaluate_mode(self):
        self.model.eval()
        if self.ema is not None:
            # Attach a read-only view of EMA tensors and current buffers. Never overwrite
            # optimizer parameters, duplicate parameter storage or advance the training RNG.
            if self.averaged is None:
                with torch.device("meta"):
                    self.averaged = network(self.c)
            self.averaged.load_state_dict({**self.model.state_dict(), **self.ema}, assign=True)
            self.averaged.eval()

    @torch.inference_mode()
    def predict(self, x, key, variant="ema"):
        if variant not in ("ema", "raw") or (variant == "raw" and self.ema is None):
            raise ValueError(f"Missing weights for {variant}")
        model = self.averaged if variant == "ema" and self.ema is not None else self.model
        x = torch.as_tensor(normalize(x), device=self.device)
        rng = torch.Generator(device=self.device).manual_seed(key)
        if self.c.method == "softrank":
            pred = pointer_sample(model, x, self.c, rng)
        elif self.c.method == "insertion_mlm":
            with network_precision(self.device, self.c.bf16):
                pred = insertion_mlm.predict(model, x, self.c.strategy, rng)
        else:
            with network_precision(self.device, self.c.bf16):
                pred = code_sample(model, x, self.c.strategy, self.c.nfe, rng)
        return pred.cpu().numpy().astype(np.int32)

    @torch.no_grad()
    def load_pair(self, ema, raw):
        self.load_weights(raw)
        self.ema = {
            k: torch.as_tensor(ema[k], device=self.device) for k, _ in self.model.named_parameters()
        }

    def weights(self, variant="ema"):
        # Regenerate masks, sinusoidal positions and frequencies at the target length.
        named = (
            dict(self.model.named_parameters())
            if self.ema is None or variant == "raw"
            else self.ema
        )
        named = {
            **named,
            **{
                k: v
                for k, v in self.model.named_buffers()
                if k.endswith(("running_mean", "running_var", "num_batches_tracked"))
            },
        }
        return {k: v.detach().cpu().numpy() for k, v in named.items()}

    @torch.no_grad()
    def load_weights(self, weights):
        check_weights(weights, self.weights())
        state = self.model.state_dict()
        for k, v in weights.items():
            state[k].copy_(torch.as_tensor(v, device=self.device))

    def save(self, path, meta):
        self.training_mode()
        torch.save(
            dict(model=self.model.state_dict(), opt=self.opt.state_dict(), ema=self.ema, meta=meta),
            path,
        )

    def resume(self, path):
        obj = torch.load(path, weights_only=True, map_location="cpu")
        self.model.load_state_dict(obj["model"])
        self.start()
        self.opt.load_state_dict(obj["opt"])
        self.ema = {k: v.to(self.device) for k, v in obj["ema"].items()}
        return obj["meta"]

    def barrier(self):
        if self.world > 1:
            dist.barrier()
