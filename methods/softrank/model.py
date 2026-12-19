"""Soft-Rank denoiser. Encoder sees X_t; decoder outputs clean order in X_t indices."""

import torch
from torch import Tensor, nn

from ..torch_layers import ImageCNN, TimeEmbedding, positions
from .cache import LayerCache
from .cgpl import Biaffine, select


class SoftRank(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n = n = cfg.n
        w = cfg.width
        self.cnn = ImageCNN(cfg) if cfg.cnn else nn.Linear(cfg.data.num_movies + 2, cfg.width)
        self.clock = TimeEmbedding(w, cfg.time_dim)
        self.register_buffer("position", positions(n, w))
        self.register_buffer("causal", torch.ones(n, n, dtype=torch.bool).triu(1))
        self.drop = nn.Dropout(cfg.dropout)
        args = {
            "d_model": w,
            "nhead": cfg.heads,
            "dim_feedforward": cfg.ff,
            "dropout": cfg.dropout,
            "batch_first": True,
        }
        self.encoder = nn.ModuleList(
            nn.TransformerEncoderLayer(**args) for _ in range(cfg.encoder_layers)
        )
        self.decoder = nn.ModuleList(
            nn.TransformerDecoderLayer(**args) for _ in range(cfg.decoder_layers)
        )
        self.bos = nn.Parameter(torch.randn(1, 1, w))
        self.index = nn.Embedding(n, w) if cfg.prefix == "index" else None
        self.head = Biaffine(w) if cfg.mode == "pointer" else nn.Linear(w, n)

    def encode(self, features: Tensor, current: Tensor, t: Tensor) -> Tensor:
        ordered = features.gather(1, current[:, :, None].expand_as(features))
        x = self.drop(ordered + self.position) + self.clock(t)[:, None, :]
        for layer in self.encoder:
            x = layer(x)
        return x

    def embed(self, memory, indices):
        if self.index is not None:
            return self.index(indices)
        return memory.gather(1, indices.unsqueeze(-1).expand(-1, -1, memory.size(-1)))

    def score(self, d, memory):
        if self.cfg.mode == "pointer":
            return self.head(d, memory)
        return self.head(d)

    def decode_prefix(self, memory: Tensor, prefix: Tensor) -> Tensor:
        """All next-item logits for BOS, prefix[0], ..., prefix[-1]. No target lookahead."""
        x = torch.cat([self.bos.expand(len(memory), -1, -1), self.embed(memory, prefix)], 1)
        size = x.size(1)
        x = self.drop(x + self.position[:, :size])
        for layer in self.decoder:
            x = layer(x, memory, tgt_mask=self.causal[:size, :size])
        return self.score(x, memory)

    def forward(self, patches, current, t, local_target):
        memory = self.encode(self.cnn(patches), current, t)
        return self.decode_prefix(memory, local_target[:, :-1])

    def step(self, memory, prefix, caches):
        i = prefix.size(1)
        token = (
            self.bos.expand(len(memory), -1, -1) if i == 0 else self.embed(memory, prefix[:, -1:])
        )
        x = token + self.position[:, i : i + 1]
        for layer, cache in zip(self.decoder, caches, strict=True):
            x = cache.step(layer, x, i)
        return self.score(x, memory)[:, 0]

    @torch.inference_mode()
    def generate(self, memory, strategy="sample", cache=True, rng=None):
        """Algorithm 2, no beam search. Cache lifetime is one diffusion step."""
        if self.training:
            raise ValueError("Call model.eval() first")
        caches = [LayerCache.build(layer, memory) for layer in self.decoder] if cache else None
        order = torch.empty(memory.shape[:2], dtype=torch.long, device=memory.device)
        used = torch.zeros_like(order, dtype=torch.bool)
        for i in range(self.n):
            prefix = order[:, :i]
            logits = (
                self.step(memory, prefix, caches)
                if cache
                else self.decode_prefix(memory, prefix)[:, -1]
            )
            pick = select(logits, used, strategy, rng)
            order[:, i : i + 1] = pick
            used.scatter_(1, pick, True)
        return order
