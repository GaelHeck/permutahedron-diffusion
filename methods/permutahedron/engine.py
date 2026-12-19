"""Flax VP diffusion. One synchronized update per global batch."""

from __future__ import annotations

import jax
import jax.numpy as j
import numpy as np
import optax
from flax import serialization, traverse_util
from jax import random as R

from core.config import image_shape, learning_rate
from core.data import normalize
from core.weights import check_weights

from .geometry import decode_perm, perm_to_vertex
from .geometry import project_H as center
from .model import ImageCNN, ModelConfig, TransformerScoreModule
from .schedule import alpha_sigma, beta


def network(c):
    opts = {}
    if c.cnn:
        k = c.cnn
        opts = dict(
            image_size=image_shape(c.dataset, c.n)[0],
            num_digits=4 if c.dataset == "mnist" else 1,
            cnn_in_channels=k.input_channels,
            cnn_hidden_channels1=k.channels[0],
            cnn_hidden_channels2=k.channels[1],
            cnn_kernel_size1=k.kernels[0],
            cnn_kernel_size2=k.kernels[1],
            cnn_padding1=k.padding[0],
            cnn_padding2=k.padding[1],
            second_pool=k.second_pool,
        )
    else:
        opts["item_dim"] = c.data.num_movies + 2
    return TransformerScoreModule(
        ModelConfig(
            n=c.n,
            hidden_dim=c.width,
            time_dim=c.time_dim,
            ff_dim=c.ff,
            n_layers=c.layers,
            n_heads=c.heads,
            dropout=c.dropout,
            positional=c.positional,
            input_drop=c.input_drop,
            use_cnn=bool(c.cnn),
            mixed=c.bf16,
            **opts,
        )
    )


def initialize(net, key):
    cfg = net.config
    shape = (
        (1, cfg.n, cfg.cnn_in_channels, cfg.image_size, cfg.num_digits * cfg.image_size)
        if cfg.use_cnn
        else (1, cfg.n, cfg.item_dim)
    )
    return net.init(key, j.zeros((1, cfg.n)), j.ones((1,)), j.zeros(shape), train=False)


def count_parameters(c):
    variables = jax.eval_shape(lambda: initialize(network(c), R.PRNGKey(0)))
    return sum(int(x.size) for x in jax.tree.leaves(variables["params"]))


def update_fn(net, c, tx):
    def update(state, x, order, key, lr, rate):
        params, stats, opt, ema = state
        kt, ke, kd = R.split(R.fold_in(key, jax.lax.axis_index("gpu")), 3)
        t = R.uniform(kt, (len(x),), minval=c.t_min)
        a, b = alpha_sigma(t[:, None], c.beta_min, c.beta_max)
        y = c.scale * perm_to_vertex(order)
        eps = center(R.normal(ke, order.shape))
        z = center(a * y + b * eps)

        def loss(p):
            out, aux = net.apply(
                {"params": p, "batch_stats": stats},
                z,
                t,
                x,
                train=True,
                rngs={"dropout": kd},
                mutable=["batch_stats"],
                batch_stats_axis_name="gpu",
            )
            err = (out - (eps if c.target == "epsilon" else y)) ** 2
            val = err.sum(1).mean() if c.target == "epsilon" or not c.cnn else err.mean()
            return val, aux.get("batch_stats", {})

        (val, stats), grads = jax.value_and_grad(loss, has_aux=True)(params)
        grads = jax.lax.pmean(grads, "gpu")
        updates, opt = tx.update(grads, opt, params)
        params = jax.tree.map(lambda p, u: p - lr * u, params, updates)
        ema = jax.tree.map(lambda e, p: e + rate * (p - e), ema, params)
        return (params, stats, opt, ema), jax.lax.pmean(val, "gpu")

    return jax.pmap(update, axis_name="gpu", in_axes=(0, 0, 0, None, None, None))


def sampler(net, c, method):
    steps = c.ddim_steps if method == "ddim" else c.em_steps

    @jax.jit
    def predict(p, stats, x, key):
        h = x
        if c.cnn:
            h = ImageCNN(net.config).apply(
                {"params": p["cnn"], "batch_stats": stats["cnn"]}, x, False
            )
        z = center(R.normal(key, x.shape[:2]))
        dt = (1.0 - 0.001) / steps

        def step(i, state):
            time = j.where(i == 0, 1.0, c.second_time) if method == "ddim" else 1.0 - i * dt
            a, b = alpha_sigma(time, c.beta_min, c.beta_max)
            pred = net.apply(
                {"params": p, "batch_stats": stats}, state, j.full((len(x),), time), h, train=False
            )
            if method == "ddim":
                clean = pred if c.target == "vertex" else (state - b * pred) / a
                aa, bb = alpha_sigma(c.second_time, c.beta_min, c.beta_max)
                return center(j.where(i == 1, clean, aa * clean + bb * (state - a * clean) / b))
            score = (a * pred - state) / (b * b) if c.target == "vertex" else -pred / b
            bd = beta(time, c.beta_min, c.beta_max) * dt
            noise = center(R.normal(R.fold_in(key, i + 1), state.shape))
            return center(state + bd * (0.5 * state + score) + j.sqrt(bd) * noise)

        z = jax.lax.fori_loop(0, steps, step, z)
        return decode_perm(z), j.isfinite(z).all()

    return predict


class Engine:
    rank = 0
    world = 1  # data are sharded inside this single process

    def __init__(self, c, seed, train):
        self.c = c
        self.key = R.PRNGKey(seed)
        self.net = network(c)
        self.devices = jax.local_devices()
        self.device_count = len(self.devices)
        self.platform = jax.default_backend()
        if train and c.train.batch_size % self.device_count:
            raise ValueError("Global batch must be divisible by the number of JAX devices")
        self.infer = {m: sampler(self.net, c, m) for m in ("ddim", "em")}
        var = initialize(self.net, R.fold_in(self.key, 0))
        p, s = var["params"], var.get("batch_stats", {})
        if sum(x.size for x in jax.tree.leaves(p)) != c.parameters:
            raise ValueError("Flax parameter mismatch")
        self.state = None
        self.initial = (p, s)
        self.raw_params = None
        if train:
            t = c.train
            self.tx = optax.chain(
                optax.clip_by_global_norm(t.clip),
                optax.scale_by_adam(b1=t.beta1, b2=t.beta2, eps=t.eps),
                optax.add_decayed_weights(t.weight_decay),
            )
            self.update = update_fn(self.net, c, self.tx)

    def start(self):
        p, s = self.initial
        self.state = self._replicate((p, s, self.tx.init(p), p))
        self.initial = None

    def _replicate(self, state):
        mesh = jax.sharding.Mesh(np.array(self.devices), ("device",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("device"))

        def replicate(x):
            return jax.make_array_from_single_device_arrays(
                (len(self.devices), *x.shape),
                sharding,
                [jax.device_put(x[None], dev) for dev in self.devices],
            )

        return jax.tree.map(replicate, state)

    def _first(self, tree):
        return jax.tree.map(lambda x: x.addressable_shards[0].data[0], tree)

    def train_step(self, x, y, i):
        t = self.c.train

        def shards(a):
            return a.reshape((self.device_count, -1, *a.shape[1:]))

        self.state, val = self.update(
            self.state,
            shards(normalize(x)),
            shards(y),
            R.fold_in(self.key, i + 1),
            np.float32(learning_rate(t, i)),
            np.float32(max(1.0 - t.ema, 1.0 / (i + 1))),
        )
        return float(val[0])

    def _variables(self, variant):
        if variant not in ("ema", "raw"):
            raise ValueError(variant)
        if self.state is not None:
            return self._first((self.state[3 if variant == "ema" else 0], self.state[1]))
        if variant == "ema":
            return self.initial
        if self.raw_params is None:
            raise ValueError("Missing raw checkpoint")
        return self.raw_params, self.initial[1]

    def evaluate_mode(self):
        self.evaluation = {"ema": self._variables("ema")}
        if self.state is not None or self.raw_params is not None:
            self.evaluation["raw"] = self._variables("raw")

    def _sample(self, name, x, key, variant):
        order, ok = self.infer[name](*self.evaluation[variant], x, key)
        if not bool(ok):
            raise FloatingPointError(f"Non-finite diffusion state ({variant}/{name})")
        return np.asarray(order)

    def predict(self, x, key, variant="ema"):
        return self._sample(self.c.sampler, normalize(x), R.PRNGKey(key), variant)

    def predict_both(self, x, key, variant="ema"):
        """Both solvers and both parameter variants share the initial Gaussian."""
        x, key = normalize(x), R.PRNGKey(key)
        return {name: self._sample(name, x, key, variant) for name in self.infer}

    def weights(self, variant="ema"):
        p, s = self._variables(variant)
        flat = traverse_util.flatten_dict({"params": p, "batch_stats": s}, sep="/")
        return {k: np.asarray(v) for k, v in flat.items()}

    def load_pair(self, ema, raw):
        self.load_weights(ema)
        raw_tree = traverse_util.unflatten_dict({k: j.asarray(v) for k, v in raw.items()}, sep="/")
        self.raw_params = raw_tree["params"]

    def load_weights(self, weights):
        check_weights(weights, self.weights())
        var = traverse_util.unflatten_dict({k: j.asarray(v) for k, v in weights.items()}, sep="/")
        self.initial = var["params"], var.get("batch_stats", {})

    def save(self, path, meta):
        state = jax.device_get(self._first(self.state))
        path.write_bytes(
            serialization.msgpack_serialize(
                {"state": serialization.to_state_dict(state), "meta": meta}
            )
        )

    def resume(self, path):
        obj = serialization.msgpack_restore(path.read_bytes())
        p, s = self.initial
        state = serialization.from_state_dict((p, s, self.tx.init(p), p), obj["state"])
        self.state = self._replicate(state)
        self.initial = None
        return obj["meta"]

    def barrier(self):
        pass
