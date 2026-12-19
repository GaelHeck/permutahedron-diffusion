from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn

from .geometry import project_H

Array = jax.Array
Params = Any


@dataclass(frozen=True)
class ModelConfig:
    positional: bool = True
    input_drop: bool = True
    mixed: bool = False
    second_pool: bool = True
    kind: str = "transformer"
    n: int = 32
    item_dim: int = 0
    hidden_dim: int = 256
    time_dim: int = 128
    ff_dim: int | None = None
    n_layers: int = 6
    n_heads: int = 8
    dropout: float = 0.1
    use_cnn: bool = False
    image_size: int = 28
    num_digits: int = 4
    cnn_in_channels: int = 1
    cnn_hidden_channels1: int = 32
    cnn_hidden_channels2: int = 64
    cnn_kernel_size1: int = 5
    cnn_kernel_size2: int = 5
    cnn_stride1: int = 1
    cnn_stride2: int = 1
    cnn_padding1: int = 2
    cnn_padding2: int = 2
    bn_momentum: float = 0.1
    bn_eps: float = 1.0e-5


def _ff_dim(config: ModelConfig) -> int:
    return config.ff_dim if config.ff_dim is not None else 4 * config.hidden_dim


def _source_timestep_embedding(t: Array, dim: int, max_period: int = 10000) -> Array:
    """SymmetricDiffusers/OpenAI-style scalar timestep embedding."""
    t = jnp.asarray(t, dtype=jnp.float32)
    half = dim // 2
    if half == 0:
        return jnp.zeros((t.shape[0], 0), dtype=t.dtype)
    freqs = jnp.exp(-math.log(float(max_period)) * jnp.arange(half, dtype=t.dtype) / half)
    args = t[:, None] * freqs[None, :]
    emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
    if dim % 2:
        emb = jnp.pad(emb, ((0, 0), (0, 1)))
    return emb


def _scalar_embedding(x: Array, dim: int, temperature: int = 10000) -> Array:
    """SymmetricDiffusers ScalarEmbedding adapted to continuous z values."""
    x = jnp.asarray(x, dtype=jnp.float32)
    idx = jnp.arange(dim, dtype=x.dtype)
    dim_t = temperature ** (2.0 * jnp.floor(idx / 2.0) / float(dim))
    pos = x[..., None] / dim_t
    return jnp.where((jnp.arange(dim) % 2) == 0, jnp.sin(pos), jnp.cos(pos))


def _positional_encoding(n: int, dim: int, dtype: jnp.dtype = jnp.float32) -> Array:
    position = jnp.arange(n, dtype=dtype)[:, None]
    idx = jnp.arange(dim, dtype=dtype)
    div_term = jnp.exp(-math.log(10000.0) * (2.0 * jnp.floor(idx / 2.0)) / float(dim))
    angles = position * div_term[None, :]
    pe = jnp.where((jnp.arange(dim) % 2) == 0, jnp.sin(angles), jnp.cos(angles))
    return pe


def _dense_kernel_init(key: Array, shape: tuple[int, ...], dtype: Any = jnp.float32) -> Array:
    in_dim, out_dim = int(shape[-2]), int(shape[-1])
    limit = math.sqrt(6.0 / float(in_dim + out_dim))
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit, dtype=dtype)


def _conv_kernel_init(key: Array, shape: tuple[int, ...], dtype: Any = jnp.float32) -> Array:
    spatial_size = math.prod(int(v) for v in shape[:-2])
    in_channels = int(shape[-2])
    out_channels = int(shape[-1])
    fan_in = in_channels * spatial_size
    fan_out = out_channels * spatial_size
    limit = math.sqrt(6.0 / float(fan_in + fan_out))
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit, dtype=dtype)


def _dense(features: int, name: str, *, mixed: bool = False) -> nn.Dense:
    # Only the matrix computation uses BF16. Master weights and AdamW stay FP32.
    return nn.Dense(
        features,
        dtype=jnp.bfloat16 if mixed else None,
        param_dtype=jnp.float32,
        kernel_init=_dense_kernel_init,
        bias_init=nn.initializers.zeros,
        name=name,
    )


def _prepare_sort_mnist_images(item_features: Array, config: ModelConfig) -> Array:
    """Return images as (batch * n, H, W, C), matching ImageCNN layout."""
    x = jnp.asarray(item_features, dtype=jnp.float32)
    batch_size, n = x.shape[:2]
    height = config.image_size
    width = config.image_size * config.num_digits
    channels = config.cnn_in_channels

    if x.ndim == 3:
        x = x.reshape((batch_size, n, channels, height, width))
    elif x.ndim == 4:
        x = x[:, :, None, :, :]
    elif x.ndim != 5:
        raise ValueError(
            f"ImageCNN expects flattened, BCHW, or BHWC item images, got shape {x.shape}"
        )

    if x.shape[2] == channels:
        x = jnp.transpose(x, (0, 1, 3, 4, 2))
    elif x.shape[-1] != channels:
        raise ValueError(f"Unexpected image channel layout for shape {x.shape}")

    return x.reshape((batch_size * n, height, width, channels))


class FlaxMLP(nn.Module):
    features: tuple[int, ...]
    activation: str = "gelu"
    mixed: bool = False

    @nn.compact
    def __call__(self, x: Array) -> Array:
        h = x
        for i, dim in enumerate(self.features):
            # Keep the scalar rank readout in FP32 before centering and sorting.
            h = _dense(dim, name=f"dense_{i}", mixed=self.mixed and i < len(self.features) - 1)(h)
            if i < len(self.features) - 1:
                if self.activation == "gelu":
                    h = jax.nn.gelu(h)
                elif self.activation == "relu":
                    h = jax.nn.relu(h)
                elif self.activation == "silu":
                    h = jax.nn.silu(h)
                else:
                    raise ValueError(f"Unknown activation: {self.activation}")
        return h


class TimeMLP(nn.Module):
    time_dim: int
    hidden_dim: int
    mixed: bool = False

    @nn.compact
    def __call__(self, t: Array) -> Array:
        emb = _source_timestep_embedding(t, self.time_dim)
        h = jax.nn.silu(_dense(self.hidden_dim, name="dense_0", mixed=self.mixed)(emb))
        return _dense(self.hidden_dim, name="dense_1", mixed=self.mixed)(h)


class ExactBatchNormNHWC(nn.Module):
    channels: int
    momentum: float = 0.1
    eps: float = 1.0e-5

    @nn.compact
    def __call__(self, x: Array, train: bool, axis_name: str | None = None) -> Array:
        x = x.astype(jnp.float32)
        scale = self.param("scale", nn.initializers.ones, (self.channels,))
        bias = self.param("bias", nn.initializers.zeros, (self.channels,))
        running_mean = self.variable(
            "batch_stats",
            "running_mean",
            lambda: jnp.zeros((self.channels,), dtype=jnp.float32),
        )
        running_var = self.variable(
            "batch_stats",
            "running_var",
            lambda: jnp.ones((self.channels,), dtype=jnp.float32),
        )

        if train:
            local_count = x.shape[0] * x.shape[1] * x.shape[2]
            count = jnp.asarray(local_count, dtype=jnp.float32)
            if axis_name is None:
                batch_mean = jnp.mean(x, axis=(0, 1, 2))
                batch_var = jnp.mean((x - batch_mean[None, None, None, :]) ** 2, axis=(0, 1, 2))
                global_count = count
            else:
                x_stats = x.astype(jnp.float32)
                local_sum = jnp.sum(x_stats, axis=(0, 1, 2))
                local_sum_sq = jnp.sum(jnp.square(x_stats), axis=(0, 1, 2))
                global_sum = jax.lax.psum(local_sum, axis_name)
                global_sum_sq = jax.lax.psum(local_sum_sq, axis_name)
                global_count = jax.lax.psum(count, axis_name)
                batch_mean = global_sum / global_count
                batch_var = jnp.maximum(global_sum_sq / global_count - jnp.square(batch_mean), 0.0)
            correction = count / float(max(local_count - 1, 1))
            if axis_name is not None:
                correction = global_count / jnp.maximum(global_count - 1.0, 1.0)
            running_var_update = batch_var * correction
            running_mean.value = (
                1.0 - self.momentum
            ) * running_mean.value + self.momentum * batch_mean
            running_var.value = (
                1.0 - self.momentum
            ) * running_var.value + self.momentum * running_var_update
            mean = batch_mean
            var = batch_var
        else:
            mean = running_mean.value
            var = running_var.value

        y = (x - mean[None, None, None, :]) * jax.lax.rsqrt(var[None, None, None, :] + self.eps)
        y = y * scale[None, None, None, :] + bias[None, None, None, :]
        return y


class ImageCNN(nn.Module):
    config: ModelConfig

    @nn.compact
    def __call__(
        self,
        item_features: Array,
        train: bool,
        batch_stats_axis_name: str | None = None,
    ) -> Array:
        batch_size, n = item_features.shape[:2]
        config = self.config

        x = _prepare_sort_mnist_images(item_features, config)
        x = nn.Conv(
            dtype=jnp.bfloat16 if config.mixed else jnp.float32,
            features=config.cnn_hidden_channels1,
            kernel_size=(config.cnn_kernel_size1, config.cnn_kernel_size1),
            strides=(config.cnn_stride1, config.cnn_stride1),
            padding=(
                (config.cnn_padding1, config.cnn_padding1),
                (config.cnn_padding1, config.cnn_padding1),
            ),
            kernel_init=_conv_kernel_init,
            bias_init=nn.initializers.zeros,
            name="conv1",
        )(x)
        x = ExactBatchNormNHWC(
            config.cnn_hidden_channels1,
            momentum=config.bn_momentum,
            eps=config.bn_eps,
            name="bn1",
        )(x, train=train, axis_name=batch_stats_axis_name)
        x = jax.nn.relu(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding="VALID")

        x = nn.Conv(
            dtype=jnp.bfloat16 if config.mixed else jnp.float32,
            features=config.cnn_hidden_channels2,
            kernel_size=(config.cnn_kernel_size2, config.cnn_kernel_size2),
            strides=(config.cnn_stride2, config.cnn_stride2),
            padding=(
                (config.cnn_padding2, config.cnn_padding2),
                (config.cnn_padding2, config.cnn_padding2),
            ),
            kernel_init=_conv_kernel_init,
            bias_init=nn.initializers.zeros,
            name="conv2",
        )(x)
        x = ExactBatchNormNHWC(
            config.cnn_hidden_channels2,
            momentum=config.bn_momentum,
            eps=config.bn_eps,
            name="bn2",
        )(x, train=train, axis_name=batch_stats_axis_name)
        x = jax.nn.relu(x)
        if config.second_pool:
            x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding="VALID")
        x = x.reshape((batch_size * n, -1))
        x = _dense(config.hidden_dim, name="mlp", mixed=config.mixed)(x)
        return x.reshape((batch_size, n, config.hidden_dim))


class SelfAttention(nn.Module):
    hidden_dim: int
    n_heads: int
    dropout: float = 0.0
    mixed: bool = False

    @nn.compact
    def __call__(self, x: Array, train: bool) -> Array:
        batch_size, n, hidden_dim = x.shape
        if hidden_dim % self.n_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by n_heads={self.n_heads}")
        head_dim = hidden_dim // self.n_heads

        def split_heads(y: Array) -> Array:
            y = y.reshape((batch_size, n, self.n_heads, head_dim))
            return jnp.transpose(y, (0, 2, 1, 3))

        q = split_heads(_dense(self.hidden_dim, name="q", mixed=self.mixed)(x))
        k = split_heads(_dense(self.hidden_dim, name="k", mixed=self.mixed)(x))
        v = split_heads(_dense(self.hidden_dim, name="v", mixed=self.mixed)(x))
        # Accumulate QK in FP32 for the scaling and softmax.
        scores = jnp.einsum(
            "bhid,bhjd->bhij", q, k, preferred_element_type=jnp.float32 if self.mixed else None
        )
        attn = jax.nn.softmax(scores / math.sqrt(float(head_dim)), axis=-1)
        attn = nn.Dropout(rate=self.dropout, name="attn_dropout")(attn, deterministic=not train)
        y = jnp.einsum("bhij,bhjd->bhid", attn.astype(v.dtype), v)
        y = jnp.transpose(y, (0, 2, 1, 3)).reshape((batch_size, n, hidden_dim))
        return _dense(self.hidden_dim, name="out", mixed=self.mixed)(y)


class TransformerEncoderLayer(nn.Module):
    hidden_dim: int
    ff_dim: int
    n_heads: int
    dropout: float
    mixed: bool = False

    @nn.compact
    def __call__(self, x: Array, train: bool) -> Array:
        attn_out = SelfAttention(
            self.hidden_dim,
            self.n_heads,
            dropout=self.dropout,
            mixed=self.mixed,
            name="attn",
        )(x, train=train)
        attn_out = nn.Dropout(rate=self.dropout, name="attn_out_dropout")(
            attn_out, deterministic=not train
        )
        h = nn.LayerNorm(epsilon=1.0e-5, name="ln1")(x + attn_out)
        ff_hidden = jax.nn.relu(_dense(self.ff_dim, name="ff_0", mixed=self.mixed)(h))
        ff_hidden = nn.Dropout(rate=self.dropout, name="ff_hidden_dropout")(
            ff_hidden, deterministic=not train
        )
        ff_out = _dense(self.hidden_dim, name="ff_1", mixed=self.mixed)(ff_hidden)
        ff_out = nn.Dropout(rate=self.dropout, name="ff_out_dropout")(
            ff_out, deterministic=not train
        )
        return nn.LayerNorm(epsilon=1.0e-5, name="ln2")(h + ff_out)


class TransformerScoreModule(nn.Module):
    config: ModelConfig

    @nn.compact
    def __call__(
        self,
        z_t: Array,
        t: Array,
        item_features: Array | None = None,
        mask: Array | None = None,
        train: bool = False,
        batch_stats_axis_name: str | None = None,
    ) -> Array:
        config = self.config
        batch_size, n = z_t.shape
        ff_dim = _ff_dim(config)

        if item_features is None:
            item_tokens = jnp.zeros((batch_size, n, config.hidden_dim), dtype=z_t.dtype)
        elif (
            config.use_cnn
            and item_features.ndim == 3
            and item_features.shape[-1] == config.hidden_dim
        ):
            item_tokens = item_features
        elif config.use_cnn:
            item_tokens = ImageCNN(config, name="cnn")(
                item_features,
                train=train,
                batch_stats_axis_name=batch_stats_axis_name,
            )
        elif config.item_dim <= 0:
            item_tokens = jnp.zeros((batch_size, n, config.hidden_dim), dtype=z_t.dtype)
        else:
            item_tokens = _dense(config.hidden_dim, name="item_proj", mixed=config.mixed)(
                item_features.astype(z_t.dtype)
            )

        z_tokens = _dense(config.hidden_dim, name="z_proj", mixed=config.mixed)(
            _scalar_embedding(z_t, config.hidden_dim).astype(z_t.dtype)
        )
        time_tokens = TimeMLP(
            config.time_dim, config.hidden_dim, mixed=config.mixed, name="time_mlp"
        )(t)[:, None, :]
        pos_tokens = _positional_encoding(n, config.hidden_dim, dtype=z_t.dtype)[None, :, :]

        # All residual additions and LayerNorms use an FP32 stream.
        if config.mixed:
            z_tokens = z_tokens.astype(jnp.float32)
        h = item_tokens + z_tokens + (pos_tokens if config.positional else 0.0)
        h = nn.Dropout(rate=config.dropout if config.input_drop else 0.0, name="input_dropout")(
            h, deterministic=not train
        )
        h = h + time_tokens
        if mask is not None:
            h = h * mask.astype(h.dtype)[..., None]
        for i in range(config.n_layers):
            h = TransformerEncoderLayer(
                config.hidden_dim,
                ff_dim,
                config.n_heads,
                config.dropout,
                mixed=config.mixed,
                name=f"layer_{i}",
            )(h, train=train)
            if mask is not None:
                h = h * mask.astype(h.dtype)[..., None]
        h = nn.LayerNorm(epsilon=1.0e-5, name="norm")(h)
        out = FlaxMLP((ff_dim, 1), mixed=config.mixed, name="head")(h).squeeze(-1)
        return project_H(out, mask=mask)
