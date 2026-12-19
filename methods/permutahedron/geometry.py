from __future__ import annotations

import jax
import jax.numpy as jnp

Array = jax.Array


def project_H(x: Array, axis: int = -1, mask: Array | None = None) -> Array:
    """Project vectors onto H = {x: sum_i x_i = 0}."""
    x = jnp.asarray(x)
    if mask is None:
        y = x - jnp.mean(x, axis=axis, keepdims=True)
        return y - jnp.mean(y, axis=axis, keepdims=True)

    mask = jnp.asarray(mask, dtype=bool)
    w = mask.astype(x.dtype)
    denom = jnp.maximum(jnp.sum(w, axis=axis, keepdims=True), jnp.asarray(1.0, x.dtype))
    mean = jnp.sum(x * w, axis=axis, keepdims=True) / denom
    y = (x - mean) * w
    residual = jnp.sum(y * w, axis=axis, keepdims=True) / denom
    return (y - residual) * w


def sample_gaussian_H(
    key: Array,
    shape: tuple[int, ...],
    dtype: jnp.dtype = jnp.float32,
    mask: Array | None = None,
) -> Array:
    """Sample a standard Gaussian restricted to H."""
    eps = jax.random.normal(key, shape, dtype=dtype)
    return project_H(eps, mask=mask)


def centered_ranks(n: int, dtype: jnp.dtype = jnp.float32) -> Array:
    """Return ((n - 1) / 2, ..., -(n - 1) / 2)."""
    k = jnp.arange(n, dtype=dtype)
    return (jnp.asarray(n - 1, dtype=dtype) / 2.0) - k


def perm_to_vertex(order: Array, dtype: jnp.dtype = jnp.float32) -> Array:
    """Encode order[..., k] = item at rank k as a centered permutahedron vertex."""
    order = jnp.asarray(order, dtype=jnp.int32)
    n = order.shape[-1]
    ranks = centered_ranks(n, dtype=dtype)

    flat_order = order.reshape((-1, n))
    rows = jnp.arange(flat_order.shape[0])[:, None]
    values = jnp.broadcast_to(ranks[None, :], flat_order.shape)
    flat_x = jnp.zeros(flat_order.shape, dtype=dtype).at[rows, flat_order].set(values)
    return project_H(flat_x.reshape(order.shape))


def decode_perm(z: Array, axis: int = -1) -> Array:
    """Decode by descending argsort; no matrix relaxation is used."""
    return jnp.argsort(-jnp.asarray(z), axis=axis).astype(jnp.int32)
