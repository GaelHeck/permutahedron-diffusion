from __future__ import annotations

import jax
import jax.numpy as jnp

Array = jax.Array


def beta(t: Array, beta_min: float = 0.1, beta_max: float = 20.0) -> Array:
    t = jnp.asarray(t)
    return beta_min + t * (beta_max - beta_min)


def gamma(t: Array, beta_min: float = 0.1, beta_max: float = 20.0) -> Array:
    t = jnp.asarray(t)
    return beta_min * t + 0.5 * (beta_max - beta_min) * t**2


def alpha_sigma(
    t: Array,
    beta_min: float = 0.1,
    beta_max: float = 20.0,
) -> tuple[Array, Array]:
    g = gamma(t, beta_min=beta_min, beta_max=beta_max)
    alpha = jnp.exp(-0.5 * g)
    sigma = jnp.sqrt(jnp.maximum(1.0 - alpha**2, 1.0e-12))
    return alpha, sigma


def log_snr(t: Array, beta_min: float = 0.1, beta_max: float = 20.0) -> Array:
    alpha, sigma = alpha_sigma(t, beta_min=beta_min, beta_max=beta_max)
    return jnp.log(alpha**2) - jnp.log(sigma**2)


def heat_time(t: Array, beta_min: float = 0.1, beta_max: float = 20.0) -> Array:
    return 0.5 * (jnp.exp(gamma(t, beta_min=beta_min, beta_max=beta_max)) - 1.0)
