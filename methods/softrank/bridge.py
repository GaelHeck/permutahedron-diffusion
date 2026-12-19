"""Soft-rank diffusion. Latent coordinates are always indexed by the initial shuffled items."""

import math

import torch
from torch import Tensor


def reflect(x: Tensor) -> Tensor:
    """Fold R onto [0,1] with period two, including multiple wall crossings."""
    r = x.remainder(2)
    return torch.where(r <= 1, r, 2 - r)


def lift(order: Tensor) -> Tensor:
    """Order[slot] = item. The grid in Eq. (3) needs ranks[item] = slot."""
    if order.size(-1) < 2:
        raise ValueError("Need at least two items")
    return order.argsort(-1).float() / (order.size(-1) - 1)


def sorted_items(z: Tensor) -> Tensor:
    return torch.argsort(z, dim=-1, stable=True)


def to_local(clean: Tensor, current: Tensor) -> Tensor:
    """Indices in X_t, in the order that restores the clean image."""
    return current.argsort(1).gather(1, clean)


def to_global(local: Tensor, current: Tensor) -> Tensor:
    """Translate a pointer sequence in X_t to indices in the original shuffled puzzle."""
    return current.gather(1, local)


def reference(shape, device, law: str, rng=None):
    if law == "uniform":
        return torch.rand(shape, device=device, generator=rng)
    if law == "gaussian":
        return torch.randn(shape, device=device, generator=rng)
    raise ValueError(law)


def forward_bridge(z0: Tensor, z1: Tensor, t: Tensor, eta: float, noise: Tensor) -> Tensor:
    """Appendix B marginal followed by reflection. One time per example, t in [0,1]."""
    u = t.reshape(-1, 1)
    proposed = (1 - u) * z0 + u * z1 + eta * torch.sqrt(u * (1 - u)) * noise
    # Preserve the raw endpoint for the Gaussian ablation, as in algorithm 1.
    return torch.where(u == 1, z1, reflect(proposed))


def reverse_bridge(
    zt: Tensor, clean_estimate: Tensor, t: float, s: float, eta: float, noise: Tensor
) -> Tensor:
    """Algorithm 1, lines 7–10. Endpoint terms cancel in mu_s + s/t (z_t - mu_t)."""
    if not 0 <= s < t <= 1:
        raise ValueError("Expected 0 <= s < t <= 1")
    mean = (1 - s / t) * clean_estimate + (s / t) * zt
    return reflect(mean + eta * math.sqrt(s * (t - s) / t) * noise)


def training_state(clean: Tensor, steps: int, eta: float, law: str, rng=None):
    """Choose one of the K reverse inputs. Never train at the clean time zero."""
    device = clean.device
    t = torch.randint(1, steps + 1, (len(clean),), device=device, generator=rng).float() / steps
    z1 = reference(clean.shape, device, law, rng)
    noise = torch.randn(clean.shape, device=device, generator=rng)
    current = sorted_items(forward_bridge(lift(clean), z1, t, eta, noise))
    return current, t, to_local(clean, current)
