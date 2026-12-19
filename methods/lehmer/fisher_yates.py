"""Forward (left-to-right), zero-based Fisher–Yates offsets. Severo et al., D.2."""

import torch
from torch import Tensor


def _identity(x: Tensor) -> Tensor:
    if x.ndim < 1 or x.shape[-1] == 0 or x.dtype != torch.long:
        raise ValueError("Expected int64 [..., n] with n >= 1")
    return torch.arange(x.shape[-1], device=x.device).expand_as(x).clone()


def _swap(base: Tensor, i: int, j: Tensor) -> None:
    # Save both values before mutation, including the no-op case j == i.
    right = base.gather(-1, j)
    base.scatter_(-1, j, base[..., i : i + 1].clone())
    base[..., i : i + 1] = right


def encode(order: Tensor, *, check: bool = True) -> Tensor:
    """Map a restoration order to its unique offset sequence."""
    base = _identity(order)
    if check and not torch.equal(order.sort(dim=-1).values, base):
        raise ValueError("Invalid permutation")
    offsets = torch.zeros_like(order)
    for i in range(order.shape[-1] - 1):
        # A fixed-size search avoids GPU synchronisation from nonzero().
        j = (base == order[..., i : i + 1]).int().argmax(-1, keepdim=True)
        offsets[..., i : i + 1] = j - i
        _swap(base, i, j)
    return offsets


def decode(offsets: Tensor, *, check: bool = True) -> Tensor:
    """Apply swaps (i, i + f_i) to the identity, with 0 <= f_i < n - i."""
    base = _identity(offsets)
    if check and ((offsets < 0) | (offsets + base >= offsets.shape[-1])).any():
        raise ValueError("Offset outside Fisher-Yates support")
    for i in range(offsets.shape[-1] - 1):
        _swap(base, i, i + offsets[..., i : i + 1])
    return base
