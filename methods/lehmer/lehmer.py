"""Standard right Lehmer code on the list of shuffled indices in restoration order."""

import torch

from .fisher_yates import _identity


def encode(order, *, check=True):
    n = order.size(-1)
    if check and not torch.equal(order.sort(-1).values, _identity(order)):
        raise ValueError("invalid permutation")
    idx = torch.arange(n, device=order.device)
    return ((order.unsqueeze(-1) > order.unsqueeze(-2)) & (idx[:, None] < idx)).sum(-1)


def decode(code, *, check=True):
    if check and ((code < 0) | (code + _identity(code) >= code.size(-1))).any():
        raise ValueError("invalid Lehmer digit")
    order = code.clone()
    for i in reversed(range(code.size(-1) - 1)):
        tail = order[..., i + 1 :]
        tail.add_((tail >= order[..., i : i + 1]).long())
    return order
