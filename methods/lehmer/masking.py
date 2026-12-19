"""Code inputs, prediction targets and visibility (fig. 4, appendix D.4)."""

import torch
from torch import Tensor


def attention_mask(n: int, mode: str) -> Tensor:
    if mode not in ("mlm", "ar"):
        raise ValueError(mode)
    # PyTorch src_mask: True blocks attention. Patch queries never read codes.
    blocked = torch.zeros(2 * n, 2 * n, dtype=torch.bool)
    blocked[:n, n:] = True
    if mode == "ar":
        blocked[n:, n:] = torch.ones(n, n, dtype=torch.bool).triu(1)
    return blocked


def invalid_classes(n: int) -> Tensor:
    i = torch.arange(n)
    return i[:, None] + i[None, :] >= n


def training_inputs(target: Tensor, mode: str, policy: str = "uniform") -> tuple[Tensor, Tensor]:
    """Special token n means MASK for MLM and BOS for AR (separate models)."""
    b, n = target.shape
    if mode == "ar":
        shifted = torch.cat((target.new_full((b, 1), n), target[:, :-1]), dim=1)
        return shifted, torch.ones_like(target, dtype=torch.bool)
    if mode != "mlm":
        raise ValueError(mode)
    if policy == "uniform":
        # Any-order objective. The exact distribution is not given in the paper.
        count = torch.randint(1, n + 1, (b, 1), device=target.device)
        ranks = torch.rand(b, n, device=target.device, dtype=torch.float64).argsort(1)
        hidden = ranks < count
    elif policy == "all":
        hidden = torch.ones_like(target, dtype=torch.bool)
    else:
        raise ValueError(policy)
    return target.masked_fill(hidden, n), hidden
