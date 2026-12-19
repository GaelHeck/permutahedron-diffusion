"""Contextualized generalized Plackett–Luce likelihood, section 3.3."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Biaffine(nn.Module):
    """s[i,k] = d_i^T W e_k + u^T d_i + v^T e_k + b. No attention rescaling."""

    def __init__(self, width):
        super().__init__()
        self.W = nn.Parameter(torch.empty(width, width))
        nn.init.xavier_uniform_(self.W)
        self.u = nn.Parameter(torch.zeros(width))
        self.v = nn.Parameter(torch.zeros(width))
        self.b = nn.Parameter(torch.zeros(()))

    def forward(self, d: Tensor, e: Tensor) -> Tensor:
        return (
            (d @ self.W) @ e.transpose(1, 2)
            + (d @ self.u).unsqueeze(-1)
            + (e @ self.v).unsqueeze(1)
            + self.b
        )


def mask_prefix(logits: Tensor, order: Tensor) -> Tensor:
    """Exclude exactly the items picked strictly before each row, never its label."""
    # selected_at[k] is the position where item k was picked.
    selected_at = order.argsort(1)
    rows = torch.arange(order.size(1), device=order.device)
    return logits.masked_fill(selected_at[:, None, :] < rows[None, :, None], -torch.inf)


def nll(logits: Tensor, order: Tensor) -> Tensor:
    """Sum conditional NLLs within each permutation, then average the batch."""
    masked = mask_prefix(logits.float(), order)
    return F.cross_entropy(masked.transpose(1, 2), order, reduction="none").sum(1).mean()


def select(logits: Tensor, used: Tensor, strategy: str, rng=None) -> Tensor:
    feasible = logits.float().masked_fill(used, -torch.inf)
    if strategy == "greedy":
        return feasible.argmax(-1, keepdim=True)
    if strategy == "sample":
        return torch.multinomial(feasible.softmax(-1), 1, generator=rng)
    raise ValueError(strategy)
