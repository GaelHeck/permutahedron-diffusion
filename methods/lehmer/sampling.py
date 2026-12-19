"""Generation without ground truth. Cache only the CNN features across NFEs."""

import torch
from torch import Tensor

from . import fisher_yates, lehmer
from .model import CodeModel


def choose(logits: Tensor, strategy: str, rng: torch.Generator | None) -> Tensor:
    if strategy == "greedy":
        return logits.argmax(-1)
    if strategy == "sample":
        probs = logits.float().softmax(-1)
        return torch.multinomial(probs.reshape(-1, probs.size(-1)), 1, generator=rng).reshape(
            probs.shape[:-1]
        )
    raise ValueError(strategy)


@torch.inference_mode()
def predict(
    model: CodeModel,
    patches: Tensor,
    strategy: str = "greedy",
    nfe: int | None = None,
    rng: torch.Generator | None = None,
) -> Tensor:
    if model.training:
        raise ValueError("Call model.eval() before prediction")
    batch, n = patches.shape[:2]
    tokens = torch.full((batch, n), n, dtype=torch.long, device=patches.device)
    visual = model.cnn(patches)
    if model.mode == "ar":
        if nfe not in (None, n):
            raise ValueError(f"AR uses {n} neural evaluations")
        draws = torch.empty_like(tokens)
        for i in range(n):
            draws[:, i] = choose(model.logits(visual, tokens)[:, i], strategy, rng)
            if i + 1 < n:
                tokens[:, i + 1] = draws[:, i]
    else:
        nfe = 1 if nfe is None else nfe
        if not 1 <= nfe <= n:
            raise ValueError(f"Expected 1 <= nfe <= {n}")
        if nfe == 1:
            draws = choose(model.logits(visual, tokens), strategy, rng)
        else:
            # Random disjoint groups (figure 5), with remainder distributed evenly.
            order = torch.rand(batch, n, generator=rng, device=patches.device).argsort(1)
            for group in order.tensor_split(nfe, dim=1):
                logits = model.logits(visual, tokens).gather(1, group[..., None].expand(-1, -1, n))
                tokens.scatter_(1, group, choose(logits, strategy, rng))
            draws = tokens
    codec = lehmer if model.coding == "lehmer" else fisher_yates
    order = codec.decode(draws, check=False)
    return order.argsort(1) if getattr(model, "inverse", False) else order
