import torch.nn.functional as F
from torch import Tensor


def code_loss(logits: Tensor, target: Tensor, predict: Tensor) -> Tensor:
    """Per-puzzle mean CE over hidden labels only, then mean across puzzles."""
    labels = target.masked_fill(~predict, -100)
    ce = F.cross_entropy(
        logits.float().transpose(1, 2), labels, reduction="none", ignore_index=-100
    )
    return (ce.sum(1) / predict.sum(1)).mean()
