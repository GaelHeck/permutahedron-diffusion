"""MovieLens insertion-vector MLM, Severo et al., ICLR 2026, §5.3 and D.3.

An order lists input indices from most to least preferred. V[i] is the position
at which movie i is inserted into the order of movies 0, ..., i-1. Thus V[0]=0
and 0 <= V[i] <= i. The separate symbol n denotes an unknown insertion.
"""

import torch
from torch import Tensor, nn

from .lehmer.masking import attention_mask
from .lehmer.sampling import choose
from .torch_layers import positions


def encode(order: Tensor) -> Tensor:
    """Count preferred predecessors in input order, using zero-based slots."""
    ranks = order.argsort(-1)
    return (ranks.unsqueeze(-2) < ranks.unsqueeze(-1)).tril(-1).sum(-1)


def decode(code: Tensor, *, check: bool = True) -> Tensor:
    """Insert each new movie without changing the order of any previous pair."""
    n = code.size(-1)
    if check and ((code < 0) | (code > torch.arange(n, device=code.device))).any():
        raise ValueError("Invalid insertion slot")
    ranks = code.clone()
    for i in range(1, n):
        earlier = ranks[..., :i]
        earlier.add_((earlier >= code[..., i : i + 1]).to(ranks.dtype))
    return ranks.argsort(-1)


def training_inputs(code: Tensor, rng=None) -> tuple[Tensor, Tensor]:
    """Any-order MLM. Keep V[0] fixed and hide a uniform count of other slots."""
    b, n = code.shape
    counts = torch.randint(1, n, (b, 1), generator=rng, device=code.device)
    priorities = torch.rand(b, n - 1, generator=rng, device=code.device, dtype=torch.float64)
    hidden = torch.zeros_like(code, dtype=torch.bool)
    hidden[:, 1:] = priorities.argsort(1) < counts
    return code.masked_fill(hidden, n), hidden


class InsertionMLM(nn.Module):
    """The first n tokens are movie IDs, the last n are masked insertion labels."""

    def __init__(self, cfg):
        super().__init__()
        n, d = cfg.n, cfg.width
        self.n = n
        self.movie = nn.Embedding(cfg.data.num_movies, d)
        self.slot = nn.Embedding(n + 1, d)
        self.register_buffer("position", positions(2 * n, d))
        self.register_buffer("blocked", attention_mask(n, "mlm"))
        self.register_buffer("invalid", torch.ones(n, n, dtype=torch.bool).triu(1))
        self.drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, cfg.dropout, batch_first=True)
            for _ in range(cfg.layers)
        )
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.head = nn.Linear(d, n)

    def forward(self, movies: Tensor, slots: Tensor) -> Tensor:
        x = torch.cat((self.movie(movies), self.slot(slots) + self.movie(movies)), dim=1)
        x = self.drop(x + self.position)
        for layer in self.layers:
            x = layer(x, src_mask=self.blocked)
        logits = self.head(self.norm(x[:, self.n :]))
        return logits.masked_fill(self.invalid, -torch.inf)


@torch.inference_mode()
def predict(model: InsertionMLM, x: Tensor, strategy: str, rng=None) -> Tensor:
    """One conditional pass with a fixed observed prefix. No target is supplied."""
    if model.training:
        raise ValueError("Call model.eval() before prediction")
    movies, observed = x.long().unbind(-1)
    logits = model(movies, observed)
    slots = torch.where(observed == model.n, choose(logits, strategy, rng), observed)
    return decode(slots, check=False)
