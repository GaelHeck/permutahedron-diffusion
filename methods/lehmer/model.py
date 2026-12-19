"""Masked prediction of Lehmer or Fisher–Yates digits."""

import torch
from torch import Tensor, nn

from ..torch_layers import ImageCNN, TimeEmbedding, positions
from .masking import attention_mask, invalid_classes


class CodeModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.coding = cfg.coding
        self.n = n = cfg.n
        self.inverse, self.aligned = cfg.inverse, cfg.aligned
        self.mode = cfg.mode
        width, heads, dropout, layers, ff = cfg.width, cfg.heads, cfg.dropout, cfg.layers, cfg.ff
        self.cnn = ImageCNN(cfg) if cfg.cnn else nn.Linear(cfg.data.num_movies + 2, cfg.width)
        self.token = nn.Embedding(n + 1, width)
        self.clock = TimeEmbedding(width, cfg.time_dim)
        pos = positions(2 * n, width)
        pos[:, :n] *= cfg.visual_position_scale
        self.register_buffer("position", pos)
        self.register_buffer("blocked", attention_mask(n, cfg.mode))
        self.register_buffer("invalid", invalid_classes(n))
        self.dropout = nn.Dropout(dropout)
        # Construct layers independently as in SymDiff (no identical cloned weights).
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(width, heads, ff, dropout, batch_first=True)
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.head = nn.Linear(width, n)

    def logits(self, visual: Tensor, tokens: Tensor) -> Tensor:
        count = (tokens == self.n).sum(1)
        if self.mode == "ar":
            count = torch.zeros_like(count)
        visual = visual + self.clock(count)[:, None]
        code = self.token(tokens)
        if self.aligned:
            code = code + visual
        x = self.dropout(torch.cat((visual, code), dim=1) + self.position)
        for layer in self.layers:
            x = layer(x, src_mask=self.blocked)
        out = self.head(self.norm(x[:, self.n :]))
        return out.masked_fill(self.invalid, -torch.inf)

    def forward(self, patches: Tensor, tokens: Tensor) -> Tensor:
        return self.logits(self.cnn(patches), tokens)
