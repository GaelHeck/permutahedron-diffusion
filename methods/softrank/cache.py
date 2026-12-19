"""Incremental inference for the exact post-norm torch TransformerDecoderLayer weights."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def heads(attn: nn.MultiheadAttention, x: Tensor) -> Tensor:
    return x.unflatten(-1, (attn.num_heads, attn.head_dim)).transpose(1, 2)


def attend(attn, q, k, v):
    output = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    return attn.out_proj(output.transpose(1, 2).flatten(2))


@dataclass
class LayerCache:
    memory_k: Tensor
    memory_v: Tensor
    self_k: Tensor
    self_v: Tensor

    @classmethod
    def build(cls, layer, memory):
        attn = layer.multihead_attn
        dim = attn.embed_dim
        kv = F.linear(memory, attn.in_proj_weight[dim:], attn.in_proj_bias[dim:])
        k, v = (heads(attn, x) for x in kv.chunk(2, -1))
        return cls(k, v, torch.empty_like(k), torch.empty_like(v))

    def step(self, layer, x, index):
        # One query only. The populated part of the cache already implements causality.
        if layer.training or layer.norm_first:
            raise ValueError("Cache requires an eval-mode, post-norm decoder")
        a = layer.self_attn
        q, k, v = (heads(a, y) for y in F.linear(x, a.in_proj_weight, a.in_proj_bias).chunk(3, -1))
        self.self_k[:, :, index : index + 1] = k
        self.self_v[:, :, index : index + 1] = v
        x = layer.norm1(
            x + attend(a, q, self.self_k[:, :, : index + 1], self.self_v[:, :, : index + 1])
        )
        a = layer.multihead_attn
        q = heads(a, F.linear(x, a.in_proj_weight[: a.embed_dim], a.in_proj_bias[: a.embed_dim]))
        x = layer.norm2(x + attend(a, q, self.memory_k, self.memory_v))
        return layer.norm3(x + layer.linear2(layer.activation(layer.linear1(x))))
