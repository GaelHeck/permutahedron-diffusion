"""Algorithm 1 from He et al. The denoiser sees only reordered items and time."""

import torch

from ..precision import network_precision
from .bridge import lift, reference, reverse_bridge, sorted_items, to_global


@torch.inference_mode()
def predict(model, patches, cfg, rng=None, *, trace=False):
    if model.training:
        raise ValueError("Call model.eval() before sampling")
    if patches.size(1) != model.n or cfg.n != model.n:
        raise ValueError("Wrong number of patches")
    z = reference(patches.shape[:2], patches.device, cfg.eval_reference or cfg.reference, rng)
    with network_precision(patches.device, cfg.bf16):
        features = model.cnn(patches)
    path = [z] if trace else None
    for k in range(cfg.steps, 0, -1):
        t, s = k / cfg.steps, (k - 1) / cfg.steps
        current = sorted_items(z)
        with network_precision(patches.device, cfg.bf16):
            memory = model.encode(features, current, z.new_full((len(z),), t))
            local = model.generate(memory, cfg.strategy, cfg.cache, rng)
        estimate = lift(to_global(local, current))
        noise = torch.randn(z.shape, device=z.device, generator=rng)
        z = reverse_bridge(z, estimate, t, s, cfg.eta, noise)
        if trace:
            path.append(z)
    order = sorted_items(z)
    return (order, torch.stack(path)) if trace else order
