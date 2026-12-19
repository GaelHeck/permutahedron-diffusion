"""Opt-in BF16 autocast. Parameters and AdamW state stay in FP32."""

from contextlib import contextmanager

import torch


def check_precision(device: torch.device, bf16: bool):
    if not bf16:
        return
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"No native BF16 support on {device}. Set bf16 to false.")
    elif device.type != "cpu":
        raise ValueError("BF16 requires CUDA or CPU. Set bf16 to false on this device.")


@contextmanager
def network_precision(device: torch.device, bf16: bool):
    if not bf16:
        yield
        return
    # In torch 2.8 the fused CPU inference path may bypass CPU autocast.
    disable_fastpath = (
        device.type == "cpu"
        and not torch.is_grad_enabled()
        and torch.backends.mha.get_fastpath_enabled()
    )
    if disable_fastpath:
        torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            yield
    finally:
        if disable_fastpath:
            torch.backends.mha.set_fastpath_enabled(True)


@contextmanager
def training_kernels(device: torch.device, bf16: bool):
    # Some AVX2 CPUs accept BF16 convolutions but lack their oneDNN backward kernel.
    if not bf16 or device.type != "cpu":
        yield
        return
    original = torch.backends.mkldnn.enabled
    try:
        torch.backends.mkldnn.enabled = False
        yield
    finally:
        torch.backends.mkldnn.enabled = original
