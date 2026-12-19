"""Checkpoint storage and strict evaluation."""

from __future__ import annotations

import fcntl
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .config import experiment


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def exclusive(directory):
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Run in progress: {directory}") from exc
        yield


def write_json(path, d):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


RAW_PREFIX = "raw::"


def check_pair(ema, raw):
    if ema.keys() != raw.keys():
        raise ValueError("EMA and raw checkpoint keys differ")
    for key, value in ema.items():
        other = raw[key]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError(f"Incompatible weights for {key}")
        if (
            key.startswith("batch_stats/")
            or key.endswith(("running_mean", "running_var", "num_batches_tracked"))
        ) and not np.array_equal(value, other):
            raise ValueError(f"Inconsistent BatchNorm state for {key}")


def save_best(path, arrays, meta, *, raw_weights):
    """Write the two snapshots of the same epoch in one atomic operation."""
    check_pair(arrays, raw_weights)
    tagged = {RAW_PREFIX + k: v for k, v in raw_weights.items()}
    info = dict(meta, weight_variants=["ema", "raw"], selection_weights="ema")
    with atomic(path) as tmp, tmp.open("wb") as out:
        np.savez(out, _metadata=json.dumps(info, allow_nan=False), **arrays, **tagged)


def _read_ema(z):
    meta = json.loads(str(z["_metadata"]))
    return {k: z[k] for k in z.files if k != "_metadata" and not k.startswith(RAW_PREFIX)}, meta


def read_pair(path):
    with np.load(path, allow_pickle=False) as z:
        ema, meta = _read_ema(z)
        raw = {k.removeprefix(RAW_PREFIX): z[k] for k in z.files if k.startswith(RAW_PREFIX)}
    check_pair(ema, raw)
    return ema, raw, meta


def identity(c, seed):
    return f"{experiment(c)}/seed-{seed}"


def check_weights(source, target):
    if source.keys() != target.keys():
        raise ValueError("Unexpected checkpoint keys in strict loading")
    for key, dst in target.items():
        if source[key].shape != dst.shape:
            raise ValueError(f"Unexpected shape for {key} in strict loading")
