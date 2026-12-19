"""Common splits and data streams. A step is determined by seed, task and step ID."""

from __future__ import annotations

import gzip
import hashlib
import os
import pickle
import shutil
import struct
import tarfile
import tempfile
import urllib.request
import warnings
from pathlib import Path

import numpy as np

from .config import image_shape

MNIST = {
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
}
CIFAR = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
ML = "e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee"


def checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(root, url, sha):
    root.mkdir(exist_ok=True, parents=True)
    path = root / url.split("/")[-1]
    if path.exists():
        if checksum(path) != sha:
            raise ValueError(f"Unexpected SHA-256 for {path}")
        return path
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
        tmp = Path(out.name)
    try:
        print(f"Download {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        if checksum(tmp) != sha:
            raise ValueError(f"Unexpected SHA-256 for {url}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def mnist(root, test):
    name = "t10k" if test else "train"

    def read(kind, d):
        filename = f"{name}-{kind}-idx{d}-ubyte.gz"
        path = fetch(
            root, "https://storage.googleapis.com/cvdf-datasets/mnist/" + filename, MNIST[filename]
        )
        with gzip.open(path) as f:
            magic, *shape = struct.unpack(">" + ("I" * (d + 1)), f.read(4 * (d + 1)))
            if magic != 2048 + d:
                raise ValueError(path)
            return np.frombuffer(f.read(), np.uint8).reshape(shape)

    return read("images", 3), read("labels", 1)


def cifar(root, test):
    archive = fetch(root, "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", CIFAR)
    names = ["test_batch"] if test else [f"data_batch_{i}" for i in range(1, 6)]
    parts = []
    # Only unpickle members of the verified official archive. No extraction to disk.
    with tarfile.open(archive, mode="r:gz") as f:
        for name in names:
            with f.extractfile("cifar-10-batches-py/" + name) as part:
                # The verified Python 2 archive uses the old NumPy dtype(align=0).
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r"dtype\(\): align should be passed .*align=0.*",
                        category=np.exceptions.VisibleDeprecationWarning,
                    )
                    parts.append(pickle.load(part, encoding="bytes")[b"data"])
    return np.concatenate(parts).reshape(-1, 3, 32, 32), None


class Data:
    def __init__(self, c, root, test=False):
        self.c = c
        root = Path(root) / c.dataset
        if c.dataset == "movielens":
            from .movie import open_movies

            self.movies = open_movies(c, root)
            return
        self.images, self.labels = (mnist if c.dataset == "mnist" else cifar)(root, test)
        if test:
            self.split = {"test": np.arange(len(self.images))}
        else:
            ids = np.arange(len(self.images))
            if c.dataset == "mnist":
                ids = np.random.default_rng(c.data.split_seed).permutation(ids)
            self.epoch_key = None
            k = c.data.validation_images
            if not 0 < k < len(ids):
                raise ValueError("Invalid validation split")
            self.split = {"train": ids[:-k], "validation": ids[-k:]}

    def batch(self, split, seed, index, size, rank=0, world=1, prefix=None):
        """Generate the same global IDs and permutations even when sharding across GPUs."""
        c = self.c
        n = c.n
        train = split == "train"
        domain = {"train": 0, "validation": 1, "test": 2}[split]
        rng = np.random.default_rng([seed if train else c.data.eval_seed, domain, n, index])
        if not 0 <= rank < world or size % world:
            raise ValueError("Invalid data partition")
        loc = slice(rank * size // world, (rank + 1) * size // world)
        if c.dataset == "movielens":
            from .movie import movies_batch

            x, y, meta = movies_batch(self.movies[split], rng, c, size, prefix)
            return x[loc], y[loc], {k: v[loc] for k, v in meta.items()}
        ids = self.split[split]
        perm = rng.random((size, n)).argsort(axis=1)[loc]
        order = perm.argsort(axis=1).astype(np.int32)
        row = np.arange(len(order))[:, None]
        if c.dataset == "mnist":
            chosen = ids[rng.integers(len(ids), size=(size, n, 4))[loc]]
            values = self.labels[chosen] @ np.array([1000, 100, 10, 1], np.int32)
            ix = np.argsort(values, axis=1, kind="stable")[row, perm]
            numbers = values[row, ix]
            digits = self.images[chosen[row, ix]]
            x = digits.transpose(0, 1, 3, 2, 4).reshape(len(order), n, 1, 28, 112)
            return x, order, {"numbers": numbers}
        if train:
            epoch, slot = divmod(index, c.train.steps_per_epoch)
            key = (seed, c.data.split_seed, epoch, size)
            if self.epoch_key != key:
                # A shuffled pass, cyclic padding only at the end of the last batch.
                shuffled = np.random.default_rng(key).permutation(ids)
                self.batches = np.resize(shuffled, (c.train.steps_per_epoch, size))
                self.epoch_key = key
            sample = self.batches[slot, loc]
        else:
            start = index * c.eval.batch_size
            sample = ids[start : start + size][loc]
            if len(sample) != len(order):
                raise ValueError("Too many CIFAR evaluation examples")
        grid = int(n**0.5)
        side = image_shape(c.dataset, n)[0]
        x = self.images[sample, :, : grid * side, : grid * side]
        x = x.reshape(len(order), 3, grid, side, grid, side).transpose(0, 2, 4, 1, 3, 5)
        x = x.reshape(len(order), n, 3, side, side)[row, perm]
        return x, order, {}


def normalize(x):
    if x.dtype != np.uint8:
        return x
    x = x.astype(np.float32) / 255
    if x.shape[2] == 3:
        x -= np.array([0.4914, 0.4822, 0.4465], np.float32)[:, None, None]
        x /= np.array([0.2023, 0.1994, 0.2010], np.float32)[:, None, None]
    return x
