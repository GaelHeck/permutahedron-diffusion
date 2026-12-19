#!/usr/bin/env python3
"""Public entry point. All experiment settings live in standalone YAML files."""

import argparse
import os
import sys
from pathlib import Path

import yaml

from core.config import CONFIGS, experiment, load
from core.experiment import backend, run, summary


def main():
    parser = argparse.ArgumentParser(description="Permutation experiments • see README.md")
    parser.add_argument(
        "action", choices=["list", "show", "check", "train", "eval", "run", "summary"]
    )
    parser.add_argument("key", nargs="?", help="mnist/52/permutahedron or path to YAML")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--all-seeds", action="store_true")
    parser.add_argument(
        "--split", choices=["test", "validation"], default="test", help="evaluation only"
    )
    args = parser.parse_args()
    if args.action in ("list", "check"):
        paths = [args.key] if args.key else sorted(str(p) for p in CONFIGS.glob("*/*/*.yaml"))
        for path in paths:
            c, raw = load(path)
            if args.action == "check":
                actual = backend(c).count_parameters(c)
                if actual != c.parameters:
                    raise ValueError(f"{path} {actual} != {c.parameters}")
            print(f"{experiment(c):35}  width={c.width:4}  ff={c.ff:4}  params={c.parameters:10,}")
        return
    if not args.key:
        parser.error("Please specify an experiment. See python run.py list")
    c, raw = load(args.key)
    if args.action == "show":
        print(yaml.safe_dump(raw, sort_keys=False))
        print(f"# {c.parameters:,} trainable parameters")
        return
    if args.action == "summary":
        summary(c, raw)
        return
    if (
        c.method != "permutahedron"
        and args.action in ("run", "train")
        and "LOCAL_RANK" not in os.environ
    ):
        import torch

        gpus = torch.cuda.device_count()
        if gpus > 1:
            os.execv(
                sys.executable,
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc-per-node={gpus}",
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                ],
            )
    if (args.action == "eval" or c.method == "permutahedron") and int(
        os.getenv("WORLD_SIZE", 1)
    ) > 1:
        parser.error("Launch this command with plain python, not torchrun.")
    try:
        for seed in (
            c.train.seeds
            if args.all_seeds
            else [args.seed if args.seed is not None else c.train.seeds[0]]
        ):
            run(c, raw, seed, args.action, args.split)
    finally:
        if "torch.distributed" in sys.modules:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
