"""One protocol for selection, checkpointing and evaluation across all methods."""

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import yaml

from .config import ROOT, digest, experiment
from .data import Data, checksum
from .metrics import metrics
from .weights import atomic, exclusive, identity, read_pair, save_best, write_json

FORMAT_VERSION = 1


def locations():
    return (
        Path(os.getenv("PERM_DATA", ROOT / "data")).resolve(),
        Path(os.getenv("PERM_RUNS", ROOT / "runs")).resolve(),
    )


def backend(c):
    if c.method == "permutahedron":
        from methods.permutahedron import engine
    else:
        from methods import torch_engine as engine
    return engine


def _average(groups):
    if not all(np.isfinite(v) for d in groups.values() for v in d.values()):
        raise FloatingPointError("Non-finite evaluation score")
    out = {k: float(np.mean([d[k] for d in groups.values()])) for k in next(iter(groups.values()))}
    if "None" not in groups:
        out["per_prefix"] = groups
    return out


def evaluate(engine, data, c, split, seed, prediction_file=None, *, variants=("ema", "raw")):
    """Evaluate every variant on a single data stream. Only EMA selects the epoch."""
    engine.evaluate_mode()
    size = c.eval.test_examples if split == "test" else c.eval.validation_examples
    prefixes = c.data.prefixes if c.dataset == "movielens" else [None]
    dual = c.method == "permutahedron"
    primary = c.sampler if dual else "main"
    solvers = ("ddim", "em") if dual else ("main",)
    by_prefix = {(v, m): {} for v in variants for m in solvers}
    arrays = {}
    for prefix in prefixes:
        sums = {key: {} for key in by_prefix}
        collected = {}
        for i, start in enumerate(range(0, size, c.eval.batch_size)):
            length = min(c.eval.batch_size, size - start)
            x, y, extra = data.batch(split, seed, i, length, prefix=prefix)
            rng_key = int(
                np.random.SeedSequence([seed, 8765 if split == "test" else 8766, i]).generate_state(
                    1
                )[0]
            )
            payload = dict(target=y, **extra)
            for variant in variants:
                preds = (
                    engine.predict_both(x, rng_key, variant)
                    if dual
                    else {primary: engine.predict(x, rng_key, variant)}
                )
                for name in solvers:
                    group = sums[variant, name]
                    for k, v in metrics(preds[name], y, extra, c).items():
                        group[k] = group.get(k, 0) + v
                if prediction_file:
                    payload[f"pred_{variant}"] = preds[primary]
                    if dual:
                        payload.update({f"pred_{variant}_{name}": preds[name] for name in solvers})
            if prediction_file:
                for k, v in payload.items():
                    collected.setdefault(k, []).append(v)
        suffix = "" if prefix is None else "_r" + str(prefix)
        if prediction_file:
            arrays.update({k + suffix: np.concatenate(v) for k, v in collected.items()})
            arrays["pred" + suffix] = arrays["pred_ema" + suffix]
            if dual:
                for name in solvers:
                    arrays[f"pred_{name}" + suffix] = arrays[f"pred_ema_{name}" + suffix]
        for key in by_prefix:
            by_prefix[key][str(prefix)] = {k: v / size for k, v in sums[key].items()}
    output = {}
    for variant in variants:
        by_solver = {name: _average(by_prefix[variant, name]) for name in solvers}
        output[variant] = dict(by_solver[primary])
        if dual:
            output[variant]["by_sampler"] = by_solver
    if prediction_file:
        with atomic(prediction_file) as tmp, tmp.open("wb") as out:
            np.savez_compressed(out, **arrays)
    # Backward-compatible metrics and pred always refer to the primary EMA result.
    return {**output["ema"], "by_weights": output}


def solver_metadata(c):
    if c.method != "permutahedron":
        return {}
    return {
        "selection_sampler": c.sampler,
        "samplers": {
            "ddim": {"steps": c.ddim_steps, "second_time": c.second_time},
            "em": {"steps": c.em_steps, "end_time": 0.001},
        },
    }


def validate_state(meta, raw, seed):
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported checkpoint format. Choose a new PERM_RUNS directory.")
    if digest(meta["config"]) != digest(raw) or seed != meta["seed"]:
        raise ValueError("Config or seed differs from checkpoint. Use another PERM_RUNS directory.")


def run(c, raw, seed, action, split="test"):
    root, runs = locations()
    directory = runs / identity(c, seed)
    train = action != "eval"
    engine = backend(c).Engine(c, seed, train)
    leader = engine.rank == 0
    lock = exclusive(directory) if leader else nullcontext()
    with lock:
        if leader:
            print(
                f"{identity(c, seed)} | {engine.platform} x {engine.device_count} | {c.parameters:,} parameters",
                flush=True,
            )
        if train:
            train_model(engine, c, raw, root, directory, seed)
        if action in ("eval", "run") and leader:
            path = directory / "best.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Train this model first.")
            weights, current, meta = read_pair(path)
            validate_state(meta, raw, seed)
            if train:
                del engine
                engine = backend(c).Engine(c, seed, False)
            engine.load_pair(weights, current)
            del weights, current
            data = Data(c, root, test=split == "test")
            output = evaluate(engine, data, c, split, seed, directory / (split + ".npz"))
            record = {
                "format_version": FORMAT_VERSION,
                "experiment": experiment(c),
                "seed": seed,
                "split": split,
                "epoch": meta["epoch"],
                "parameters": c.parameters,
                "config_hash": digest(raw),
                "checkpoint_sha256": checksum(path),
                "examples_per_prefix": c.eval.test_examples
                if split == "test"
                else c.eval.validation_examples,
                "metrics": output,
                "selection_weights": "ema",
                "evaluated_weights": list(output["by_weights"]),
                **solver_metadata(c),
            }
            write_json(directory / (split + ".json"), record)
            print(json.dumps(record, indent=2), flush=True)
        if train and c.method != "permutahedron":
            import torch.distributed as dist

            if dist.is_initialized():
                dist.barrier()


def last_path(directory, c):
    return directory / ("last.msgpack" if c.method == "permutahedron" else "last.pt")


def train_model(engine, c, raw, root, directory, seed):
    leader = engine.rank == 0
    t = c.train
    last = last_path(directory, c)
    best = directory / "best.npz"
    snapshot = directory / "config.yaml"
    engine.barrier()
    if snapshot.exists() and digest(yaml.safe_load(snapshot.read_text())) != digest(raw):
        raise ValueError(
            f"Existing experiment differs at {directory}. Choose another PERM_RUNS directory."
        )
    if last.exists():
        state = engine.resume(last)
        validate_state(state, raw, seed)
        if state["device_count"] != engine.device_count:
            raise ValueError("Resume with the same number of devices for deterministic training.")
        if state["best_score"] is not None and not best.exists():
            raise FileNotFoundError("The selected best.npz checkpoint is missing.")
        if leader:
            print("Resume after epoch", state["epoch"], flush=True)
    else:
        if best.exists():
            raise ValueError("Existing best without last checkpoint. Choose a new PERM_RUNS.")
        engine.start()
        state = dict(
            format_version=FORMAT_VERSION,
            config=raw,
            seed=seed,
            epoch=0,
            best_score=None,
            device_count=engine.device_count,
        )
        if leader:
            with atomic(snapshot) as tmp:
                tmp.write_text(yaml.safe_dump(raw, sort_keys=False))
    if state["epoch"] >= t.epochs:
        return
    # Rank 0 alone builds any missing archives and the MovieLens cache.
    if leader:
        data = Data(c, root)
    engine.barrier()
    if not leader:
        data = Data(c, root)
    engine.barrier()
    for epoch in range(state["epoch"] + 1, t.epochs + 1):
        tic = time.perf_counter()
        total = 0.0
        for j in range(t.steps_per_epoch):
            step = (epoch - 1) * t.steps_per_epoch + j
            x, y, _ = data.batch("train", seed, step, t.batch_size, engine.rank, engine.world)
            loss = engine.train_step(x, y, step)
            if not np.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at {step}")
            total += loss
        state["epoch"] = epoch
        validation = epoch % t.validate_every == 0 or epoch == t.epochs
        if leader:
            info = dict(
                epoch=epoch,
                updates=epoch * t.steps_per_epoch,
                loss=total / t.steps_per_epoch,
                train_seconds=time.perf_counter() - tic,
            )
            if validation:
                output = evaluate(engine, data, c, "validation", seed)
                info["validation"] = output
                info.update(solver_metadata(c))
                info.update(selection_weights="ema", evaluated_weights=list(output["by_weights"]))
                score = output["by_weights"]["ema"][c.eval.selection]
                if state["best_score"] is None or score > state["best_score"]:
                    state.update(best_score=score, best_epoch=epoch)
                    save_best(best, engine.weights(), state, raw_weights=engine.weights("raw"))
            if validation or epoch % t.save_every == 0:
                with atomic(last) as tmp:
                    engine.save(tmp, state)
            write_json(directory / "history" / f"{epoch:04d}.json", info)
            print(json.dumps(info), flush=True)
        engine.barrier()


def aggregate(values):
    if isinstance(values[0], dict):
        return {key: aggregate([row[key] for row in values]) for key in values[0]}
    return {
        "mean": float(np.mean(values)),
        "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
    }


def summary(c, raw):
    _, runs = locations()
    results = []
    for seed in c.train.seeds:
        path = runs / identity(c, seed) / "test.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record.get("format_version") != FORMAT_VERSION:
                raise ValueError(f"Unsupported test report format: {path}")
            if record["config_hash"] != digest(raw):
                raise ValueError(f"Configuration mismatch: {path}")
            if c.method == "permutahedron" and "by_sampler" not in record["metrics"]:
                raise ValueError(f"Run eval again to obtain both samplers: {path}")
            results.append(record)
    if not results:
        raise FileNotFoundError("No new test scores for this configuration")
    print(
        json.dumps(
            dict(
                evaluated_weights=results[0]["evaluated_weights"],
                seeds=[r["seed"] for r in results],
                expected=c.train.seeds,
                metrics=aggregate([r["metrics"] for r in results]),
            ),
            indent=2,
        )
    )
