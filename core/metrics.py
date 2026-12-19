"""All probabilities are fractions. Comparisons are on CPU in a common convention."""

import numpy as np


def take(values, indices):
    return np.take_along_axis(values, indices, axis=1)


def tau(x, y):
    # Equal weight per pair. Bound memory by processing evaluation batches.
    n = x.shape[1]
    d = (x[:, :, None] < x[:, None, :]) != (y[:, :, None] < y[:, None, :])
    return 1 - 2 * d.sum((1, 2)) / (n * (n - 1))


def metrics(pred, truth, extras, c):
    if (
        pred.shape != truth.shape
        or not np.issubdtype(pred.dtype, np.integer)
        or not np.all(np.sort(pred, axis=1) == np.arange(c.n))
    ):
        raise ValueError("Invalid predicted permutation")
    ok = pred == truth
    ranks = pred.argsort(axis=1)
    target = truth.argsort(axis=1)
    result = {
        "exact_strict": ok.all(1),
        "position_strict": ok.mean(1),
        "tau_order": tau(pred, truth),
        "tau_rank": tau(ranks, target),
        "rank_mae": abs(ranks - target).mean(1),
    }
    if "numbers" in extras:
        result["kendall_distance"] = (1 - result["tau_order"]) * c.n * (c.n - 1) / 4
        for k in (1, 3, 5, 10):
            if k <= c.n:
                result[f"precision@{k}"] = (take(target, pred[:, :k]) < k).mean(1)
        values = extras["numbers"]
        sorted_numbers = take(values, truth)
        eq = take(values, pred) == sorted_numbers
        result.update(
            exact_ties=eq.all(1),
            position_ties=eq.mean(1),
            has_ties=(np.diff(sorted_numbers, axis=1) == 0).any(1),
        )
    if c.dataset == "cifar10":
        d = int(c.n**0.5)
        result["manhattan"] = (abs(ranks // d - target // d) + abs(ranks % d - target % d)).mean(1)
    if "ratings" in extras:
        seen = np.arange(c.n)[None, :] < extras["prefix"][:, None]
        visible_pairs = seen[:, :, None] & seen[:, None, :]
        rev = (ranks[:, :, None] < ranks[:, None, :]) != (target[:, :, None] < target[:, None, :])
        result["prefix_violation"] = (rev & visible_pairs).any((1, 2))
        gains = np.exp2(extras["ratings"].astype(float)) - 1
        discount = np.log2(2 + np.arange(c.n))
        for k in c.data.top_k:

            def dcg(idx):
                return (take(gains, idx)[:, :k] / discount[:k]).sum(1)

            result[f"ndcg@{k}"] = dcg(pred) / dcg(truth)
        result["ndcg"] = np.mean([result[f"ndcg@{k}"] for k in c.data.top_k], axis=0)
    return {k: float(v.sum(dtype=float)) for k, v in result.items()}
