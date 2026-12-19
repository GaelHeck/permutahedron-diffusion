from __future__ import annotations

import csv
import os
import zipfile
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MovieLensRerankSplit:
    name: str
    user_ids: np.ndarray
    indptr: np.ndarray
    movie_local_ids: np.ndarray
    rating_x2: np.ndarray
    selected_movie_ids: np.ndarray
    movie_counts: np.ndarray
    user_positions: np.ndarray
    num_movies: int


def _cache_path(
    root: str | Path,
    num_movies: int,
    min_movie_ratings: int,
    movie_sample_seed: int,
    movie_sample_strategy: str,
) -> Path:
    root = Path(root)
    strategy = str(movie_sample_strategy).replace("-", "_")
    return root / (
        f"movielens32m_rerank_m{num_movies}_min{min_movie_ratings}_"
        f"{strategy}_seed{movie_sample_seed}.npz"
    )


def _build_movielens_cache(
    root: str | Path,
    cache_path: Path,
    num_movies: int,
    min_movie_ratings: int,
    movie_sample_seed: int,
    movie_sample_strategy: str,
) -> None:
    ratings_path = root / "ratings.csv"
    movie_counts: dict[int, int] = {}
    print(f"movielens_preprocess=count_movies path={ratings_path}")
    with ratings_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            movie_id = int(row["movieId"])
            movie_counts[movie_id] = movie_counts.get(movie_id, 0) + 1

    eligible = np.asarray(
        [movie_id for movie_id, count in movie_counts.items() if count >= min_movie_ratings]
    )
    if eligible.shape[0] < num_movies:
        raise ValueError(
            f"Only {eligible.shape[0]} movies have at least {min_movie_ratings} ratings; "
            f"cannot sample {num_movies}."
        )
    if movie_sample_strategy == "uniform":
        rng = np.random.default_rng(movie_sample_seed)
        selected_movie_ids = rng.choice(eligible, size=num_movies, replace=False).astype(np.int32)
    elif movie_sample_strategy == "most_rated":
        eligible_with_counts = sorted(
            ((movie_id, movie_counts[int(movie_id)]) for movie_id in eligible),
            key=lambda pair: (-pair[1], pair[0]),
        )
        selected_movie_ids = np.asarray(
            [movie_id for movie_id, _ in eligible_with_counts[:num_movies]], dtype=np.int32
        )
    else:
        raise ValueError(f"Unknown MovieLens movie_sample_strategy: {movie_sample_strategy}")
    selected_movie_ids = np.sort(selected_movie_ids)
    selected_lookup = {int(movie_id): i for i, movie_id in enumerate(selected_movie_ids)}
    selected_counts = np.asarray(
        [movie_counts[int(movie_id)] for movie_id in selected_movie_ids], dtype=np.int32
    )

    users = array("q")
    movies = array("h")
    ratings_x2 = array("b")
    print(f"movielens_preprocess=filter_ratings selected_movies={num_movies}")
    with ratings_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            local_movie = selected_lookup.get(int(row["movieId"]))
            if local_movie is None:
                continue
            users.append(int(row["userId"]))
            movies.append(local_movie)
            ratings_x2.append(int(round(2.0 * float(row["rating"]))))

    user_arr = np.frombuffer(users, dtype=np.int64).copy()
    movie_arr = np.frombuffer(movies, dtype=np.int16).copy()
    rating_arr = np.frombuffer(ratings_x2, dtype=np.int8).copy()
    order = np.argsort(user_arr, kind="stable")
    user_arr = user_arr[order]
    movie_arr = movie_arr[order]
    rating_arr = rating_arr[order]

    unique_users, starts, counts = np.unique(user_arr, return_index=True, return_counts=True)
    indptr = np.concatenate([starts, np.asarray([len(user_arr)], dtype=starts.dtype)]).astype(
        np.int64
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        user_ids=unique_users.astype(np.int64),
        indptr=indptr,
        movie_local_ids=movie_arr.astype(np.int16),
        rating_x2=rating_arr.astype(np.int8),
        selected_movie_ids=selected_movie_ids.astype(np.int32),
        movie_counts=selected_counts.astype(np.int32),
        user_rating_counts=counts.astype(np.int32),
    )
    print(
        f"movielens_preprocess=done cache={cache_path} ratings={len(user_arr)} users={len(unique_users)}"
    )


def insertion_codes(order):
    """At item i count better-ranked items j < i. Vectorized over the batch."""
    rank = order.argsort(1)
    n = order.shape[1]
    prev = np.arange(n)[None, :] < np.arange(n)[:, None]
    return np.sum((rank[:, None, :] < rank[:, :, None]) & prev, axis=2, dtype=np.int32)


def make_movielens_rerank_batch(
    rng: np.random.Generator,
    split: MovieLensRerankSplit,
    batch_size: int,
    ranking_size: int,
    observed_rank_sizes: tuple[int, ...] = (1,),
    tie_break: str = "random",
    encoding: str = "relative_rank",
):
    n = int(ranking_size)
    user_positions = rng.choice(split.user_positions, size=batch_size, replace=True)
    movie_local = np.empty((batch_size, n), dtype=np.int32)
    ratings = np.empty((batch_size, n), dtype=np.float32)
    order = np.empty((batch_size, n), dtype=np.int32)
    observed_prefix_size = np.empty((batch_size,), dtype=np.int32)

    for b, user_pos in enumerate(user_positions):
        start = int(split.indptr[user_pos])
        end = int(split.indptr[user_pos + 1])
        count = end - start
        chosen = rng.choice(count, size=n, replace=False)
        perm = rng.permutation(n)
        local = split.movie_local_ids[start + chosen].astype(np.int32)[perm]
        rating = split.rating_x2[start + chosen].astype(np.float32)[perm] / 2.0
        if tie_break == "random":
            row_order = np.lexsort((rng.random(n), -rating)).astype(np.int32)
        elif tie_break == "movie_id":
            row_order = np.lexsort((local, -rating)).astype(np.int32)
        else:
            raise ValueError(f"Unknown tie_break: {tie_break}")

        obs_size = int(rng.choice(observed_rank_sizes))
        obs_size = min(max(obs_size, 0), n)

        movie_local[b] = local
        ratings[b] = rating
        order[b] = row_order
        observed_prefix_size[b] = obs_size

    insertion_vector = insertion_codes(order)
    if encoding == "insertion_tokens":
        # Integer ID and visible insertion slot only. The sentinel n is outside
        # every slot's support. No suffix rank or rating is available to predict().
        visible = np.arange(n)[None, :] < observed_prefix_size[:, None]
        tokens = np.where(visible, insertion_vector, n)
        x = np.stack((movie_local, tokens), axis=-1)
        return x, order, {"ratings": ratings, "prefix": observed_prefix_size}
    one_hot = np.zeros((batch_size, n, split.num_movies), dtype=np.float32)
    rows = np.arange(batch_size)[:, None]
    cols = np.arange(n)[None, :]
    one_hot[rows, cols, movie_local] = 1.0
    observed = np.arange(n)[None, :] < observed_prefix_size[:, None]
    # Relative ranks of visible items only. Decode the insertion prefix, never use suffix labels.
    rank = np.zeros_like(insertion_vector)
    for i in range(1, n):
        rank[:, :i] += (rank[:, :i] >= insertion_vector[:, i, None]) & observed[:, i, None]
        rank[:, i] = np.where(observed[:, i], insertion_vector[:, i], 0)
    scaled = rank / np.maximum(observed_prefix_size[:, None] - 1, 1)
    if encoding == "insertion":
        scaled = insertion_vector / np.maximum(np.arange(n), 1)
    x = np.concatenate(
        (one_hot, observed[:, :, None], (scaled * observed)[:, :, None]), axis=-1, dtype=np.float32
    )
    return x, order, {"ratings": ratings, "prefix": observed_prefix_size}


def open_movies(c, root):
    from .data import ML, fetch

    cache = _cache_path(root, c.data.num_movies, c.data.min_movie_ratings, 0, "most_rated")
    if not cache.exists():
        if not (root / "ratings.csv").exists():
            import shutil

            z = fetch(root, "https://files.grouplens.org/datasets/movielens/ml-32m.zip", ML)
            tmp = root / f"ratings-{os.getpid()}.tmp"
            with (
                zipfile.ZipFile(z) as f,
                f.open("ml-32m/ratings.csv") as src,
                tmp.open("wb") as out,
            ):
                shutil.copyfileobj(src, out)
            tmp.replace(root / "ratings.csv")
        tmp = root / f"cache-{os.getpid()}.npz"
        _build_movielens_cache(
            root, tmp, c.data.num_movies, c.data.min_movie_ratings, 0, "most_rated"
        )
        tmp.replace(cache)
    with np.load(cache, allow_pickle=False) as z:
        data = {
            k: z[k]
            for k in (
                "user_ids",
                "indptr",
                "movie_local_ids",
                "rating_x2",
                "selected_movie_ids",
                "movie_counts",
            )
        }
    eligible = np.flatnonzero(np.diff(data["indptr"]) >= c.n)
    users = np.random.default_rng(c.data.split_seed).permutation(eligible)
    held = round(len(users) * 0.2)
    pool = np.random.default_rng(c.data.dev_seed).permutation(np.sort(users[held:]))
    dev = c.data.dev_users
    if held < 2 or not 1 <= dev < len(pool):
        raise ValueError("Not enough eligible MovieLens users")
    return {
        k: MovieLensRerankSplit(
            k, user_positions=np.sort(pos), num_movies=c.data.num_movies, **data
        )
        for k, pos in [("train", pool[dev:]), ("validation", pool[:dev]), ("test", users[:held])]
    }


def movies_batch(split, rng, c, size, prefix):
    return make_movielens_rerank_batch(
        rng,
        split,
        size,
        c.n,
        tuple(c.data.prefixes) if prefix is None else (prefix,),
        encoding=c.data.encoding,
    )
