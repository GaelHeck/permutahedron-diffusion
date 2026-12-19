"""One standalone YAML per experiment. No framework imports for list/show."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
NAMES = ("permutahedron", "softrank", "lehmer", "fisher_yates", "insertion_mlm")


def namespace(d):
    return SimpleNamespace(**{k: namespace(v) if isinstance(v, dict) else v for k, v in d.items()})


def digest(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, allow_nan=False).encode()).hexdigest()


def image_shape(dataset, n):
    if dataset == "mnist":
        return (28, 112)
    if dataset == "cifar10":
        g = int(n**0.5)
        if g not in (2, 3, 4) or n != g * g:
            raise ValueError("CIFAR-10: n = 4, 9, 16")
        return (32 // g,) * 2
    if dataset == "movielens":
        return None
    raise ValueError(dataset)


def cnn_feature_shape(c):
    """NHWC layout immediately before the image projection in both backends."""
    h, w = image_shape(c.dataset, c.n)
    for i, (k, p) in enumerate(zip(c.cnn.kernels, c.cnn.padding, strict=True)):
        stride = 2 if i == 0 or c.cnn.second_pool else 1
        h, w = (h + 2 * p - k + 1) // stride, (w + 2 * p - k + 1) // stride
    return h, w, c.cnn.channels[-1]


def flattened(c):
    if not c.cnn:
        return 0
    h, w, channels = cnn_feature_shape(c)
    return h * w * channels


def count(c):
    """Trainable scalars, including biases and BN affine terms, excluding running stats."""
    d, f, n = c.width, c.ff, c.n
    if c.method == "insertion_mlm":
        inp = c.data.num_movies * d
    elif c.cnn:
        channels = [c.cnn.input_channels, *c.cnn.channels]
        inp = sum((channels[i] * k * k + 3) * channels[i + 1] for i, k in enumerate(c.cnn.kernels))
        inp += (c.flat_dim + 1) * d
    else:
        inp = (c.data.num_movies + 3) * d
    time = (c.time_dim + d + 2) * d if c.time_dim else 0
    blocks = c.layers * (4 * d * (d + 1) + (2 * d + 1) * f + d + 4 * d)
    if c.method == "permutahedron":
        extra = (d + 1) * d + 2 * d + (d + 2) * f + 1
    elif c.method == "softrank":
        extra = c.decoder_layers * (4 * d * (d + 1) + 2 * d) + d + n * d + d * d + 2 * d + 1
    else:
        extra = (n + 1) * d + n * (d + 1)
    return inp + time + blocks + extra


def validate_keys(raw):
    """Catch silent typos, especially changes that would leave the model untouched."""

    def expect(name, group, keys):
        keys = set(keys.split())
        if not isinstance(group, dict):
            raise ValueError(f"{name} must be a mapping")
        if keys != group.keys():
            raise ValueError(
                f"{name}: missing {sorted(keys - group.keys())}, unknown {sorted(group.keys() - keys)}"
            )

    common = "dataset n method data cnn width time_dim ff_dim layers heads dropout bf16 train eval "
    method = raw.get("method")
    extra = {
        "permutahedron": "target positional input_drop beta_min beta_max t_min scale sampler second_time ddim_steps em_steps",
        "softrank": "mode prefix encoder_layers decoder_layers reference eta steps strategy cache",
        "insertion_mlm": "mode coding strategy nfe",
    }
    expect(
        "config",
        raw,
        common
        + extra.get(method, "mode coding inverse aligned visual_position_scale strategy nfe"),
    )
    expect(
        "train",
        raw["train"],
        "seeds epochs batch_size steps_per_epoch lr schedule warmup weight_decay beta1 beta2 eps clip ema validate_every save_every",
    )
    expect("eval", raw["eval"], "batch_size validation_examples test_examples selection")
    if raw["dataset"] == "movielens":
        expect(
            "data",
            raw["data"],
            "split_seed dev_seed dev_users eval_seed num_movies min_movie_ratings prefixes top_k encoding",
        )
    else:
        expect("data", raw["data"], "split_seed eval_seed validation_images")
        expect("cnn", raw["cnn"], "input_channels second_pool channels kernels padding")


def resolve(raw):
    validate_keys(raw)
    c = namespace(raw)
    if c.method not in NAMES or c.n < 2:
        raise ValueError("Invalid method or length")
    insertion = c.method == "insertion_mlm"
    if insertion and c.dataset != "movielens":
        raise ValueError("Insertion MLM is only configured for MovieLens")
    c.ff = c.ff_dim
    image_shape(c.dataset, c.n)
    if bool(c.cnn) != (c.dataset != "movielens"):
        raise ValueError("Check CNN and dataset")
    if c.dataset == "movielens":
        encodings = ("insertion_tokens",) if insertion else ("insertion", "relative_rank")
        if (
            c.data.encoding not in encodings
            or not c.data.prefixes
            or not c.data.top_k
            or any(k < 1 or k > c.n for k in c.data.prefixes + c.data.top_k)
        ):
            raise ValueError("Invalid MovieLens settings")
    if c.eval.selection not in (
        ("ndcg",) if c.dataset == "movielens" else ("exact_strict", "position_strict", "tau_rank")
    ):
        raise ValueError("Invalid validation criterion")
    if (
        c.heads < 1
        or not 0 <= c.dropout < 1
        or c.width % c.heads
        or c.width % 2
        or c.time_dim % 2
        or min(c.layers, c.ff, c.width) < 1
        or (c.time_dim != 0 if insertion else c.time_dim < 1)
    ):
        raise ValueError("Invalid Transformer dimensions")
    if insertion:
        if (
            c.coding != "insertion"
            or c.mode != "mlm"
            or c.strategy not in ("sample", "greedy")
            or c.nfe != 1
        ):
            raise ValueError("MovieLens insertion MLM requires insertion coding and one pass")
    elif c.method == "softrank":
        if (
            c.mode != "pointer"
            or c.prefix != "index"
            or c.encoder_layers + c.decoder_layers != c.layers
            or c.steps < 1
            or c.strategy not in ("greedy", "sample")
            or c.reference != "uniform"
        ):
            raise ValueError("Expected Pointer-cGPL with index prefix and uniform endpoint")
        if min(c.encoder_layers, c.decoder_layers) < 1 or c.eta < 0:
            raise ValueError("Invalid Soft-Rank settings")
        c.eval_reference = None
    elif c.method == "permutahedron":
        if c.sampler not in ("em", "ddim") or (
            c.ddim_steps != 2
            or not 0 < c.second_time < 1
            or type(c.em_steps) is not int
            or c.em_steps < 1
        ):
            raise ValueError("Supported solvers are EM and DDIM2")
        if (
            c.target not in ("vertex", "epsilon")
            or not 0 < c.t_min < 1
            or c.scale <= 0
            or not 0 < c.beta_min <= c.beta_max
        ):
            raise ValueError("Invalid VP parameters")
    else:
        if (
            c.coding != c.method
            or c.mode not in ("mlm", "ar")
            or not 1 <= c.nfe <= c.n
            or (c.mode == "ar" and c.nfe != c.n)
            or c.strategy not in ("greedy", "sample")
        ):
            raise ValueError("Invalid code or sampling settings")
    c.flat_dim = flattened(c)
    c.parameters = count(c)
    t = c.train
    if (
        min(
            t.epochs,
            t.batch_size,
            t.steps_per_epoch,
            t.validate_every,
            t.save_every,
            c.eval.batch_size,
            c.eval.validation_examples,
            c.eval.test_examples,
        )
        < 1
    ):
        raise ValueError("Expected positive training/evaluation sizes")
    if (
        min(t.lr, t.clip, t.eps) <= 0
        or not 0 <= t.beta1 < 1
        or not 0 <= t.beta2 < 1
        or t.weight_decay < 0
    ):
        raise ValueError("Invalid AdamW settings")
    if c.dataset == "cifar10" and (
        c.eval.validation_examples > c.data.validation_images or c.eval.test_examples > 10000
    ):
        raise ValueError("Too many CIFAR-10 evaluation images")
    if (
        t.warmup < 0
        or t.schedule not in ("cosine", "constant", "inverse_sqrt")
        or not 0 <= t.ema < 1
    ):
        raise ValueError("Invalid optimizer settings")
    if len(set(t.seeds)) != len(t.seeds) or not t.seeds:
        raise ValueError("Missing or duplicated seed")
    return c


def load(key):
    path = Path(key)
    if not path.is_file():
        # Backwards-compatible MovieLens command. An existing explicit YAML
        # always wins, including old Lehmer config.yaml files saved in runs/.
        path = Path(str(key).removesuffix(".yaml") + ".yaml")
        if not path.is_absolute() and path.parts[0] != "configs":
            path = CONFIGS / path
        path = path.resolve()
        if path.name == "lehmer.yaml" and path.parent.parent == CONFIGS / "movielens":
            path = path.with_name("insertion_mlm.yaml")
    if not path.is_file():
        raise ValueError(f"Unknown experiment {key}. See python run.py list")
    raw = yaml.safe_load(path.read_text())
    return resolve(raw), raw


def experiment(c):
    grid = int(c.n**0.5)
    key = f"{grid}x{grid}" if c.dataset == "cifar10" else str(c.n)
    return f"{c.dataset}/{key}/{c.method}"


def learning_rate(t, step):
    import math

    if step < t.warmup:
        return t.lr * (step + 1) / t.warmup
    if t.schedule == "constant":
        return t.lr
    if t.schedule == "inverse_sqrt":
        return t.lr * math.sqrt(max(t.warmup, 1) / (step + 1))
    frac = (step - t.warmup) / max(t.epochs * t.steps_per_epoch - 1 - t.warmup, 1)
    return t.lr * (0.05 + 0.95 * (1 + math.cos(math.pi * min(1, frac))) / 2)
