# Euclidean Score-Based Generative Modeling with Permutation Semantics

**Gaël Heck · Nassim Bourarach · Sylvie Le Hégarat-Mascle · Nicolas Lermé**

Official implementation of the paper. This release covers four-digit MNIST sorting, CIFAR-10 jigsaw reconstruction and MovieLens 32M preference ranking.

[Method](#method) · [Installation](#installation) · [Train and evaluate](#train-and-evaluate) · [Data and checkpoints](#data-and-checkpoints) · [Pretrained models](#pretrained-models)

## Method

The model learns a distribution over orders by denoising vectors whose coordinates sum to zero. Each coordinate belongs to one input item. Sorting the final coordinates in descending order returns the predicted permutation.

For example, if the desired order is **B, C, A**, the clean target assigns ranks **−1, 1, 0** to the inputs **A, B, C**. The target is a vertex of the permutahedron. Under squared error, the optimal prediction at a noisy state is the conditional mean of these vertices.

The [Flax model](methods/permutahedron/model.py) predicts this clean target. The [sampler](methods/permutahedron/engine.py) runs DDIM or Euler–Maruyama in the centered subspace and [decodes the order](methods/permutahedron/geometry.py) once at the end.

## Installation

Use Python 3.12 on Linux. For CPU checks, run the following from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.1
python -m pip install -r requirements.txt
python run.py check
```

For NVIDIA training, use a fresh environment with compatible GPU builds of PyTorch and JAX. On a CUDA 13 setup, the following installs the pinned dependencies with JAX CUDA support.

```bash
python -m pip install -r requirements.txt 'jax[cuda13]==0.10.0'
```

The configurations enable BF16 mixed precision. The PyTorch training code requires native BF16 support on CUDA. Use one Python command per host. Flax shards the global batch across local JAX devices. PyTorch starts one training process per visible GPU. The global batch size must be divisible by the number of devices.

## Train and evaluate

Each experiment has a YAML configuration. Use the same configuration, seed and output directory for training and evaluation. For example, to sort lists of 32 four-digit MNIST numbers, run

```bash
python run.py train configs/mnist/32/permutahedron.yaml --seed 43
python run.py eval configs/mnist/32/permutahedron.yaml --seed 43
```

1. **Train.** The model starts from random initialization on a new run. Validation selects the epoch and saves its weights in `best.npz`. Training leaves the test set closed.
2. **Evaluate.** The evaluation command checks the configuration and seed, loads `best.npz` and writes `test.json` and `test.npz`. To evaluate on validation data instead, append `--split validation`.

The run directory also contains the exact training configuration. To evaluate the saved experiment using that file, run

```bash
python run.py eval runs/mnist/32/permutahedron/seed-43/config.yaml --seed 43
```

The default seed is 43. Use `--all-seeds` for five separate trainings (43 through 47) and the corresponding evaluations.

```bash
python run.py train cifar10/2x2/permutahedron --all-seeds
python run.py eval cifar10/2x2/permutahedron --all-seeds
python run.py summary cifar10/2x2/permutahedron
```

`summary` reports the available seeds, means and sample standard deviations. The `run` command combines `train` and `eval`. To inspect configurations without downloading data, use `python run.py list` or `python run.py show mnist/32/permutahedron`.

## Data and checkpoints

The [data loader](core/data.py) downloads missing datasets on first use and verifies the archives. Set `PERM_DATA` to change the default `data/` directory. The first MovieLens run also builds a local ratings cache. This repository contains no datasets, trained weights or run histories.

By default, outputs are stored in `runs/<dataset>/<size>/<method>/seed-<seed>/`. Set `PERM_RUNS` to choose another output directory. Rerunning the same training command resumes the last saved state when the configuration, seed and device count match. For a fresh run, use an empty output directory. Keep the same `PERM_RUNS` for evaluation and summaries.

| File | Contents |
|---|---|
| `config.yaml` | Configuration used for training |
| `history/*.json` | Training loss and validation metrics by epoch |
| `last.msgpack` or `last.pt` | State for resuming training |
| `best.npz` | EMA and current weights at the epoch selected on validation |
| `test.json`, `test.npz` | Test metrics, predictions and targets |

In `test.json`, `metrics.by_weights.ema` and `metrics.by_weights.raw` separate the two weight sets. For Flax, each also contains `by_sampler.ddim` and `by_sampler.em`.

## Pretrained models

Download the pretrained models from [Google Drive](https://drive.google.com/file/d/1PCANtmNA4cIutTXLeo9uSWLiiPX_p3nz/view?usp=sharing).
