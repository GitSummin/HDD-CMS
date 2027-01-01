# HDD-CMS

**H**ierarchical **D**ense **D**iffusion for **C**omplete **M**ass **S**pectra — predicts a
full electron-ionisation (EI) mass spectrum directly from a molecular graph.

HDD-CMS treats a spectrum as a dense vector over a fixed nominal-mass grid and learns it with a
conditional diffusion model. Because prediction and reference live on the same grid, there is no
peak-assignment step between them: every metric is computed over the model's complete predicted
peak set rather than a handful of top-ranked peaks.

## What the model does

```
SMILES ──► graph encoder ──► molecule summary ──┐
                                                ├──► reverse diffusion ──► per-bin decoder ──► spectrum
            per-bin identity embedding ─────────┘                            (existence gate
                                                                              × magnitude)
```

- **Graph encoder.** A bond-masked message-passing network over the molecular graph, fused with
  nine molecular descriptors (ten when the aromatic-ring descriptor is enabled), attention-pooled
  into one per-molecule summary vector.
- **Dense spectrum representation.** 541 bins spanning m/z 10–550 at 1 Da. Each bin is a token; the
  reverse-diffusion Transformer refines all of them jointly over three steps.
- **Hurdle-style intensity decoder.** A sigmoid existence gate multiplies a softplus magnitude, so
  "is there a peak here" and "how strong is it" are decoded separately. Empty bins reach zero
  instead of being approximated by a very negative logit.
- **Neutral-loss head.** A second per-bin head indexed by neutral loss (MolWt − m/z), gathered back
  into absolute coordinates and blended with the forward head by a learned gate. Peaks such as
  M−15, M−18 and M−28 share a loss offset rather than an absolute mass, and this head sees them as
  one recurring pattern.
- **Real-valued m/z.** Parabolic interpolation over each local intensity maximum recovers
  sub-integer positions, bounded to ±0.5 Da so a refined peak can never cross into the next bin.
- **Objective.** A magnitude term plus a shape term that anneals from a Wasserstein-1 distance
  (position-aware, early) to a KL divergence (magnitude-aware, late), with auxiliary terms for
  sparsity, peak count, spectral cosine and dominant-peak ordering.

## Installation

```bash
git clone https://github.com/GitSummin/HDD-CMS.git
cd HDD-CMS
pip install -e .
```

RDKit is the only non-trivial dependency; `pip install rdkit` works on all supported platforms.

## Data layout

Place one directory per dataset under `data/`, holding whitespace-separated peak lists — one row
per peak, grouped by SMILES:

```
data/<dataset>/data_train.txt
data/<dataset>/data_test.txt
```

| column | meaning |
| --- | --- |
| 1 | SMILES |
| 2 | m/z of the peak |
| 3 | raw intensity |
| 4 | intensity normalised to the base peak |

```
CCO    31    999    0.999
CCO    45    431    0.431
CCO    46    220    0.220
```

Train/validation/test partitions are drawn from `data_train.txt` and cached under
`output/splits/`, so repeated runs on one dataset always see the same partition. The partition is
drawn under a fixed seed of its own and does not follow `--seed`: changing the training seed
re-initialises and re-samples the model but leaves the molecule assignment untouched.

## Training

```bash
python scripts/train.py --data mz_clean --split scaffold --out runs/scaffold
python scripts/train.py --data mz_clean --split random   --out runs/random
```

`--split` selects the partitioning scheme and, with it, the two settings that differ between them:
the `scaffold` partition uses the aromatic-ring descriptor and a tighter size-aware sparsity
multiplier, the `random` partition uses conditioning dropout and the adaptive-margin term.
Everything else is shared and fixed; `src/hddcms/config.py` holds the complete configuration.

Optimisation takes **one step per molecule**: the loss is computed and backpropagated for a single
molecule at a time, with no mini-batching and no gradient accumulation, so there is no batch-size
setting. The training partition is iterated in its stored order, the same order in every epoch,
with no shuffling. The cosine warm-restart schedule advances on the fractional position within the
epoch, so the learning-rate trajectory follows that fixed order too.

Every checkpoint carries the model and optimiser state, the full configuration and the state of
every random stream, so `--resume` continues the run as the same computation rather than restarting
the noise schedule from a fresh seed.

Training reports validation full-spectrum cosine every epoch, keeps `best.pth` by that score, and
stops after 30 epochs with no new best (never before epoch 50, since the learning-rate schedule's
first warm restart lands there). Per-epoch history is appended to `epoch_metrics.csv`. Checkpoint
selection is therefore by validation cosine only; `last.pth` is the most recent epoch and is what
`--resume` continues from.

Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--epochs` | 200 | maximum epochs |
| `--patience` | 30 | epochs with no new best before stopping |
| `--min-epoch` | 50 | earliest epoch an early stop may fire |
| `--seed` | 1 | seeds model initialisation and the sampled noise; not the partition, and not the training order |
| `--resume` | — | continue from a checkpoint; the optimiser and every random stream are restored with the weights |
| `--start-epoch` | the resumed checkpoint's epoch | override where the epoch counter, and with it the learning-rate schedule, picks up |

## Evaluation

```bash
python scripts/evaluate.py --data mz_clean \
    --checkpoint runs/scaffold/best.pth --out runs/scaffold/eval
```

The evaluation is **native**: every metric is computed from the model's own prediction alone. The
reference spectrum is the comparison target and nothing else — it never selects, masks or
re-weights which predicted peaks are scored. Intensities are normalised to a base peak of 1.0, and
anything below 2 % of that is treated as noise, the usual peak-picking convention.

The model is rebuilt from the configuration stored inside the checkpoint, so an evaluation can
never reconstruct a different architecture than the one that was trained; a checkpoint missing
that record is refused rather than guessed at. Only checkpoints written by `scripts/train.py` carry
that record, which is what makes the refusal a clear error rather than a silent guess.

Inference is stochastic: the initial perturbation and the first of the three reverse updates both
draw noise. `scripts/evaluate.py` therefore pins the random state once at start-up (seed 1234),
applies the same determinism settings training uses — `cudnn.deterministic`, no `cudnn.benchmark`,
`use_deterministic_algorithms` — and scores molecules in the partition's stored order, so repeated
evaluations of one checkpoint agree. The evaluation seed is fixed and independent of `--seed`:
scoring a checkpoint is its own reproducible procedure. For bitwise determinism on GPU, export
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before launching; both entry points warn when it is unset.

Training is reproducible run to run on both CPU and GPU, and a resumed run reproduces an
uninterrupted one. The fused attention backends are disabled in favour of the math backend for
this reason: they choose a nondeterministic reduction order, and with them enabled two GPU runs
of one seed diverge from the first epoch.

Reported metrics, all over the complete peak set:

- **Similarity** — cosine, NIST-weighted cosine (m/z³ · I⁰·⁶), reverse weighted cosine, spectral
  entropy similarity, Manhattan similarity, Pearson correlation, Bhattacharyya coefficient
- **Peak detection** — precision, recall, F1 at 0.5 Da tolerance
- **Ranking** — top-{1,3,5,10} recall and precision
- **Intensity accuracy** — MAE, RMSE and correlation over matched peaks
- **Counts** — matched, reference and predicted peaks per molecule

Outputs: `metrics_full_spectrum_per_molecule.csv` (one full-precision row per molecule),
`metrics_full_spectrum.csv` (mean, sample SD and the defined-value count per metric), and
`predictions.csv` (the predicted peak list).

## Using the model directly

```python
import torch
from hddcms import HDDCMS, model_config_for

cfg = model_config_for("scaffold")          # proposed model, scaffold partition
model = HDDCMS(n_fingerprints, cfg, device)

# training step
out = model(fingerprints, adjacency, mol_sizes, dependency, features, t)
loss, *components = model.loss_fn(...)

# inference
mz, intensity = model.predict_topk_peaks(
    fingerprints, adjacency, mol_sizes, zero_dependency, features)[:2]
```

Any field of `ModelConfig` can be overridden for an ablation without touching model code:

```python
cfg = model_config_for("random", use_reverse_mz_head=False)
```

## Repository layout

```
src/hddcms/
  config.py              model and training configuration; the m/z grid
  model/
    diffusion.py         HDD-CMS: forward diffusion, decoders, objective, sampling
    encoder.py           bond-masked graph encoder
    reverse_diffusion.py reverse-diffusion Transformer with FiLM conditioning
    modules.py           FiLM conditioning layer
  data/preprocess.py     spectra parsing, descriptors, graph featurisation, partitioning
  evaluation/metrics.py  full-spectrum metrics
scripts/
  train.py               training entry point
  evaluate.py            native evaluation entry point
```

## Acknowledgements

The graph encoder (`src/hddcms/model/encoder.py`) and the r-radius fingerprint
featurisation in `src/hddcms/data/preprocess.py` are derived from
[molecularGNN_smiles](https://github.com/masashitsubaki/molecularGNN_smiles) by
Masashi Tsubaki, licensed under the Apache License, Version 2.0. Both files have
been modified for dense mass-spectrum prediction; see [LICENSE](LICENSE) for
what changed.

## License

MIT, with the derived portions above under the Apache License, Version 2.0 —
see [LICENSE](LICENSE).
