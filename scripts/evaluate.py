#!/usr/bin/env python
"""Evaluate an HDD-CMS checkpoint with the native full-spectrum metrics.

Example
-------
    python scripts/evaluate.py --data mz_clean --checkpoint runs/scaffold/best.pth \
        --out runs/scaffold/eval

Every metric is computed from the model's own prediction alone: the reference
spectrum is used only as the comparison target, never to select, mask or
re-weight which predicted peaks are scored. The model is rebuilt from the
configuration stored inside the checkpoint, so the architecture evaluated is
always the one that was trained.

Inference is stochastic -- the initial perturbation and the first reverse
update both draw noise -- so the random state is pinned once at start-up to
EVAL_SEED, and the molecules are scored in the partition's stored order.

Outputs
-------
``metrics_full_spectrum_per_molecule.csv``
    One row per molecule, full precision.
``metrics_full_spectrum.csv``
    Dataset-level mean and standard deviation of each metric.
``predictions.csv``
    The predicted peak list for every molecule.
"""
import argparse
import dataclasses  # noqa: F401
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from hddcms import (  # noqa: E402
    EVAL_TIMESTEP,
    HDDCMS,
    ModelConfig,
    PEAK_FLOOR_FRAC_OF_TOP1,
)
from hddcms.data import preprocess as pp  # noqa: E402
from hddcms.evaluation import metrics as me  # noqa: E402

#: Random seed pinned before inference. The reverse process draws noise (see
#: HDDCMS.q_sample and HDDCMS.p_sample), so without this the predicted
#: spectra differ between two runs of the same checkpoint. It is deliberately
#: independent of the training seed recorded in the checkpoint: evaluating a
#: checkpoint is its own reproducible procedure.
EVAL_SEED = 1234



def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="dataset directory name under data/")
    p.add_argument("--checkpoint", required=True, help="path to best.pth")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--partition", default="test", choices=("val", "test"),
                   help="which held-out partition to score")
    p.add_argument("--device", default=None, help="cuda or cpu (default: autodetect)")
    return p.parse_args(argv)


def load_model(checkpoint_path, device):
    """Rebuild the model exactly as the checkpoint records it."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    for key in ("model_config", "N_fingerprints", "split"):
        if key not in ckpt:
            raise RuntimeError(
                f"{checkpoint_path} has no '{key}'; it was not written by "
                f"scripts/train.py and the architecture cannot be reconstructed.")
    stored = ckpt["model_config"]
    cfg = stored if isinstance(stored, ModelConfig) else ModelConfig(**stored)
    model = HDDCMS(ckpt["N_fingerprints"], cfg, device).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg, ckpt


def predict_spectrum(model, row, device):
    _, fingerprints, adjacency, mol_sizes, _, _, _, features, _ = row
    dep_zero = torch.zeros(1, 1, device=device)
    t = torch.full((1,), EVAL_TIMESTEP, dtype=torch.long, device=device)
    pred_mz_list, pred_I_list, *_ = model(
        fingerprints, adjacency, mol_sizes, dep_zero, features, t)

    pred_mz = pred_mz_list[-1].reshape(1, -1)
    pred_I = pred_I_list[-1].reshape(1, -1).clamp(0, 1)
    pred_I = pred_I / pred_I.max(dim=1, keepdim=True).values.clamp_min(1e-6)
    floor = PEAK_FLOOR_FRAC_OF_TOP1 * pred_I.max(dim=1, keepdim=True).values
    pred_I = torch.where(pred_I < floor, torch.zeros_like(pred_I), pred_I)
    return (pred_mz[0].detach().cpu().numpy().reshape(-1),
            pred_I[0].detach().cpu().numpy().reshape(-1))


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(args.out, exist_ok=True)

    # Seed exactly as training does: pinning the seeds alone leaves
    # cudnn.benchmark on and the nondeterministic kernel set enabled, so two
    # runs of one checkpoint could still disagree. pp.set_seed also sets
    # cudnn.deterministic, disables benchmark, turns on
    # use_deterministic_algorithms and warns when CUBLAS_WORKSPACE_CONFIG is
    # unset -- all of which evaluation needs for the same reason training does.
    pp.set_seed(EVAL_SEED)

    model, cfg, ckpt = load_model(args.checkpoint, device)
    split = ckpt["split"]
    radius = ckpt.get("radius", 1)
    feature_dim = pp.use_aromatic_ring_feature(cfg.use_aromatic_ring_feature)
    if feature_dim != cfg.feature_dim:
        raise RuntimeError(
            f"descriptor width {feature_dim} does not match the checkpoint's "
            f"feature_dim {cfg.feature_dim}")

    print(f"[INFO] checkpoint epoch {ckpt.get('epoch', '?')}, split={split}, "
          f"descriptors={feature_dim}, device={device}")

    checkpoint_dir = os.path.dirname(os.path.abspath(args.checkpoint))
    dataset, _ = pp.create_split_test_dataset(
        args.data, radius, device, checkpoint_dir=checkpoint_dir,
        split_mode=split, partition=args.partition)
    print(f"[INFO] scoring {len(dataset)} molecules from the '{args.partition}' partition")

    rows, preds = [], []
    with torch.no_grad():
        for row in dataset:
            smiles = row[0]
            pm, pi = predict_spectrum(model, row, device)
            tm = row[4].detach().cpu().numpy().reshape(-1)
            ti = row[5].detach().cpu().numpy().reshape(-1)
            m = me.metrics_to_dict(me.compute_full_spectrum_metrics(tm, ti, pm, pi))
            m["SMILES"] = smiles
            rows.append(m)

            keep = pi > 0
            order = np.lexsort((pm[keep], -pi[keep]))
            for mz_v, i_v in zip(pm[keep][order], pi[keep][order]):
                preds.append({"SMILES": smiles, "mz": mz_v, "intensity": i_v})

    if not rows:
        raise SystemExit(
            f"[ERROR] the '{args.partition}' partition of '{args.data}' is empty; "
            f"nothing to score. Check that data/{args.data}/ holds the partition "
            f"and that --split matches the checkpoint.")

    df = pd.DataFrame(rows)
    df = df[["SMILES"] + [c for c in df.columns if c != "SMILES"]]
    per_mol = os.path.join(args.out, "metrics_full_spectrum_per_molecule.csv")
    df.to_csv(per_mol, index=False)

    numeric = df.drop(columns=["SMILES"]).apply(pd.to_numeric, errors="coerce")
    summary = pd.DataFrame({
        "metric": numeric.columns,
        "mean": [np.nanmean(numeric[c]) for c in numeric.columns],
        "std": [np.nanstd(numeric[c], ddof=1) for c in numeric.columns],
        "n_defined": [int(np.isfinite(numeric[c]).sum()) for c in numeric.columns],
    })
    summary_path = os.path.join(args.out, "metrics_full_spectrum.csv")
    summary.to_csv(summary_path, index=False)

    pred_path = os.path.join(args.out, "predictions.csv")
    pd.DataFrame(preds).to_csv(pred_path, index=False)

    me.save_topk_bottomk_samples(df, args.out, k=10, rank_col="full_cosine")

    print(f"\n{'metric':28s}{'mean':>10s}{'sd':>10s}{'n':>7s}")
    for _, r in summary.iterrows():
        print(f"{r['metric']:28s}{r['mean']:>10.4f}{r['std']:>10.4f}{r['n_defined']:>7d}")
    print(f"\n[INFO] wrote {per_mol}\n[INFO] wrote {summary_path}\n[INFO] wrote {pred_path}")


if __name__ == "__main__":
    main()
