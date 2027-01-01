#!/usr/bin/env python
"""Train HDD-CMS on an EI-MS corpus.

Example
-------
    python scripts/train.py --data mz_clean --split scaffold --out runs/scaffold

The model configuration comes from :func:`hddcms.model_config_for`, so the
command line only selects the data partitioning scheme, the output directory
and the optimisation budget. The complete configuration is written into every
checkpoint, and ``scripts/evaluate.py`` rebuilds the architecture from it, so
an evaluation can never silently reconstruct a different model than was
trained.
"""
import argparse
import csv
import dataclasses
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.optim as optim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from hddcms import (  # noqa: E402
    EVAL_TIMESTEP,
    HDDCMS,
    PEAK_FLOOR_FRAC_OF_TOP1,
    TrainConfig,
    model_config_for,
)
from hddcms.config import SPLITS  # noqa: E402
from hddcms.data import preprocess as pp  # noqa: E402
from hddcms.evaluation import metrics as me  # noqa: E402



def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True,
                   help="dataset directory name under data/ (e.g. mz_clean)")
    p.add_argument("--split", required=True, choices=SPLITS,
                   help="data partitioning scheme")
    p.add_argument("--out", required=True, help="output directory for this run")
    p.add_argument("--epochs", type=int, default=None, help="maximum epochs")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--radius", type=int, default=1,
                   help="fingerprint radius for the graph encoder")
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=None,
                   help="stop after this many epochs with no new best")
    p.add_argument("--min-epoch", type=int, default=None,
                   help="allow no early stop before this epoch")
    p.add_argument("--resume", default=None, help="checkpoint to continue from")
    p.add_argument("--start-epoch", type=int, default=None,
                   help="completed epoch count of the checkpoint given to --resume "
                        "(default: the epoch recorded in that checkpoint)")
    p.add_argument("--device", default=None, help="cuda or cpu (default: autodetect)")
    return p.parse_args(argv)


def build_train_config(args):
    over = {k: v for k, v in (
        ("max_epochs", args.epochs),
        ("lr", args.lr),
        ("seed", args.seed),
        ("early_stop_patience", args.patience),
        ("early_stop_min_epoch", args.min_epoch),
    ) if v is not None}
    return TrainConfig(**over)


def predict_spectrum(model, row, device):
    """Run inference on one dataset row and return the scored (mz, intensity)."""
    _, fingerprints, adjacency, mol_sizes, _, _, _, features, _ = row
    dep_zero = torch.zeros(1, 1, device=device)
    t = torch.full((1,), EVAL_TIMESTEP, dtype=torch.long, device=device)
    pred_mz_list, pred_I_list, *_ = model(
        fingerprints, adjacency, mol_sizes, dep_zero, features, t)

    pred_mz = pred_mz_list[-1].reshape(1, -1)
    pred_I = pred_I_list[-1].reshape(1, -1).clamp(0, 1)
    # Normalise to a base peak of 1.0, then drop everything under the floor.
    pred_I = pred_I / pred_I.max(dim=1, keepdim=True).values.clamp_min(1e-6)
    floor = PEAK_FLOOR_FRAC_OF_TOP1 * pred_I.max(dim=1, keepdim=True).values
    pred_I = torch.where(pred_I < floor, torch.zeros_like(pred_I), pred_I)
    return (pred_mz[0].detach().cpu().numpy().reshape(-1),
            pred_I[0].detach().cpu().numpy().reshape(-1))


def validation_summary(model, dataset, device):
    """Mean full-spectrum cosine over a dataset, scored exactly as at test time."""
    if not dataset:
        return None
    model.eval()
    cos, n_pred, top1_mz = [], [], []
    with torch.no_grad():
        for row in dataset:
            pm, pi = predict_spectrum(model, row, device)
            tm = row[4].detach().cpu().numpy().reshape(-1)
            ti = row[5].detach().cpu().numpy().reshape(-1)
            m = me.metrics_to_dict(me.compute_full_spectrum_metrics(tm, ti, pm, pi))
            cos.append(m["full_cosine"])
            n_pred.append(m["n_pred_peaks"])
            if pi.max() > 0:
                top1_mz.append(float(pm[int(np.argmax(pi))]))
    model.train()
    conc = me.top1_concentration_indicator(top1_mz) if top1_mz else None
    return {
        "full_cosine_mean": float(np.nanmean(cos)),
        "n_pred_peaks_mean": float(np.nanmean(n_pred)),
        "top1_concentration": float(np.mean(conc)) if conc is not None else float("nan"),
    }


def rng_state():
    """Every random stream the training loop consumes, as plain tensors."""
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def load_rng_state(state):
    """Put the streams back where the interrupted run left them.

    Without this a resumed run re-draws the per-molecule diffusion timestep
    from a freshly seeded stream, so continuing a run is not the same
    computation as never stopping it. Restoring is best-effort: a checkpoint
    taken on a machine with a different GPU count cannot supply a matching
    CUDA state, and that is reported rather than allowed to abort the resume.
    """
    if not state:
        print("[WARN] this checkpoint predates RNG-state capture; the resumed "
              "run continues from a freshly seeded stream and will not match "
              "an uninterrupted run exactly")
        return
    torch.set_rng_state(state["torch"].cpu() if torch.is_tensor(state["torch"])
                        else state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    # .cpu() is required, not defensive: torch.load(map_location="cuda") puts
    # these ByteTensors on the GPU, and set_rng_state_all refuses anything but
    # a CPU ByteTensor. A CPU-only test never reaches this branch.
    cuda = [c.cpu() if torch.is_tensor(c) else c for c in (state.get("cuda") or [])]
    if cuda and torch.cuda.is_available():
        if len(cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda)
        else:
            print(f"[WARN] checkpoint holds {len(cuda)} CUDA RNG states but this "
                  f"host has {torch.cuda.device_count()} devices; CUDA streams "
                  f"not restored")


def restore_best(metrics_path):
    """Recover the best score already reached, from the append-only log."""
    best_metric = best_epoch = None
    if not os.path.exists(metrics_path):
        return best_metric, best_epoch
    with open(metrics_path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                v = float(row["full_cosine_mean"])
            except (TypeError, ValueError, KeyError):
                continue
            if best_metric is None or v > best_metric:
                best_metric, best_epoch = v, int(row["epoch"])
    return best_metric, best_epoch


def main(argv=None):
    args = parse_args(argv)
    cfg = model_config_for(args.split)
    train_cfg = build_train_config(args)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(args.out, exist_ok=True)

    pp.set_seed(train_cfg.seed)
    feature_dim = pp.use_aromatic_ring_feature(cfg.use_aromatic_ring_feature)
    if feature_dim != cfg.feature_dim:
        raise RuntimeError(
            f"descriptor width {feature_dim} does not match the model's "
            f"feature_dim {cfg.feature_dim}")

    print(f"[INFO] split={args.split} device={device} seed={train_cfg.seed}")
    print(f"[INFO] descriptors={feature_dim} bins={cfg.n_bins} "
          f"max_epochs={train_cfg.max_epochs} patience={train_cfg.early_stop_patience} "
          f"min_epoch={train_cfg.early_stop_min_epoch}")

    dataset_train, dataset_val, _, N_fingerprints, _ = pp.create_datasets(
        args.data, args.radius, device,
        checkpoint_dir=args.out, split_mode=args.split)

    model = HDDCMS(N_fingerprints, cfg, device).to(device)
    print(f"[INFO] parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=train_cfg.lr,
                            weight_decay=args.weight_decay)
    # The first warm restart lands exactly at epoch 50, which is why no early
    # stop is permitted before then: the restart routinely recovers a run that
    # looks flat in the epochs just before it.
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=1e-6)

    start_epoch = args.start_epoch or 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if args.start_epoch is None:
            # Taking it from the checkpoint rather than defaulting to 0: the
            # warm-restart schedule is a function of the absolute epoch, so a
            # silent restart at 0 would replay the opening learning rate on
            # weights that are already far past it.
            start_epoch = int(ckpt.get("epoch", 0))
        load_rng_state(ckpt.get("rng_state"))
        print(f"[INFO] resumed from {args.resume} at epoch {start_epoch}")

    metrics_path = os.path.join(args.out, "epoch_metrics.csv")
    best_metric, best_epoch = restore_best(metrics_path)
    if best_epoch is not None:
        print(f"[INFO] restored best full_cosine_mean={best_metric:.4f} @ epoch {best_epoch}")

    epoch_times = []
    t_start = time.time()
    for epoch in range(start_epoch, train_cfg.max_epochs):
        model.set_epoch_info(epoch, train_cfg.schedule_total_epochs)
        model.train()
        t_epoch = time.time()
        totals = np.zeros(5)
        # The training set is consumed in its stored order, identically in
        # every epoch: there is no shuffling anywhere in the pipeline. The
        # warm-restart schedule below advances on the fractional position
        # within the epoch, so a fixed order also makes the learning-rate
        # trajectory a function of the data alone.
        n_train = len(dataset_train)

        for i, row in enumerate(dataset_train):
            (_, fingerprints, adjacency, mol_sizes, _, _,
             dependency, features, dense_target) = row
            t = torch.randint(0, model.num_timesteps, (1,), device=device)

            (pred_mz, pred_I, noise, pred_noise, x_t, x_tm1, z,
             pred_I_logit, pred_gate_logit) = model(
                fingerprints, adjacency, mol_sizes, dependency, features, t)

            loss, mag, kl, noise_l, recon, l2, _, _, _ = model.loss_fn(
                predicted_mz_list=pred_mz,
                predicted_intensity_list=pred_I,
                target_dense=dense_target,
                z_0=z, x_t_list=x_t, x_t_minus_1_list=x_tm1,
                noise=noise, predicted_noise_list=pred_noise, t=t,
                dependency=dependency,
                predicted_intensity_logit_list=pred_I_logit,
                predicted_gate_logit_list=pred_gate_logit)

            # One molecule per optimiser step: the loss is computed and
            # backpropagated for a single molecule at a time, and there is no
            # mini-batching or gradient accumulation anywhere in the pipeline.
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           max_norm=train_cfg.grad_clip)
            optimizer.step()
            scheduler.step(epoch + i / max(1, n_train))
            totals += [mag.item(), kl.item(), noise_l.item(), recon.item(), l2.item()]

        epoch_times.append(time.time() - t_epoch)
        epoch_num = epoch + 1
        stats = validation_summary(model, dataset_val, device)

        last_path = os.path.join(args.out, "last.pth")
        torch.save({
            "model_config": dataclasses.asdict(cfg),
            "train_config": dataclasses.asdict(train_cfg),
            "N_fingerprints": N_fingerprints,
            "split": args.split,
            "radius": args.radius,
            "epoch": epoch_num,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "rng_state": rng_state(),
        }, last_path)

        new_log = not os.path.exists(metrics_path)
        with open(metrics_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_log:
                w.writerow(["epoch", "full_cosine_mean", "n_pred_peaks_mean",
                            "top1_concentration", "mag", "kl", "noise", "recon", "l2"])
            n = max(1, n_train)
            w.writerow([epoch_num,
                        f"{stats['full_cosine_mean']:.6f}" if stats else "",
                        f"{stats['n_pred_peaks_mean']:.4f}" if stats else "",
                        f"{stats['top1_concentration']:.4f}" if stats else "",
                        *[f"{v / n:.6f}" for v in totals]])

        if stats is None:
            continue
        metric = stats["full_cosine_mean"]
        if best_metric is None or metric > best_metric:
            best_metric, best_epoch = metric, epoch_num
            shutil.copyfile(last_path, os.path.join(args.out, "best.pth"))
            print(f"[BEST] epoch {epoch_num}: full_cosine_mean={metric:.4f}, "
                  f"n_pred_peaks={stats['n_pred_peaks_mean']:.1f} - new best")
        else:
            print(f"[INFO] epoch {epoch_num}: full_cosine_mean={metric:.4f}, "
                  f"n_pred_peaks={stats['n_pred_peaks_mean']:.1f} "
                  f"(best so far: {best_metric:.4f} @ epoch {best_epoch})")

        if (train_cfg.early_stop_patience > 0
                and epoch_num - best_epoch >= train_cfg.early_stop_patience
                and epoch_num >= train_cfg.early_stop_min_epoch):
            print(f"[STOP] no new best in {train_cfg.early_stop_patience} epochs "
                  f"(best={best_metric:.4f} @ epoch {best_epoch}) - "
                  f"stopping at epoch {epoch_num}")
            break

    with open(os.path.join(args.out, "timing_train.txt"), "w") as f:
        f.write(f"Total training time (sec): {time.time() - t_start:.3f}\n")
        if epoch_times:
            f.write(f"Average epoch time (sec): {np.mean(epoch_times):.3f}\n")
        for i, s in enumerate(epoch_times, 1):
            f.write(f"epoch_{i:03d}: {s:.3f}\n")

    print(f"[DONE] best full_cosine_mean={best_metric} @ epoch {best_epoch}; "
          f"checkpoints in {args.out}")


if __name__ == "__main__":
    main()
