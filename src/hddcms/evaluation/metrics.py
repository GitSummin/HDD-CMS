"""Full-spectrum evaluation metrics.

Every metric here is computed over the model's COMPLETE predicted peak
set, binned onto a dense nominal-mass grid alongside the full reference
spectrum, rather than over a fixed number of top-ranked peaks.

All functions take raw ``(mz, intensity)`` peak-list arrays; callers
extract these from the model output and the reference spectra.
"""
from dataclasses import dataclass, asdict

import numpy as np

# The shared dense-spectrum grid. Every consumer bins onto this identical
# m/z axis, so no two components can disagree about the axis.
from ..config import BIN_WIDTH, MZ_MAX, MZ_MIN, N_BINS



def bin_spectrum(mz, intensity, mz_min=MZ_MIN, mz_max=MZ_MAX, bin_width=BIN_WIDTH, agg="max"):
    """ Bin a sparse (mz, intensity) peak list onto a dense nominal-mass grid.
    Standard EI-MS convention: multiple peaks falling in the same nominal
    bin are combined by max (the usual choice for unit-resolution spectra;
    pass agg="sum" for summed-intensity binning instead). Non-finite,
    non-positive-intensity, or out-of-range peaks are dropped. """
    n_bins = int(round((mz_max - mz_min) / bin_width)) + 1
    dense = np.zeros(n_bins, dtype=float)

    mz = np.asarray(mz, dtype=float).reshape(-1)
    intensity = np.asarray(intensity, dtype=float).reshape(-1)
    valid = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0)
    mz, intensity = mz[valid], intensity[valid]

    bin_idx = np.round((mz - mz_min) / bin_width).astype(int)
    in_range = (bin_idx >= 0) & (bin_idx < n_bins)
    bin_idx, intensity = bin_idx[in_range], intensity[in_range]

    if agg == "max":
        np.maximum.at(dense, bin_idx, intensity)
    elif agg == "sum":
        np.add.at(dense, bin_idx, intensity)
    else:
        raise ValueError(f"Unknown agg mode: {agg}")
    return dense


def mz_grid(mz_min=MZ_MIN, mz_max=MZ_MAX, bin_width=BIN_WIDTH):
    n_bins = int(round((mz_max - mz_min) / bin_width)) + 1
    return mz_min + bin_width * np.arange(n_bins)


def cosine_sim(a, b, eps=1e-9):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b) + eps
    return float(dot / norm)


def weighted_cosine_sim(dense_true, dense_pred, grid, mz_power=3.0, intensity_power=0.6, eps=1e-9):
    """ NIST-style weighted dot-product: w = m/z^a * intensity^b (defaults
    a=3, b=0.6, the values used by NIST MS Search / most GC-MS library
    matching software). """
    w_true = np.power(np.clip(grid, 1.0, None), mz_power) * np.power(dense_true, intensity_power)
    w_pred = np.power(np.clip(grid, 1.0, None), mz_power) * np.power(dense_pred, intensity_power)
    return cosine_sim(w_true, w_pred, eps=eps)


def reverse_weighted_cosine_sim(dense_true, dense_pred, grid, mz_power=3.0, intensity_power=0.6, eps=1e-9):
    """ NIST-style Reverse Match Factor: the standard companion statistic to
    weighted_cosine_sim (Forward MF) reported alongside it by NIST MS
    Search / GC-MS library-matching software, originally meant for impure
    or incompletely-resolved chromatographic peaks. Same m/z^a * I^b
    weighting as Forward MF, but the predicted spectrum is first masked to
    zero everywhere the reference (true) spectrum has no peak, BEFORE
    weighting and normalizing - so predicted-only ("extra") peaks are
    excluded from the comparison entirely (not just down-weighted) and do
    not depress the score. Forward and Reverse MF are always reported as a
    pair, never one in place of the other: Forward penalizes both missing
    and extra peaks; Reverse penalizes only missing peaks. Read together
    with peak_precision (which already penalizes extra peaks directly),
    this pair should never be used to replace peak_precision, only to
    supplement the whole-spectrum shape-similarity metrics. """
    pred_masked = np.where(dense_true > eps, dense_pred, 0.0)
    w_true = np.power(np.clip(grid, 1.0, None), mz_power) * np.power(dense_true, intensity_power)
    w_pred = np.power(np.clip(grid, 1.0, None), mz_power) * np.power(pred_masked, intensity_power)
    return cosine_sim(w_true, w_pred, eps=eps)


def spectral_entropy_similarity(dense_true, dense_pred, eps=1e-12):
    """ Entropy-based similarity (Li et al. 2021, "Spectral entropy outperforms
    MS/MS dot product similarity..."): 1 - (2*S(merged) - S(p) - S(q)) / ln(4),
    where p, q are intensity-sum-normalized spectra and S is Shannon entropy.
    Bounded in [0, 1]; 1 = identical distributions. """
    total_true = dense_true.sum()
    total_pred = dense_pred.sum()
    if total_true <= eps or total_pred <= eps:
        return 0.0
    p = dense_true / total_true
    q = dense_pred / total_pred
    merged = 0.5 * (p + q)

    def entropy(x):
        x = x[x > eps]
        if x.size == 0:
            return 0.0
        return float(-np.sum(x * np.log(x)))

    s_merged, s_p, s_q = entropy(merged), entropy(p), entropy(q)
    similarity = 1.0 - (2 * s_merged - s_p - s_q) / np.log(4)
    return float(np.clip(similarity, 0.0, 1.0))


def manhattan_similarity(dense_true, dense_pred, eps=1e-12):
    """ 1 - Total Variation distance = 1 - 0.5*sum(|p-q|) between
    intensity-sum-normalized spectra. NOTE: `spectral_entropy_similarity`
    above is already mathematically identical to a Jensen-Shannon
    similarity (Li et al. 2021's own paper notes this equivalence:
    1 - JS_divergence/ln(2)), so a separately-named "JS similarity" metric
    would be a pure duplicate under a different name, not new information -
    verified numerically before adding this instead. Total Variation is a
    genuinely different distance family (L1/Manhattan, not entropy- or
    angle-based): it penalizes per-bin absolute mass mismatch linearly and
    additively, without cosine's insensitivity to magnitude-only errors or
    entropy-similarity's log-weighting of small probabilities. Bounded
    [0, 1]; 1 = identical distributions. """
    total_true = dense_true.sum()
    total_pred = dense_pred.sum()
    if total_true <= eps or total_pred <= eps:
        return 0.0
    p = dense_true / total_true
    q = dense_pred / total_pred
    tv_dist = 0.5 * float(np.sum(np.abs(p - q)))
    return float(np.clip(1.0 - tv_dist, 0.0, 1.0))


def pearson_correlation_sim(dense_true, dense_pred, eps=1e-12):
    """ Pearson correlation coefficient across the shared m/z grid. Unlike
    cosine (which passes through the origin and is scale- but not
    location-invariant), Pearson mean-centers both spectra first, so it
    scores co-variation in WHERE intensity rises and falls relative to
    each spectrum's own average, independent of either spectrum's overall
    sparsity/baseline level. Reported as raw r in [-1, 1] (not rescaled),
    the standard convention. """
    a = dense_true - dense_true.mean()
    b = dense_pred - dense_pred.mean()
    denom = np.sqrt(np.sum(a ** 2)) * np.sqrt(np.sum(b ** 2)) + eps
    if denom <= eps:
        return 0.0
    r = float(np.sum(a * b) / denom)
    return float(np.clip(r, -1.0, 1.0))


def bhattacharyya_coefficient(dense_true, dense_pred, eps=1e-12):
    """ Bhattacharyya coefficient BC = sum(sqrt(p*q)) between the two
    intensity-sum-normalized spectra - a distributional-overlap measure
    (1 - BC gives the Bhattacharyya distance, related to the Hellinger
    distance) widely used alongside cosine/JS in spectral-similarity
    surveys. Rewards overlapping support even when relative intensities
    differ, in a way that is neither a pure angle (cosine) nor a pure
    shape-divergence (JS) measure. Bounded [0, 1]; 1 = identical. """
    total_true = dense_true.sum()
    total_pred = dense_pred.sum()
    if total_true <= eps or total_pred <= eps:
        return 0.0
    p = dense_true / total_true
    q = dense_pred / total_pred
    bc = float(np.sum(np.sqrt(p * q)))
    return float(np.clip(bc, 0.0, 1.0))


def match_peaks(mz_true, mz_pred, tolerance=0.5):
    """ Greedy one-to-one nearest-neighbor matching between two peak lists
    within a m/z tolerance. Returns (matched_true_idx, matched_pred_idx) as
    parallel index arrays into the ORIGINAL (unsorted) mz_true/mz_pred. """
    mz_true = np.asarray(mz_true, dtype=float).reshape(-1)
    mz_pred = np.asarray(mz_pred, dtype=float).reshape(-1)
    if mz_true.size == 0 or mz_pred.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    # All candidate (true_idx, pred_idx, |delta|) pairs within tolerance,
    # sorted by proximity so the greedy pass prefers the closest matches.
    diff = np.abs(mz_true[:, None] - mz_pred[None, :])
    ti, pi = np.where(diff <= tolerance)
    if ti.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    order = np.argsort(diff[ti, pi])
    ti, pi = ti[order], pi[order]

    used_true, used_pred = set(), set()
    matched_true, matched_pred = [], []
    for t, p in zip(ti, pi):
        if t in used_true or p in used_pred:
            continue
        used_true.add(t)
        used_pred.add(p)
        matched_true.append(t)
        matched_pred.append(p)
    return np.array(matched_true, dtype=int), np.array(matched_pred, dtype=int)


def peak_precision_recall_f1(mz_true, I_true, mz_pred, I_pred, tolerance=0.5, intensity_threshold=0.0):
    """ Peak-presence precision/recall/F1 at a fixed m/z tolerance. A
    predicted peak counts as a true positive if it matches (within
    tolerance, one-to-one) a ground-truth peak whose intensity exceeds
    intensity_threshold. """
    mz_true = np.asarray(mz_true, dtype=float).reshape(-1)
    I_true = np.asarray(I_true, dtype=float).reshape(-1)
    mz_pred = np.asarray(mz_pred, dtype=float).reshape(-1)
    I_pred = np.asarray(I_pred, dtype=float).reshape(-1)

    keep_true = np.isfinite(mz_true) & np.isfinite(I_true) & (I_true > intensity_threshold)
    keep_pred = np.isfinite(mz_pred) & np.isfinite(I_pred) & (I_pred > intensity_threshold)
    mz_true, mz_pred = mz_true[keep_true], mz_pred[keep_pred]

    n_true, n_pred = mz_true.size, mz_pred.size
    if n_pred == 0 or n_true == 0:
        return 0.0, 0.0, 0.0

    matched_t, _ = match_peaks(mz_true, mz_pred, tolerance=tolerance)
    n_matched = matched_t.size
    precision = n_matched / n_pred
    recall = n_matched / n_true
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return float(precision), float(recall), float(f1)


def topk_peak_recall(mz_true, I_true, mz_pred, I_pred, k, tolerance=0.5):
    """ Of the top-k ground-truth peaks by intensity, what fraction are
    matched (within tolerance) by ANY predicted peak (not restricted to the
    model's own top-k)? """
    mz_true = np.asarray(mz_true, dtype=float).reshape(-1)
    I_true = np.asarray(I_true, dtype=float).reshape(-1)
    mz_pred = np.asarray(mz_pred, dtype=float).reshape(-1)
    I_pred = np.asarray(I_pred, dtype=float).reshape(-1)

    keep_true = np.isfinite(mz_true) & np.isfinite(I_true) & (I_true > 0)
    keep_pred = np.isfinite(mz_pred) & np.isfinite(I_pred) & (I_pred > 0)
    mz_true, I_true = mz_true[keep_true], I_true[keep_true]
    mz_pred = mz_pred[keep_pred]

    if mz_true.size == 0:
        return float("nan")
    order = np.argsort(-I_true)[:k]
    top_true_mz = mz_true[order]
    if mz_pred.size == 0:
        return 0.0

    n_hit = 0
    for t_mz in top_true_mz:
        if np.any(np.abs(mz_pred - t_mz) <= tolerance):
            n_hit += 1
    return float(n_hit / top_true_mz.size)


def topk_peak_precision(mz_true, I_true, mz_pred, I_pred, k, tolerance=0.5):
    """ Mirror of topk_peak_recall with the two spectra's roles swapped: of
    the model's own top-k predicted peaks by intensity, what fraction are
    matched (within tolerance) by ANY ground-truth peak? Recall-at-k alone
    can't distinguish "found the right peaks among a few" from "found the
    right peaks by predicting hundreds of extras" - this is the
    over-generation-penalizing counterpart requested to sit alongside it. """
    mz_true = np.asarray(mz_true, dtype=float).reshape(-1)
    I_true = np.asarray(I_true, dtype=float).reshape(-1)
    mz_pred = np.asarray(mz_pred, dtype=float).reshape(-1)
    I_pred = np.asarray(I_pred, dtype=float).reshape(-1)

    keep_true = np.isfinite(mz_true) & np.isfinite(I_true) & (I_true > 0)
    keep_pred = np.isfinite(mz_pred) & np.isfinite(I_pred) & (I_pred > 0)
    mz_true = mz_true[keep_true]
    mz_pred, I_pred = mz_pred[keep_pred], I_pred[keep_pred]

    if mz_pred.size == 0:
        return float("nan")
    order = np.argsort(-I_pred)[:k]
    top_pred_mz = mz_pred[order]
    if mz_true.size == 0:
        return 0.0

    n_hit = 0
    for p_mz in top_pred_mz:
        if np.any(np.abs(mz_true - p_mz) <= tolerance):
            n_hit += 1
    return float(n_hit / top_pred_mz.size)


def matched_intensity_error(mz_true, I_true, mz_pred, I_pred, tolerance=0.5):
    """ MAE/RMSE of predicted vs true intensity, restricted to peaks that
    have a matched counterpart within tolerance (unmatched peaks on either
    side are a coverage/precision-recall issue, not an intensity-magnitude
    issue, so they are excluded here rather than silently zero-filled). """
    mz_true = np.asarray(mz_true, dtype=float).reshape(-1)
    I_true = np.asarray(I_true, dtype=float).reshape(-1)
    mz_pred = np.asarray(mz_pred, dtype=float).reshape(-1)
    I_pred = np.asarray(I_pred, dtype=float).reshape(-1)

    matched_t, matched_p = match_peaks(mz_true, mz_pred, tolerance=tolerance)
    if matched_t.size == 0:
        return float("nan"), float("nan"), 0
    err = I_pred[matched_p] - I_true[matched_t]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return mae, rmse, int(matched_t.size)


def matched_intensity_correlation(mz_true, I_true, mz_pred, I_pred, tolerance=0.5):
    """ Pearson correlation between predicted and true intensity, computed
    ONLY over matched peak pairs (same population matched_intensity_error
    scores) - genuinely distinct from both matched_intensity_mae/rmse
    (an error magnitude, not a shape/ranking statistic) and from
    pearson_corr() in FullSpectrumMetrics (which correlates the FULL
    N_BINS-length dense vectors, so its value is dominated by the shared-zero
    majority and by every unmatched false-positive/false-negative bin
    contributing a (0, x) or (x, 0) pair that drags correlation down
    regardless of whether the peaks the model DID get right are well-
    ranked). This isolates "of the peaks correctly identified as existing
    on both sides, how well does relative intensity agree" - a shape
    question over a strictly smaller, cleaner population than any other
    metric in this module. Needs >=2 matched pairs with nonzero variance on
    both sides to be defined; returns NaN otherwise (not 0 - a single
    matched peak has no meaningful correlation, that should not silently
    read as "worst possible"). """
    mz_true = np.asarray(mz_true, dtype=float).reshape(-1)
    I_true = np.asarray(I_true, dtype=float).reshape(-1)
    mz_pred = np.asarray(mz_pred, dtype=float).reshape(-1)
    I_pred = np.asarray(I_pred, dtype=float).reshape(-1)

    matched_t, matched_p = match_peaks(mz_true, mz_pred, tolerance=tolerance)
    if matched_t.size < 2:
        return float("nan")
    a, b = I_true[matched_t], I_pred[matched_p]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


@dataclass
class FullSpectrumMetrics:
    full_cosine: float
    weighted_cosine: float
    reverse_weighted_cosine: float
    spectral_entropy_sim: float
    manhattan_sim: float
    pearson_corr: float
    bhattacharyya_coef: float
    peak_precision: float
    peak_recall: float
    peak_f1: float
    top1_recall: float
    top3_recall: float
    top5_recall: float
    top10_recall: float
    top1_precision: float
    top3_precision: float
    top5_precision: float
    top10_precision: float
    matched_intensity_mae: float
    matched_intensity_rmse: float
    matched_intensity_corr: float
    n_matched_peaks: int
    n_true_peaks: int
    n_pred_peaks: int


def compute_full_spectrum_metrics(
    mz_true, I_true, mz_pred, I_pred,
    mz_min=MZ_MIN, mz_max=MZ_MAX, bin_width=BIN_WIDTH, tolerance=0.5,
) -> FullSpectrumMetrics:
    """ Single entry point: computes every full-spectrum metric for one
    molecule's (ground-truth, predicted) peak-list pair. """
    dense_true = bin_spectrum(mz_true, I_true, mz_min, mz_max, bin_width, agg="max")
    dense_pred = bin_spectrum(mz_pred, I_pred, mz_min, mz_max, bin_width, agg="max")
    grid = mz_grid(mz_min, mz_max, bin_width)

    full_cos = cosine_sim(dense_true, dense_pred)
    w_cos = weighted_cosine_sim(dense_true, dense_pred, grid)
    rev_w_cos = reverse_weighted_cosine_sim(dense_true, dense_pred, grid)
    entropy_sim = spectral_entropy_similarity(dense_true, dense_pred)
    manh_sim = manhattan_similarity(dense_true, dense_pred)
    pearson_r = pearson_correlation_sim(dense_true, dense_pred)
    bhatt = bhattacharyya_coefficient(dense_true, dense_pred)

    precision, recall, f1 = peak_precision_recall_f1(mz_true, I_true, mz_pred, I_pred, tolerance=tolerance)
    top1_r = topk_peak_recall(mz_true, I_true, mz_pred, I_pred, k=1, tolerance=tolerance)
    top3_r = topk_peak_recall(mz_true, I_true, mz_pred, I_pred, k=3, tolerance=tolerance)
    top5_r = topk_peak_recall(mz_true, I_true, mz_pred, I_pred, k=5, tolerance=tolerance)
    top10_r = topk_peak_recall(mz_true, I_true, mz_pred, I_pred, k=10, tolerance=tolerance)
    top1_p = topk_peak_precision(mz_true, I_true, mz_pred, I_pred, k=1, tolerance=tolerance)
    top3_p = topk_peak_precision(mz_true, I_true, mz_pred, I_pred, k=3, tolerance=tolerance)
    top5_p = topk_peak_precision(mz_true, I_true, mz_pred, I_pred, k=5, tolerance=tolerance)
    top10_p = topk_peak_precision(mz_true, I_true, mz_pred, I_pred, k=10, tolerance=tolerance)

    mae, rmse, n_matched = matched_intensity_error(mz_true, I_true, mz_pred, I_pred, tolerance=tolerance)
    matched_corr = matched_intensity_correlation(mz_true, I_true, mz_pred, I_pred, tolerance=tolerance)

    n_true = int(np.sum(np.isfinite(np.asarray(mz_true, float)) & (np.asarray(I_true, float) > 0)))
    n_pred = int(np.sum(np.isfinite(np.asarray(mz_pred, float)) & (np.asarray(I_pred, float) > 0)))

    return FullSpectrumMetrics(
        full_cosine=full_cos,
        weighted_cosine=w_cos,
        reverse_weighted_cosine=rev_w_cos,
        spectral_entropy_sim=entropy_sim,
        manhattan_sim=manh_sim,
        pearson_corr=pearson_r,
        bhattacharyya_coef=bhatt,
        peak_precision=precision,
        peak_recall=recall,
        peak_f1=f1,
        top1_recall=top1_r,
        top3_recall=top3_r,
        top5_recall=top5_r,
        top10_recall=top10_r,
        top1_precision=top1_p,
        top3_precision=top3_p,
        top5_precision=top5_p,
        top10_precision=top10_p,
        matched_intensity_mae=mae,
        matched_intensity_rmse=rmse,
        matched_intensity_corr=matched_corr,
        n_matched_peaks=n_matched,
        n_true_peaks=n_true,
        n_pred_peaks=n_pred,
    )


def metrics_to_dict(m: FullSpectrumMetrics) -> dict:
    return asdict(m)


def top1_concentration_indicator(top1_mz_values):
    """Population-level generative-diversity (mode-collapse) diagnostic.


    Rounds each molecule's predicted Top-1 (highest-intensity) m/z to
    nominal mass, finds the single most common value across the WHOLE
    population, and returns a per-molecule 0/1 indicator array (1 = this
    molecule's Top-1 IS that population mode). A model that genuinely
    conditions its output on molecular structure should rarely repeat the
    same Top-1 m/z across unrelated molecules; a collapsed model that
    outputs near-identical spectra regardless of input will have a small
    number of modes absorbing most of the population, giving a high mean
    of this indicator (close to 1.0 in the worst case).

    Deliberately returns a per-molecule array (not a single population
    scalar) so it slots into the existing per-molecule-CSV + mean/std
    aggregation pattern every other metric in this module uses - the mean
    IS the population concentration fraction; the std is incidentally
    informative too (bounded by the binary-indicator variance formula).
    """
    values = np.round(np.asarray(top1_mz_values, dtype=float))
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.full(values.shape, np.nan)
    uniq, counts = np.unique(finite, return_counts=True)
    mode_value = uniq[np.argmax(counts)]
    return (values == mode_value).astype(float)


def save_topk_bottomk_samples(df, out_dir, k=10, rank_col="full_cosine"):
    """Write the k best- and k worst-scoring molecules to CSV.

    Ranks an already-built per-molecule metrics DataFrame by ``rank_col``
    and writes ``top{k}_best_samples.csv`` / ``bottom{k}_worst_samples.csv``
    into ``out_dir``. Every column of ``df`` comes along, so this is a sort
    and slice rather than a recomputation. Rows whose ``rank_col`` is NaN
    cannot be ranked and are dropped before ranking.
    """
    import os
    import pandas as pd

    if rank_col not in df.columns:
        print(f"[WARN] save_topk_bottomk_samples: '{rank_col}' not in columns, skipping")
        return
    ranked = df.copy()
    ranked[rank_col] = pd.to_numeric(ranked[rank_col], errors="coerce")
    ranked = ranked.dropna(subset=[rank_col]).sort_values(rank_col, ascending=False)

    k = min(k, len(ranked))
    if k == 0:
        return
    best_path = os.path.join(out_dir, f"top{k}_best_samples.csv")
    worst_path = os.path.join(out_dir, f"bottom{k}_worst_samples.csv")
    ranked.head(k).to_csv(best_path, index=False, encoding="utf-8-sig")
    ranked.tail(k).sort_values(rank_col).to_csv(worst_path, index=False, encoding="utf-8-sig")
    print(f"[INFO] Saved top/bottom-{k} samples (by {rank_col}): {best_path}, {worst_path}")


