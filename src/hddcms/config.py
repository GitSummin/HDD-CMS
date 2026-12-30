"""Configuration for HDD-CMS.

The defaults in :class:`ModelConfig` define the HDD-CMS model. Two presets are
provided because two of the model's settings are chosen per data partition:

``scaffold``
    Uses the aromatic-ring descriptor (ten molecular descriptors) and a
    size-aware sparsity multiplier of 1.5.

``random``
    Uses nine molecular descriptors, a size-aware sparsity multiplier of 2.0,
    conditioning dropout, and the adaptive-margin penalty, which separates
    target-positive from target-empty predictions.

Everything else is shared. Construct a configuration with
:func:`model_config_for`, which returns the preset for a partition name.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


#: The nominal-mass grid every component scores on. Model and evaluation
#: import these from here so the two can never disagree.
MZ_MIN = 10.0
MZ_MAX = 550.0
BIN_WIDTH = 1.0
N_BINS = int(round((MZ_MAX - MZ_MIN) / BIN_WIDTH)) + 1

#: Intensity below this fraction of the strongest predicted peak counts as
#: noise and is zeroed before scoring -- the usual peak-picking convention.
#: Training-time validation and the evaluation entry point both read it from
#: here, so the two can never score differently.
PEAK_FLOOR_FRAC_OF_TOP1 = 0.02

#: Diffusion timestep used at inference. It sets how much noise the denoiser
#: assumes, and therefore how sharply it concentrates intensity.
EVAL_TIMESTEP = 1


@dataclass(frozen=True)
class ModelConfig:
    """Architecture, objective, and sampling settings for HDD-CMS."""

    # ---- spectrum grid -----------------------------------------------------
    mz_min: float = MZ_MIN
    mz_max: float = MZ_MAX
    bin_width: float = BIN_WIDTH

    # ---- encoder and latent space -----------------------------------------
    dim: int = 50
    num_layers: int = 6
    latent_dim: int = 128
    feature_dim: int = 9
    use_aromatic_ring_feature: bool = False

    # ---- diffusion ---------------------------------------------------------
    num_timesteps: int = 100
    noise_mode: str = "hybrid_gamma"
    num_steps: int = 3
    multi_step_training: bool = True
    normalize_pred_intensity: bool = True

    # ---- intensity decoding ------------------------------------------------
    use_gated_intensity_decoder: bool = True
    gate_bias_init: float = 2.0
    use_reverse_mz_head: bool = True
    reverse_gate_bias_init: float = 2.0

    # ---- objective: reconstruction ----------------------------------------
    loss_mode: str = "wass_to_kl"
    use_dynamic_schedule: bool = True
    schedule_a: float = 10.0
    schedule_e0: float = 0.5
    dynamic_schedule_weight: float = 1.0
    intensity_loss_power: float = 1.0

    # ---- objective: auxiliary terms ---------------------------------------
    # Size-aware sparsity limits intensity at target-empty bins.
    use_size_aware_sparsity: bool = True
    w_sparsity: float = 0.1
    size_aware_ref_count: float = 10.0
    size_aware_max_mult: float = 1.5

    # Pairwise intensity ranking promotes the ordering of dominant peaks.
    use_pairwise_rank_loss: bool = True
    w_pairwise_rank: float = 0.5
    pairwise_rank_k: int = 5
    pairwise_rank_margin: float = 0.05

    # Count calibration limits excess predicted peaks.
    use_count_calibration: bool = True
    w_count_calib: float = 0.01
    count_calib_slack: float = 1.5
    count_calib_threshold: float = 0.05
    count_calib_sharpness: float = 300.0
    use_adaptive_count_calib_slack: bool = True
    adaptive_slack_ref_count: float = 55.0
    adaptive_slack_min_mult: float = 0.6
    adaptive_slack_max_mult: float = 1.8

    # Direct cosine alignment compares complete intensity vectors.
    use_direct_cosine_loss: bool = True
    w_direct_cosine: float = 0.5

    # Dominant-peak identity. Disabled: the pairwise ranking term above
    # supersedes it, and the two together over-constrain the top peak.
    w_top1_ce: float = 0.0

    # Adaptive margin, used for the random partition only.
    use_floor_margin_loss: bool = False
    floor_margin_frac: float = 0.02
    floor_margin_width: float = 0.02
    w_floor_margin: float = 0.2

    # ---- conditioning ------------------------------------------------------
    use_cond_dropout: bool = False
    cond_dropout_p: float = 0.15

    @property
    def n_bins(self) -> int:
        """Number of bins on the scoring grid."""
        return int(round((self.mz_max - self.mz_min) / self.bin_width)) + 1


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation and schedule settings.

    There is no batch size: training takes one optimiser step per molecule,
    with no mini-batching or gradient accumulation. ``scripts/train.py``
    iterates the training partition in its stored order.
    """

    lr: float = 1e-3
    max_epochs: int = 200
    schedule_total_epochs: int = 100
    early_stop_patience: int = 30
    early_stop_min_epoch: int = 50
    grad_clip: float = 1.0
    seed: int = 1


#: Settings that differ between the two partitions.
_PRESETS = {
    "scaffold": dict(
        use_aromatic_ring_feature=True,
        feature_dim=10,
        size_aware_max_mult=1.5,
    ),
    "random": dict(
        use_aromatic_ring_feature=False,
        feature_dim=9,
        size_aware_max_mult=2.0,
        use_cond_dropout=True,
        use_floor_margin_loss=True,
    ),
}

SPLITS = tuple(_PRESETS)


def model_config_for(split: str, **overrides) -> ModelConfig:
    """Return the :class:`ModelConfig` for ``split``.

    Parameters
    ----------
    split:
        Either ``"scaffold"`` or ``"random"``.
    **overrides:
        Any field of :class:`ModelConfig`, applied on top of the preset.
    """
    if split not in _PRESETS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return replace(ModelConfig(**_PRESETS[split]), **overrides)
