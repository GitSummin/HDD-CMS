"""HDD-CMS: electron-ionisation mass-spectrum prediction from molecular graphs."""

from .config import (
    BIN_WIDTH,
    EVAL_TIMESTEP,
    MZ_MAX,
    MZ_MIN,
    N_BINS,
    PEAK_FLOOR_FRAC_OF_TOP1,
    ModelConfig,
    TrainConfig,
    model_config_for,
)
from .model import HDDCMS

__all__ = [
    "HDDCMS",
    "ModelConfig",
    "TrainConfig",
    "model_config_for",
    "MZ_MIN",
    "MZ_MAX",
    "BIN_WIDTH",
    "N_BINS",
    "PEAK_FLOOR_FRAC_OF_TOP1",
    "EVAL_TIMESTEP",
]
