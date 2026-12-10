
from __future__ import annotations
import numpy as np


def sign_flip(global_params: list[np.ndarray], local_params: list[np.ndarray], gamma: float) -> list[np.ndarray]:
    return [(g + (-gamma) * (l - g)).astype(np.float32) for g, l in zip(global_params, local_params)]
