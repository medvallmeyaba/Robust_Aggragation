from __future__ import annotations
import numpy as np


def iid_partition(labels: np.ndarray, n_clients: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(labels))
    return [np.sort(p) for p in np.array_split(perm, n_clients)]
