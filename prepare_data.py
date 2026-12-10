from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np

from common.config import N_HOME, NUM_CLIENTS, SEED
from common.partition import iid_partition

ROOT = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser(description="Partitions IID pour le TP4")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    from common.data import mnist                       
    labels = mnist(args.data_dir, True).targets.numpy()
    out = ROOT / "partitions"
    out.mkdir(exist_ok=True)
    for n in (NUM_CLIENTS, N_HOME):
        parts = iid_partition(labels, n, args.seed)
        np.savez(out / f"iid_{n}.npz", **{f"client_{k}": idx for k, idx in enumerate(parts)})
        print(f"iid_{n}.npz : effectifs par client = {[len(x) for x in parts]}")
        print("   part de la classe la plus fréquente :",
              [round(float(np.bincount(labels[x]).max() / len(x)), 3) for x in parts])


if __name__ == "__main__":
    main()
