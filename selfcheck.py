"""Auto-vérification avant de lancer les expériences :  python selfcheck.py

Contrôle : version de Python, paquets, comportement des 5 règles d'agrégation face à une attaque sign-flip simulée
(sans MNIST), faisabilité de Krum, partitions IID.
"""
from __future__ import annotations
import importlib
import platform
import sys

import numpy as np


def check_python() -> bool:
    ok = (3, 10) <= sys.version_info[:2] <= (3, 12)
    print(f"Python {platform.python_version()} :", "OK" if ok else "ERREUR - utiliser Python 3.10, 3.11 ou 3.12 (Flower 1.8.0)")
    return ok


def check_packages() -> bool:
    ok = True
    for name in ("flwr", "torch", "torchvision", "numpy", "pandas", "matplotlib"):
        try:
            m = importlib.import_module(name)
            print(f"  {name:12s} {getattr(m, '__version__', '?')}")
        except ImportError:
            print(f"  {name:12s} MANQUANT -> pip install -r requirements.txt")
            ok = False
    return ok


def simulate(n: int, n_adv: int, f: int, gamma: float = 5.0, seed: int = 0) -> dict[str, float]:
    """Agrège des mises à jour fictives : n - n_adv honnêtes (direction commune + bruit) et n_adv en sign-flip.

    Retourne, pour chaque règle, la distance entre le modèle agrégé et la moyenne des mises à jour honnêtes.
    """
    from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
    from common.attack import sign_flip
    from common.config import STRATEGIES
    from common.strategies import build_strategy

    rng = np.random.default_rng(seed)
    shapes = [(10, 784), (10,)]
    glob = [rng.normal(size=s).astype(np.float32) for s in shapes]
    direction = [0.05 * rng.normal(size=s).astype(np.float32) for s in shapes]
    local = [[g + d + 0.01 * rng.normal(size=g.shape).astype(np.float32) for g, d in zip(glob, direction)] for _ in range(n)]
    honest = local[: n - n_adv]
    sent = honest + [sign_flip(glob, local[k], gamma) for k in range(n - n_adv, n)]
    results = [(None, FitRes(status=Status(Code.OK, "ok"), parameters=ndarrays_to_parameters(w), num_examples=12000, metrics={}))
               for w in sent]
    honest_mean = [np.mean([w[i] for w in honest], axis=0) for i in range(len(shapes))]

    errors = {}
    for name in STRATEGIES:
        strat = build_strategy(name, glob, None, n, f=f)
        params, _ = strat.aggregate_fit(1, list(results), [])
        agg = parameters_to_ndarrays(params)
        errors[name] = float(np.sqrt(sum(np.sum((a - h) ** 2) for a, h in zip(agg, honest_mean))))
    return errors


def check_strategies() -> bool:
    """FedAvg doit être nettement déplacé par l'attaque ; les quatre règles robustes doivent rester près des honnêtes."""
    from common.config import LABELS
    ok = True
    for n, n_adv, f, label in ((5, 1, 1, "n=5, 1 adversaire, f=1"), (7, 2, 2, "n=7, 2 adversaires, f=2")):
        errors = simulate(n, n_adv, f)
        print(f"  [{label}]  distance au modèle des clients honnêtes (plus petit = plus robuste) :")
        for name, e in errors.items():
            print(f"      {LABELS[name]:14s} {e:9.3f}")
        if n == 5:   # configuration du scénario principal : toutes les règles robustes doivent bien se comporter
            robust = [v for k, v in errors.items() if k != "fedavg"]
            good = errors["fedavg"] > 3 * max(robust)
            print("      FedAvg nettement plus éloigné que les règles robustes :", "OK" if good else "ERREUR")
            ok &= good
    return bool(ok)


def check_feasibility() -> bool:
    from common.strategies import krum_feasible
    ok = krum_feasible(5, 1) and krum_feasible(7, 2) and not krum_feasible(4, 1)
    print("  Krum : n=5,f=1 ->", krum_feasible(5, 1), "| n=7,f=2 ->", krum_feasible(7, 2), "| n=4,f=1 ->", krum_feasible(4, 1),
          "(condition n > 2f + 2)", "OK" if ok else "ERREUR")
    from common.strategies import strategy_params
    t5, t7 = strategy_params("trimmed", 5)["trimmed_per_side"], strategy_params("trimmed", 7)["trimmed_per_side"]
    print(f"  FedTrimmedAvg beta=0,2 : valeurs retranchées par côté = {t5} avec n=5, {t7} avec n=7")
    return ok and t5 == 1 and t7 == 1


def check_partitions() -> bool:
    from common.partition import iid_partition
    labels = np.random.default_rng(0).integers(0, 10, size=60000)
    ok = True
    for n in (5, 7):
        parts = iid_partition(labels, n, 42)
        all_idx = np.concatenate(parts)
        good = len(all_idx) == len(set(all_idx.tolist())) == len(labels)
        print(f"  iid_{n} tailles={[len(p) for p in parts]}", "OK" if good else "ERREUR")
        ok &= good
    return ok


if __name__ == "__main__":
    print("=== TP4 - auto-vérification ===")
    results = [check_python()]
    print("Paquets :")
    results.append(check_packages())
    print("Règles d'agrégation sous attaque simulée :")
    results.append(check_strategies())
    print("Faisabilité :")
    results.append(check_feasibility())
    print("Partitions :")
    results.append(check_partitions())
    print("\nTout est OK." if all(results) else "\nDes vérifications ont échoué (voir ci-dessus).")
    sys.exit(0 if all(results) else 1)
