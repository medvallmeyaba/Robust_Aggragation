"""Métriques calculées à partir d'un CSV de log (round, loss, accuracy, round_duration_s)."""
from __future__ import annotations
import numpy as np
import pandas as pd


def summarize(df: pd.DataFrame) -> dict:
    """Indicateurs de l'énoncé : accuracy et loss finales, durée totale, stabilité des 3 derniers rounds.

    Stabilité = écart-type (population, ddof=0) des accuracies des 3 derniers rounds ; plus faible = plus stable.
    On ajoute la pire accuracy sur tous les rounds, utile pour repérer un effondrement transitoire.
    """
    acc = df["accuracy"].to_numpy()
    return {
        "Accuracy finale": float(acc[-1]),
        "Loss finale": float(df["loss"].iloc[-1]),
        "Pire accuracy (tous rounds)": float(acc.min()),
        "Stabilité (σ 3 derniers rounds)": float(np.std(acc[-3:])),
        "Temps total (s)": float(df["round_duration_s"].sum()),
    }


def robustness(acc_clean: float, acc_attacked: float) -> dict:
    """ΔAcc = Acc_propre − Acc_perturbée (en points) ; R = 100 × Acc_perturbée / Acc_propre (en %)."""
    return {"ΔAcc (pts)": 100.0 * (acc_clean - acc_attacked), "R (%)": 100.0 * acc_attacked / acc_clean}
