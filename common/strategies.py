"""Fabrique des cinq règles d'agrégation Flower 1.8.0 + chronométrage des rounds.

Ce module n'importe pas PyTorch : il peut être testé sans MNIST (voir selfcheck.py).

    fedavg     FedAvg : moyenne pondérée par n_k (baseline non robuste)
    fedmedian  FedMedian : médiane coordonnée par coordonnée
    trimmed    FedTrimmedAvg(beta) : retranche int(beta * n) valeurs basses et autant de hautes, par coordonnée
    krum       Krum(f) : garde LA mise à jour de score minimal (distances entre mises à jour complètes)
    multikrum  Multi-Krum(f, keep) : moyenne les `keep` mises à jour de plus faible score
"""
from __future__ import annotations
import time
from flwr.common import ndarrays_to_parameters
from flwr.server.strategy import FedAvg, FedMedian, FedTrimmedAvg, Krum
from .config import KRUM_F, MULTIKRUM_KEEP, TRIMMED_BETA


class RoundTimer:
    """t0 est posé APRÈS l'échantillonnage des clients : l'attente de connexion n'est donc pas comptée."""
    t0: float | None = None


TIMER = RoundTimer()


def with_timer(cls):
    class Timed(cls):
        def configure_fit(self, server_round, parameters, client_manager):
            instructions = super().configure_fit(server_round, parameters, client_manager)
            TIMER.t0 = time.time()
            return instructions
    Timed.__name__ = cls.__name__
    return Timed


def krum_feasible(n: int, f: int) -> bool:
    """Condition classique de Krum : n > 2f + 2."""
    return n > 2 * f + 2


def strategy_params(name: str, n: int, f: int = KRUM_F, beta: float = TRIMMED_BETA, keep: int = MULTIKRUM_KEEP) -> dict:
    """Paramètres spécifiques de la règle (ceux de l'énoncé par défaut)."""
    if name in ("fedavg", "fedmedian"):
        return {}
    if name == "trimmed":
        return {"beta": beta, "trimmed_per_side": int(beta * n)}
    if name == "krum":
        if not krum_feasible(n, f):
            raise ValueError(f"Krum impossible : n={n} doit vérifier n > 2f+2 avec f={f}.")
        return {"f": f}
    if name == "multikrum":
        if not krum_feasible(n, f):
            raise ValueError(f"Multi-Krum impossible : n={n} doit vérifier n > 2f+2 avec f={f}.")
        if not 1 <= keep <= n - f - 2:
            raise ValueError(f"Multi-Krum : keep={keep} doit vérifier 1 <= keep <= n-f-2 = {n - f - 2}.")
        return {"f": f, "keep": keep}
    raise ValueError(f"Stratégie inconnue : {name}")


def build_strategy(name: str, init_ndarrays, evaluate_fn, n_clients: int,
                   f: int = KRUM_F, beta: float = TRIMMED_BETA, keep: int = MULTIKRUM_KEEP):
    """Même configuration pour toutes les règles : seul l'agrégateur change.

    - initial_parameters identiques -> même point de départ ;
    - fraction_fit=1.0 et min_fit_clients=n_clients -> les n clients participent à chaque round ;
    - fraction_evaluate=0.0 -> pas d'évaluation côté clients : seule evaluate_fn (test global MNIST) est utilisée.
    """
    p = strategy_params(name, n_clients, f, beta, keep)
    common = dict(
        fraction_fit=1.0, fraction_evaluate=0.0,
        min_fit_clients=n_clients, min_evaluate_clients=0, min_available_clients=n_clients,
        evaluate_fn=evaluate_fn,
        initial_parameters=ndarrays_to_parameters(init_ndarrays),
    )
    if name == "fedavg":
        cls, extra = FedAvg, {}
    elif name == "fedmedian":
        cls, extra = FedMedian, {}
    elif name == "trimmed":
        cls, extra = FedTrimmedAvg, {"beta": beta}
    elif name == "krum":
        cls, extra = Krum, {"num_malicious_clients": f, "num_clients_to_keep": 0}
    else:  # multikrum
        cls, extra = Krum, {"num_malicious_clients": f, "num_clients_to_keep": keep}
    strategy = with_timer(cls)(**common, **extra)
    strategy.tp4_params = p
    return strategy
