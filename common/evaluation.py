"""Évaluation globale côté serveur (test MNIST) et journalisation CSV après chaque round."""
from __future__ import annotations
import csv
import time
from pathlib import Path

from .data import global_test_loader
from .model import Net, evaluate, set_parameters
from .strategies import TIMER

HEADER = ["round", "loss", "accuracy", "round_duration_s", "timestamp", "strategy", "setting", "params"]


def make_evaluate_fn(data_dir, log_path, strategy: str, setting: str, params: str, eval_limit=None):
    """Retourne (evaluate_fn, fichier_ouvert). Flower appelle evaluate_fn(round, paramètres, config) après chaque round.

    Round 0 = modèle initial (affiché, non enregistré). Durée du round = temps écoulé entre la fin de
    configure_fit (clients déjà connectés) et le début de cette évaluation : entraînement local + communication
    + agrégation, sans l'attente de connexion ni le temps d'évaluation.
    """
    model = Net()
    loader = global_test_loader(data_dir, limit=eval_limit)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(fh)
    writer.writerow(HEADER)

    def evaluate_fn(server_round, parameters, config):
        duration = (time.time() - TIMER.t0) if (server_round > 0 and TIMER.t0 is not None) else 0.0
        set_parameters(model, parameters)
        loss, acc = evaluate(model, loader)
        if server_round == 0:
            print(f"[{strategy}/{setting}] round 0 (init) loss={loss:.4f} acc={acc:.4f}", flush=True)
        else:
            writer.writerow([server_round, f"{loss:.6f}", f"{acc:.6f}", f"{duration:.3f}",
                             time.strftime("%Y-%m-%d %H:%M:%S"), strategy, setting, params])
            fh.flush()
            print(f"[{strategy}/{setting}] round {server_round} loss={loss:.4f} acc={acc:.4f} durée={duration:.2f}s",
                  flush=True)
        return loss, {"accuracy": acc}

    return evaluate_fn, fh
