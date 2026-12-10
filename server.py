"""Serveur Flower du TP4 : seule la règle d'agrégation change (et la présence d'un client adversarial côté clients).

    python server.py --strategy fedavg    --setting clean      --log logs/clean_fedavg.csv
    python server.py --strategy krum      --setting attack_g5  --log logs/attack_g5_krum.csv
    python server.py --strategy multikrum --num-clients 7 --f 2 --setting n7_attack_g5 --log logs/n7_attack_g5_multikrum.csv

Le serveur est honnête : il ne sait pas quel client est adversarial. `--f` est le paramètre de DÉFENSE de Krum / Multi-Krum
(nombre maximal de clients adversariaux supposé), pas une information sur l'attaque réelle.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import flwr as fl

from common.config import KRUM_F, MULTIKRUM_KEEP, NUM_CLIENTS, ROUNDS, SEED, TRIMMED_BETA
from common.evaluation import make_evaluate_fn
from common.model import initial_parameters
from common.strategies import build_strategy, strategy_params

ROOT = Path(__file__).resolve().parent
CHOICES = ["fedavg", "fedmedian", "trimmed", "krum", "multikrum"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serveur Flower - TP4 robustesse des agrégations")
    p.add_argument("--strategy", choices=CHOICES, required=True)
    p.add_argument("--setting", default="clean", help="étiquette du scénario écrite dans le CSV (clean, attack_g5, ...)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8200)
    p.add_argument("--num-clients", type=int, default=NUM_CLIENTS)
    p.add_argument("--rounds", type=int, default=ROUNDS)
    p.add_argument("--f", type=int, default=KRUM_F, help="Krum / Multi-Krum : nombre maximal d'adversaires supposé")
    p.add_argument("--keep", type=int, default=MULTIKRUM_KEEP, help="Multi-Krum : nombre de mises à jour conservées")
    p.add_argument("--beta", type=float, default=TRIMMED_BETA, help="FedTrimmedAvg : proportion retranchée de chaque côté")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--eval-limit", type=int, default=None, help="limite d'images de test (debug uniquement)")
    p.add_argument("--log", default=None)
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log = Path(args.log) if args.log else ROOT / "logs" / f"{args.setting}_{args.strategy}.csv"
    params = strategy_params(args.strategy, args.num_clients, args.f, args.beta, args.keep)   # vérifie la faisabilité de Krum

    evaluate_fn, fh = make_evaluate_fn(args.data_dir, log, args.strategy, args.setting, json.dumps(params), args.eval_limit)
    strategy = build_strategy(args.strategy, initial_parameters(args.seed), evaluate_fn, args.num_clients,
                              args.f, args.beta, args.keep)
    print(f"Serveur {args.strategy} | setting={args.setting} | n={args.num_clients} | rounds={args.rounds} | "
          f"paramètres={params} | log={log}", flush=True)
    try:
        fl.server.start_server(server_address=f"{args.host}:{args.port}",
                               config=fl.server.ServerConfig(num_rounds=args.rounds),
                               strategy=strategy)
    finally:
        fh.close()


if __name__ == "__main__":
    main()
