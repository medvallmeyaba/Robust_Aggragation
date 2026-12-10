"""Lance toutes les expériences du TP4, l'une après l'autre.

    python run_all.py                       # principal (10 CSV) + sensibilité à gamma (4 CSV supplémentaires)
    python run_all.py --only main           # propre + perturbé gamma=5 pour les 5 règles (10 CSV)
    python run_all.py --only gamma          # FedAvg, FedTrimmedAvg, Krum avec gamma = 1 et 3 (gamma = 5 est dans main)
    python run_all.py --only home           # travail à domicile : n=7, 2 adversaires, f=2 (10 CSV)
    python run_all.py --only extra          # variante diagnostique : FedTrimmedAvg beta=0,3 avec n=7
    python run_all.py --force               # refait même si le CSV existe déjà

Une expérience dont le CSV existe déjà est ignorée (sauf --force). Durée indicative : environ 1 minute par expérience.

Noms des fichiers : logs/<setting>_<strategie>.csv avec setting dans
    clean, attack_g1, attack_g3, attack_g5, n7_clean, n7_attack_g5.
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path

import pandas as pd

from common.config import (ADV_HOME, F_HOME, GAMMA_MAIN, GAMMA_STRATEGIES, GAMMAS, KRUM_F, N_HOME, NUM_CLIENTS,
                           NUM_ADVERSARIAL, ROUNDS, STRATEGIES, TRIMMED_BETA, TRIMMED_BETA_EXTRA)
from run_experiment import ROOT, run


def build_jobs(only: list[str]) -> list[dict]:
    jobs = []
    L = lambda name: ROOT / "logs" / f"{name}.csv"
    if "main" in only:
        for s in STRATEGIES:
            jobs.append(dict(strategy=s, setting="clean", n=NUM_CLIENTS, adv=0, gamma=GAMMA_MAIN, f=KRUM_F, log=L(f"clean_{s}")))
        for s in STRATEGIES:
            jobs.append(dict(strategy=s, setting="attack_g5", n=NUM_CLIENTS, adv=NUM_ADVERSARIAL, gamma=GAMMA_MAIN, f=KRUM_F,
                             log=L(f"attack_g5_{s}")))
    if "gamma" in only:
        for s in GAMMA_STRATEGIES:
            for g in GAMMAS:
                if g == int(GAMMA_MAIN):
                    continue                                   # gamma = 5 : déjà dans main
                jobs.append(dict(strategy=s, setting=f"attack_g{g}", n=NUM_CLIENTS, adv=NUM_ADVERSARIAL, gamma=float(g),
                                 f=KRUM_F, log=L(f"attack_g{g}_{s}")))
    if "home" in only:
        for s in STRATEGIES:
            jobs.append(dict(strategy=s, setting="n7_clean", n=N_HOME, adv=0, gamma=GAMMA_MAIN, f=F_HOME, log=L(f"n7_clean_{s}")))
        for s in STRATEGIES:
            jobs.append(dict(strategy=s, setting="n7_attack_g5", n=N_HOME, adv=ADV_HOME, gamma=GAMMA_MAIN, f=F_HOME,
                             log=L(f"n7_attack_g5_{s}")))
    if "extra" in only:
        jobs.append(dict(strategy="trimmed", setting="n7_attack_g5", n=N_HOME, adv=ADV_HOME, gamma=GAMMA_MAIN, f=F_HOME,
                         beta=TRIMMED_BETA_EXTRA, log=L("n7_attack_g5_trimmed_b03")))
        jobs.append(dict(strategy="trimmed", setting="n7_clean", n=N_HOME, adv=0, gamma=GAMMA_MAIN, f=F_HOME,
                         beta=TRIMMED_BETA_EXTRA, log=L("n7_clean_trimmed_b03")))
    return jobs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", choices=["main", "gamma", "home", "extra"], default=["main", "gamma"])
    p.add_argument("--rounds", type=int, default=ROUNDS)
    p.add_argument("--base-port", type=int, default=8200)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    jobs = build_jobs(args.only)
    print(f"{len(jobs)} expérience(s) prévue(s).")
    t_all = time.time()
    for i, j in enumerate(jobs):
        log: Path = j["log"]
        if log.exists() and not args.force:
            print(f"[{i + 1}/{len(jobs)}] {log.name} existe déjà -> ignoré")
            continue
        t0 = time.time()
        print(f"[{i + 1}/{len(jobs)}] {j['strategy']} | {j['setting']} | n={j['n']} | adversaires={j['adv']} | gamma={j['gamma']}", flush=True)
        code = run(j["strategy"], j["setting"], args.base_port + i, log, j["n"], j["adv"], j["gamma"], j["f"],
                   beta=j.get("beta", TRIMMED_BETA), rounds=args.rounds)
        rows = len(pd.read_csv(log)) if log.exists() else 0
        status = "OK" if (code == 0 and rows == args.rounds) else f"PROBLÈME (code={code}, {rows} lignes ; voir logs/_proc/)"
        print(f"      -> {log.name} : {rows} lignes, {time.time() - t0:.0f} s, {status}", flush=True)
    print(f"Terminé en {time.time() - t_all:.0f} s.")


if __name__ == "__main__":
    main()
