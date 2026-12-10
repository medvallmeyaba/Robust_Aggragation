"""Lance UNE expérience complète : 1 serveur + n clients (processus séparés), les derniers clients étant adversariaux si demandé.

    python run_experiment.py --strategy fedavg --setting clean
    python run_experiment.py --strategy krum --setting attack_g5 --adversaries 1 --gamma 5
    python run_experiment.py --strategy multikrum --num-clients 7 --f 2 --adversaries 2 --gamma 5 --setting n7_attack_g5
"""
from __future__ import annotations
import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

from common.config import GAMMA_MAIN, KRUM_F, MULTIKRUM_KEEP, NUM_CLIENTS, ROUNDS, TRIMMED_BETA, adversary_ids

ROOT = Path(__file__).resolve().parent


def wait_port(host: str, port: int, timeout: float = 120.0) -> bool:
    """Attend que le serveur écoute (le chargement de PyTorch/Flower prend quelques secondes)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def run(strategy: str, setting: str, port: int, log: Path, n_clients: int = NUM_CLIENTS, adversaries: int = 0,
        gamma: float = GAMMA_MAIN, f: int = KRUM_F, keep: int = MULTIKRUM_KEEP, beta: float = TRIMMED_BETA,
        rounds: int = ROUNDS) -> int:
    proc_dir = ROOT / "logs" / "_proc"
    proc_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(log).stem
    adv = set(adversary_ids(n_clients, adversaries)) if adversaries else set()

    server_cmd = [sys.executable, "server.py", "--strategy", strategy, "--setting", setting, "--port", str(port),
                  "--rounds", str(rounds), "--num-clients", str(n_clients), "--f", str(f), "--keep", str(keep),
                  "--beta", str(beta), "--log", str(log)]
    with open(proc_dir / f"{stem}_server.txt", "w", encoding="utf-8") as sout:
        server = subprocess.Popen(server_cmd, cwd=ROOT, stdout=sout, stderr=subprocess.STDOUT)
        clients, handles = [], []
        try:
            if not wait_port("127.0.0.1", port):
                raise RuntimeError(f"Le serveur n'écoute pas sur le port {port} (voir logs/_proc/{stem}_server.txt)")
            for k in range(n_clients):
                cmd = [sys.executable, "client.py", "--client-id", str(k), "--num-clients", str(n_clients),
                       "--server", f"127.0.0.1:{port}"]
                if k in adv:
                    cmd += ["--adversarial", "--gamma", str(gamma)]
                h = open(proc_dir / f"{stem}_client{k}.txt", "w", encoding="utf-8")
                handles.append(h)
                clients.append(subprocess.Popen(cmd, cwd=ROOT, stdout=h, stderr=subprocess.STDOUT))
            server.wait(timeout=3600)
        finally:
            for c in clients:
                try:
                    c.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    c.kill()
            if server.poll() is None:
                server.kill()
            for h in handles:
                h.close()
    return server.returncode


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", required=True)
    p.add_argument("--setting", default="clean")
    p.add_argument("--port", type=int, default=8200)
    p.add_argument("--num-clients", type=int, default=NUM_CLIENTS)
    p.add_argument("--adversaries", type=int, default=0, help="nombre de clients adversariaux (les derniers ids)")
    p.add_argument("--gamma", type=float, default=GAMMA_MAIN)
    p.add_argument("--f", type=int, default=KRUM_F)
    p.add_argument("--keep", type=int, default=MULTIKRUM_KEEP)
    p.add_argument("--beta", type=float, default=TRIMMED_BETA)
    p.add_argument("--rounds", type=int, default=ROUNDS)
    p.add_argument("--log", default=None)
    a = p.parse_args()
    log = Path(a.log) if a.log else ROOT / "logs" / f"{a.setting}_{a.strategy}.csv"
    sys.exit(run(a.strategy, a.setting, a.port, log, a.num_clients, a.adversaries, a.gamma, a.f, a.keep, a.beta, a.rounds))
