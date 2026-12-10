"""Client Flower du TP4 : mode normal ou mode adversarial contrôlé (sign-flip amplifié).

    python client.py --client-id 0 --num-clients 5 --server 127.0.0.1:8200
    python client.py --client-id 4 --num-clients 5 --server 127.0.0.1:8200 --adversarial --gamma 5
"""
from __future__ import annotations
import argparse
from pathlib import Path

import flwr as fl
import torch

from common.attack import sign_flip
from common.config import BATCH_SIZE, GAMMA_MAIN, LOCAL_EPOCHS, LOCAL_LR, NUM_CLIENTS, SEED
from common.data import client_loader
from common.model import Net, get_parameters, set_parameters, train_local

ROOT = Path(__file__).resolve().parent


class Client(fl.client.NumPyClient):
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model = Net()
        self.loader = client_loader(args.data_dir, ROOT, args.num_clients, args.client_id, args.batch_size, args.seed)
        mode = f"ADVERSARIAL (sign-flip, gamma={args.gamma})" if args.adversarial else "normal"
        print(f"Client {args.client_id}/{args.num_clients} | mode {mode} | {len(self.loader.dataset)} exemples", flush=True)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)                                       # 1. modèle global reçu
        loss = train_local(self.model, self.loader, self.args.epochs, self.args.lr)  # 2. entraînement local NORMAL
        local = get_parameters(self.model)
        if self.args.adversarial:                                                    # 3. seule la mise à jour envoyée est modifiée
            local = sign_flip(parameters, local, self.args.gamma)
        return local, len(self.loader.dataset), {"train_loss": float(loss), "adversarial": int(self.args.adversarial)}


def main() -> None:
    p = argparse.ArgumentParser(description="Client Flower - TP4")
    p.add_argument("--client-id", type=int, required=True)
    p.add_argument("--num-clients", type=int, default=NUM_CLIENTS, help="sert à choisir la partition iid_<n>")
    p.add_argument("--server", default="127.0.0.1:8200")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--adversarial", action="store_true", help="active le sign-flip amplifié sur la mise à jour envoyée")
    p.add_argument("--gamma", type=float, default=GAMMA_MAIN, help="amplification : Delta_adv = -gamma * Delta")
    p.add_argument("--epochs", type=int, default=LOCAL_EPOCHS)
    p.add_argument("--lr", type=float, default=LOCAL_LR)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--threads", type=int, default=1, help="threads PyTorch (1 = reproductible, évite la contention CPU)")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed + args.client_id)
    fl.client.start_numpy_client(server_address=args.server, client=Client(args))


if __name__ == "__main__":
    main()
