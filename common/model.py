"""Classifieur linéaire 784 -> 10, conversion des paramètres en tableaux NumPy, entraînement local, évaluation."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(784, 10)          # 7 850 paramètres (7 840 poids + 10 biais)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.view(x.size(0), -1))


def get_parameters(model: nn.Module) -> list[np.ndarray]:
    """Liste de tableaux NumPy float32 : le format échangé par Flower."""
    return [v.detach().cpu().numpy().astype(np.float32) for v in model.state_dict().values()]


def set_parameters(model: nn.Module, params: list[np.ndarray]) -> None:
    keys = list(model.state_dict().keys())
    state = {k: torch.tensor(np.asarray(v, dtype=np.float32)) for k, v in zip(keys, params)}
    model.load_state_dict(state, strict=True)


def initial_parameters(seed: int = 42) -> list[np.ndarray]:
    """Même graine => mêmes paramètres initiaux pour toutes les stratégies."""
    torch.manual_seed(seed)
    return get_parameters(Net())


def train_local(model: nn.Module, loader, epochs: int = 1, lr: float = 0.1) -> float:
    """SGD sans momentum côté client (le momentum, s'il y en a un, est celui du SERVEUR). Retourne la loss moyenne."""
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    total, n = 0.0, 0
    for _ in range(epochs):
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader) -> tuple[float, float]:
    """(loss moyenne, accuracy) sur tout le loader."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        out = model(x)
        total += loss_fn(out, y).item()
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return total / n, correct / n
