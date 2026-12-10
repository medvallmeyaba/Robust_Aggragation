from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])


def mnist(data_dir, train: bool):
    return datasets.MNIST(str(data_dir), train=train, download=True, transform=TRANSFORM)


def partition_file(root, n_clients: int) -> Path:
    return Path(root) / "partitions" / f"iid_{n_clients}.npz"


def load_partition(root, n_clients: int) -> list[np.ndarray]:
    path = partition_file(root, n_clients)
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : lancez d'abord `python prepare_data.py`.")
    z = np.load(path)
    return [z[f"client_{k}"] for k in range(len(z.files))]


def client_loader(data_dir, root, n_clients: int, client_id: int, batch_size: int = 32, seed: int = 42) -> DataLoader:
    """DataLoader d'entraînement d'un client : sous-ensemble MNIST défini par la partition IID à n clients."""
    idx = load_partition(root, n_clients)[client_id]
    generator = torch.Generator()
    generator.manual_seed(seed + client_id)        # mélange reproductible, identique d'une stratégie à l'autre
    return DataLoader(Subset(mnist(data_dir, True), idx.tolist()), batch_size=batch_size,
                      shuffle=True, generator=generator)


def global_test_loader(data_dir, batch_size: int = 1000, limit: int | None = None) -> DataLoader:
    """Test MNIST global (10 000 images), identique pour toutes les stratégies."""
    ds = mnist(data_dir, False)
    if limit:
        ds = Subset(ds, list(range(limit)))
    return DataLoader(ds, batch_size=batch_size, shuffle=False)
