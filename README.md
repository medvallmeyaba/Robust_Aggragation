# TP4 — Robustesse des agrégations en apprentissage fédéré (Flower 1.8.0)

Comparaison de **FedAvg, FedMedian, FedTrimmedAvg (β = 0,20), Krum (f = 1) et Multi-Krum (f = 1, 2 mises à jour conservées)** avec 5 clients, en l'absence puis en présence d'un client adversarial contrôlé (sign-flip amplifié).
**Seules la règle d'agrégation et la présence de la perturbation changent.** Partitions IID, initialisation (seed 42), 5 rounds, 1 époque locale (SGD, lr 0,1, batch 32) restent identiques.

## Modèle de menace

Serveur honnête, 5 clients présents à chaque round, **un seul client adversarial (le client 4)**. Il entraîne normalement son modèle local, puis ne modifie que la mise à jour renvoyée :
`Δ = θ_local − θ_global`, `Δ_adv = −γ·Δ`, `θ_adv = θ_global + Δ_adv` avec γ = 5. Les données des clients honnêtes ne sont jamais modifiées.
Ne sont pas traités : chiffrement, secure aggregation, differential privacy, backdoors, attaques adaptatives.

## Organisation

```
TP4_Robust_Aggregation/
├── common/      config.py (constantes), model.py, data.py, evaluation.py, metrics.py, partition.py, attack.py, strategies.py
├── prepare_data.py   partitions IID à 5 et 7 clients
├── server.py         serveur Flower (--strategy fedavg|fedmedian|trimmed|krum|multikrum)
├── client.py         client Flower (mode normal ou --adversarial --gamma)
├── run_experiment.py lance 1 serveur + n clients pour UNE expérience
├── run_all.py        lance toutes les expériences, l'une après l'autre
├── selfcheck.py      auto-vérification (dont les règles sous attaque simulée, sans MNIST)
├── logs/  partitions/  figures/
└── analysis/TP4_Robustness_Analysis.ipynb
```

## Étapes

**1. Environnement (Python 3.10 à 3.12, pas 3.13)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python selfcheck.py
```

`selfcheck.py` simule une attaque sign-flip sur des mises à jour fictives et doit finir par « Tout est OK » : FedAvg y est nettement plus éloigné des clients honnêtes que les quatre règles robustes.

**2. Données et partitions** (réutilise MNIST d'un TP précédent si vous indiquez son dossier `data`)

```powershell
python prepare_data.py --data-dir ..\TP3_Aggregation_FL\data
```

**3. Une expérience de test (≈ 1 minute)**

```powershell
python run_experiment.py --strategy fedavg --setting clean
python run_experiment.py --strategy fedavg --setting attack_g5 --adversaries 1 --gamma 5 --log logs/test_attack.csv
```

Chaque CSV doit contenir 5 lignes (round, loss, accuracy, round_duration_s, …). Dans le second, le client 4 s'annonce « ADVERSARIAL » dans `logs/_proc/test_attack_client4.txt`.

**4. Expériences principales et sensibilité à γ (14 CSV)**

```powershell
python run_all.py
```

Produit `logs/clean_<règle>.csv`, `logs/attack_g5_<règle>.csv` (5 règles chacun) et `logs/attack_g1_*.csv`, `logs/attack_g3_*.csv` pour FedAvg, FedTrimmedAvg (`trimmed`) et Krum. Un CSV déjà présent est ignoré (`--force` pour le refaire).

**5. Notebook** : `analysis/TP4_Robustness_Analysis.ipynb`, *Restart & Run All* (tableaux, courbes, barres ΔAcc et R, coût de la robustesse, sensibilité à γ).

**6. Travail à domicile (n = 7, 2 adversaires, f = 2)**

```powershell
python run_all.py --only home          # 10 CSV : n7_clean_* et n7_attack_g5_*
python run_all.py --only extra         # facultatif : FedTrimmedAvg avec β = 0,3 (2 valeurs retranchées par côté)
```

Condition de faisabilité de Krum : n > 2f + 2, soit 7 > 6 (vérifiée). Les clients adversariaux sont les deux derniers (ids 5 et 6). Attention : avec β = 0,2 et n = 7, FedTrimmedAvg ne retranche que `int(0,2 × 7) = 1` valeur par côté, moins que le nombre d'adversaires.

**7. Rapport** (2 à 3 pages) : protocole, tableau de robustesse (partie G), figure principale, coût de la robustesse, sensibilité à γ, recommandation chiffrée.

## Remarques de méthode

- `--f` du serveur est le paramètre de **défense** de Krum / Multi-Krum, pas une information sur l'attaque réelle : le serveur est honnête et ne connaît pas l'adversaire. En scénario propre, Krum utilise aussi f = 1.
- Krum garde **une seule** mise à jour (celle de score minimal) ; Multi-Krum moyenne les 2 de plus faible score ; FedMedian et FedTrimmedAvg agissent coordonnée par coordonnée et ignorent les poids n_k.
- **Durées** : mesurées de la fin de l'échantillonnage des clients jusqu'à l'évaluation ; elles dépendent de la charge de la machine et sont à interpréter avec prudence.
- **Stabilité** : écart-type (population, ddof = 0) des accuracies des 3 derniers rounds.
- **Reproductibilité** : le client utilise 1 thread PyTorch et un mélange des données dépendant de la graine.
- **Port occupé / client qui ne se connecte pas** : fermez les anciens terminaux Python, relancez avec `--base-port 8300`.
