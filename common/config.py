

SEED = 42                    
NUM_CLIENTS = 5            
ROUNDS = 5
LOCAL_EPOCHS = 1
LOCAL_LR = 0.1
BATCH_SIZE = 32

NUM_ADVERSARIAL = 1          # scénario principal : le client d'identifiant 4 est perturbé
GAMMA_MAIN = 5.0             
GAMMAS = [1, 3, 5]           
GAMMA_STRATEGIES = ["fedavg", "trimmed", "krum"]

STRATEGIES = ["fedavg", "fedmedian", "trimmed", "krum", "multikrum"]
LABELS = {"fedavg": "FedAvg", "fedmedian": "FedMedian", "trimmed": "FedTrimmedAvg",
          "krum": "Krum", "multikrum": "Multi-Krum"}

TRIMMED_BETA = 0.20          
KRUM_F = 1                   
MULTIKRUM_KEEP = 2           

# Travail à domicile : 7 clients, 2 adversariaux
N_HOME = 7
ADV_HOME = 2
F_HOME = 2
TRIMMED_BETA_EXTRA = 0.30    


def adversary_ids(n_clients: int, n_adversarial: int) -> list[int]:
    return list(range(n_clients - n_adversarial, n_clients))
