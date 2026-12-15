"""Chargement des datasets S8, dataset synthétique équitable et promotion temporaire en prod."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from engine import storage
from engine.contract import DatasetContract, contract_to_yaml, load_contract

ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_DIR = ROOT / "contracts"
DATA_DIR = ROOT / "data"

SYNTH_NAME = "synth-fair"


def synth_contract() -> DatasetContract:
    return DatasetContract(
        name=SYNTH_NAME,
        file=f"{SYNTH_NAME}.csv",
        target="y",
        task="classification",
        id_columns=["row_id"],
        sensitive_features=["group"],
        metric_primary="f1",
    )


def make_synth_fair(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Dataset synthétique équitable par construction (attribut sensible indépendant de la cible)."""
    X, y = make_classification(
        n_samples=n,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df.insert(0, "row_id", range(n))
    df["group"] = rng.choice(["a", "b"], size=n)
    df["y"] = y.astype(int)
    return df


def load_local_dataset(name: str) -> tuple[pd.DataFrame, DatasetContract]:
    """Charge un dataset S8 (réel depuis data/ + contracts/, ou synth-fair en mémoire)."""
    if name == SYNTH_NAME:
        return make_synth_fair(), synth_contract()
    contract = load_contract(CONTRACTS_DIR / f"{name}.yaml")
    csv_path = DATA_DIR / name / contract.file
    if not csv_path.exists():
        raise FileNotFoundError(
            f"dataset local introuvable : {csv_path} (lancez python -m scripts.prepare_datasets)"
        )
    return pd.read_csv(csv_path), contract


def deposit_raw(df: pd.DataFrame, contract: DatasetContract, client) -> None:
    """Dépose le CSV et son contrat dans raw/<nom>/ pour l'orchestrateur."""
    csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    yaml_bytes = contract_to_yaml(contract).encode("utf-8")
    storage.upload_bytes("raw", storage.raw_key(contract.name, contract.file), csv_bytes, client=client)
    storage.upload_bytes("raw", storage.raw_key(contract.name, "contract.yaml"), yaml_bytes, client=client)


def promote_to_production(dataset_name: str, run_id: str, client=None) -> None:
    """Copie un candidat vers models/<nom>/production/ (utilitaire S8 via compte root)."""
    client = client or storage.get_client()
    for filename in ("model.joblib", "metadata.json"):
        src = storage.model_key(dataset_name, f"candidates/{run_id}", filename)
        dst = storage.model_key(dataset_name, "production", filename)
        storage.upload_bytes("models", dst, storage.download_bytes("models", src, client=client), client=client)


def clear_production(dataset_name: str, client=None) -> int:
    """Supprime models/<nom>/production/ après une répétition S-dégradé."""
    client = client or storage.get_client()
    keys = storage.list_keys("models", f"{dataset_name}/production/", client=client)
    removed = 0
    for key in keys:
        if hasattr(client, "remove_object"):
            client.remove_object("models", key)
            removed += 1
        elif hasattr(client, "store"):
            client.store.pop(("models", key), None)
            removed += 1
    return removed
