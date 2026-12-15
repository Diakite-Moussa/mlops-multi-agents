"""Agent Training : dataset versionné -> modèle candidat + run MLflow.

Droits (compte agent-training) : lit datasets/ et les contrats de raw/, écrit uniquement
models/<nom>/candidates/.
"""
import getpass
import io
import os
import subprocess
import uuid
from datetime import datetime, timezone

import pandas as pd

from engine import storage
from engine.agents.training import ops
from engine.contract import ContractError, load_contract_from_storage
from engine.tracking import MlflowTracker


def _code_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def _author() -> str:
    try:
        out = subprocess.run(["git", "config", "user.name"], capture_output=True, text=True, timeout=5)
        name = out.stdout.strip()
        if name:
            return name
    except Exception:
        pass
    return os.getenv("GIT_AUTHOR_NAME") or getpass.getuser() or "unknown"


def run(dataset_name: str, dataset_hash: str, run_id: str | None = None, seed: int = ops.SEED,
        client=None, tracker=None) -> dict:
    client = client or storage.get_agent_client("training")
    tracker = tracker or MlflowTracker()
    run_id = run_id or uuid.uuid4().hex[:12]

    # 1. contrat, puis le dataset EXACT désigné par son hash
    contract = load_contract_from_storage(dataset_name, client=client)
    if contract.name != dataset_name:
        raise ContractError(f"le contrat s'appelle « {contract.name} » mais il est dans raw/{dataset_name}/")
    data_key = storage.dataset_key(dataset_name, dataset_hash)
    if not storage.exists("datasets", data_key, client=client):
        raise ops.TrainingError(f"dataset introuvable : s3://datasets/{data_key}")
    csv_bytes = storage.download_bytes("datasets", data_key, client=client)
    if storage.sha256_bytes(csv_bytes) != dataset_hash:     # intégrité : le fichier n'a pas changé
        raise ops.TrainingError("le hash du dataset ne correspond plus : fichier modifié ou corrompu")
    df = pd.read_csv(io.BytesIO(csv_bytes))

    # 2. entraînement et évaluation (fonctions pures)
    result = ops.train(df, contract, seed)
    metrics, info = result["metrics"], result["info"]

    # 3. suivi MLflow : paramètres, métriques, tags
    mlflow_run_id = tracker.log_run(
        experiment=dataset_name, run_name=run_id,
        params={"seed": seed, "task": contract.task, "primary_metric": contract.metric_primary,
                "test_size": info["test_size"], "rows_train": info["rows_train"],
                "n_numeric": len(info["numeric_features"]), "n_categorical": len(info["categorical_features"])},
        metrics=metrics,
        tags={"dataset_hash": dataset_hash, "run_id": run_id, **ops.library_versions()},
    )

    # 4. modèle candidat dans MinIO : le modèle d'abord, les métadonnées en dernier (elles valident le tout)
    version = f"candidates/{run_id}"
    model_key = storage.model_key(dataset_name, version, "model.joblib")
    meta_key = storage.model_key(dataset_name, version, "metadata.json")
    metadata = {
        "dataset_name": dataset_name, "dataset_hash": dataset_hash,
        "dataset_uri": storage.make_uri("datasets", data_key),
        "run_id": run_id, "mlflow_run_id": mlflow_run_id,
        "code_commit": _code_commit(), "author": _author(),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics, **info, "libraries": ops.library_versions(),
    }
    storage.upload_bytes("models", model_key, ops.model_to_bytes(result["pipeline"]),
                         content_type="application/octet-stream", client=client)
    storage.put_json("models", meta_key, metadata, client=client)

    model_uri, metadata_uri = storage.make_uri("models", model_key), storage.make_uri("models", meta_key)
    return {
        "dataset_name": dataset_name, "dataset_hash": dataset_hash, "run_id": run_id,
        "mlflow_run_id": mlflow_run_id, "model_uri": model_uri, "metadata_uri": metadata_uri,
        "metrics": metrics,
        "decision": {          # entrée du journal de décisions de l'état partagé (S4)
            "agent": "training", "ts": datetime.now(timezone.utc).isoformat(), "action": "train_candidate",
            "why": f"{contract.metric_primary}={info['primary_value']} sur {info['rows_test']} lignes de test",
            "inputs": {"dataset_uri": metadata["dataset_uri"], "dataset_hash": dataset_hash, "seed": seed},
            "outputs": {"model_uri": model_uri, "mlflow_run_id": mlflow_run_id},
        },
    }