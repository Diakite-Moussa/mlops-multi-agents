"""Agent QA : modèle candidat + contrat (+ prod éventuelle) -> qa_report.json.

Droits (compte agent-qa) : lecture seule sur contrats, datasets et modèles ; écriture
uniquement sur reports/<nom>/<run_id>/qa_report.json.
"""
import io
from datetime import datetime, timezone

import pandas as pd

from engine import storage
from engine.agents.qa import ops
from engine.agents.training import ops as training_ops
from engine.contract import ContractError, load_contract_from_storage


def _load_dataset(dataset_name: str, dataset_hash: str, client) -> pd.DataFrame:
    data_key = storage.dataset_key(dataset_name, dataset_hash)
    if not storage.exists("datasets", data_key, client=client):
        raise ops.QAError(f"dataset introuvable : s3://datasets/{data_key}")
    csv_bytes = storage.download_bytes("datasets", data_key, client=client)
    if storage.sha256_bytes(csv_bytes) != dataset_hash:
        raise ops.QAError("le hash du dataset ne correspond plus : fichier modifié ou corrompu")
    return pd.read_csv(io.BytesIO(csv_bytes))


def _summary(report: dict) -> str:
    nr = report["non_regression"]
    parts = [f"{nr['metric']}={nr['candidate_value']}"]
    if nr["has_baseline"]:
        parts[0] += f" (delta={nr['delta_relative']:+.4f})"
    else:
        parts[0] += " (baseline)"
    if not report["robustness"]["skipped"]:
        parts.append(f"robustness_drop={report['robustness']['drop_relative']}")
    if not report["fairness"]["skipped"]:
        parts.append(f"fairness_gap={report['fairness']['gap']}")
    if not report["drift"]["skipped"]:
        parts.append(f"drift_share={report['drift']['drift_share']}")
    return ", ".join(parts)


def run(dataset_name: str, dataset_hash: str, run_id: str, client=None) -> dict:
    client = client or storage.get_agent_client("qa")

    # 1. contrat et modèle candidat
    contract = load_contract_from_storage(dataset_name, client=client)
    if contract.name != dataset_name:
        raise ContractError(f"le contrat s'appelle « {contract.name} » mais il est dans raw/{dataset_name}/")

    cand_version = f"candidates/{run_id}"
    cand_model_key = storage.model_key(dataset_name, cand_version, "model.joblib")
    cand_meta_key = storage.model_key(dataset_name, cand_version, "metadata.json")
    if not storage.exists("models", cand_model_key, client=client):
        raise ops.QAError(f"modèle candidat introuvable : s3://models/{cand_model_key}")
    if not storage.exists("models", cand_meta_key, client=client):
        raise ops.QAError(f"métadonnées du candidat introuvables : s3://models/{cand_meta_key}")

    cand_meta = storage.get_json("models", cand_meta_key, client=client)
    if cand_meta.get("dataset_hash") != dataset_hash:
        raise ops.QAError("le modèle candidat ne correspond pas au dataset_hash demandé")
    pipeline = training_ops.model_from_bytes(storage.download_bytes("models", cand_model_key, client=client))

    # 2. dataset versionné (intégrité revérifiée) + même split de test que le Training
    df = _load_dataset(dataset_name, dataset_hash, client)
    seed = cand_meta.get("seed", training_ops.SEED)
    test_size = cand_meta.get("test_size", training_ops.TEST_SIZE)
    _, test_df = training_ops.split(df, contract, seed=seed, test_size=test_size)
    numeric = cand_meta["numeric_features"]
    categorical = cand_meta["categorical_features"]
    cand_metrics = training_ops.evaluate(pipeline, test_df, contract, numeric, categorical)

    # 3. modèle en production (optionnel) et dataset de référence pour la dérive
    prod_meta_key = storage.model_key(dataset_name, "production", "metadata.json")
    prod_model_key = storage.model_key(dataset_name, "production", "model.joblib")
    same_dataset = None
    comparison_basis = None
    prod_hash = None
    if storage.exists("models", prod_meta_key, client=client):
        prod_meta = storage.get_json("models", prod_meta_key, client=client)
        prod_uri = storage.make_uri("models", prod_model_key)
        prod_hash = prod_meta.get("dataset_hash")
        same_dataset = (prod_hash == dataset_hash) if prod_hash else None
        if prod_hash == dataset_hash:
            ref_df = df
        elif prod_hash and storage.exists("datasets", storage.dataset_key(dataset_name, prod_hash), client=client):
            ref_df = _load_dataset(dataset_name, prod_hash, client)
        else:
            ref_df = None

        prod_metrics = prod_meta.get("metrics")
        comparison_basis = "recorded_production_metrics"
        if storage.exists("models", prod_model_key, client=client):
            prod_pipeline = training_ops.model_from_bytes(
                storage.download_bytes("models", prod_model_key, client=client)
            )
            prod_num = prod_meta.get("numeric_features", numeric)
            prod_cat = prod_meta.get("categorical_features", categorical)
            try:
                prod_metrics = training_ops.evaluate(prod_pipeline, test_df, contract, prod_num, prod_cat)
                comparison_basis = "same_test_df"
            except (KeyError, ValueError, training_ops.TrainingError):
                pass
    else:
        prod_metrics, prod_uri, ref_df = None, None, None

    non_regression = ops.non_regression(cand_metrics, prod_metrics, contract)
    if non_regression["has_baseline"]:
        non_regression["same_dataset"] = same_dataset
        non_regression["comparison_basis"] = comparison_basis
        if same_dataset is False:
            non_regression["note"] = (
                "dataset_hash différent de la production : modèle prod ré-évalué sur test_df courant, "
                "recoupement possible entre train prod et test candidat"
            )

    drift_report = ops.drift(df, ref_df, numeric + categorical)
    if ref_df is None and prod_uri is not None and prod_hash:
        drift_report["reason"] = f"dataset de référence de la production introuvable : {prod_hash}"

    # 4. les 4 contrôles QA et publication du rapport dans reports/<nom>/<run_id>/qa_report.json
    qa_report = {
        "dataset_name": dataset_name,
        "dataset_hash": dataset_hash,
        "run_id": run_id,
        "model_uri": storage.make_uri("models", cand_model_key),
        "production_model_uri": prod_uri,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "primary_metric": contract.metric_primary,
        "metrics": cand_metrics,
        "non_regression": non_regression,
        "robustness": ops.robustness(pipeline, test_df, contract, numeric, categorical, seed=seed),
        "drift": drift_report,
        "fairness": ops.fairness(pipeline, test_df, contract, numeric, categorical),
    }

    report_key = storage.report_key(dataset_name, run_id, "qa_report.json")
    report_uri = storage.put_json("reports", report_key, qa_report, client=client)

    return {
        "dataset_name": dataset_name,
        "dataset_hash": dataset_hash,
        "run_id": run_id,
        "qa_report": qa_report,
        "qa_report_uri": report_uri,
        "decision": {
            "agent": "qa",
            "ts": datetime.now(timezone.utc).isoformat(),
            "action": "evaluate_candidate",
            "why": _summary(qa_report),
            "inputs": {
                "model_uri": qa_report["model_uri"],
                "dataset_hash": dataset_hash,
                "production_model_uri": prod_uri,
            },
            "outputs": {"qa_report_uri": report_uri},
        },
    }