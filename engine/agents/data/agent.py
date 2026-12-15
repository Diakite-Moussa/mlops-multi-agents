"""Agent Data : CSV brut + contrat -> dataset nettoyé, versionné par son hash, avec rapport qualité.

Droits prévus : lecture de raw/, écriture de datasets/ (compte MinIO dédié, étape suivante).
"""
from datetime import datetime, timezone

from engine import storage
from engine.agents.data import ops
from engine.contract import ContractError, load_contract_from_storage, validate_against_columns


def run(dataset_name: str, client=None) -> dict:
    client = client or storage.get_agent_client("data")

    # 1. le contrat dit au moteur quoi faire ; on vérifie qu'il décrit bien ce dataset
    contract = load_contract_from_storage(dataset_name, client=client)
    if contract.name != dataset_name:
        raise ContractError(f"le contrat s'appelle « {contract.name} » mais il est dans raw/{dataset_name}/")

    # 2. lecture du CSV brut et vérification que les colonnes du contrat existent
    raw_key = storage.raw_key(contract.name, contract.file)
    if not storage.exists("raw", raw_key, client=client):
        raise ops.DataError(f"fichier brut introuvable : s3://raw/{raw_key}")
    raw_bytes = storage.download_bytes("raw", raw_key, client=client)
    df = ops.read_csv_bytes(raw_bytes)
    validate_against_columns(contract, list(df.columns))

    # 3. diagnostic, nettoyage, verdict
    before = ops.quality_report(df, contract)
    clean_df, log = ops.clean(df, contract)
    ops.check_usable(clean_df, contract)          # lève DataError : le graphe s'arrêtera
    quality_summary = {
        "duplicates_removed": next(
            (e["count"] for e in log if e["action"] == "drop_duplicates"),
            before["duplicates"],
        ),
        "rows_dropped": int(before["rows"] - len(clean_df)),
        "max_missing_pct": max((c["missing_pct"] or 0.0 for c in before["columns"].values()), default=0.0),
        "outlier_columns": len(before["outliers_iqr"]),
    }

    # 4. versionnement : le dossier porte le hash du CSV propre
    csv_bytes = ops.to_csv_bytes(clean_df)
    digest = storage.sha256_bytes(csv_bytes)
    data_key = storage.dataset_key(contract.name, digest)
    report_key = storage.dataset_key(contract.name, digest, "quality_report.json")

    reused = storage.exists("datasets", data_key, client=client)
    if not reused:
        report = {
            "dataset": contract.name,
            "raw_hash": storage.sha256_bytes(raw_bytes),
            "clean_hash": digest,
            "before_cleaning": before,
            "cleaning_log": log,
            "after_cleaning": ops.quality_report(clean_df, contract),
        }
        # le rapport d'abord, le CSV en dernier : le CSV sert de « tampon de validation »
        storage.put_json("datasets", report_key, report, client=client)
        storage.upload_bytes("datasets", data_key, csv_bytes, content_type="text/csv", client=client)

    dataset_uri = storage.make_uri("datasets", data_key)
    report_uri = storage.make_uri("datasets", report_key)
    return {
        "dataset_name": contract.name,
        "dataset_hash": digest,
        "dataset_uri": dataset_uri,
        "data_report_uri": report_uri,
        "reused": reused,
        # entrée du journal de décisions de l'état partagé (S4) : qui, quoi, pourquoi, entrées/sorties
        "decision": {
            "agent": "data",
            "ts": datetime.now(timezone.utc).isoformat(),
            "action": "reuse_dataset" if reused else "create_dataset",
            "why": ("même contenu nettoyé déjà versionné" if reused
                    else f"{len(df)} lignes brutes -> {len(clean_df)} après nettoyage"),
            "inputs": {"raw_uri": storage.make_uri("raw", raw_key)},
            "outputs": {
                "dataset_uri": dataset_uri,
                "dataset_hash": digest,
                "quality_summary": quality_summary,
            },
        },
    }