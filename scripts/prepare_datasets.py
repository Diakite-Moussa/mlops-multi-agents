"""Prépare les datasets de test et les dépose dans MinIO (raw/<nom>/).

Usage : python -m scripts.prepare_datasets
Nécessite Internet (OpenML) la première fois, puis le cache scikit-learn.
"""
from pathlib import Path

from sklearn.datasets import fetch_california_housing, fetch_openml

from engine import storage
from engine.contract import CONTRACT_FILENAME, load_contract, validate_against_columns

ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_DIR = ROOT / "contracts"
DATA_DIR = ROOT / "data"          # ignoré par git (/data/ dans .gitignore)


def adult():
    df = fetch_openml(data_id=1590, as_frame=True).frame
    df["income"] = (df["class"] == ">50K").astype(int)     # cible 0/1 : f1 sans ambiguïté
    return df.drop(columns=["class"])


def titanic():
    # parser="liac-arff" : le parseur pandas par défaut échoue avec pandas 3 sur ce fichier
    df = fetch_openml(data_id=40945, as_frame=True, parser="liac-arff").frame
    df["survived"] = df["survived"].astype(str).astype(int)
    # boat et body révèlent la survie (fuite de cible) : on les retire du CSV
    return df.drop(columns=["boat", "body", "home.dest"])


def california_housing():
    return fetch_california_housing(as_frame=True).frame


DATASETS = {"adult": adult, "titanic": titanic, "california-housing": california_housing}


def main():
    storage.ensure_buckets()
    for name, build in DATASETS.items():
        contract_path = CONTRACTS_DIR / f"{name}.yaml"
        contract = load_contract(contract_path)
        df = build()
        validate_against_columns(contract, list(df.columns))

        csv = df.to_csv(index=False).encode("utf-8")
        (DATA_DIR / name).mkdir(parents=True, exist_ok=True)
        (DATA_DIR / name / contract.file).write_bytes(csv)

        storage.upload_bytes("raw", storage.raw_key(name, contract.file), csv, content_type="text/csv")
        storage.upload_bytes("raw", storage.raw_key(name, CONTRACT_FILENAME),
                             contract_path.read_bytes(), content_type="application/x-yaml")
        print(f"{name:20s} {len(df):6d} lignes, {df.shape[1]:2d} colonnes -> s3://raw/{name}/")


main()