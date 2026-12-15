"""Dépose le dataset surprise « wine » (multi-classe) et son contrat dans MinIO (raw/wine/).

Usage : python -m scripts.prepare_surprise_wine
"""
from pathlib import Path

from sklearn.datasets import load_wine

from engine import storage
from engine.contract import CONTRACT_FILENAME, load_contract, validate_against_columns

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = ROOT / "contracts" / "wine.yaml"
DATA_PATH = ROOT / "data" / "wine" / "wine.csv"


def main() -> None:
    storage.ensure_buckets()
    contract = load_contract(CONTRACT_PATH)
    df = load_wine(as_frame=True).frame
    validate_against_columns(contract, list(df.columns))

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_bytes(csv_bytes)

    storage.upload_bytes("raw", storage.raw_key("wine", contract.file), csv_bytes, content_type="text/csv")
    storage.upload_bytes(
        "raw",
        storage.raw_key("wine", CONTRACT_FILENAME),
        CONTRACT_PATH.read_bytes(),
        content_type="application/x-yaml",
    )
    print(f"wine                 {len(df):6d} lignes, {df.shape[1]:2d} colonnes -> s3://raw/wine/")


if __name__ == "__main__":
    main()
