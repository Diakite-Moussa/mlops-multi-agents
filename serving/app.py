"""Service de prédiction FastAPI générique : une seule image pour tous les datasets.

Au démarrage, charge s3://models/<DATASET_NAME>/<MODEL_PREFIX>/{metadata.json, model.joblib}
et valide dynamiquement les entrées selon numeric_features et categorical_features.
"""
from contextlib import asynccontextmanager
import io
import json
import os
from typing import Any

from fastapi import FastAPI, HTTPException
import joblib
from minio import Minio
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1)


def _download_bytes(client, bucket: str, key: str) -> bytes:
    resp = client.get_object(bucket, key)
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()


def _build_minio_client() -> Minio:
    endpoint = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    user = os.getenv("MINIO_USER") or os.getenv("AGENT_RELEASE_USER")
    password = os.getenv("MINIO_PASSWORD") or os.getenv("AGENT_RELEASE_PASSWORD")
    if not user or not password:
        raise RuntimeError("identifiants MinIO absents (MINIO_USER / MINIO_PASSWORD)")
    secure = os.getenv("MINIO_SECURE", "false").lower() in ("1", "true", "yes")
    return Minio(endpoint, access_key=user, secret_key=password, secure=secure)


def load_model_bundle(dataset_name: str, model_prefix: str = "production", client=None) -> dict[str, Any]:
    """Charge metadata.json et model.joblib depuis MinIO."""
    if not dataset_name or not dataset_name.strip():
        raise RuntimeError("variable d'environnement DATASET_NAME manquante ou vide")
    client = client or _build_minio_client()

    meta_key = f"{dataset_name}/{model_prefix}/metadata.json"
    model_key = f"{dataset_name}/{model_prefix}/model.joblib"
    metadata = json.loads(_download_bytes(client, "models", meta_key).decode("utf-8"))
    pipeline = joblib.load(io.BytesIO(_download_bytes(client, "models", model_key)))

    numeric = metadata.get("numeric_features")
    categorical = metadata.get("categorical_features")
    if not isinstance(numeric, list) or not isinstance(categorical, list) or (not numeric and not categorical):
        raise RuntimeError("schéma numeric_features / categorical_features invalide dans metadata.json")

    return {
        "dataset_name": dataset_name,
        "metadata": metadata,
        "pipeline": pipeline,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "expected_features": numeric + categorical,
    }


def build_input_frame(
    records: list[dict[str, Any]],
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Valide chaque enregistrement par rapport au schéma et prépare le DataFrame pour scikit-learn."""
    expected = numeric_features + categorical_features
    expected_set = set(expected)
    numeric_set = set(numeric_features)
    rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"enregistrement #{idx} invalide : objet JSON attendu")
        missing = [c for c in expected if c not in rec]
        extra = sorted(k for k in rec if k not in expected_set)
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"colonnes manquantes={missing}")
            if extra:
                parts.append(f"colonnes inconnues={extra}")
            raise ValueError(f"enregistrement #{idx} non conforme au schéma ({', '.join(parts)})")

        clean_row: dict[str, Any] = {}
        for col in expected:
            val = rec[col]
            if col in numeric_set:
                if val is None:
                    clean_row[col] = np.nan
                elif isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(
                        f"enregistrement #{idx} : la colonne numérique {col!r} attend un nombre, reçu {val!r}"
                    )
                else:
                    clean_row[col] = float(val)
            else:
                clean_row[col] = np.nan if val is None else str(val)
        rows.append(clean_row)

    df = pd.DataFrame(rows, columns=expected)
    # Même convention que engine/agents/training/ops.py (_frame) pour SimpleImputer sous pandas 3
    for col in categorical_features:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


def create_app(
    dataset_name: str | None = None,
    model_prefix: str | None = None,
    minio_client=None,
) -> FastAPI:
    state: dict[str, Any] = {"bundle": None, "error": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ds = dataset_name if dataset_name is not None else os.getenv("DATASET_NAME", "")
        prefix = model_prefix if model_prefix is not None else os.getenv("MODEL_PREFIX", "production")
        try:
            state["bundle"] = load_model_bundle(ds, model_prefix=prefix, client=minio_client)
            state["error"] = None
        except Exception as exc:
            state["bundle"] = None
            state["error"] = f"{type(exc).__name__}: {exc}"
        yield

    api = FastAPI(title="MLOps Generic Model Serving", lifespan=lifespan)

    def _require_ready() -> dict[str, Any]:
        if state["bundle"] is None:
            raise HTTPException(status_code=503, detail=f"modèle non chargé : {state['error']}")
        return state["bundle"]

    @api.get("/health")
    def health():
        bundle = _require_ready()
        meta = bundle["metadata"]
        return {
            "status": "ok",
            "dataset_name": bundle["dataset_name"],
            "version": meta.get("version"),
            "run_id": meta.get("run_id"),
        }

    @api.get("/metadata")
    def metadata():
        bundle = _require_ready()
        meta = bundle["metadata"]
        return {
            "dataset_name": bundle["dataset_name"],
            "version": meta.get("version"),
            "run_id": meta.get("run_id"),
            "dataset_hash": meta.get("dataset_hash"),
            "author": meta.get("author"),
            "code_commit": meta.get("code_commit"),
            "numeric_features": bundle["numeric_features"],
            "categorical_features": bundle["categorical_features"],
            "metrics": meta.get("metrics"),
        }

    @api.post("/predict")
    def predict(req: PredictRequest):
        bundle = _require_ready()
        try:
            df = build_input_frame(
                req.records,
                bundle["numeric_features"],
                bundle["categorical_features"],
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        pipeline = bundle["pipeline"]
        preds = pipeline.predict(df).tolist()

        probabilities = None
        if hasattr(pipeline, "predict_proba"):
            classes = [str(c) for c in pipeline.classes_]
            raw_proba = pipeline.predict_proba(df)
            probabilities = [
                {cls: round(float(p), 6) for cls, p in zip(classes, row)}
                for row in raw_proba
            ]

        meta = bundle["metadata"]
        return {
            "dataset_name": bundle["dataset_name"],
            "version": meta.get("version"),
            "run_id": meta.get("run_id"),
            "count": len(preds),
            "predictions": preds,
            "probabilities": probabilities,
        }

    return api


app = create_app()