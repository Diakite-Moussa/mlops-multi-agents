"""Deux variantes classiques (linéaires, sans LangGraph ni journal d'audit) pour S8."""
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from engine import storage
from engine.agents.data import ops as data_ops
from engine.agents.qa import ops as qa_ops
from engine.agents.training import ops as training_ops
from engine.contract import DatasetContract
from engine.gate import DEFAULT_GATE_PATH, evaluate_gate, load_gate_config


def run_naive(df: pd.DataFrame, contract: DatasetContract, seed: int = training_ops.SEED) -> dict[str, Any]:
    """Pipeline classique naïf : nettoyage minimal, entraînement simple, seuil absolu, sans QA."""
    t0 = time.perf_counter()
    try:
        clean_df = df.dropna().reset_index(drop=True)
        excluded = {contract.target, *contract.id_columns}
        features = [c for c in clean_df.columns if c not in excluded]
        numeric = [
            c
            for c in features
            if pd.api.types.is_numeric_dtype(clean_df[c]) and not pd.api.types.is_bool_dtype(clean_df[c])
        ]
        categorical = [c for c in features if c not in numeric]

        transformers = []
        if numeric:
            transformers.append(("num", StandardScaler(), numeric))
        if categorical:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical))

        y = clean_df[contract.target]
        stratify = y if contract.task == "classification" and y.value_counts().min() >= 2 else None
        train_df, test_df = train_test_split(clean_df, test_size=training_ops.TEST_SIZE, random_state=seed, stratify=stratify)

        model = (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
            if contract.task == "classification"
            else Ridge(random_state=seed)
        )
        pipe = Pipeline([("prep", ColumnTransformer(transformers)), ("model", model)])
        pipe.fit(train_df[numeric + categorical], train_df[contract.target])
        pred = pipe.predict(test_df[numeric + categorical])
        y_test = test_df[contract.target]

        if contract.task == "classification":
            classes = list(pipe.classes_)
            avg = "binary" if len(classes) == 2 else "weighted"
            kw = {"average": avg, **({"pos_label": classes[1]} if len(classes) == 2 else {})}
            metrics = {
                "accuracy": round(float(accuracy_score(y_test, pred)), 6),
                "f1": round(float(f1_score(y_test, pred, zero_division=0, **kw)), 6),
            }
            passed = metrics.get(contract.metric_primary, metrics["f1"]) >= 0.5
        else:
            metrics = {
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 6),
                "mae": round(float(mean_absolute_error(y_test, pred)), 6),
                "r2": round(float(r2_score(y_test, pred)), 6),
            }
            passed = metrics["r2"] >= 0.0

        return {
            "pipeline": "naive",
            "status": "deployed" if passed else "rejected_by_threshold",
            "crashed": False,
            "duration_s": round(time.perf_counter() - t0, 6),
            "metrics": metrics,
            "primary_value": metrics.get(contract.metric_primary),
            "quality_summary": None,
            "gate_decision": None,
            "dataset_hash": None,
            "traceability_pct": 0.0,
            "error": None,
        }
    except Exception as exc:
        return {
            "pipeline": "naive",
            "status": "crashed",
            "crashed": True,
            "duration_s": round(time.perf_counter() - t0, 6),
            "metrics": None,
            "primary_value": None,
            "quality_summary": None,
            "gate_decision": None,
            "dataset_hash": None,
            "traceability_pct": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_equivalent(
    df: pd.DataFrame,
    contract: DatasetContract,
    seed: int = training_ops.SEED,
    prod_pipeline=None,
    prod_metrics: dict[str, float] | None = None,
    reference_df: pd.DataFrame | None = None,
    gate_path: str | Path = DEFAULT_GATE_PATH,
    tests_passed: bool = True,
) -> dict[str, Any]:
    """Pipeline classique équivalent : mêmes contrôles et même gate, sans graphe ni journal."""
    t0 = time.perf_counter()
    try:
        # 1. Data (mêmes ops pures, sans MinIO ni journal)
        before = data_ops.quality_report(df, contract)
        clean_df, log = data_ops.clean(df, contract)
        data_ops.check_usable(clean_df, contract)
        dataset_hash = storage.sha256_bytes(data_ops.to_csv_bytes(clean_df))
        quality_summary = {
            "duplicates_removed": next(
                (e["count"] for e in log if e["action"] == "drop_duplicates"),
                before["duplicates"],
            ),
            "rows_dropped": int(before["rows"] - len(clean_df)),
            "max_missing_pct": max((c["missing_pct"] or 0.0 for c in before["columns"].values()), default=0.0),
            "outlier_columns": len(before["outliers_iqr"]),
        }

        # 2. Training (mêmes ops pures, sans MLflow ni MinIO)
        result = training_ops.train(clean_df, contract, seed=seed)
        pipeline = result["pipeline"]
        metrics = result["metrics"]
        info = result["info"]
        numeric = info["numeric_features"]
        categorical = info["categorical_features"]
        _, test_df = training_ops.split(clean_df, contract, seed=seed)

        # 3. QA (mêmes ops pures, incluant ré-évaluation du modèle prod sur test_df si fourni)
        baseline_metrics = prod_metrics
        if prod_pipeline is not None:
            try:
                baseline_metrics = training_ops.evaluate(prod_pipeline, test_df, contract, numeric, categorical)
            except (KeyError, ValueError, training_ops.TrainingError):
                pass

        qa_report = {
            "non_regression": qa_ops.non_regression(metrics, baseline_metrics, contract),
            "robustness": qa_ops.robustness(pipeline, test_df, contract, numeric, categorical, seed=seed),
            "drift": qa_ops.drift(clean_df, reference_df, numeric + categorical),
            "fairness": qa_ops.fairness(pipeline, test_df, contract, numeric, categorical),
        }

        # 4. Quality Gate déclaratif (sans LLM, sans interruption humaine, sans journal d'audit)
        gate_cfg = load_gate_config(gate_path)
        gate_decision = evaluate_gate(qa_report, contract, gate_cfg, tests_passed=tests_passed)
        status = "deployed" if gate_decision["passed"] else "rejected_by_gate"

        return {
            "pipeline": "equivalent",
            "status": status,
            "crashed": False,
            "duration_s": round(time.perf_counter() - t0, 6),
            "metrics": metrics,
            "primary_value": metrics.get(contract.metric_primary),
            "quality_summary": quality_summary,
            "qa_report": qa_report,
            "gate_decision": gate_decision,
            "dataset_hash": dataset_hash,
            "trained_pipeline": pipeline,
            "traceability_pct": 0.0,
            "error": None,
        }
    except Exception as exc:
        return {
            "pipeline": "equivalent",
            "status": "failed",
            "crashed": False,
            "duration_s": round(time.perf_counter() - t0, 6),
            "metrics": None,
            "primary_value": None,
            "quality_summary": None,
            "qa_report": None,
            "gate_decision": None,
            "dataset_hash": None,
            "trained_pipeline": None,
            "traceability_pct": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }
