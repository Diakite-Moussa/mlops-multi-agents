"""Opérations pures de l'Agent Training : aucune lecture MinIO, aucune colonne propre à un dataset."""
import io
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from engine.contract import DatasetContract

SEED = 42
TEST_SIZE = 0.2
MAX_CATEGORIES = 50     # au-delà : colonne quasi-identifiant, un one-hot n'aurait pas de sens


class TrainingError(ValueError):
    """Entraînement impossible : le message est lisible par un humain."""


def _is_number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


# --- choix des colonnes (déduit des types, rien en dur) -----------------------------------

def select_features(df: pd.DataFrame, contract: DatasetContract):
    """Renvoie (numériques, catégorielles, écartées)."""
    excluded = {contract.target, *contract.id_columns}
    columns = [c for c in df.columns if c not in excluded]
    numeric = [c for c in columns if _is_number(df[c])]
    other = [c for c in columns if c not in numeric]
    dropped = [c for c in other if df[c].nunique(dropna=True) > MAX_CATEGORIES]
    categorical = [c for c in other if c not in dropped]
    return numeric, categorical, dropped


def _frame(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    X = df[numeric + categorical].copy()
    for c in categorical:      # objet + np.nan : le format que SimpleImputer gère le mieux
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


# --- découpage (réutilisé par l'Agent QA pour évaluer sur le MÊME jeu de test) --------------

def split(df: pd.DataFrame, contract: DatasetContract, seed: int = SEED, test_size: float = TEST_SIZE):
    y = df[contract.target]
    stratify = y if contract.task == "classification" and y.value_counts().min() >= 2 else None
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=stratify)


# --- pipeline --------------------------------------------------------------------------------

def build_pipeline(numeric: list[str], categorical: list[str], task: str, seed: int = SEED) -> Pipeline:
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                              ("scale", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    if task == "classification":
        model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    else:
        model = Ridge(random_state=seed)
    return Pipeline([("prep", ColumnTransformer(transformers)), ("model", model)])


# --- évaluation ------------------------------------------------------------------------------

def evaluate(pipeline: Pipeline, test_df: pd.DataFrame, contract: DatasetContract,
             numeric: list[str], categorical: list[str]) -> dict:
    X, y = _frame(test_df, numeric, categorical), test_df[contract.target]
    pred = pipeline.predict(X)
    if contract.task == "classification":
        classes = list(pipeline.classes_)
        binary = len(classes) == 2
        kw = {"average": "binary", "pos_label": classes[1]} if binary else {"average": "weighted"}
        metrics = {
            "accuracy": accuracy_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0, **kw),
            "precision": precision_score(y, pred, zero_division=0, **kw),
            "recall": recall_score(y, pred, zero_division=0, **kw),
        }
        try:
            proba = pipeline.predict_proba(X)
            metrics["roc_auc"] = (roc_auc_score(y, proba[:, 1]) if binary else
                                  roc_auc_score(y, proba, multi_class="ovr", average="weighted", labels=classes))
        except ValueError:     # classe absente du jeu de test : AUC non définie
            pass
    else:
        metrics = {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
                   "mae": mean_absolute_error(y, pred), "r2": r2_score(y, pred)}
    metrics = {k: round(float(v), 6) for k, v in metrics.items()}
    if contract.metric_primary not in metrics:
        raise TrainingError(f"métrique « {contract.metric_primary} » non calculable sur ce jeu de test")
    return metrics


# --- entraînement complet ----------------------------------------------------------------------

def train(df: pd.DataFrame, contract: DatasetContract, seed: int = SEED) -> dict:
    numeric, categorical, dropped = select_features(df, contract)
    if not numeric and not categorical:
        raise TrainingError("aucune colonne explicative exploitable")
    train_df, test_df = split(df, contract, seed)
    pipeline = build_pipeline(numeric, categorical, contract.task, seed)
    pipeline.fit(_frame(train_df, numeric, categorical), train_df[contract.target])
    metrics = evaluate(pipeline, test_df, contract, numeric, categorical)
    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "info": {
            "seed": seed, "test_size": TEST_SIZE,
            "rows_train": int(len(train_df)), "rows_test": int(len(test_df)),
            "numeric_features": numeric, "categorical_features": categorical,
            "dropped_high_cardinality": dropped,
            "primary_metric": contract.metric_primary,
            "primary_value": metrics[contract.metric_primary],
            "primary_higher_is_better": contract.higher_is_better,
        },
    }


# --- sérialisation et environnement ----------------------------------------------------------------

def model_to_bytes(pipeline: Pipeline) -> bytes:
    buf = io.BytesIO()
    joblib.dump(pipeline, buf)
    return buf.getvalue()


def model_from_bytes(data: bytes) -> Pipeline:
    return joblib.load(io.BytesIO(data))


def library_versions() -> dict:
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__}