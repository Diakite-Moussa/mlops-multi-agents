"""Opérations pures de l'Agent Data : aucun accès MinIO, aucune colonne propre à un dataset.

Tout ce qui dépend du dataset (cible, identifiants...) vient du contrat.
"""
import io
from typing import Any

import numpy as np
import pandas as pd

from engine.contract import DatasetContract

MISSING_TOKENS = {"", "?", "na", "n/a", "nan", "null", "none"}   # marqueurs de « valeur absente »
MIN_ROWS = 20          # en dessous, un modèle n'a aucun sens
IQR_FACTOR = 1.5       # règle classique : au-delà de Q1 - 1,5*IQR ou Q3 + 1,5*IQR = aberrant


class DataError(ValueError):
    """Données inutilisables : le message est lisible par un humain."""


# --- petits utilitaires ---------------------------------------------------------

def _is_text(s: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(s)     # (pandas 3 : les textes ont le dtype « str »)


def _is_number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _py(x: Any):
    """numpy -> type Python natif (json.dumps ne sait pas écrire un np.int64) ; NaN -> None."""
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 6)
    return x


def _feature_columns(df: pd.DataFrame, contract: DatasetContract) -> list[str]:
    excluded = {contract.target, *contract.id_columns}
    return [c for c in df.columns if c not in excluded]


def _iqr_outliers(s: pd.Series):
    s = s.dropna()
    if s.empty:
        return 0, None, None
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:        # colonne quasi constante (ex. 90 % de zéros) : tout le reste serait « aberrant »
        return 0, None, None
    low, high = q1 - IQR_FACTOR * iqr, q3 + IQR_FACTOR * iqr
    return int(((s < low) | (s > high)).sum()), _py(low), _py(high)


# --- lecture --------------------------------------------------------------------

def read_csv_bytes(data: bytes) -> pd.DataFrame:
    try:
        return pd.read_csv(io.BytesIO(data))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as e:
        raise DataError(f"CSV illisible : {e}") from e


# --- rapport qualité -------------------------------------------------------------

def quality_report(df: pd.DataFrame, contract: DatasetContract) -> dict:
    columns = {}
    for col in df.columns:
        s = df[col]
        columns[col] = {
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_pct": _py(s.isna().mean() * 100),
            "unique": int(s.nunique(dropna=True)),
        }

    outliers = {}
    for col in _feature_columns(df, contract):
        if _is_number(df[col]):
            count, low, high = _iqr_outliers(df[col])
            if count:
                outliers[col] = {"count": count, "lower": low, "upper": high}

    target = df[contract.target]
    summary: dict[str, Any] = {"name": contract.target, "missing": int(target.isna().sum())}
    if contract.task == "classification":
        summary["classes"] = {str(k): int(v) for k, v in target.value_counts().items()}
    elif _is_number(target):
        summary.update(min=_py(target.min()), max=_py(target.max()), mean=_py(target.mean()))

    return {
        "rows": int(len(df)),
        "columns_count": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "columns": columns,
        "outliers_iqr": outliers,
        "target": summary,
    }


# --- nettoyage journalisé ----------------------------------------------------------

def clean(df: pd.DataFrame, contract: DatasetContract) -> tuple[pd.DataFrame, list[dict]]:
    """Renvoie (dataset propre, journal). Chaque étape ajoute une ligne au journal."""
    df = df.copy()
    log: list[dict] = []
    protected = {contract.target, *contract.id_columns, *contract.sensitive_features}

    def note(action: str, count: int, detail: str) -> None:
        log.append({"action": action, "count": int(count), "detail": detail})

    # 1. espaces parasites et marqueurs de valeur absente (« ? », « N/A »...) -> vraie valeur manquante
    replaced = 0
    for col in df.columns:
        s = df[col]
        if not _is_text(s):
            continue
        stripped = s.str.strip()
        is_missing = stripped.str.lower().isin(MISSING_TOKENS)
        replaced += int((is_missing & s.notna()).sum())
        df[col] = stripped.mask(is_missing)
    note("missing_tokens_to_nan", replaced, "espaces retirés ; « ? », « N/A », vide... deviennent NaN")

    # 2. colonne texte qui ne contient en fait que des nombres (ex. âge avec un « ? ») -> numérique
    converted = []
    for col in df.columns:
        s = df[col]
        if col in contract.id_columns or not _is_text(s):
            continue
        num = pd.to_numeric(s, errors="coerce")
        if s.notna().any() and num.notna().sum() == s.notna().sum():
            df[col] = num
            converted.append(col)
    note("convert_to_numeric", len(converted), ", ".join(converted))

    # 3. colonnes explicatives entièrement vides : inutiles
    empty = [c for c in df.columns if c not in protected and df[c].isna().all()]
    df = df.drop(columns=empty)
    note("drop_empty_columns", len(empty), ", ".join(empty))

    # 4. lignes strictement identiques
    before = len(df)
    df = df.drop_duplicates()
    note("drop_duplicates", before - len(df), "lignes identiques sur toutes les colonnes")

    # 5. lignes sans cible : inutilisables pour entraîner
    before = len(df)
    df = df.dropna(subset=[contract.target])
    note("drop_rows_without_target", before - len(df), f"cible : {contract.target}")

    return df.reset_index(drop=True), log


# --- verdict : peut-on entraîner dessus ? -------------------------------------------

def check_usable(df: pd.DataFrame, contract: DatasetContract) -> None:
    if len(df) < MIN_ROWS:
        raise DataError(f"seulement {len(df)} lignes exploitables après nettoyage (minimum {MIN_ROWS})")
    target = df[contract.target]
    if contract.task == "classification" and target.nunique() < 2:
        raise DataError("la cible n'a qu'une seule classe : rien à apprendre")
    if contract.task == "regression" and not _is_number(target):
        raise DataError("la cible d'une régression doit être numérique")
    if not _feature_columns(df, contract):
        raise DataError("aucune colonne explicative après nettoyage")


# --- empreinte -----------------------------------------------------------------------

def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Sérialisation canonique : même DataFrame -> mêmes octets -> même hash."""
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")