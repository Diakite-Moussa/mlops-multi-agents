"""Opérations pures de l'Agent QA : aucune lecture MinIO, aucune colonne propre à un dataset.

Convention de signe : « improvement » est positif quand le candidat est meilleur, quel que soit
le sens de la métrique (rmse : plus petit = mieux). « drop » est positif quand le modèle se dégrade.
"""
import math

import numpy as np
import pandas as pd
from fairlearn.metrics import (MetricFrame, demographic_parity_difference,
                               equalized_odds_difference, selection_rate)

from engine.agents.training import ops as training_ops
from engine.contract import LOWER_IS_BETTER, DatasetContract

NOISE_LEVEL = 0.10      # bruit gaussien = 10 % de l'écart-type de chaque colonne numérique
NOISE_REPEATS = 5
MIN_GROUP_SIZE = 30     # sous ce seuil, un écart entre groupes n'est que du bruit statistique
MAX_BINS = 4            # une colonne sensible numérique (ex. âge) est découpée en quartiles


class QAError(ValueError):
    """Contrôle QA impossible : le message est lisible par un humain."""


def _num(x) -> float | None:
    """Arrondi 6 décimales ; None si non fini (NaN n'est pas du JSON valide)."""
    x = float(x)
    return round(x, 6) if math.isfinite(x) else None


def improvement(candidate: float, reference: float, higher_is_better: bool) -> float:
    """Amélioration RELATIVE du candidat par rapport à la référence (positif = mieux)."""
    delta = candidate - reference if higher_is_better else reference - candidate
    return delta / abs(reference) if reference else delta


# --- 1. non-régression ----------------------------------------------------------------------

def non_regression(candidate: dict, production: dict | None, contract: DatasetContract) -> dict:
    metric = contract.metric_primary
    if production is None:
        return {"has_baseline": False, "metric": metric, "candidate_value": candidate[metric],
                "note": "aucun modèle en production : le candidat devient la baseline"}
    if metric not in production:
        raise QAError(f"le modèle en production n'a pas la métrique « {metric} »")
    per_metric = {m: _num(improvement(candidate[m], production[m], m not in LOWER_IS_BETTER))
                  for m in candidate if m in production}
    return {
        "has_baseline": True, "metric": metric,
        "candidate_value": candidate[metric], "production_value": production[metric],
        "delta_absolute": _num(candidate[metric] - production[metric]),
        "delta_relative": _num(improvement(candidate[metric], production[metric], contract.higher_is_better)),
        "per_metric_relative": per_metric,
    }


# --- 2. robustesse --------------------------------------------------------------------------

def perturb_numeric(df: pd.DataFrame, numeric: list[str], noise_level: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    noisy = df.copy()
    for c in numeric:
        std = df[c].std()
        if pd.notna(std) and std > 0:
            noisy[c] = df[c] + rng.normal(0, noise_level * std, size=len(df))   # les NaN restent NaN
    return noisy


def robustness(pipeline, test_df: pd.DataFrame, contract: DatasetContract, numeric: list[str],
               categorical: list[str], noise_level: float = NOISE_LEVEL, repeats: int = NOISE_REPEATS,
               seed: int = training_ops.SEED) -> dict:
    if not numeric:
        return {"skipped": True, "reason": "aucune colonne numérique à perturber"}
    metric = contract.metric_primary
    clean = training_ops.evaluate(pipeline, test_df, contract, numeric, categorical)[metric]
    noisy = [training_ops.evaluate(pipeline, perturb_numeric(test_df, numeric, noise_level, seed + i),
                                   contract, numeric, categorical)[metric] for i in range(repeats)]
    mean = float(np.mean(noisy))
    return {
        "skipped": False, "metric": metric, "noise_level": noise_level, "repeats": repeats,
        "clean_value": _num(clean), "noisy_mean": _num(mean), "noisy_std": _num(np.std(noisy)),
        "drop_relative": _num(-improvement(mean, clean, contract.higher_is_better)),
    }


# --- 3. équité (Fairlearn) -------------------------------------------------------------------

def _groups(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > 10:
        return pd.qcut(series, q=MAX_BINS, duplicates="drop").astype(str)
    return series.astype(object).where(series.notna(), "inconnu").astype(str)


def fairness(pipeline, test_df: pd.DataFrame, contract: DatasetContract, numeric: list[str],
             categorical: list[str], min_group_size: int = MIN_GROUP_SIZE) -> dict:
    if not contract.sensitive_features:
        return {"skipped": True, "reason": "aucun attribut sensible dans le contrat"}
    if contract.task != "classification":
        return {"skipped": True, "reason": "équité mesurée seulement en classification"}
    classes = list(pipeline.classes_)
    if len(classes) != 2:
        return {"skipped": True, "reason": "équité mesurée seulement en classification binaire"}

    y_true = (test_df[contract.target] == classes[1]).astype(int)
    pred = pipeline.predict(training_ops._frame(test_df, numeric, categorical))
    y_pred = pd.Series((pred == classes[1]).astype(int), index=test_df.index)

    features = []
    for feature in contract.sensitive_features:
        groups = _groups(test_df[feature])
        sizes = groups.value_counts()
        kept = [g for g, n in sizes.items() if n >= min_group_size]
        excluded = {str(g): int(n) for g, n in sizes.items() if n < min_group_size}
        if len(kept) < 2:
            features.append({"feature": feature, "skipped": True, "excluded_groups": excluded,
                             "reason": f"moins de 2 groupes d'au moins {min_group_size} lignes"})
            continue
        mask = groups.isin(kept)
        yt, yp, sf = y_true[mask], y_pred[mask], groups[mask]
        frame = MetricFrame(metrics={"selection_rate": selection_rate}, y_true=yt, y_pred=yp,
                            sensitive_features=sf)
        features.append({
            "feature": feature, "skipped": False,
            "demographic_parity_difference": _num(demographic_parity_difference(yt, yp, sensitive_features=sf)),
            "equalized_odds_difference": _num(equalized_odds_difference(yt, yp, sensitive_features=sf)),
            "selection_rate_by_group": {str(g): _num(v) for g, v in frame.by_group["selection_rate"].items()},
            "group_sizes": {str(g): int(sizes[g]) for g in kept},
            "excluded_groups": excluded,
        })

    gaps = [f["equalized_odds_difference"] for f in features
            if not f["skipped"] and f["equalized_odds_difference"] is not None]
    return {
        "skipped": not gaps, "reason": None if gaps else "aucun attribut sensible évaluable",
        "gap": max(gaps) if gaps else None,
        "gap_definition": "max sur les attributs sensibles de equalized_odds_difference",
        "features": features,
    }


# --- 4. dérive des données (Evidently) --------------------------------------------------------

def _load_evidently():
    """Import tardif d'Evidently.

    Contournement pandas 3 : Evidently 0.7.23 appelle infer_dtype_from_object
    (supprimée en pandas 3), remplacée ici par pd.api.types.infer_dtype.
    Limite connue : la sémantique diffère (chaîne de type pandas vs type Python).
    """
    import pandas.core.dtypes.common as pd_common

    if not hasattr(pd_common, "infer_dtype_from_object"):
        pd_common.infer_dtype_from_object = pd.api.types.infer_dtype
    from evidently import Report
    from evidently.presets import DataDriftPreset

    return Report, DataDriftPreset


def drift(current_df: pd.DataFrame, reference_df: pd.DataFrame | None,
          columns: list[str], drift_share: float = 0.5) -> dict:
    if reference_df is None:
        return {"skipped": True, "reason": "aucun jeu de référence pour mesurer la dérive"}
    cols = [c for c in columns if c in current_df.columns and c in reference_df.columns]
    if not cols:
        return {"skipped": True, "reason": "aucune colonne commune pour mesurer la dérive"}

    Report, DataDriftPreset = _load_evidently()
    report = Report([DataDriftPreset(columns=cols, drift_share=drift_share)], include_tests=True)
    snapshot = report.run(current_data=current_df[cols], reference_data=reference_df[cols]).dict()

    drifted_count, share = 0, 0.0
    per_column: dict[str, dict] = {}
    for m in snapshot.get("metrics", []):
        cfg = m.get("config", {})
        mtype = cfg.get("type", "")
        if mtype.endswith("DriftedColumnsCount"):
            val = m.get("value", {})
            drifted_count = int(val.get("count", 0))
            share = _num(val.get("share", 0.0)) or 0.0
        elif mtype.endswith("ValueDrift"):
            col = cfg.get("column")
            if col:
                per_column[col] = {
                    "method": cfg.get("method"),
                    "score": _num(m.get("value")),
                    "threshold": _num(cfg.get("threshold")),
                    "drifted": False,
                }

    for t in snapshot.get("tests", []):
        params = t.get("metric_config", {}).get("params", {})
        if params.get("type", "").endswith("ValueDrift"):
            col = params.get("column")
            if col in per_column:
                status = t.get("status")
                status_val = getattr(status, "value", status)
                per_column[col]["drifted"] = (str(status_val).upper() == "FAIL")

    drifted_columns = sorted(col for col, info in per_column.items() if info["drifted"])
    return {
        "skipped": False,
        "dataset_drift": share >= drift_share,
        "drift_share_threshold": drift_share,
        "n_columns": len(cols),
        "n_drifted_columns": drifted_count,
        "drift_share": share,
        "drifted_columns": drifted_columns,
        "columns": per_column,
    }
