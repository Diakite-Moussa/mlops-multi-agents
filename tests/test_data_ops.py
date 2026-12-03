import pandas as pd
import pytest

from engine.agents.data import ops
from engine.contract import parse_contract

CONTRACT = parse_contract("""
dataset:
  name: clients
  file: clients.csv
  target: churn
  task: classification
  id_columns: [client_id]
  sensitive_features: [gender]
  metric_primary: f1
""")


def make_df(n=40):
    return pd.DataFrame({
        "client_id": range(n),
        "gender": ["F", "M"] * (n // 2),
        "age": [20 + i % 30 for i in range(n)],
        "churn": [i % 2 for i in range(n)],
    })


def actions(log):
    return {e["action"]: e["count"] for e in log}


def test_missing_tokens_become_nan():
    df = make_df()
    df["city"] = ["Paris", " ? ", "Rabat", ""] * 10
    cleaned, log = ops.clean(df, CONTRACT)
    assert cleaned["city"].isna().sum() == 20
    assert actions(log)["missing_tokens_to_nan"] == 20


def test_text_column_with_question_mark_becomes_numeric():
    df = make_df()
    df["age"] = df["age"].astype(str)
    df.loc[3, "age"] = "?"
    cleaned, log = ops.clean(df, CONTRACT)
    assert pd.api.types.is_numeric_dtype(cleaned["age"])
    assert cleaned["age"].isna().sum() == 1
    assert actions(log)["convert_to_numeric"] == 1


def test_duplicates_are_removed():
    df = pd.concat([make_df(), make_df().iloc[[0]]], ignore_index=True)
    cleaned, log = ops.clean(df, CONTRACT)
    assert len(cleaned) == 40
    assert actions(log)["drop_duplicates"] == 1


def test_rows_without_target_are_dropped():
    df = make_df()
    df["churn"] = df["churn"].astype(float)
    df.loc[0, "churn"] = float("nan")
    cleaned, log = ops.clean(df, CONTRACT)
    assert len(cleaned) == 39
    assert actions(log)["drop_rows_without_target"] == 1


def test_outliers_are_reported_not_removed():
    df = make_df()
    df.loc[5, "age"] = 1000
    report = ops.quality_report(df, CONTRACT)
    assert report["outliers_iqr"]["age"]["count"] >= 1
    cleaned, _ = ops.clean(df, CONTRACT)
    assert (cleaned["age"] == 1000).any()          # signalée, jamais supprimée


def test_report_is_json_ready():
    import json
    json.dumps(ops.quality_report(make_df(), CONTRACT))     # ne doit pas lever d'exception


def test_hash_is_deterministic():
    a = ops.to_csv_bytes(ops.clean(make_df(), CONTRACT)[0])
    b = ops.to_csv_bytes(ops.clean(make_df(), CONTRACT)[0])
    assert a == b


def test_too_few_rows():
    cleaned, _ = ops.clean(make_df(10), CONTRACT)
    with pytest.raises(ops.DataError, match="lignes"):
        ops.check_usable(cleaned, CONTRACT)


def test_single_class_target():
    df = make_df()
    df["churn"] = 1
    with pytest.raises(ops.DataError, match="classe"):
        ops.check_usable(ops.clean(df, CONTRACT)[0], CONTRACT)


def test_regression_needs_numeric_target():
    c = parse_contract("dataset: {name: d, file: d.csv, target: label, task: regression, metric_primary: rmse}")
    df = pd.DataFrame({"x": range(30), "label": ["a", "b", "c"] * 10})
    with pytest.raises(ops.DataError, match="numérique"):
        ops.check_usable(df, c)


def test_surprise_dataset_needs_no_code_change():
    """Autres colonnes, autre tâche : le moteur n'a rien à savoir d'avance."""
    c = parse_contract("dataset: {name: maisons, file: maisons.csv, target: prix, task: regression, "
                       "metric_primary: rmse, id_columns: [ref]}")
    df = pd.DataFrame({"ref": range(30), "surface": [50 + i for i in range(30)],
                       "prix": [100_000 + 1_000 * i for i in range(30)]})
    cleaned, _ = ops.clean(df, c)
    ops.check_usable(cleaned, c)
    assert list(cleaned.columns) == ["ref", "surface", "prix"]