import numpy as np
import pandas as pd
import pytest

from engine.agents.training import ops
from engine.contract import parse_contract

CLS = parse_contract("""
dataset:
  name: clients
  file: clients.csv
  target: churn
  task: classification
  id_columns: [client_id]
  sensitive_features: [gender]
  metric_primary: f1
""")


def make_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, n).astype(float)
    city = rng.choice(["A", "B", "C"], n)
    churn = ((age + (city == "A") * 25 + rng.normal(0, 8, n)) > 60).astype(int)
    df = pd.DataFrame({"client_id": range(n), "gender": rng.choice(["F", "M"], n),
                       "age": age, "city": city, "churn": churn})
    df.loc[::17, "age"] = np.nan          # valeurs manquantes : le pipeline doit les imputer
    df.loc[::23, "city"] = np.nan
    return df


def test_features_exclude_target_and_ids():
    numeric, categorical, dropped = ops.select_features(make_df(), CLS)
    assert numeric == ["age"]
    assert categorical == ["gender", "city"]
    assert dropped == []


def test_high_cardinality_column_is_dropped():
    df = make_df()
    df["code"] = [f"c{i}" for i in range(len(df))]
    _, categorical, dropped = ops.select_features(df, CLS)
    assert dropped == ["code"] and "code" not in categorical


def test_classification_trains_and_scores():
    result = ops.train(make_df(), CLS)
    m = result["metrics"]
    assert {"accuracy", "f1", "precision", "recall", "roc_auc"} <= set(m)
    assert m["accuracy"] > 0.7
    assert result["info"]["primary_higher_is_better"] is True


def test_two_identical_runs_give_identical_metrics():
    assert ops.train(make_df(), CLS)["metrics"] == ops.train(make_df(), CLS)["metrics"]


def test_split_is_reproducible():
    df = make_df()
    a, b = ops.split(df, CLS, seed=42)[1], ops.split(df, CLS, seed=42)[1]
    assert list(a.index) == list(b.index)
    assert list(a.index) != list(ops.split(df, CLS, seed=7)[1].index)


def test_model_roundtrip_gives_same_predictions():
    result = ops.train(make_df(), CLS)
    pipe = result["pipeline"]
    numeric, categorical, _ = ops.select_features(make_df(), CLS)
    X = ops._frame(make_df(), numeric, categorical)
    restored = ops.model_from_bytes(ops.model_to_bytes(pipe))
    assert (restored.predict(X) == pipe.predict(X)).all()


def test_no_usable_feature():
    df = make_df()[["client_id", "churn"]]
    with pytest.raises(ops.TrainingError, match="explicative"):
        ops.train(df, CLS)


def test_surprise_regression_dataset_needs_no_code_change():
    """Autres colonnes, autre tâche : le moteur n'a rien à savoir d'avance."""
    contract = parse_contract("dataset: {name: maisons, file: maisons.csv, target: prix, task: regression, "
                              "metric_primary: rmse, id_columns: [ref]}")
    rng = np.random.default_rng(1)
    n = 200
    surface = rng.uniform(30, 200, n)
    quartier = rng.choice(["centre", "nord", "sud"], n)
    prix = 1000 * surface + 20000 * (quartier == "centre") + rng.normal(0, 2000, n)
    df = pd.DataFrame({"ref": range(n), "surface": surface, "quartier": quartier, "prix": prix})
    result = ops.train(df, contract)
    assert result["metrics"]["r2"] > 0.9
    assert "rmse" in result["metrics"]
    assert result["info"]["primary_higher_is_better"] is False