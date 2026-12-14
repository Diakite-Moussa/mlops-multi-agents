"""Tests des opérations pures de l'Agent QA (données synthétiques, sans MinIO)."""
import json

import numpy as np
import pandas as pd
import pytest

from engine.agents.qa import ops
from engine.agents.training import ops as training_ops
from engine.contract import DatasetContract


def make_contract(**overrides) -> DatasetContract:
    fields = dict(name="demo", file="demo.csv", target="y", task="classification",
                  metric_primary="f1", sensitive_features=["group"])
    fields.update(overrides)
    return DatasetContract(**fields)


def make_df(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                       "group": rng.choice(["a", "b"], size=n)})
    df["y"] = ((df["x1"] + 0.5 * df["x2"] + rng.normal(scale=0.5, size=n)) > 0).astype(int)
    return df


class FakePipeline:
    """Faux modèle : les prédictions sont dictées par une fonction, pour des tests déterministes."""

    def __init__(self, fn, classes=(0, 1)):
        self.fn, self.classes_ = fn, np.array(classes)

    def predict(self, X):
        return self.fn(X)


FEATURES = (["x1", "x2"], ["group"])


# --- improvement / non-régression ----------------------------------------------------------

def test_improvement_sign_depends_on_metric_direction():
    assert ops.improvement(0.9, 1.0, True) == pytest.approx(-0.1)     # f1 plus bas : régression
    assert ops.improvement(0.9, 1.0, False) == pytest.approx(0.1)     # rmse plus bas : amélioration
    assert ops.improvement(0.5, 0.0, True) == pytest.approx(0.5)      # référence nulle : pas de division


def test_non_regression_without_baseline():
    out = ops.non_regression({"f1": 0.8}, None, make_contract())
    assert out["has_baseline"] is False and out["candidate_value"] == 0.8


def test_non_regression_flags_a_degraded_candidate():
    out = ops.non_regression({"f1": 0.70, "accuracy": 0.8}, {"f1": 0.80, "accuracy": 0.8}, make_contract())
    assert out["has_baseline"] is True
    assert out["delta_relative"] == pytest.approx(-0.125)
    assert out["delta_absolute"] == pytest.approx(-0.10)


def test_non_regression_lower_is_better_for_rmse():
    contract = make_contract(task="regression", metric_primary="rmse", sensitive_features=[])
    out = ops.non_regression({"rmse": 12.0}, {"rmse": 10.0}, contract)
    assert out["delta_relative"] == pytest.approx(-0.2)               # rmse plus haut = pire


def test_non_regression_requires_the_metric_in_production():
    with pytest.raises(ops.QAError):
        ops.non_regression({"f1": 0.8}, {"accuracy": 0.8}, make_contract())


# --- robustesse -----------------------------------------------------------------------------------

def test_perturb_numeric_only_touches_numeric_columns():
    df = make_df(200)
    df.loc[0, "x1"] = np.nan
    before = df.copy()
    noisy = ops.perturb_numeric(df, ["x1", "x2"], 0.5, seed=1)
    pd.testing.assert_frame_equal(df, before)                         # l'entrée n'est pas modifiée
    assert (noisy["x2"] != df["x2"]).any()
    pd.testing.assert_series_equal(noisy["group"], df["group"])
    pd.testing.assert_series_equal(noisy["y"], df["y"])
    assert np.isnan(noisy.loc[0, "x1"])                               # les NaN restent NaN
    pd.testing.assert_frame_equal(noisy, ops.perturb_numeric(df, ["x1", "x2"], 0.5, seed=1))


def test_robustness_detects_sensitivity_to_noise():
    contract = make_contract()
    df = make_df()
    result = training_ops.train(df, contract)
    info = result["info"]
    test_df = training_ops.split(df, contract)[1]
    args = (result["pipeline"], test_df, contract, info["numeric_features"], info["categorical_features"])
    strong = ops.robustness(*args, noise_level=2.0)
    weak = ops.robustness(*args, noise_level=0.01)
    assert strong["skipped"] is False and strong["drop_relative"] > 0.05
    assert weak["drop_relative"] < 0.02
    assert strong == ops.robustness(*args, noise_level=2.0)           # reproductible


def test_robustness_skipped_without_numeric_columns():
    out = ops.robustness(None, make_df(50), make_contract(), [], ["group"])
    assert out["skipped"] is True


# --- équité ----------------------------------------------------------------------------------------

def test_fairness_skipped_when_not_applicable():
    df = make_df(100)
    fair = FakePipeline(lambda X: (X["x1"] > 0).astype(int))
    assert ops.fairness(fair, df, make_contract(sensitive_features=[]), *FEATURES)["skipped"] is True
    reg = make_contract(task="regression", metric_primary="rmse")
    assert ops.fairness(fair, df, reg, *FEATURES)["skipped"] is True
    multi = FakePipeline(lambda X: np.zeros(len(X)), classes=(0, 1, 2))
    assert ops.fairness(multi, df, make_contract(), *FEATURES)["skipped"] is True


def test_fairness_separates_a_fair_model_from_a_biased_one():
    df, contract = make_df(), make_contract()
    fair = FakePipeline(lambda X: (X["x1"] > 0).astype(int))
    biased = FakePipeline(lambda X: np.where(X["group"] == "b", 0, 1))
    assert ops.fairness(fair, df, contract, *FEATURES)["gap"] < 0.15
    assert ops.fairness(biased, df, contract, *FEATURES)["gap"] > 0.9


def test_fairness_excludes_tiny_groups_and_traces_them():
    df = make_df()
    df.loc[:4, "group"] = "c"                                         # 5 lignes seulement
    fair = FakePipeline(lambda X: (X["x1"] > 0).astype(int))
    out = ops.fairness(fair, df, make_contract(), *FEATURES)
    assert out["features"][0]["excluded_groups"] == {"c": 5}
    assert "c" not in out["features"][0]["group_sizes"]


def test_fairness_report_is_valid_json():
    df = make_df()
    biased = FakePipeline(lambda X: np.where(X["group"] == "b", 0, 1))
    out = ops.fairness(biased, df, make_contract(), *FEATURES)
    json.dumps(out, allow_nan=False)                                  # pas de NaN dans le rapport

# --- dérive (Evidently) ----------------------------------------------------------------------------

def test_drift_skipped_without_reference_or_columns():
    df = make_df(50)
    assert ops.drift(df, None, ["x1", "x2"])["skipped"] is True
    assert ops.drift(df, df, ["inconnue"])["skipped"] is True


def test_drift_detects_shifted_distribution_and_stays_valid_json():
    ref = make_df(200, seed=0)
    same = make_df(200, seed=1)
    no_drift = ops.drift(same, ref, ["x1", "x2", "group"])
    assert no_drift["skipped"] is False and no_drift["dataset_drift"] is False

    shifted = ref.copy()
    shifted["x1"] = shifted["x1"] + 5.0
    shifted["group"] = "b"
    drifted = ops.drift(shifted, ref, ["x1", "x2", "group"])
    assert drifted["skipped"] is False and drifted["dataset_drift"] is True
    assert "x1" in drifted["drifted_columns"] and "group" in drifted["drifted_columns"]
    json.dumps(drifted, allow_nan=False)
