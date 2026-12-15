import json

import numpy as np
import pandas as pd
import pytest

from engine import storage
from engine.agents.data import agent as data_agent
from engine.agents.qa import agent, ops
from engine.agents.training import agent as training_agent
from engine.contract import ContractError, ContractNotFound
from tests.fakes import FakeClient
from tests.test_training_agent import CONTRACT, FakeTracker, prepare
from tests.test_training_ops import make_df


def _promote_to_production(client: FakeClient, dataset_name: str, run_id: str) -> None:
    """Copie un candidat vers production/ pour simuler une release existante."""
    for filename in ("model.joblib", "metadata.json"):
        src = storage.model_key(dataset_name, f"candidates/{run_id}", filename)
        dst = storage.model_key(dataset_name, "production", filename)
        storage.upload_bytes("models", dst, storage.download_bytes("models", src, client=client), client=client)


def test_agent_evaluates_first_candidate_without_production():
    client = FakeClient()
    h = prepare(client, df=make_df(400))
    training_agent.run("clients", h, run_id="r1", client=client, tracker=FakeTracker())

    out = agent.run("clients", h, run_id="r1", client=client)

    assert storage.list_keys("reports", "clients/", client=client) == ["clients/r1/qa_report.json"]
    report = storage.get_json("reports", "clients/r1/qa_report.json", client=client)
    assert report == out["qa_report"]
    json.dumps(report, allow_nan=False)

    assert report["non_regression"]["has_baseline"] is False
    assert report["drift"]["skipped"] is True
    assert report["robustness"]["skipped"] is False
    assert report["fairness"]["skipped"] is False
    assert isinstance(report["fairness"]["gap"], float)
    assert out["decision"]["agent"] == "qa"
    assert out["decision"]["action"] == "evaluate_candidate"
    assert out["decision"]["outputs"]["qa_report_uri"] == out["qa_report_uri"]


def test_agent_compares_against_production_and_detects_drift():
    client = FakeClient()
    df_ref = make_df(300, seed=0)
    h1 = prepare(client, df=df_ref)
    training_agent.run("clients", h1, run_id="r1", client=client, tracker=FakeTracker())
    _promote_to_production(client, "clients", "r1")

    # Même dataset : pas de dérive, delta nul
    training_agent.run("clients", h1, run_id="r2", client=client, tracker=FakeTracker())
    same = agent.run("clients", h1, run_id="r2", client=client)["qa_report"]
    assert same["non_regression"]["has_baseline"] is True
    assert same["non_regression"]["same_dataset"] is True
    assert same["non_regression"]["comparison_basis"] == "same_test_df"
    assert same["non_regression"]["delta_relative"] == 0.0
    assert same["drift"]["skipped"] is False
    assert same["drift"]["dataset_drift"] is False

    # Dataset dérivé : dérive détectée par Evidently
    df_shifted = df_ref.copy()
    df_shifted["age"] = df_shifted["age"] + 50.0
    df_shifted["city"] = "C"
    df_shifted["gender"] = "F"
    h2 = prepare(client, df=df_shifted)
    training_agent.run("clients", h2, run_id="r3", client=client, tracker=FakeTracker())

    drifted = agent.run("clients", h2, run_id="r3", client=client)["qa_report"]
    assert drifted["non_regression"]["has_baseline"] is True
    assert drifted["non_regression"]["same_dataset"] is False
    assert drifted["non_regression"]["comparison_basis"] == "same_test_df"
    assert "note" in drifted["non_regression"]
    assert drifted["drift"]["skipped"] is False
    assert drifted["drift"]["dataset_drift"] is True
    assert "age" in drifted["drift"]["drifted_columns"]
    json.dumps(drifted, allow_nan=False)


def test_agent_detects_degraded_candidate_against_production():
    client = FakeClient()
    df = make_df(300, seed=0)
    h1 = prepare(client, df=df)
    training_agent.run("clients", h1, run_id="r1", client=client, tracker=FakeTracker())
    _promote_to_production(client, "clients", "r1")

    # Candidat entraîné sur des étiquettes bruitées -> régression
    rng = np.random.default_rng(7)
    df_noisy = df.copy()
    flip = rng.random(len(df_noisy)) < 0.45
    df_noisy.loc[flip, "churn"] = 1 - df_noisy.loc[flip, "churn"]
    h2 = prepare(client, df=df_noisy)
    training_agent.run("clients", h2, run_id="r2", client=client, tracker=FakeTracker())

    report = agent.run("clients", h2, run_id="r2", client=client)["qa_report"]
    assert report["non_regression"]["has_baseline"] is True
    assert report["non_regression"]["delta_relative"] < 0


def test_agent_is_reproducible():
    client = FakeClient()
    h = prepare(client)
    training_agent.run("clients", h, run_id="r1", client=client, tracker=FakeTracker())

    a = agent.run("clients", h, run_id="r1", client=client)["qa_report"]
    b = agent.run("clients", h, run_id="r1", client=client)["qa_report"]
    for section in ("metrics", "non_regression", "robustness", "fairness", "drift"):
        assert a[section] == b[section]


def test_agent_refuses_tampered_dataset():
    client = FakeClient()
    h = prepare(client)
    training_agent.run("clients", h, run_id="r1", client=client, tracker=FakeTracker())
    storage.upload_bytes("datasets", storage.dataset_key("clients", h), b"x,y\n1,2\n", client=client)

    with pytest.raises(ops.QAError, match="hash"):
        agent.run("clients", h, run_id="r1", client=client)


def test_agent_refuses_mismatched_candidate_dataset_hash():
    client = FakeClient()
    h1 = prepare(client, df=make_df(120, seed=0))
    training_agent.run("clients", h1, run_id="r1", client=client, tracker=FakeTracker())
    h2 = prepare(client, df=make_df(120, seed=1))

    with pytest.raises(ops.QAError, match="dataset_hash"):
        agent.run("clients", h2, run_id="r1", client=client)


def test_agent_missing_artifacts_and_contract():
    with pytest.raises(ContractNotFound):
        agent.run("clients", "sha256:" + "0" * 64, run_id="r1", client=FakeClient())

    client = FakeClient()
    bad_contract = CONTRACT.replace("name: clients", "name: autre")
    storage.upload_bytes("raw", "clients/contract.yaml", bad_contract.encode(), client=client)
    with pytest.raises(ContractError):
        agent.run("clients", "sha256:" + "0" * 64, run_id="r1", client=client)

    client = FakeClient()
    h = prepare(client)
    with pytest.raises(ops.QAError, match="modèle candidat introuvable"):
        agent.run("clients", h, run_id="r1", client=client)

    storage.upload_bytes("models", storage.model_key("clients", "candidates/r1", "model.joblib"),
                         b"dummy", client=client)
    with pytest.raises(ops.QAError, match="métadonnées du candidat introuvables"):
        agent.run("clients", h, run_id="r1", client=client)


def test_agent_works_on_a_surprise_regression_dataset():
    client = FakeClient()
    rng = np.random.default_rng(1)
    surface = rng.uniform(30, 200, 120)
    df = pd.DataFrame({"ref": range(120), "surface": surface,
                       "prix": 1000 * surface + rng.normal(0, 1000, 120)})
    contract = ("dataset: {name: maisons, file: maisons.csv, target: prix, task: regression, "
                "metric_primary: rmse, id_columns: [ref]}")
    storage.upload_bytes("raw", "maisons/maisons.csv", df.to_csv(index=False).encode(), client=client)
    storage.upload_bytes("raw", "maisons/contract.yaml", contract.encode(), client=client)
    h = data_agent.run("maisons", client=client)["dataset_hash"]
    training_agent.run("maisons", h, run_id="r1", client=client, tracker=FakeTracker())

    report = agent.run("maisons", h, run_id="r1", client=client)["qa_report"]
    assert report["primary_metric"] == "rmse"
    assert report["fairness"]["skipped"] is True
    assert report["robustness"]["skipped"] is False
    assert report["non_regression"]["candidate_value"] == report["metrics"]["rmse"]
    json.dumps(report, allow_nan=False)


def test_agent_skips_drift_when_production_dataset_is_missing():
    client = FakeClient()
    h1 = prepare(client, df=make_df(150, seed=0))
    training_agent.run("clients", h1, run_id="r1", client=client, tracker=FakeTracker())
    _promote_to_production(client, "clients", "r1")

    # Simule la disparition du dataset de référence en production
    client.store.pop(("datasets", storage.dataset_key("clients", h1)), None)

    h2 = prepare(client, df=make_df(150, seed=1))
    training_agent.run("clients", h2, run_id="r2", client=client, tracker=FakeTracker())
    report = agent.run("clients", h2, run_id="r2", client=client)["qa_report"]

    assert report["non_regression"]["has_baseline"] is True
    assert report["drift"]["skipped"] is True
    assert "introuvable" in report["drift"]["reason"]
    json.dumps(report, allow_nan=False)

