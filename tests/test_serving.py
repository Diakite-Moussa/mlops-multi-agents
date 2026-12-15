"""Tests du service de prédiction générique FastAPI (classification, régression, schéma et santé)."""
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from engine import storage
from engine.agents.data import agent as data_agent
from engine.agents.qa import agent as qa_agent
from engine.agents.release import agent as release_agent
from engine.agents.training import agent as training_agent
from serving.app import create_app
from tests.fakes import FakeClient
from tests.test_release_agent import FakeBuilder, FakeDeployer
from tests.test_training_agent import FakeTracker, prepare
from tests.test_training_ops import make_df


def _train_and_release_classification(client: FakeClient) -> None:
    h = prepare(client, df=make_df(300))
    training_agent.run("clients", h, run_id="r1", client=client, tracker=FakeTracker())
    qa_agent.run("clients", h, run_id="r1", client=client)
    release_agent.run(
        "clients",
        "r1",
        approval=True,
        client=client,
        builder=FakeBuilder(),
        deployer=FakeDeployer(),
    )


def test_serving_loads_promoted_classification_model_and_predicts():
    client = FakeClient()
    _train_and_release_classification(client)

    with TestClient(create_app(dataset_name="clients", minio_client=client)) as tc:
        health = tc.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "dataset_name": "clients", "version": "v1", "run_id": "r1"}

        meta = tc.get("/metadata")
        assert meta.status_code == 200
        assert meta.json()["numeric_features"] == ["age"]
        assert meta.json()["categorical_features"] == ["gender", "city"]

        pred = tc.post("/predict", json={
            "records": [
                {"age": 25, "gender": "F", "city": "A"},
                {"age": None, "gender": None, "city": "INCONNUE"},  # imputation + catégorie jamais vue
            ]
        })
        assert pred.status_code == 200
        body = pred.json()
        assert body["count"] == 2 and len(body["predictions"]) == 2
        assert body["probabilities"] is not None and len(body["probabilities"]) == 2
        assert sum(body["probabilities"][0].values()) == pytest.approx(1.0, abs=1e-4)


def test_same_serving_code_works_on_surprise_regression_dataset():
    client = FakeClient()
    rng = np.random.default_rng(1)
    surface = rng.uniform(30, 200, 140)
    df = pd.DataFrame({
        "ref": range(140),
        "surface": surface,
        "prix": 1000 * surface + rng.normal(0, 500, 140),
    })
    contract = (
        "dataset: {name: maisons, file: maisons.csv, target: prix, task: regression, "
        "metric_primary: rmse, id_columns: [ref]}"
    )
    storage.upload_bytes("raw", "maisons/maisons.csv", df.to_csv(index=False).encode(), client=client)
    storage.upload_bytes("raw", "maisons/contract.yaml", contract.encode(), client=client)

    h = data_agent.run("maisons", client=client)["dataset_hash"]
    training_agent.run("maisons", h, run_id="r1", client=client, tracker=FakeTracker())
    qa_agent.run("maisons", h, run_id="r1", client=client)
    release_agent.run("maisons", "r1", approval=True, client=client, builder=FakeBuilder(), deployer=FakeDeployer())

    with TestClient(create_app(dataset_name="maisons", minio_client=client)) as tc:
        res = tc.post("/predict", json={"records": [{"surface": 100.0}]})
        assert res.status_code == 200
        body = res.json()
        assert body["probabilities"] is None
        assert body["predictions"][0] == pytest.approx(100_000.0, rel=0.05)


@pytest.mark.parametrize("bad_record,expected_word", [
    ({"age": 30, "gender": "F"}, "manquantes"),
    ({"age": 30, "gender": "F", "city": "A", "bonus": 1}, "inconnues"),
    ({"age": "trente", "gender": "F", "city": "A"}, "numérique"),
    ({"age": True, "gender": "F", "city": "A"}, "numérique"),
])
def test_serving_rejects_invalid_feature_schema_with_422(bad_record, expected_word):
    client = FakeClient()
    _train_and_release_classification(client)

    with TestClient(create_app(dataset_name="clients", minio_client=client)) as tc:
        res = tc.post("/predict", json={"records": [bad_record]})
        assert res.status_code == 422
        assert expected_word in res.json()["detail"]


def test_serving_returns_503_when_model_is_missing_for_k8s_probes():
    with TestClient(create_app(dataset_name="inexistant", minio_client=FakeClient())) as tc:
        assert tc.get("/health").status_code == 503
        assert tc.post("/predict", json={"records": [{"x": 1}]}).status_code == 503