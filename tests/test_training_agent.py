import pytest

from engine import storage
from engine.agents.data import agent as data_agent
from engine.agents.training import agent, ops
from engine.contract import ContractNotFound
from tests.fakes import FakeClient
from tests.test_training_ops import make_df

CONTRACT = """
dataset:
  name: clients
  file: clients.csv
  target: churn
  task: classification
  id_columns: [client_id]
  sensitive_features: [gender]
  metric_primary: f1
"""


class FakeTracker:
    def __init__(self):
        self.calls = []

    def log_run(self, **kw):
        self.calls.append(kw)
        return f"mlflow-{len(self.calls)}"


def prepare(client, df=None, contract=CONTRACT, name="clients"):
    """Dépose le brut + le contrat, passe l'Agent Data, renvoie le hash du dataset versionné."""
    df = make_df() if df is None else df
    storage.upload_bytes("raw", f"{name}/{name}.csv", df.to_csv(index=False).encode(), client=client)
    storage.upload_bytes("raw", f"{name}/contract.yaml", contract.encode(), client=client)
    return data_agent.run(name, client=client)["dataset_hash"]


def test_agent_writes_candidate_and_logs_to_mlflow():
    client, tracker = FakeClient(), FakeTracker()
    h = prepare(client)
    out = agent.run("clients", h, run_id="r1", client=client, tracker=tracker)

    assert storage.list_keys("models", "clients/candidates/", client=client) == [
        "clients/candidates/r1/metadata.json", "clients/candidates/r1/model.joblib"]
    meta = storage.get_json("models", "clients/candidates/r1/metadata.json", client=client)
    assert meta["dataset_hash"] == h and meta["seed"] == ops.SEED and meta["mlflow_run_id"] == "mlflow-1"
    assert isinstance(meta["author"], str) and meta["author"].strip() != ""
    assert meta["metrics"] == out["metrics"]
    assert len(tracker.calls) == 1 and tracker.calls[0]["params"]["seed"] == ops.SEED
    assert out["decision"]["agent"] == "training"


def test_two_identical_runs_give_same_metrics():
    client, tracker = FakeClient(), FakeTracker()
    h = prepare(client)
    a = agent.run("clients", h, run_id="a", client=client, tracker=tracker)["metrics"]
    b = agent.run("clients", h, run_id="b", client=client, tracker=tracker)["metrics"]
    assert a == b


def test_tampered_dataset_is_refused():
    client = FakeClient()
    h = prepare(client)
    storage.upload_bytes("datasets", storage.dataset_key("clients", h), b"x,y\n1,2\n", client=client)
    with pytest.raises(ops.TrainingError, match="hash"):
        agent.run("clients", h, client=client, tracker=FakeTracker())


def test_unknown_dataset_hash():
    client = FakeClient()
    prepare(client)
    with pytest.raises(ops.TrainingError, match="introuvable"):
        agent.run("clients", "sha256:" + "0" * 64, client=client, tracker=FakeTracker())


def test_missing_contract():
    with pytest.raises(ContractNotFound):
        agent.run("clients", "sha256:" + "0" * 64, client=FakeClient(), tracker=FakeTracker())


def test_agent_works_on_a_surprise_regression_dataset():
    import numpy as np
    import pandas as pd
    client = FakeClient()
    rng = np.random.default_rng(1)
    surface = rng.uniform(30, 200, 120)
    df = pd.DataFrame({"ref": range(120), "surface": surface,
                       "prix": 1000 * surface + rng.normal(0, 1000, 120)})
    contract = ("dataset: {name: maisons, file: maisons.csv, target: prix, task: regression, "
                "metric_primary: rmse, id_columns: [ref]}")
    h = prepare(client, df=df, contract=contract, name="maisons")
    out = agent.run("maisons", h, client=client, tracker=FakeTracker())
    assert out["metrics"]["r2"] > 0.9