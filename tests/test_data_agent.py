import pandas as pd
import pytest

from engine import storage
from engine.agents.data import agent, ops
from engine.contract import ContractNotFound
from tests.fakes import FakeClient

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


def make_df(n=40):
    return pd.DataFrame({"client_id": range(n), "gender": ["F", "M"] * (n // 2),
                         "age": [20 + i % 30 for i in range(n)], "churn": [i % 2 for i in range(n)]})


def deposit(client, df, contract=CONTRACT, name="clients", filename="clients.csv"):
    storage.upload_bytes("raw", f"{name}/{filename}", df.to_csv(index=False).encode(), client=client)
    storage.upload_bytes("raw", f"{name}/contract.yaml", contract.encode(), client=client)


def test_agent_versions_then_reuses():
    client = FakeClient()
    deposit(client, make_df())

    first = agent.run("clients", client=client)
    assert not first["reused"]
    keys = storage.list_keys("datasets", "clients/", client=client)
    assert len(keys) == 2
    assert any(k.endswith("/clean.csv") for k in keys) and any(k.endswith("/quality_report.json") for k in keys)

    report = storage.get_json("datasets", keys[0] if keys[0].endswith(".json") else keys[1], client=client)
    assert report["clean_hash"] == first["dataset_hash"] and report["before_cleaning"]["rows"] == 40

    second = agent.run("clients", client=client)          # mêmes données : rien de nouveau
    assert second["reused"] and second["dataset_hash"] == first["dataset_hash"]
    assert len(storage.list_keys("datasets", "clients/", client=client)) == 2


def test_agent_records_a_decision():
    client = FakeClient()
    deposit(client, make_df())
    d = agent.run("clients", client=client)["decision"]
    assert d["agent"] == "data" and d["action"] == "create_dataset" and d["outputs"]["dataset_hash"]


def test_agent_rejects_unusable_data():
    client = FakeClient()
    df = make_df()
    df["churn"] = 1
    deposit(client, df)
    with pytest.raises(ops.DataError):
        agent.run("clients", client=client)
    assert storage.list_keys("datasets", client=client) == []      # rien n'a été publié


def test_agent_missing_raw_file():
    client = FakeClient()
    storage.upload_bytes("raw", "clients/contract.yaml", CONTRACT.encode(), client=client)
    with pytest.raises(ops.DataError, match="introuvable"):
        agent.run("clients", client=client)


def test_agent_missing_contract():
    with pytest.raises(ContractNotFound):
        agent.run("clients", client=FakeClient())


def test_agent_works_on_a_surprise_dataset():
    client = FakeClient()
    contract = ("dataset: {name: maisons, file: maisons.csv, target: prix, task: regression, "
                "metric_primary: rmse, id_columns: [ref]}")
    df = pd.DataFrame({"ref": range(30), "surface": [50 + i for i in range(30)],
                       "prix": [100_000 + 1_000 * i for i in range(30)]})
    deposit(client, df, contract=contract, name="maisons", filename="maisons.csv")
    assert agent.run("maisons", client=client)["dataset_hash"].startswith("sha256:")