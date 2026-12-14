from pathlib import Path

import pytest

from engine import storage
from engine.contract import (ContractError, ContractNotFound, contract_to_yaml, load_contract,
                             load_contract_from_storage, parse_contract, validate_against_columns)
from tests.fakes import FakeClient

CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "contracts"

VALID = """
dataset:
  name: clients
  file: clients.csv
  target: churn
  task: classification
  id_columns: [client_id]
  sensitive_features: [gender]
  metric_primary: f1
  gate_overrides: {}
"""


def with_change(**changes):
    """Contrat valide dont on remplace quelques champs (dictionnaire -> YAML)."""
    import yaml
    data = yaml.safe_load(VALID)["dataset"]
    data.update(changes)
    return yaml.safe_dump({"dataset": data})


def error_of(text):
    with pytest.raises(ContractError) as e:
        parse_contract(text)
    return str(e.value)


# --- contrat valide ----------------------------------------------------------------

def test_valid_contract():
    c = parse_contract(VALID)
    assert (c.name, c.target, c.task, c.metric_primary) == ("clients", "churn", "classification", "f1")
    assert c.id_columns == ["client_id"] and c.sensitive_features == ["gender"]
    assert c.higher_is_better


def test_optional_fields_default_to_empty():
    c = parse_contract("dataset: {name: d, file: d.csv, target: y, task: regression, metric_primary: rmse}")
    assert c.id_columns == [] and c.sensitive_features == [] and c.gate_overrides == {}
    assert not c.higher_is_better       # rmse : plus petit = mieux


def test_yaml_roundtrip():
    c = parse_contract(VALID)
    assert parse_contract(contract_to_yaml(c)) == c


@pytest.mark.parametrize(
    "path",
    [p for p in sorted(CONTRACTS_DIR.glob("*.yaml")) if p.name != "gate.yaml"],
    ids=lambda p: p.name,
)
def test_every_contract_in_repo_is_valid(path):
    assert load_contract(path).name


# --- contrats invalides ---------------------------------------------------------------

def test_typo_in_field_name_is_rejected():
    assert "taget" in error_of(VALID.replace("target:", "taget:"))


def test_missing_required_field():
    msg = error_of("dataset: {name: d, file: d.csv, task: regression, metric_primary: rmse}")
    assert "target" in msg


def test_bad_task():
    assert "task" in error_of(with_change(task="clustering"))


@pytest.mark.parametrize("bad", ["Clients", "mes clients", "a/b", "", "-x", "x" * 80])
def test_bad_name(bad):
    assert "name" in error_of(with_change(name=bad))


@pytest.mark.parametrize("bad", ["data/clients.csv", "..\\x.csv", "clients.xlsx", "clients"])
def test_bad_file(bad):
    assert "file" in error_of(with_change(file=bad))


def test_metric_must_match_task():
    assert "rmse" in error_of(with_change(metric_primary="rmse"))
    assert "f1" in error_of(with_change(task="regression", metric_primary="f1"))


def test_target_cannot_be_id_or_sensitive():
    assert "id_columns" in error_of(with_change(id_columns=["churn"]))
    assert "sensitive_features" in error_of(with_change(sensitive_features=["churn"]))


def test_duplicates_and_overlap():
    assert "doublons" in error_of(with_change(id_columns=["a", "a"]))
    assert "identifiant et sensible" in error_of(with_change(id_columns=["g"], sensitive_features=["g"]))


# --- surcharges du quality gate ------------------------------------------------------------

def test_gate_overrides_are_normalised():
    c = parse_contract(with_change(gate_overrides={"max_fairness_gap": 0.3, "min_primary_metric": None,
                                                   "require_human_approval": True, "max_robustness_drop": 1}))
    assert c.gate_overrides == {"max_fairness_gap": 0.3, "min_primary_metric": None,
                                "require_human_approval": True, "max_robustness_drop": 1.0}


@pytest.mark.parametrize("overrides", [
    {"max_fairnes_gap": 0.3},               # faute de frappe
    {"max_fairness_gap": "0.3"},            # texte au lieu d'un nombre
    {"max_fairness_gap": True},             # booléen au lieu d'un nombre
    {"max_fairness_gap": None},             # null autorisé seulement pour min_primary_metric
    {"require_human_approval": "oui"},      # texte au lieu d'un booléen
])
def test_bad_gate_overrides(overrides):
    assert "gate_overrides" in error_of(with_change(gate_overrides=overrides))


# --- fichier YAML --------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["", "- a\n- b", "name: x", "dataset: texte", "dataset: [1, 2]"])
def test_wrong_structure(text):
    assert "dataset" in error_of(text)


def test_unreadable_yaml():
    assert "YAML" in error_of("dataset: {name: [")


def test_load_contract_from_file(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text(VALID, encoding="utf-8")
    assert load_contract(f).name == "clients"


# --- contrat vs colonnes du CSV ---------------------------------------------------------------

def test_validate_against_columns():
    c = parse_contract(VALID)
    validate_against_columns(c, ["client_id", "gender", "churn", "age"])
    with pytest.raises(ContractError, match="gender"):
        validate_against_columns(c, ["client_id", "churn"])


# --- lecture dans MinIO -----------------------------------------------------------------------

def test_load_contract_from_storage():
    client = FakeClient()
    storage.upload_bytes("raw", "clients/contract.yaml", VALID.encode("utf-8"), client=client)
    assert load_contract_from_storage("clients", client=client).target == "churn"


def test_missing_contract_is_a_distinct_error():
    with pytest.raises(ContractNotFound):          # l'Agent Data (S1) l'attrapera pour inférer
        load_contract_from_storage("clients", client=FakeClient())
    assert issubclass(ContractNotFound, ContractError)
