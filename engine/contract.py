"""Contrat de dataset : ce qui rend le moteur générique.

Un dataset est déposé dans MinIO avec son contrat (raw/<nom>/contract.yaml). Le moteur lit
le contrat et n'a plus aucune valeur propre à un dataset en dur.

    dataset:
      name: clients
      file: clients.csv
      target: churn
      task: classification          # ou regression
      id_columns: [client_id]
      sensitive_features: [gender]  # optionnel
      metric_primary: f1
      gate_overrides: {}            # optionnel
"""
import re
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from engine import storage

CLASSIFICATION_METRICS = {"accuracy", "f1", "precision", "recall", "roc_auc"}
REGRESSION_METRICS = {"rmse", "mae", "r2"}
LOWER_IS_BETTER = {"rmse", "mae"}

# Seuils du quality gate qu'un contrat a le droit de surcharger (clé -> type attendu).
GATE_KEYS: dict[str, type] = {
    "min_primary_metric_delta": float,
    "min_primary_metric": float,
    "max_fairness_gap": float,
    "max_robustness_drop": float,
    "tests_must_pass": bool,
    "require_human_approval": bool,
}

CONTRACT_FILENAME = "contract.yaml"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")


class ContractError(ValueError):
    """Contrat invalide : le message est lisible par un humain."""


class ContractNotFound(ContractError):
    """Aucun contrat dans MinIO : l'Agent Data pourra en proposer un par inférence."""


class DatasetContract(BaseModel):
    model_config = ConfigDict(extra="forbid")   # une faute de frappe (« taget ») est refusée

    name: str
    file: str
    target: str = Field(min_length=1)
    task: Literal["classification", "regression"]
    id_columns: list[str] = Field(default_factory=list)
    sensitive_features: list[str] = Field(default_factory=list)
    metric_primary: str
    gate_overrides: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not _NAME_RE.match(v):
            raise ValueError("doit contenir seulement a-z, 0-9, _ ou - (il sert de chemin dans MinIO)")
        return v

    @field_validator("file")
    @classmethod
    def _file(cls, v: str) -> str:
        if "/" in v or "\\" in v or ".." in v or not v.lower().endswith(".csv"):
            raise ValueError("doit être un simple nom de fichier .csv (sans dossier)")
        return v

    @field_validator("id_columns", "sensitive_features")
    @classmethod
    def _no_duplicates(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("contient des doublons")
        return v

    @field_validator("gate_overrides")
    @classmethod
    def _gate(cls, v: dict[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        for key, value in v.items():
            if key not in GATE_KEYS:
                raise ValueError(f"seuil inconnu {key!r} (autorisés : {', '.join(GATE_KEYS)})")
            expected = GATE_KEYS[key]
            if value is None and key == "min_primary_metric":
                clean[key] = None
            elif expected is bool:
                if not isinstance(value, bool):
                    raise ValueError(f"{key} doit être true ou false")
                clean[key] = value
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{key} doit être un nombre")
                clean[key] = float(value)
        return clean

    @model_validator(mode="after")
    def _consistency(self) -> "DatasetContract":
        allowed = CLASSIFICATION_METRICS if self.task == "classification" else REGRESSION_METRICS
        if self.metric_primary not in allowed:
            raise ValueError(f"metric_primary {self.metric_primary!r} impossible pour une tâche de "
                             f"{self.task} (possibles : {', '.join(sorted(allowed))})")
        if self.target in self.id_columns:
            raise ValueError("la cible ne peut pas être dans id_columns")
        if self.target in self.sensitive_features:
            raise ValueError("la cible ne peut pas être dans sensitive_features")
        if set(self.id_columns) & set(self.sensitive_features):
            raise ValueError("une colonne ne peut pas être à la fois identifiant et sensible")
        return self

    @property
    def higher_is_better(self) -> bool:
        """Sens de la métrique principale (utile au quality gate : pour rmse, plus petit = mieux)."""
        return self.metric_primary not in LOWER_IS_BETTER


# --- lecture / écriture ---------------------------------------------------------

def _format_errors(error: ValidationError) -> str:
    lines = []
    for e in error.errors():
        field = ".".join(str(p) for p in e["loc"]) or "contrat"
        lines.append(f"champ « {field} » : {e['msg'].removeprefix('Value error, ')}")
    return "\n".join(lines)


def parse_contract(text: str) -> DatasetContract:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ContractError(f"YAML illisible : {e}") from e
    if not isinstance(data, dict) or "dataset" not in data:
        raise ContractError("le contrat doit commencer par la clé « dataset: »")
    if not isinstance(data["dataset"], dict):
        raise ContractError("« dataset » doit contenir des champs (name, file, target, ...)")
    try:
        return DatasetContract(**data["dataset"])
    except ValidationError as e:
        raise ContractError(_format_errors(e)) from e


def load_contract(path) -> DatasetContract:
    with open(path, encoding="utf-8") as f:
        return parse_contract(f.read())


def contract_to_yaml(contract: DatasetContract) -> str:
    return yaml.safe_dump({"dataset": contract.model_dump()}, sort_keys=False, allow_unicode=True)


def load_contract_from_storage(name: str, client=None) -> DatasetContract:
    key = storage.raw_key(name, CONTRACT_FILENAME)
    if not storage.exists("raw", key, client=client):
        raise ContractNotFound(f"aucun contrat dans s3://raw/{key}")
    return parse_contract(storage.download_bytes("raw", key, client=client).decode("utf-8"))


def validate_against_columns(contract: DatasetContract, columns: list[str]) -> None:
    """Vérifie que les colonnes citées par le contrat existent dans le CSV."""
    wanted = [contract.target, *contract.id_columns, *contract.sensitive_features]
    missing = [c for c in wanted if c not in columns]
    if missing:
        raise ContractError("colonnes du contrat absentes du CSV : " + ", ".join(missing))
