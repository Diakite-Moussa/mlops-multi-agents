"""Quality Gate déclaratif : seuils par défaut (contracts/gate.yaml) + surcharges contrat."""
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from engine.contract import ContractError, DatasetContract

DEFAULT_GATE_PATH = Path("contracts/gate.yaml")


class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_primary_metric_delta: float = -0.02
    min_primary_metric: float | None = None
    max_fairness_gap: float = 0.10
    max_robustness_drop: float = 0.05
    tests_must_pass: bool = True
    require_human_approval: bool = True


def load_gate_config(path: str | Path = DEFAULT_GATE_PATH) -> GateConfig:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or not isinstance(data.get("gate"), dict):
        raise ContractError("le fichier gate.yaml doit contenir la clé racine « gate: »")
    try:
        return GateConfig(**data["gate"])
    except ValidationError as e:
        raise ContractError(f"gate.yaml invalide : {e}") from e


def resolve_thresholds(base: GateConfig, contract: DatasetContract) -> GateConfig:
    """Applique les gate_overrides du contrat par-dessus la config par défaut."""
    merged: dict[str, Any] = base.model_dump()
    merged.update(contract.gate_overrides)
    return GateConfig(**merged)


def evaluate_gate(
    qa_report: dict,
    contract: DatasetContract,
    gate_config: GateConfig | None = None,
    tests_passed: bool = True,
) -> dict:
    """Évalue de façon 100 % déterministe si le candidat passe le Quality Gate."""
    cfg = resolve_thresholds(gate_config or load_gate_config(), contract)
    checks: list[dict[str, Any]] = []

    # 1. Tests unitaires / pipeline
    if cfg.tests_must_pass:
        checks.append({
            "name": "tests_must_pass",
            "passed": bool(tests_passed),
            "value": bool(tests_passed),
            "threshold": True,
            "detail": "tests réussis" if tests_passed else "échec des tests requis par le gate",
        })

    # 2. Non-régression vs production
    nr = qa_report["non_regression"]
    if nr["has_baseline"]:
        delta = nr["delta_relative"]
        ok = delta is not None and delta >= cfg.min_primary_metric_delta
        checks.append({
            "name": "non_regression",
            "passed": ok,
            "value": delta,
            "threshold": cfg.min_primary_metric_delta,
            "detail": f"delta_relative={delta} (seuil >= {cfg.min_primary_metric_delta})",
        })
    else:
        checks.append({
            "name": "non_regression",
            "passed": True,
            "value": nr["candidate_value"],
            "threshold": None,
            "detail": "aucun modèle en production : candidat retenu comme baseline",
        })

    # 3. Seuil absolu optionnel sur la métrique principale
    if cfg.min_primary_metric is not None:
        val = nr["candidate_value"]
        ok = val >= cfg.min_primary_metric if contract.higher_is_better else val <= cfg.min_primary_metric
        op = ">=" if contract.higher_is_better else "<="
        checks.append({
            "name": "min_primary_metric",
            "passed": ok,
            "value": val,
            "threshold": cfg.min_primary_metric,
            "detail": f"{contract.metric_primary}={val} (attendu {op} {cfg.min_primary_metric})",
        })

    # 4. Robustesse au bruit
    rob = qa_report["robustness"]
    if not rob.get("skipped"):
        drop = rob["drop_relative"]
        ok = drop is not None and drop <= cfg.max_robustness_drop
        checks.append({
            "name": "robustness",
            "passed": ok,
            "value": drop,
            "threshold": cfg.max_robustness_drop,
            "detail": f"drop_relative={drop} (seuil <= {cfg.max_robustness_drop})",
        })

    # 5. Équité (Fairlearn, si applicable)
    fair = qa_report["fairness"]
    if not fair.get("skipped") and fair.get("gap") is not None:
        gap = fair["gap"]
        ok = gap <= cfg.max_fairness_gap
        checks.append({
            "name": "fairness",
            "passed": ok,
            "value": gap,
            "threshold": cfg.max_fairness_gap,
            "detail": f"gap={gap} (seuil <= {cfg.max_fairness_gap})",
        })

    failed = [c for c in checks if not c["passed"]]
    return {
        "passed": len(failed) == 0,
        "requires_human_approval": cfg.require_human_approval,
        "thresholds": cfg.model_dump(),
        "checks": checks,
        "reasons": [f"{c['name']}: {c['detail']}" for c in failed],
    }