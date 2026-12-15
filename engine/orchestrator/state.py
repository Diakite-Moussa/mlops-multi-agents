"""État partagé LangGraph et utilitaire de journalisation."""
import operator
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict


class PipelineState(TypedDict, total=False):
    run_id: str
    dataset_name: str
    dataset_hash: str | None
    mlflow_run_id: str | None
    model_uri: str | None
    qa_report_uri: str | None
    metrics: dict[str, float] | None
    qa_report: dict[str, Any] | None
    gate_decision: dict[str, Any] | None
    qa_summary: dict[str, Any] | None
    approval: bool | None
    approval_comment: str | None
    decisions: Annotated[list[dict[str, Any]], operator.add]
    status: str
    error: str | None
    notification: dict[str, Any] | None
    release_version: str | None
    release_status: str | None
    release_report_uri: str | None
    release_report: dict[str, Any] | None


def make_decision(
    agent: str,
    action: str,
    why: str,
    inputs: dict[str, Any] | None = None,
    outputs: dict[str, Any] | None = None,
    duration_s: float | None = None,
) -> dict[str, Any]:
    return {
        "agent": agent,
        "ts": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "why": why,
        "inputs": inputs or {},
        "outputs": outputs or {},
        "duration_s": duration_s,
    }