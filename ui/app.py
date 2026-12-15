"""IHM Web de suivi des exécutions et d'approbation humaine (S7).

Lancement : uvicorn ui.app:app --reload --port 8501
"""
import os
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel

from engine.orchestrator import decide, get_run, list_runs, run_pipeline

UI_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = UI_DIR / "templates"
CONTRACTS_DIR = UI_DIR.parent / "contracts"

PIPELINE_STAGES = [
    ("data", "1. Agent Data"),
    ("training", "2. Agent Training"),
    ("qa", "3. Agent QA"),
    ("quality_gate", "4. Quality Gate"),
    ("human", "5. Approbation"),
    ("release", "6. Agent Release"),
]


class DecisionPayload(BaseModel):
    approved: bool
    comment: str = ""


def discover_datasets(contracts_dir: Path = CONTRACTS_DIR) -> list[str]:
    """Liste les contrats de datasets disponibles (hors gate.yaml et example.yaml)."""
    if not contracts_dir.is_dir():
        return []
    ignored = {"gate.yaml", "example.yaml"}
    return sorted(p.stem for p in contracts_dir.glob("*.yaml") if p.name not in ignored)


def compute_agent_statuses(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Déduit l'état visuel de chaque agent à partir du journal decisions et du statut global."""
    by_agent = {d["agent"]: d for d in run.get("decisions", [])}
    run_status = run.get("status", "running")
    awaiting = bool(run.get("awaiting_approval")) or run_status == "awaiting_approval"
    stopped = run_status in ("failed", "rejected_by_gate", "rejected_by_human")

    stages: list[dict[str, Any]] = []
    for key, label in PIPELINE_STAGES:
        entry = by_agent.get(key)
        duration = entry.get("duration_s") if entry else None

        if key in ("data", "training", "qa"):
            if entry:
                state = "failed" if entry.get("action") == "fail" else "done"
            else:
                state = "skipped" if stopped else "pending"

        elif key == "quality_gate":
            if entry:
                if entry.get("action") == "fail":
                    state = "failed"
                elif (run.get("gate_decision") or {}).get("passed") is False:
                    state = "rejected"
                else:
                    state = "done"
            else:
                state = "skipped" if run_status == "failed" else "pending"

        elif key == "human":
            if entry:
                state = "done" if entry.get("action") == "approve" else "rejected"
            elif awaiting:
                state = "waiting"
            elif run_status == "approved" and run.get("approval") is True:
                state = "done"
            elif run_status in ("failed", "rejected_by_gate"):
                state = "skipped"
            else:
                state = "pending"

        else:  # release
            if entry:
                if entry.get("action") == "deploy_model":
                    state = "done"
                elif entry.get("action") == "rollback_model":
                    state = "rejected"
                else:
                    state = "failed"
            elif run_status == "approved":
                state = "ready"
            elif stopped:
                state = "skipped"
            else:
                state = "pending"

        stages.append({
            "key": key,
            "label": label,
            "state": state,
            "duration_s": duration,
            "why": entry.get("why") if entry else None,
        })
    return stages


def create_app(
    db_path: str | Path | None = None,
    mlflow_url: str | None = None,
    contracts_dir: Path = CONTRACTS_DIR,
    pipeline_runner: Callable[..., dict[str, Any]] | None = None,
    graph_kwargs: dict[str, Any] | None = None,
) -> FastAPI:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    extra_kwargs = dict(graph_kwargs or {})
    runner = pipeline_runner or run_pipeline

    def _mlflow_base() -> str:
        return (mlflow_url or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")).rstrip("/")

    api = FastAPI(title="MLOps Multi-Agents — IHM de suivi et d'approbation")

    def _render_dashboard(selected_run_id: str | None = None, flash: str | None = None, error_msg: str | None = None):
        runs = list_runs(db_path=db_path)
        selected = None
        if selected_run_id:
            try:
                selected = get_run(selected_run_id, db_path=db_path)
            except ValueError as exc:
                error_msg = error_msg or str(exc)
        elif runs:
            selected = runs[0]

        stages = compute_agent_statuses(selected) if selected else []
        tpl = env.get_template("dashboard.html")
        html = tpl.render(
            runs=runs,
            selected=selected,
            stages=stages,
            datasets=discover_datasets(contracts_dir),
            mlflow_url=_mlflow_base(),
            flash=flash,
            error_msg=error_msg,
        )
        return HTMLResponse(html)

    # --- Pages HTML ----------------------------------------------------------------------------

    @api.get("/", response_class=HTMLResponse)
    def home(flash: str | None = None, error: str | None = None):
        return _render_dashboard(flash=flash, error_msg=error)

    @api.get("/runs/{run_id}", response_class=HTMLResponse)
    def view_run(run_id: str, flash: str | None = None, error: str | None = None):
        return _render_dashboard(selected_run_id=run_id, flash=flash, error_msg=error)

    @api.post("/runs/trigger")
    async def trigger_run(request: Request):
        raw = (await request.body()).decode("utf-8")
        form = parse_qs(raw)
        dataset = (form.get("dataset", [""])[0]).strip()
        if not dataset:
            return RedirectResponse(url="/?error=" + quote("Nom de dataset requis"), status_code=303)
        try:
            out = runner(dataset, db_path=db_path, **extra_kwargs)
            rid = out["run_id"]
            msg = quote(f"Pipeline exécuté pour « {dataset} » (run {rid})")
            return RedirectResponse(url=f"/runs/{rid}?flash={msg}", status_code=303)
        except Exception as exc:
            return RedirectResponse(url="/?error=" + quote(str(exc)), status_code=303)

    @api.post("/runs/{run_id}/decide")
    async def submit_decision(run_id: str, request: Request):
        raw = (await request.body()).decode("utf-8")
        form = parse_qs(raw)
        action = (form.get("decision", [""])[0]).strip().lower()
        comment = (form.get("comment", [""])[0]).strip()
        if action not in ("approve", "reject"):
            return RedirectResponse(
                url=f"/runs/{run_id}?error=" + quote("Action invalide (attendu approve ou reject)"),
                status_code=303,
            )
        approved = action == "approve"
        try:
            decide(run_id, approved=approved, comment=comment, db_path=db_path, **extra_kwargs)
            verdict = "approuvé" if approved else "rejeté"
            return RedirectResponse(
                url=f"/runs/{run_id}?flash=" + quote(f"Run {run_id} {verdict} avec succès."),
                status_code=303,
            )
        except ValueError as exc:
            return RedirectResponse(url=f"/runs/{run_id}?error=" + quote(str(exc)), status_code=303)

    # --- Endpoints JSON (API REST) -------------------------------------------------------------

    @api.get("/api/runs")
    def api_list_runs():
        return {"runs": list_runs(db_path=db_path), "mlflow_url": _mlflow_base()}

    @api.get("/api/runs/{run_id}")
    def api_get_run(run_id: str):
        try:
            run = get_run(run_id, db_path=db_path)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {**run, "agent_statuses": compute_agent_statuses(run), "mlflow_url": _mlflow_base()}

    @api.post("/api/runs/{run_id}/decide")
    def api_decide_run(run_id: str, payload: DecisionPayload):
        try:
            updated = decide(
                run_id,
                approved=payload.approved,
                comment=payload.comment,
                db_path=db_path,
                **extra_kwargs,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {**updated, "agent_statuses": compute_agent_statuses(updated)}

    return api


app = create_app()