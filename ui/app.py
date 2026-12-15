"""IHM Studio minimaliste : suivi temps réel agent-par-agent et approbation humaine (S7).

Lancement : uvicorn ui.app:app --reload --port 8501
"""
import os
from pathlib import Path
import threading
from typing import Any, Callable
from urllib.parse import parse_qs, quote
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel

from engine.orchestrator import decide, get_run, list_runs, run_pipeline

UI_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = UI_DIR / "templates"
CONTRACTS_DIR = UI_DIR.parent / "contracts"

PIPELINE_STAGES = [
    ("data", "Agent Data", "Agent", "Contrôle qualité, nettoyage & hash SHA-256"),
    ("training", "Agent Training", "Agent", "Pipeline scikit-learn & suivi MLflow"),
    ("qa", "Agent QA", "Agent", "Non-régression, bruit, Fairlearn & Evidently"),
    ("quality_gate", "Quality Gate", "Gate", "Règles déclaratives YAML & synthèse QA"),
    ("human", "Human Approval", "Approval", "Validation humaine avant production"),
    ("release", "Agent Release", "Release", "Promotion MinIO & déploiement Kubernetes"),
]

ACTIVE_STATUSES = {"running", "data_done", "training_done", "qa_done"}


class DecisionPayload(BaseModel):
    approved: bool
    comment: str = ""


class TriggerPayload(BaseModel):
    dataset: str


def discover_datasets(contracts_dir: Path = CONTRACTS_DIR) -> list[str]:
    if not contracts_dir.is_dir():
        return []
    ignored = {"gate.yaml", "example.yaml"}
    return sorted(p.stem for p in contracts_dir.glob("*.yaml") if p.name not in ignored)


def compute_agent_statuses(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Déduit l'état temps réel de chaque nœud du graphe (pending, running, waiting, done...)."""
    by_agent = {d["agent"]: d for d in run.get("decisions", [])}
    run_status = run.get("status", "running")
    awaiting = bool(run.get("awaiting_approval")) or run_status == "awaiting_approval"
    stopped = run_status in ("failed", "rejected_by_gate", "rejected_by_human")

    # Détermine quel agent est en train de tourner en direct selon le dernier checkpoint SQLite
    currently_running = {
        "running": "data",
        "data_done": "training",
        "training_done": "qa",
        "qa_done": "quality_gate",
    }.get(run_status)

    stages: list[dict[str, Any]] = []
    for key, label, role, default_desc in PIPELINE_STAGES:
        entry = by_agent.get(key)
        duration = entry.get("duration_s") if entry else None

        if key in ("data", "training", "qa"):
            if entry:
                state = "failed" if entry.get("action") == "fail" else "done"
            elif currently_running == key:
                state = "running"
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
            elif currently_running == "quality_gate":
                state = "running"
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
            "role": role,
            "subtitle": entry.get("why") if entry and entry.get("why") else default_desc,
            "state": state,
            "duration_s": duration,
            "ts": entry.get("ts") if entry else None,
            "action": entry.get("action") if entry else None,
            "why": entry.get("why") if entry else None,
            "inputs": entry.get("inputs", {}) if entry else {},
            "outputs": entry.get("outputs", {}) if entry else {},
        })
    return stages


def create_app(
    db_path: str | Path | None = None,
    mlflow_url: str | None = None,
    contracts_dir: Path = CONTRACTS_DIR,
    pipeline_runner: Callable[..., dict[str, Any]] | None = None,
    graph_kwargs: dict[str, Any] | None = None,
    background_runs: bool = True,
) -> FastAPI:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    extra_kwargs = dict(graph_kwargs or {})
    runner = pipeline_runner or run_pipeline
    inflight: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()

    def _mlflow_base() -> str:
        return (mlflow_url or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")).rstrip("/")

    def _merged_runs() -> list[dict[str, Any]]:
        persisted = list_runs(db_path=db_path)
        seen = {r["run_id"] for r in persisted}
        with lock:
            pending = [dict(v) for rid, v in inflight.items() if rid not in seen]
        return pending + persisted

    def _resolve_run(run_id: str) -> dict[str, Any]:
        try:
            run = get_run(run_id, db_path=db_path)
            with lock:
                stub = inflight.get(run_id)
                if stub and stub.get("error") and run.get("status") in ACTIVE_STATUSES:
                    run = {**run, "status": "failed", "error": stub["error"]}
            return run
        except ValueError:
            with lock:
                if run_id in inflight:
                    return dict(inflight[run_id])
            raise

    def _start_run(dataset: str) -> str:
        if not background_runs:
            out = runner(dataset, db_path=db_path, **extra_kwargs)
            return out["run_id"]

        run_id = uuid.uuid4().hex[:12]
        stub = {
            "run_id": run_id,
            "dataset_name": dataset,
            "status": "running",
            "decisions": [],
            "awaiting_approval": False,
            "updated_at": None,
            "error": None,
        }
        with lock:
            inflight[run_id] = stub

        def _worker():
            try:
                runner(dataset, run_id=run_id, db_path=db_path, **extra_kwargs)
                with lock:
                    inflight.pop(run_id, None)
            except Exception as exc:
                with lock:
                    if run_id in inflight:
                        inflight[run_id] = {**inflight[run_id], "status": "failed", "error": str(exc)}

        threading.Thread(target=_worker, daemon=True).start()
        return run_id

    api = FastAPI(title="MLOps Multi-Agents — Workflow Studio")

    def _render_dashboard(selected_run_id: str | None = None, flash: str | None = None, error_msg: str | None = None):
        runs = _merged_runs()
        selected = None
        if selected_run_id:
            try:
                selected = _resolve_run(selected_run_id)
            except ValueError as exc:
                error_msg = error_msg or str(exc)
        elif runs:
            selected = _resolve_run(runs[0]["run_id"])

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
            rid = _start_run(dataset)
            return RedirectResponse(url=f"/runs/{rid}", status_code=303)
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
                url=f"/runs/{run_id}?error=" + quote("Action invalide"),
                status_code=303,
            )
        approved = action == "approve"
        try:
            decide(run_id, approved=approved, comment=comment, db_path=db_path, **extra_kwargs)
            verdict = "approuvé" if approved else "rejeté"
            return RedirectResponse(
                url=f"/runs/{run_id}?flash=" + quote(f"Run {run_id} {verdict}."),
                status_code=303,
            )
        except ValueError as exc:
            return RedirectResponse(url=f"/runs/{run_id}?error=" + quote(str(exc)), status_code=303)

    # --- API JSON temps réel -------------------------------------------------------------------

    @api.get("/api/runs")
    def api_list_runs():
        return {"runs": _merged_runs(), "mlflow_url": _mlflow_base()}

    @api.post("/api/runs/trigger")
    def api_trigger_run(payload: TriggerPayload):
        ds = payload.dataset.strip()
        if not ds:
            raise HTTPException(status_code=422, detail="Nom de dataset requis")
        rid = _start_run(ds)
        run = _resolve_run(rid)
        return {**run, "agent_statuses": compute_agent_statuses(run), "mlflow_url": _mlflow_base()}

    @api.get("/api/runs/{run_id}")
    def api_get_run(run_id: str):
        try:
            run = _resolve_run(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            **run,
            "is_active": run.get("status") in ACTIVE_STATUSES,
            "agent_statuses": compute_agent_statuses(run),
            "mlflow_url": _mlflow_base(),
        }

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


app = create_app(
    graph_kwargs={"enable_release": os.getenv("AUTO_RELEASE", "false").lower() in ("1", "true", "yes")}
)