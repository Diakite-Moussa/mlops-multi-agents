"""Tests de l'IHM Workflow Studio (suivi temps réel agent-par-agent, approbation, rejet et API)."""
from fastapi.testclient import TestClient
import pytest

from engine import storage
from engine.orchestrator import get_run, run_pipeline
from tests.fakes import FakeClient
from tests.test_llm import FakeProvider
from tests.test_training_agent import CONTRACT, FakeTracker
from tests.test_training_ops import make_df
from ui.app import compute_agent_statuses, create_app


def _deposit(client: FakeClient, name: str = "clients") -> None:
    df = make_df(320)
    storage.upload_bytes("raw", f"{name}/{name}.csv", df.to_csv(index=False).encode(), client=client)
    storage.upload_bytes("raw", f"{name}/contract.yaml", CONTRACT.encode(), client=client)


def _make_test_env(tmp_path):
    db = tmp_path / "ui.db"
    client, tracker, llm = FakeClient(), FakeTracker(), FakeProvider("Synthèse pour l'IHM.")
    _deposit(client)
    g_kwargs = {"client": client, "tracker": tracker, "llm_provider": llm}
    app = create_app(
        db_path=db,
        mlflow_url="http://mlflow.local:5000",
        graph_kwargs=g_kwargs,
        background_runs=False,
    )
    return db, g_kwargs, TestClient(app)


@pytest.mark.parametrize("run_status,expected_running", [
    ("running", "data"),
    ("data_done", "training"),
    ("training_done", "qa"),
    ("qa_done", "quality_gate"),
])
def test_realtime_intermediate_agent_statuses(run_status, expected_running):
    done_before = {
        "running": [],
        "data_done": ["data"],
        "training_done": ["data", "training"],
        "qa_done": ["data", "training", "qa"],
    }[run_status]
    fake_run = {
        "run_id": "live-1",
        "status": run_status,
        "decisions": [{"agent": a, "action": "ok", "why": "ok", "duration_s": 0.1} for a in done_before],
    }
    states = {s["key"]: s["state"] for s in compute_agent_statuses(fake_run)}
    assert states[expected_running] == "running"
    for a in done_before:
        assert states[a] == "done"


def test_ui_empty_state_renders_cleanly(tmp_path):
    tc = TestClient(create_app(db_path=tmp_path / "vide.db", mlflow_url="http://mlflow.local:5000"))
    res = tc.get("/")
    assert res.status_code == 200
    assert "Aucune exécution enregistrée" in res.text
    assert "http://mlflow.local:5000" in res.text
    assert tc.get("/api/runs").json()["runs"] == []


def test_ui_displays_paused_run_metrics_decisions_and_buttons(tmp_path):
    db, g_kwargs, tc = _make_test_env(tmp_path)
    run_pipeline("clients", run_id="run-ui-1", db_path=db, **g_kwargs)

    page = tc.get("/runs/run-ui-1")
    assert page.status_code == 200
    html = page.text
    assert "run-ui-1" in html and "clients" in html
    assert "Synthèse pour l&#39;IHM." in html or "Synthèse pour l'IHM." in html
    assert 'value="approve"' in html and 'value="reject"' in html
    assert "mlflow-1" in html

    detail = tc.get("/api/runs/run-ui-1").json()
    states = {s["key"]: s["state"] for s in detail["agent_statuses"]}
    assert states == {
        "data": "done",
        "training": "done",
        "qa": "done",
        "quality_gate": "done",
        "human": "waiting",
        "release": "pending",
    }


def test_ui_approve_and_reject_forms_resume_langgraph(tmp_path):
    db, g_kwargs, tc = _make_test_env(tmp_path)
    run_pipeline("clients", run_id="run-ok", db_path=db, **g_kwargs)
    run_pipeline("clients", run_id="run-ko", db_path=db, **g_kwargs)

    r_ok = tc.post("/runs/run-ok/decide", data={"decision": "approve", "comment": "Validé en revue"})
    assert r_ok.status_code == 200
    saved_ok = get_run("run-ok", db_path=db)
    assert saved_ok["status"] == "approved" and saved_ok["approval"] is True
    states_ok = {s["key"]: s["state"] for s in compute_agent_statuses(saved_ok)}
    assert states_ok["human"] == "done" and states_ok["release"] == "ready"

    r_ko = tc.post("/runs/run-ko/decide", data={"decision": "reject", "comment": "Risque métier"})
    assert r_ko.status_code == 200
    saved_ko = get_run("run-ko", db_path=db)
    assert saved_ko["status"] == "rejected_by_human" and saved_ko["approval"] is False
    states_ko = {s["key"]: s["state"] for s in compute_agent_statuses(saved_ko)}
    assert states_ko["human"] == "rejected" and states_ko["release"] == "skipped"


def test_ui_trigger_endpoints_and_api_errors(tmp_path):
    _db, _g_kwargs, tc = _make_test_env(tmp_path)

    trig = tc.post("/api/runs/trigger", json={"dataset": "clients"})
    assert trig.status_code == 200
    rid = trig.json()["run_id"]

    assert tc.post(f"/api/runs/{rid}/decide", json={"approved": True, "comment": "API"}).status_code == 200
    assert tc.post(f"/api/runs/{rid}/decide", json={"approved": False}).status_code == 400
    assert tc.get("/api/runs/inexistant").status_code == 404