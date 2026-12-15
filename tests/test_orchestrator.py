from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
import pytest

from engine import storage
from engine.orchestrator import build_graph, decide, get_run, list_runs, resume_pipeline, run_pipeline
from tests.fakes import FakeClient
from tests.test_llm import FakeProvider
from tests.test_training_agent import CONTRACT, FakeTracker
from tests.test_training_ops import make_df


def _deposit(client: FakeClient, df=None, contract=CONTRACT, name="clients"):
    df = make_df(400) if df is None else df
    storage.upload_bytes("raw", f"{name}/{name}.csv", df.to_csv(index=False).encode(), client=client)
    storage.upload_bytes("raw", f"{name}/contract.yaml", contract.encode(), client=client)


def test_nominal_pipeline_interrupts_then_approves_and_rejects():
    client, tracker = FakeClient(), FakeTracker()
    _deposit(client)
    notifs = []
    app = build_graph(
        MemorySaver(),
        client=client,
        tracker=tracker,
        llm_provider=FakeProvider("OK pour déploiement."),
        notifier=lambda *args: notifs.append(args) or {"sent": False, "channel": "test"},
    )
    cfg = {"configurable": {"thread_id": "run-1"}}
    paused = app.invoke({"run_id": "run-1", "dataset_name": "clients", "decisions": [], "status": "running"}, cfg)

    assert "__interrupt__" in paused
    assert paused["status"] == "awaiting_approval"
    assert paused["gate_decision"]["passed"] is True
    assert [d["agent"] for d in paused["decisions"]] == ["data", "training", "qa", "quality_gate"]
    gate_entry = paused["decisions"][-1]
    assert gate_entry["why"] == "gate validé : approbation humaine requise"
    assert gate_entry["outputs"]["llm_summary"] == "OK pour déploiement."
    assert isinstance(gate_entry["outputs"]["llm_duration_s"], float)
    assert gate_entry["outputs"]["llm_duration_s"] >= 0
    assert all(isinstance(d["duration_s"], float) and d["duration_s"] > 0 for d in paused["decisions"])
    assert notifs == []

    approved = app.invoke(Command(resume={"approved": True, "comment": "LGTM"}), cfg)
    assert approved["status"] == "approved"
    assert approved["approval"] is True
    assert approved["decisions"][-1]["agent"] == "human"
    assert approved["decisions"][-1]["duration_s"] is None


def test_pipeline_stops_at_gate_when_model_fails_fairness():
    client = FakeClient()
    contract = CONTRACT.replace("metric_primary: f1", "metric_primary: f1\n  gate_overrides:\n    max_fairness_gap: 0.0")
    _deposit(client, contract=contract)
    app = build_graph(MemorySaver(), client=client, tracker=FakeTracker(), llm_provider=FakeProvider())

    out = app.invoke(
        {"run_id": "run-bias", "dataset_name": "clients", "decisions": [], "status": "running"},
        {"configurable": {"thread_id": "run-bias"}},
    )
    assert "__interrupt__" not in out
    assert out["status"] == "rejected_by_gate"
    assert out["gate_decision"]["passed"] is False


def test_pipeline_fails_and_notifies_on_corrupted_data():
    client = FakeClient()
    df = make_df(100)
    df["churn"] = 1  # une seule classe -> DataError
    _deposit(client, df=df)
    notifs = []
    app = build_graph(
        MemorySaver(),
        client=client,
        tracker=FakeTracker(),
        notifier=lambda r, d, e: notifs.append((r, d, e)) or {"sent": True, "channel": "webhook"},
    )

    out = app.invoke(
        {"run_id": "run-bad", "dataset_name": "clients", "decisions": [], "status": "running"},
        {"configurable": {"thread_id": "run-bad"}},
    )
    assert out["status"] == "failed"
    assert len(notifs) == 1 and notifs[0][0] == "run-bad"
    assert [d["agent"] for d in out["decisions"]] == ["data", "notifier"]
    assert all(isinstance(d["duration_s"], float) and d["duration_s"] >= 0 for d in out["decisions"])


def test_sqlite_persistence_resumes_across_invocations(tmp_path):
    client, tracker = FakeClient(), FakeTracker()
    _deposit(client)
    db = tmp_path / "checkpoints.db"

    paused = run_pipeline(
        "clients",
        run_id="run-sqlite",
        db_path=db,
        client=client,
        tracker=tracker,
        llm_provider=FakeProvider("Résumé SQLite."),
    )
    assert "__interrupt__" in paused and db.exists()

    resumed = resume_pipeline(
        "run-sqlite",
        approved=False,
        comment="refusé en revue",
        db_path=db,
        client=client,
        tracker=tracker,
        llm_provider=FakeProvider("Résumé SQLite."),
    )
    assert resumed["status"] == "rejected_by_human"
    assert resumed["approval"] is False

def test_resume_unknown_run_id_raises(tmp_path):
    with pytest.raises(ValueError, match="aucun run en attente"):
        resume_pipeline("inconnu", approved=True, db_path=tmp_path / "checkpoints.db")


def test_api_list_get_and_decide(tmp_path):
    client, tracker = FakeClient(), FakeTracker()
    _deposit(client)
    db = tmp_path / "checkpoints.db"

    assert list_runs(db_path=db) == []
    with pytest.raises(ValueError, match="introuvable"):
        get_run("inexistant", db_path=db)

    run_pipeline(
        "clients",
        run_id="run-api",
        db_path=db,
        client=client,
        tracker=tracker,
        llm_provider=FakeProvider("Synthèse API."),
    )
    runs = list_runs(db_path=db)
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run-api"
    assert runs[0]["awaiting_approval"] is True

    detail = get_run("run-api", db_path=db)
    assert detail["status"] == "awaiting_approval"
    assert detail["qa_summary"]["summary"] == "Synthèse API."

    updated = decide(
        "run-api",
        approved=True,
        comment="Validé via API",
        db_path=db,
        client=client,
        tracker=tracker,
        llm_provider=FakeProvider("Synthèse API."),
    )
    assert updated["status"] == "approved"
    assert updated["awaiting_approval"] is False
    assert updated["approval"] is True
    assert updated["approval_comment"] == "Validé via API"


def test_pipeline_blocks_when_tests_failed():
    client = FakeClient()
    _deposit(client)
    app = build_graph(
        MemorySaver(),
        client=client,
        tracker=FakeTracker(),
        llm_provider=FakeProvider(),
        tests_passed=False,
    )
    out = app.invoke(
        {"run_id": "run-tests-ko", "dataset_name": "clients", "decisions": [], "status": "running"},
        {"configurable": {"thread_id": "run-tests-ko"}},
    )
    assert out["status"] == "rejected_by_gate"
    assert out["gate_decision"]["passed"] is False
    assert any("tests_must_pass" in r for r in out["gate_decision"]["reasons"])


def test_pipeline_chains_approval_to_release_when_enabled(tmp_path):
    client, tracker = FakeClient(), FakeTracker()
    _deposit(client)
    db = tmp_path / "checkpoints.db"
    released = []

    def fake_release(dataset_name, run_id, *, approval=None, client=None):
        assert approval is True
        released.append((dataset_name, run_id))
        return {
            "status": "deployed",
            "version": "v1",
            "release_report_uri": f"s3://reports/{dataset_name}/{run_id}/release_report.json",
            "release_report": {"status": "deployed", "version": "v1"},
            "decision": {
                "agent": "release",
                "action": "deploy_model",
                "why": "modèle v1 déployé",
                "inputs": {"approval": True},
                "outputs": {"version": "v1"},
            },
        }

    run_pipeline("clients", run_id="run-e2e", db_path=db, client=client, tracker=tracker, llm_provider=FakeProvider())
    final = decide("run-e2e", approved=True, comment="Go prod", db_path=db, release_runner=fake_release)
    assert released == [("clients", "run-e2e")]
    assert final["status"] == "deployed"
    assert final["release_version"] == "v1"
    assert [d["agent"] for d in final["decisions"]] == ["data", "training", "qa", "quality_gate", "human", "release"]


def test_pipeline_notifies_when_release_rolls_back(tmp_path):
    client, tracker = FakeClient(), FakeTracker()
    _deposit(client)
    db = tmp_path / "checkpoints.db"
    notifs = []

    def fake_rollback(dataset_name, run_id, *, approval=None, client=None):
        return {
            "status": "rolled_back",
            "version": "v2",
            "release_report_uri": f"s3://reports/{dataset_name}/{run_id}/release_report.json",
            "release_report": {"status": "rolled_back", "rollback_reason": "readinessProbe timeout"},
            "decision": {
                "agent": "release",
                "action": "rollback_model",
                "why": "rollback automatique effectué",
                "inputs": {"approval": True},
                "outputs": {"status": "rolled_back"},
            },
        }

    run_pipeline("clients", run_id="run-rb", db_path=db, client=client, tracker=tracker, llm_provider=FakeProvider())
    final = decide(
        "run-rb",
        approved=True,
        db_path=db,
        release_runner=fake_rollback,
        notifier=lambda *args: notifs.append(args) or {"sent": True, "channel": "test"},
    )
    assert final["status"] == "failed"
    assert "readinessProbe timeout" in final["error"]
    assert len(notifs) == 1
    assert [d["agent"] for d in final["decisions"]] == ["data", "training", "qa", "quality_gate", "human", "release", "notifier"]
