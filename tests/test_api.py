"""Tests de l'API de consultation/approbation (utilisée par l'IHM) et de la CLI engine.run."""
import pytest

from engine import run as cli
from engine.orchestrator import decide, get_run, list_runs, run_pipeline
from tests.fakes import FakeClient
from tests.test_llm import FakeProvider
from tests.test_orchestrator import _deposit
from tests.test_training_agent import FakeTracker
from tests.test_training_ops import make_df


def _launch(db, run_id, client, df=None, **kwargs):
    _deposit(client, df=df)
    return run_pipeline("clients", run_id=run_id, db_path=db, client=client, tracker=FakeTracker(),
                        llm_provider=FakeProvider("Résumé de test."), **kwargs)


def test_list_runs_is_empty_when_no_database(tmp_path):
    assert list_runs(tmp_path / "absente.db") == []


def test_list_and_get_run_expose_a_paused_run(tmp_path):
    db, client = tmp_path / "c.db", FakeClient()
    _launch(db, "run-1", client)

    runs = list_runs(db)
    assert [r["run_id"] for r in runs] == ["run-1"]
    assert runs[0]["status"] == "awaiting_approval"
    assert runs[0]["awaiting_approval"] is True

    run = get_run("run-1", db)
    assert run["dataset_name"] == "clients"
    assert run["updated_at"] is not None
    assert "created_at" not in run
    assert run["gate_decision"]["passed"] is True
    assert [d["agent"] for d in run["decisions"]] == ["data", "training", "qa", "quality_gate"]


def test_get_run_unknown_raises(tmp_path):
    with pytest.raises(ValueError, match="introuvable"):
        get_run("inconnu", tmp_path / "absente.db")
    _launch(tmp_path / "c.db", "run-1", FakeClient())
    with pytest.raises(ValueError, match="introuvable"):
        get_run("inconnu", tmp_path / "c.db")


def test_list_runs_returns_most_recent_first(tmp_path):
    db, client = tmp_path / "c.db", FakeClient()
    _launch(db, "run-a", client)
    _launch(db, "run-b", client)
    assert [r["run_id"] for r in list_runs(db)] == ["run-b", "run-a"]


def test_decide_approves_and_a_second_decision_is_refused(tmp_path):
    db = tmp_path / "c.db"
    _launch(db, "run-1", FakeClient())

    run = decide("run-1", approved=True, comment="OK", db_path=db)
    assert run["status"] == "approved" and run["approval"] is True
    assert run["awaiting_approval"] is False
    assert run["decisions"][-1]["agent"] == "human"
    assert get_run("run-1", db)["status"] == "approved"

    with pytest.raises(ValueError, match="aucun run en attente"):
        decide("run-1", approved=False, db_path=db)


def test_decide_rejects(tmp_path):
    db = tmp_path / "c.db"
    _launch(db, "run-1", FakeClient())
    run = decide("run-1", approved=False, comment="trop risqué", db_path=db)
    assert run["status"] == "rejected_by_human" and run["approval"] is False
    assert run["approval_comment"] == "trop risqué"


def test_failed_run_is_listed_with_its_error(tmp_path):
    db = tmp_path / "c.db"
    df = make_df(100)
    df["churn"] = 1        # une seule classe : l'agent Data échoue
    _launch(db, "run-bad", FakeClient(), df=df,
            notifier=lambda *a: {"sent": False, "channel": "test", "error": None, "payload": {}})
    run = get_run("run-bad", db)
    assert run["status"] == "failed" and run["error"].startswith("data:")
    assert run["awaiting_approval"] is False


# --- CLI ---------------------------------------------------------------------------------------

def test_cli_list_show_and_approve(tmp_path, monkeypatch, capsys):
    db = tmp_path / "c.db"
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(db))
    _launch(db, "run-cli", FakeClient())

    cli.main(["list"])
    assert "run-cli" in capsys.readouterr().out

    cli.main(["show", "run-cli"])
    assert '"status": "awaiting_approval"' in capsys.readouterr().out

    cli.main(["approve", "run-cli", "--comment", "ok"])
    assert "status : approved" in capsys.readouterr().out


def test_cli_unknown_run_exits_with_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "c.db"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["show", "inconnu"])
    assert exc.value.code == 1
    assert "erreur" in capsys.readouterr().err


def test_cli_run_exits_nonzero_when_rejected_or_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli,
        "run_pipeline",
        lambda *a, **kw: {"run_id": "r1", "status": "rejected_by_gate", "decisions": []},
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "adult"])
    assert exc.value.code == 1

    monkeypatch.setattr(
        cli,
        "run_pipeline",
        lambda *a, **kw: {"run_id": "r2", "status": "failed", "error": "boom", "decisions": []},
    )
    with pytest.raises(SystemExit) as exc2:
        cli.main(["run", "adult"])
    assert exc2.value.code == 1

    monkeypatch.setattr(
        cli,
        "run_pipeline",
        lambda *a, **kw: {"run_id": "r3", "status": "awaiting_approval", "decisions": []},
    )
    cli.main(["run", "california-housing"])
