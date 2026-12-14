"""API Python de consultation et d'approbation des runs pour l'IHM (S7) et la CLI."""
import os
from pathlib import Path
from typing import Any

from engine.orchestrator.graph import DEFAULT_DB_PATH, build_graph, open_sqlite_checkpointer, resume_pipeline


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    return Path(db_path or os.getenv("CHECKPOINT_DB_PATH", str(DEFAULT_DB_PATH)))


def _snapshot_to_dict(snapshot) -> dict[str, Any]:
    data = dict(snapshot.values or {})
    data["updated_at"] = snapshot.created_at
    data["awaiting_approval"] = bool(snapshot.interrupts)
    return data


def list_runs(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Liste tous les runs enregistrés dans SQLite, du plus récent au plus ancien."""
    path = _resolve_db_path(db_path)
    if not path.exists():
        return []
    saver, conn = open_sqlite_checkpointer(path)
    try:
        app = build_graph(saver)
        rows = conn.execute(
            "SELECT DISTINCT thread_id FROM checkpoints WHERE checkpoint_ns = ''"
        ).fetchall()
        runs = []
        for (thread_id,) in rows:
            snap = app.get_state({"configurable": {"thread_id": thread_id}})
            if snap.values and snap.values.get("run_id"):
                runs.append(_snapshot_to_dict(snap))
        runs.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
        return runs
    finally:
        conn.close()


def get_run(run_id: str, db_path: str | Path | None = None) -> dict[str, Any]:
    """Retourne l'état complet d'un run par son identifiant."""
    path = _resolve_db_path(db_path)
    if not path.exists():
        raise ValueError(f"run introuvable : {run_id!r}")
    saver, conn = open_sqlite_checkpointer(path)
    try:
        app = build_graph(saver)
        snap = app.get_state({"configurable": {"thread_id": run_id}})
        if not snap.values or not snap.values.get("run_id"):
            raise ValueError(f"run introuvable : {run_id!r}")
        return _snapshot_to_dict(snap)
    finally:
        conn.close()


def decide(
    run_id: str,
    approved: bool,
    comment: str = "",
    db_path: str | Path | None = None,
    **graph_kwargs,
) -> dict[str, Any]:
    """Enregistre la décision humaine (approuver/rejeter) et reprend le graphe."""
    resume_pipeline(run_id, approved=approved, comment=comment, db_path=db_path, **graph_kwargs)
    return get_run(run_id, db_path=db_path)
