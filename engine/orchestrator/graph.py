"""Orchestrateur LangGraph : Data -> Training -> QA -> Quality Gate -> Approbation humaine."""
import os
import sqlite3
import time
import uuid
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from engine import llm, storage
from engine.agents.data import agent as data_agent
from engine.agents.qa import agent as qa_agent
from engine.agents.release import agent as release_agent
from engine.agents.training import agent as training_agent
from engine.contract import load_contract_from_storage
from engine.gate import DEFAULT_GATE_PATH, evaluate_gate, load_gate_config
from engine.orchestrator.notify import notify_failure
from engine.orchestrator.state import PipelineState, make_decision

DEFAULT_DB_PATH = Path("logs/checkpoints.db")


def _elapsed(t0: float) -> float:
    return round(time.perf_counter() - t0, 6)


def _with_duration(decision: dict, t0: float) -> dict:
    return {**decision, "duration_s": _elapsed(t0)}


def open_sqlite_checkpointer(db_path: str | Path | None = None) -> tuple[SqliteSaver, sqlite3.Connection]:
    path = Path(db_path or os.getenv("CHECKPOINT_DB_PATH", str(DEFAULT_DB_PATH)))
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


def build_graph(
    checkpointer,
    client=None,
    tracker=None,
    llm_provider=None,
    notifier=notify_failure,
    gate_path: str | Path = DEFAULT_GATE_PATH,
    tests_passed: bool = True,
    release_runner=None,
    enable_release: bool = False,
):
    def node_data(state: PipelineState) -> dict:
        t0 = time.perf_counter()
        try:
            out = data_agent.run(state["dataset_name"], client=client)
            return {
                "dataset_hash": out["dataset_hash"],
                "decisions": [_with_duration(out["decision"], t0)],
                "status": "data_done",
            }
        except Exception as exc:
            msg = f"data: {exc}"
            return {
                "status": "failed",
                "error": msg,
                "decisions": [
                    make_decision("data", "fail", msg, {"dataset_name": state["dataset_name"]}, duration_s=_elapsed(t0))
                ],
            }

    def node_training(state: PipelineState) -> dict:
        t0 = time.perf_counter()
        try:
            out = training_agent.run(
                state["dataset_name"],
                state["dataset_hash"],
                run_id=state["run_id"],
                client=client,
                tracker=tracker,
            )
            return {
                "mlflow_run_id": out["mlflow_run_id"],
                "model_uri": out["model_uri"],
                "metrics": out["metrics"],
                "decisions": [_with_duration(out["decision"], t0)],
                "status": "training_done",
            }
        except Exception as exc:
            msg = f"training: {exc}"
            return {
                "status": "failed",
                "error": msg,
                "decisions": [
                    make_decision(
                        "training",
                        "fail",
                        msg,
                        {"dataset_hash": state.get("dataset_hash")},
                        duration_s=_elapsed(t0),
                    )
                ],
            }

    def node_qa(state: PipelineState) -> dict:
        t0 = time.perf_counter()
        try:
            out = qa_agent.run(
                state["dataset_name"],
                state["dataset_hash"],
                run_id=state["run_id"],
                client=client,
            )
            return {
                "qa_report": out["qa_report"],
                "qa_report_uri": out["qa_report_uri"],
                "decisions": [_with_duration(out["decision"], t0)],
                "status": "qa_done",
            }
        except Exception as exc:
            msg = f"qa: {exc}"
            return {
                "status": "failed",
                "error": msg,
                "decisions": [
                    make_decision("qa", "fail", msg, {"model_uri": state.get("model_uri")}, duration_s=_elapsed(t0))
                ],
            }

    def node_quality_gate(state: PipelineState) -> dict:
        t0 = time.perf_counter()
        try:
            contract_client = client or storage.get_agent_client("qa")
            contract = load_contract_from_storage(state["dataset_name"], client=contract_client)
            gate_cfg = load_gate_config(gate_path)
            gate_decision = evaluate_gate(state["qa_report"], contract, gate_cfg, tests_passed=tests_passed)
            summary = llm.summarize_qa(state["dataset_name"], state["qa_report"], gate_decision, provider=llm_provider)

            if not gate_decision["passed"]:
                status = "rejected_by_gate"
                why = "gate refusé : " + " ; ".join(gate_decision["reasons"])
            elif gate_decision["requires_human_approval"]:
                status = "awaiting_approval"
                why = "gate validé : approbation humaine requise"
            else:
                status = "approved"
                why = "gate validé sans approbation humaine requise"

            return {
                "gate_decision": gate_decision,
                "qa_summary": summary,
                "approval": True if status == "approved" else None,
                "status": status,
                "decisions": [
                    make_decision(
                        "quality_gate",
                        "evaluate_gate",
                        why,
                        inputs={"qa_report_uri": state.get("qa_report_uri")},
                        outputs={
                            "passed": gate_decision["passed"],
                            "llm_fallback": summary["fallback"],
                            "llm_summary": summary["summary"],
                            "llm_duration_s": summary["duration_s"],
                        },
                        duration_s=_elapsed(t0),
                    )
                ],
            }
        except Exception as exc:
            msg = f"quality_gate: {exc}"
            return {
                "status": "failed",
                "error": msg,
                "decisions": [make_decision("quality_gate", "fail", msg, duration_s=_elapsed(t0))],
            }

    def node_human_approval(state: PipelineState) -> dict:
        response = interrupt({
            "run_id": state["run_id"],
            "dataset_name": state["dataset_name"],
            "metrics": state.get("metrics"),
            "gate_decision": state.get("gate_decision"),
            "summary": (state.get("qa_summary") or {}).get("summary"),
        })
        if isinstance(response, dict):
            approved = bool(response.get("approved", False))
            comment = str(response.get("comment") or "")
        else:
            approved = bool(response)
            comment = ""
        status = "approved" if approved else "rejected_by_human"
        why = ("approuvé par l'humain" if approved else "rejeté par l'humain") + (f" ({comment})" if comment else "")
        return {
            "approval": approved,
            "approval_comment": comment or None,
            "status": status,
            "decisions": [
                make_decision(
                    "human",
                    "approve" if approved else "reject",
                    why,
                    inputs={"run_id": state["run_id"]},
                    outputs={"approval": approved},
                    duration_s=None,
                )
            ],
        }

    def node_release(state: PipelineState) -> dict:
        t0 = time.perf_counter()
        runner = release_runner or release_agent.run
        try:
            out = runner(
                state["dataset_name"],
                state["run_id"],
                approval=state.get("approval"),
                client=client,
            )
            status = "deployed" if out.get("status") == "deployed" else "failed"
            update: dict = {
                "release_version": out.get("version"),
                "release_status": out.get("status"),
                "release_report_uri": out.get("release_report_uri"),
                "release_report": out.get("release_report"),
                "status": status,
                "decisions": [_with_duration(out["decision"], t0)],
            }
            if status == "failed":
                reason = (out.get("release_report") or {}).get("rollback_reason") or "rollback effectué"
                update["error"] = f"release: {reason}"
            return update
        except Exception as exc:
            msg = f"release: {exc}"
            return {
                "status": "failed",
                "error": msg,
                "decisions": [
                    make_decision(
                        "release",
                        "fail",
                        msg,
                        {"run_id": state["run_id"]},
                        duration_s=_elapsed(t0),
                    )
                ],
            }

    def node_notify_failure(state: PipelineState) -> dict:
        t0 = time.perf_counter()
        notif = notifier(state["run_id"], state["dataset_name"], state.get("error") or "erreur inconnue")
        return {
            "notification": notif,
            "decisions": [
                make_decision(
                    "notifier",
                    "notify_failure",
                    f"notification ({notif['channel']})",
                    outputs={"sent": notif["sent"]},
                    duration_s=_elapsed(t0),
                )
            ],
        }

    should_release = bool(enable_release or release_runner is not None)

    def route_after_agent(next_node: str):
        return lambda s: "notify_failure" if s.get("status") == "failed" else next_node

    def route_after_gate(state: PipelineState) -> str:
        status = state.get("status")
        if status == "failed":
            return "notify_failure"
        if status == "awaiting_approval":
            return "human_approval"
        if status == "approved" and should_release:
            return "release"
        return END

    def route_after_approval(state: PipelineState) -> str:
        if state.get("status") == "approved" and should_release:
            return "release"
        return END

    graph = StateGraph(PipelineState)
    graph.add_node("data", node_data)
    graph.add_node("training", node_training)
    graph.add_node("qa", node_qa)
    graph.add_node("quality_gate", node_quality_gate)
    graph.add_node("human_approval", node_human_approval)
    graph.add_node("release", node_release)
    graph.add_node("notify_failure", node_notify_failure)

    graph.add_edge(START, "data")
    graph.add_conditional_edges("data", route_after_agent("training"), {"training": "training", "notify_failure": "notify_failure"})
    graph.add_conditional_edges("training", route_after_agent("qa"), {"qa": "qa", "notify_failure": "notify_failure"})
    graph.add_conditional_edges("qa", route_after_agent("quality_gate"), {"quality_gate": "quality_gate", "notify_failure": "notify_failure"})
    graph.add_conditional_edges(
        "quality_gate",
        route_after_gate,
        {"human_approval": "human_approval", "release": "release", "notify_failure": "notify_failure", END: END},
    )
    graph.add_conditional_edges("human_approval", route_after_approval, {"release": "release", END: END})
    graph.add_conditional_edges("release", route_after_agent(END), {END: END, "notify_failure": "notify_failure"})
    graph.add_edge("notify_failure", END)

    return graph.compile(checkpointer=checkpointer)


def run_pipeline(
    dataset_name: str,
    run_id: str | None = None,
    db_path: str | Path | None = None,
    **graph_kwargs,
) -> dict:
    """Lance le pipeline jusqu'à la gate (ou l'interruption humaine)."""
    run_id = run_id or uuid.uuid4().hex[:12]
    saver, conn = open_sqlite_checkpointer(db_path)
    try:
        app = build_graph(saver, **graph_kwargs)
        initial: PipelineState = {
            "run_id": run_id,
            "dataset_name": dataset_name,
            "decisions": [],
            "status": "running",
        }
        return app.invoke(initial, config={"configurable": {"thread_id": run_id}})
    finally:
        conn.close()


def resume_pipeline(
    run_id: str,
    approved: bool,
    comment: str = "",
    db_path: str | Path | None = None,
    **graph_kwargs,
) -> dict:
    """Reprend un run interrompu après approbation ou rejet humain."""
    saver, conn = open_sqlite_checkpointer(db_path)
    try:
        app = build_graph(saver, **graph_kwargs)
        config = {"configurable": {"thread_id": run_id}}
        snapshot = app.get_state(config)
        if not snapshot.values or not snapshot.interrupts:
            raise ValueError(f"aucun run en attente d'approbation pour run_id={run_id!r}")
        return app.invoke(
            Command(resume={"approved": approved, "comment": comment}),
            config=config,
        )
    finally:
        conn.close()