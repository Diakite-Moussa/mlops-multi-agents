"""Exécuteur du protocole S8 : compare naive, equivalent et agentic sur N répétitions.

Usage :
  python -m experiments.run_benchmark
  python -m experiments.run_benchmark --repetitions 10 --storage memory --groq-runs 10
  python -m experiments.run_benchmark --repetitions 10 --storage minio
"""
import argparse
import csv
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from engine import storage
from engine.agents.training import ops as training_ops
from engine.orchestrator import build_graph, open_sqlite_checkpointer
from engine.tracking import MlflowTracker
from experiments.classic_pipeline import run_equivalent, run_naive
from experiments.datasets import (
    clear_production,
    deposit_raw,
    load_local_dataset,
    promote_to_production,
)
from experiments.scenarios import inject_scenario
from tests.fakes import FakeClient

CONTROLLED_PLAN = (
    ("california-housing", "S-nominal"),
    ("california-housing", "S-corrompu"),
    ("california-housing", "S-dégradé"),
    ("synth-fair", "S-nominal"),
    ("synth-fair", "S-biaisé"),
)
NATURAL_PLAN = (
    ("adult", "S-naturel"),
    ("titanic", "S-naturel"),
)

CSV_FIELDS = [
    "pipeline",
    "dataset",
    "scenario",
    "repetition",
    "cache_mode",
    "llm_mode",
    "duration_s",
    "human_approval_s",
    "llm_duration_s",
    "llm_calls",
    "total_tokens",
    "status",
    "primary_metric",
    "primary_value",
    "issue_detected",
    "false_positive",
    "traceability_pct",
    "human_interventions",
    "dataset_hash",
    "error",
]


class _NoopTracker:
    def log_run(self, **kw) -> str:
        return f"noop-{kw.get('run_name', '0')}"


def _make_client_and_tracker(storage_mode: str):
    if storage_mode == "memory":
        return FakeClient(), _NoopTracker()
    if storage_mode == "minio":
        client = storage.get_client()
        storage.ensure_buckets(client=client)
        return client, MlflowTracker()
    raise ValueError(f"mode storage inconnu : {storage_mode!r}")


def _traceability_pct(decisions: list[dict[str, Any]]) -> float:
    if not decisions:
        return 0.0
    required = {"agent", "ts", "action", "why", "inputs", "outputs", "duration_s"}
    complete = sum(1 for d in decisions if required.issubset(d.keys()))
    return round(100.0 * complete / len(decisions), 2)


def _quality_anomaly_flagged(
    quality_summary: dict | None,
    baseline_quality: dict | None = None,
) -> bool:
    """Détecte une anomalie au-delà des valeurs naturelles observées sur le dataset sain."""
    if not quality_summary:
        return False
    base = baseline_quality or {}
    base_outliers = base.get("outlier_columns", 0)
    return (
        quality_summary.get("duplicates_removed", 0) > base.get("duplicates_removed", 0)
        or quality_summary.get("rows_dropped", 0) > base.get("rows_dropped", 0)
        or quality_summary.get("max_missing_pct", 0.0) >= max(10.0, base.get("max_missing_pct", 0.0) + 5.0)
        or (baseline_quality is not None and quality_summary.get("outlier_columns", 0) > base_outliers)
    )


def _detect_issue(
    scenario: str,
    status: str,
    quality_summary: dict | None,
    gate_decision: dict | None,
    baseline_quality: dict | None = None,
) -> bool:
    if scenario == "S-corrompu":
        return status == "failed" or _quality_anomaly_flagged(quality_summary, baseline_quality)
    if scenario in ("S-dégradé", "S-biaisé", "S-naturel"):
        return status == "rejected_by_gate" or bool(gate_decision and not gate_decision["passed"])
    return False


def _run_agentic_once(
    df,
    contract,
    run_id: str,
    client,
    tracker,
    use_sqlite: bool = False,
    db_path: Path | None = None,
    llm_mode: str = "none",
) -> dict[str, Any]:
    prev_llm = os.environ.get("LLM_PROVIDER")
    os.environ["LLM_PROVIDER"] = "groq" if llm_mode == "groq" else "none"
    try:
        deposit_raw(df, contract, client)
        conn = None
        if use_sqlite and db_path is not None:
            saver, conn = open_sqlite_checkpointer(db_path)
        else:
            saver = MemorySaver()
        try:
            app = build_graph(
                saver,
                client=client,
                tracker=tracker,
                notifier=lambda r, d, e: {"sent": False, "channel": "benchmark", "error": None},
            )
            cfg = {"configurable": {"thread_id": run_id}}
            t0 = time.perf_counter()
            out = app.invoke(
                {"run_id": run_id, "dataset_name": contract.name, "decisions": [], "status": "running"},
                cfg,
            )
            pipeline_duration = time.perf_counter() - t0

            human_s = 0.0
            human_interventions = 0
            if "__interrupt__" in out:
                t_h = time.perf_counter()
                out = app.invoke(Command(resume={"approved": True, "comment": "auto-S8"}), cfg)
                human_s = time.perf_counter() - t_h
                human_interventions = 1

            qa_summary = out.get("qa_summary") or {}
            usage = qa_summary.get("usage") or {}
            llm_duration = float(qa_summary.get("duration_s") or 0.0)
            # Le protocole mesure le temps hors LLM (sauf dans le lot Groq dédié)
            effective_duration = pipeline_duration if llm_mode == "groq" else max(0.0, pipeline_duration - llm_duration)

            decisions = out.get("decisions", [])
            data_qs = next(
                (d.get("outputs", {}).get("quality_summary") for d in decisions if d.get("agent") == "data"),
                None,
            )
            metrics = out.get("metrics") or {}
            return {
                "duration_s": round(effective_duration, 6),
                "human_approval_s": round(human_s, 6),
                "llm_duration_s": round(llm_duration, 6),
                "llm_calls": int(usage.get("calls", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "status": out.get("status", "unknown"),
                "primary_value": metrics.get(contract.metric_primary),
                "quality_summary": data_qs,
                "gate_decision": out.get("gate_decision"),
                "traceability_pct": _traceability_pct(decisions),
                "human_interventions": human_interventions,
                "dataset_hash": out.get("dataset_hash"),
                "error": out.get("error"),
            }
        finally:
            if conn is not None:
                conn.close()
    finally:
        if prev_llm is None:
            os.environ.pop("LLM_PROVIDER", None)
        else:
            os.environ["LLM_PROVIDER"] = prev_llm


def run_benchmark(
    repetitions: int = 10,
    storage_mode: str = "memory",
    groq_runs: int = 0,
    include_natural: bool = True,
    output_dir: str | Path = "experiments/results",
) -> list[dict[str, Any]]:
    """Exécute la campagne complète et écrit results.csv."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "s8_checkpoints.db"

        # 1. Scénarios contrôlés
        for dataset_name, scenario in CONTROLLED_PLAN:
            base_df, contract = load_local_dataset(dataset_name)
            baseline_quality = run_equivalent(base_df, contract).get("quality_summary")
            # Client réutilisé entre rep=0 (cold) et rep>=1 (warm) pour S-nominal / S-corrompu / S-biaisé
            agentic_client, agentic_tracker = _make_client_and_tracker(storage_mode)

            scen_df = inject_scenario(base_df, contract, scenario, seed=training_ops.SEED)

            for rep in range(repetitions):
                cache_mode = "cold" if rep == 0 else "warm"

                # Préparation baseline en production pour S-dégradé
                eq_prod_pipe, eq_prod_metrics, eq_ref_df = None, None, None
                if scenario == "S-dégradé":
                    base_eq = run_equivalent(base_df, contract)
                    eq_prod_pipe = base_eq["trained_pipeline"]
                    eq_prod_metrics = base_eq["metrics"]
                    eq_ref_df = base_df

                    base_run_id = f"s8-base-{dataset_name}-{rep}"
                    _run_agentic_once(
                        base_df,
                        contract,
                        base_run_id,
                        agentic_client,
                        agentic_tracker,
                        use_sqlite=True,
                        db_path=db_path,
                    )
                    promote_to_production(contract.name, base_run_id, client=agentic_client)

                # --- Variante 1 : Classique Naïf ---
                res_naive = run_naive(scen_df, contract)
                rows.append({
                    "pipeline": "naive",
                    "dataset": dataset_name,
                    "scenario": scenario,
                    "repetition": rep,
                    "cache_mode": cache_mode,
                    "llm_mode": "none",
                    "duration_s": res_naive["duration_s"],
                    "human_approval_s": 0.0,
                    "llm_duration_s": 0.0,
                    "llm_calls": 0,
                    "total_tokens": 0,
                    "status": res_naive["status"],
                    "primary_metric": contract.metric_primary,
                    "primary_value": res_naive["primary_value"],
                    "issue_detected": False,
                    "false_positive": scenario == "S-nominal" and res_naive["status"] != "deployed",
                    "traceability_pct": 0.0,
                    "human_interventions": 0,
                    "dataset_hash": "",
                    "error": res_naive["error"] or "",
                })

                # --- Variante 2 : Classique Équivalent ---
                res_eq = run_equivalent(
                    scen_df,
                    contract,
                    prod_pipeline=eq_prod_pipe,
                    prod_metrics=eq_prod_metrics,
                    reference_df=eq_ref_df,
                )
                rows.append({
                    "pipeline": "equivalent",
                    "dataset": dataset_name,
                    "scenario": scenario,
                    "repetition": rep,
                    "cache_mode": cache_mode,
                    "llm_mode": "none",
                    "duration_s": res_eq["duration_s"],
                    "human_approval_s": 0.0,
                    "llm_duration_s": 0.0,
                    "llm_calls": 0,
                    "total_tokens": 0,
                    "status": res_eq["status"],
                    "primary_metric": contract.metric_primary,
                    "primary_value": res_eq["primary_value"],
                    "issue_detected": _detect_issue(
                        scenario,
                        res_eq["status"],
                        res_eq["quality_summary"],
                        res_eq["gate_decision"],
                        baseline_quality,
                    ),
                    "false_positive": scenario == "S-nominal" and res_eq["status"] != "deployed",
                    "traceability_pct": 0.0,
                    "human_interventions": 0,
                    "dataset_hash": res_eq["dataset_hash"] or "",
                    "error": res_eq["error"] or "",
                })

                # --- Variante 3 : Agentique ---
                run_id = f"s8-{dataset_name}-{scenario}-{rep}"
                res_ag = _run_agentic_once(
                    scen_df,
                    contract,
                    run_id,
                    agentic_client,
                    agentic_tracker,
                    use_sqlite=True,
                    db_path=db_path,
                )
                if scenario == "S-dégradé":
                    clear_production(contract.name, client=agentic_client)

                rows.append({
                    "pipeline": "agentic",
                    "dataset": dataset_name,
                    "scenario": scenario,
                    "repetition": rep,
                    "cache_mode": cache_mode,
                    "llm_mode": "none",
                    "duration_s": res_ag["duration_s"],
                    "human_approval_s": res_ag["human_approval_s"],
                    "llm_duration_s": res_ag["llm_duration_s"],
                    "llm_calls": res_ag["llm_calls"],
                    "total_tokens": res_ag["total_tokens"],
                    "status": res_ag["status"],
                    "primary_metric": contract.metric_primary,
                    "primary_value": res_ag["primary_value"],
                    "issue_detected": _detect_issue(
                        scenario,
                        res_ag["status"],
                        res_ag["quality_summary"],
                        res_ag["gate_decision"],
                        baseline_quality,
                    ),
                    "false_positive": scenario == "S-nominal" and res_ag["status"] != "approved",
                    "traceability_pct": res_ag["traceability_pct"],
                    "human_interventions": res_ag["human_interventions"],
                    "dataset_hash": res_ag["dataset_hash"] or "",
                    "error": res_ag["error"] or "",
                })

        # 2. Cas naturels (adult, titanic) : 1 série
        if include_natural:
            for dataset_name, scenario in NATURAL_PLAN:
                df, contract = load_local_dataset(dataset_name)
                client, tracker = _make_client_and_tracker(storage_mode)
                for pipe_name, fn in (("naive", run_naive), ("equivalent", run_equivalent)):
                    r = fn(df, contract)
                    rows.append({
                        "pipeline": pipe_name,
                        "dataset": dataset_name,
                        "scenario": scenario,
                        "repetition": 0,
                        "cache_mode": "cold",
                        "llm_mode": "none",
                        "duration_s": r["duration_s"],
                        "human_approval_s": 0.0,
                        "llm_duration_s": 0.0,
                        "llm_calls": 0,
                        "total_tokens": 0,
                        "status": r["status"],
                        "primary_metric": contract.metric_primary,
                        "primary_value": r["primary_value"],
                        "issue_detected": _detect_issue(
                            scenario, r["status"], r["quality_summary"], r["gate_decision"]
                        ),
                        "false_positive": False,
                        "traceability_pct": 0.0,
                        "human_interventions": 0,
                        "dataset_hash": r["dataset_hash"] or "",
                        "error": r["error"] or "",
                    })

                r_ag = _run_agentic_once(
                    df,
                    contract,
                    f"s8-{dataset_name}-natural",
                    client,
                    tracker,
                    use_sqlite=True,
                    db_path=db_path,
                )
                rows.append({
                    "pipeline": "agentic",
                    "dataset": dataset_name,
                    "scenario": scenario,
                    "repetition": 0,
                    "cache_mode": "cold",
                    "llm_mode": "none",
                    "duration_s": r_ag["duration_s"],
                    "human_approval_s": r_ag["human_approval_s"],
                    "llm_duration_s": r_ag["llm_duration_s"],
                    "llm_calls": r_ag["llm_calls"],
                    "total_tokens": r_ag["total_tokens"],
                    "status": r_ag["status"],
                    "primary_metric": contract.metric_primary,
                    "primary_value": r_ag["primary_value"],
                    "issue_detected": _detect_issue(
                        scenario, r_ag["status"], r_ag["quality_summary"], r_ag["gate_decision"]
                    ),
                    "false_positive": False,
                    "traceability_pct": r_ag["traceability_pct"],
                    "human_interventions": r_ag["human_interventions"],
                    "dataset_hash": r_ag["dataset_hash"] or "",
                    "error": r_ag["error"] or "",
                })

        # 3. Lot séparé Groq (mesure tokens & latence LLM)
        if groq_runs > 0:
            df_cal, c_cal = load_local_dataset("california-housing")
            g_client, g_tracker = _make_client_and_tracker(storage_mode)
            for rep in range(groq_runs):
                r_g = _run_agentic_once(
                    df_cal,
                    c_cal,
                    f"s8-groq-{rep}",
                    g_client,
                    g_tracker,
                    use_sqlite=True,
                    db_path=db_path,
                    llm_mode="groq",
                )
                rows.append({
                    "pipeline": "agentic",
                    "dataset": "california-housing",
                    "scenario": "S-nominal-groq",
                    "repetition": rep,
                    "cache_mode": "cold" if rep == 0 else "warm",
                    "llm_mode": "groq",
                    "duration_s": r_g["duration_s"],
                    "human_approval_s": r_g["human_approval_s"],
                    "llm_duration_s": r_g["llm_duration_s"],
                    "llm_calls": r_g["llm_calls"],
                    "total_tokens": r_g["total_tokens"],
                    "status": r_g["status"],
                    "primary_metric": c_cal.metric_primary,
                    "primary_value": r_g["primary_value"],
                    "issue_detected": False,
                    "false_positive": r_g["status"] != "approved",
                    "traceability_pct": r_g["traceability_pct"],
                    "human_interventions": r_g["human_interventions"],
                    "dataset_hash": r_g["dataset_hash"] or "",
                    "error": r_g["error"] or "",
                })

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner de benchmark S8")
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--storage", choices=("memory", "minio"), default="memory")
    parser.add_argument("--groq-runs", type=int, default=0)
    parser.add_argument("--no-natural", action="store_true")
    parser.add_argument("--output-dir", default="experiments/results")
    args = parser.parse_args()

    rows = run_benchmark(
        repetitions=args.repetitions,
        storage_mode=args.storage,
        groq_runs=args.groq_runs,
        include_natural=not args.no_natural,
        output_dir=args.output_dir,
    )
    print(f"{len(rows)} exécutions enregistrées dans {Path(args.output_dir) / 'results.csv'}")


if __name__ == "__main__":
    main()
