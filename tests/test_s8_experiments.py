import pandas as pd
import pytest

from engine import storage
from engine.agents.qa import ops as qa_ops
from experiments.analyze import analyze_file
from experiments.classic_pipeline import run_equivalent, run_naive
from experiments import datasets as exp_datasets
from experiments.datasets import (
    clear_production,
    load_local_dataset,
    make_synth_fair,
    promote_to_production,
    synth_contract,
)
from experiments.run_benchmark import _quality_anomaly_flagged, run_benchmark
from experiments.scenarios import inject_scenario
from tests.fakes import FakeClient


def test_synth_fair_nominal_passes_and_biased_fails_fairness():
    df = make_synth_fair(seed=42)
    contract = synth_contract()

    nom = run_equivalent(df, contract)
    assert nom["status"] == "deployed"
    assert nom["qa_report"]["fairness"]["gap"] <= 0.10

    biased_df = inject_scenario(df, contract, "S-biaisé", seed=42, bias_flip_fraction=0.40)
    biased = run_equivalent(biased_df, contract)
    assert biased["status"] == "rejected_by_gate"
    assert biased["qa_report"]["fairness"]["gap"] > 0.10
    assert any("fairness" in r for r in biased["gate_decision"]["reasons"])


def test_corrupted_scenario_surfaces_anomalies_in_equivalent_but_not_naive():
    df = make_synth_fair(n=400, seed=1)
    contract = synth_contract()
    corrupt = inject_scenario(df, contract, "S-corrompu", seed=1)

    res_eq = run_equivalent(corrupt, contract)
    assert res_eq["quality_summary"] is not None
    assert res_eq["quality_summary"]["duplicates_removed"] >= 5
    assert res_eq["quality_summary"]["max_missing_pct"] >= 19.0
    assert res_eq["quality_summary"]["outlier_columns"] >= 1

    res_naive = run_naive(corrupt, contract)
    assert res_naive["quality_summary"] is None


def test_quality_anomaly_criterion_ignores_clean_california_housing():
    df, contract = load_local_dataset("california-housing")
    clean_qs = run_equivalent(df, contract)["quality_summary"]
    assert clean_qs["outlier_columns"] > 0
    assert _quality_anomaly_flagged(clean_qs, clean_qs) is False
    assert _quality_anomaly_flagged(clean_qs) is False

    corrupt_qs = run_equivalent(inject_scenario(df, contract, "S-corrompu", seed=42), contract)["quality_summary"]
    assert _quality_anomaly_flagged(corrupt_qs, clean_qs) is True


def test_degraded_scenario_preserves_test_split_and_triggers_non_regression():
    df, contract = load_local_dataset("california-housing")
    base = run_equivalent(df, contract)
    assert base["status"] == "deployed"

    deg_df = inject_scenario(df, contract, "S-dégradé", seed=42)
    deg = run_equivalent(
        deg_df,
        contract,
        prod_pipeline=base["trained_pipeline"],
        prod_metrics=base["metrics"],
        reference_df=df,
    )
    assert deg["status"] == "rejected_by_gate"
    assert any("non_regression" in r for r in deg["gate_decision"]["reasons"])


def test_promote_and_clear_production_helpers():
    client = FakeClient()
    for fname in ("model.joblib", "metadata.json"):
        storage.upload_bytes("models", storage.model_key("demo", "candidates/r1", fname), b"x", client=client)

    promote_to_production("demo", "r1", client=client)
    assert storage.list_keys("models", "demo/production/", client=client) == [
        "demo/production/metadata.json",
        "demo/production/model.joblib",
    ]
    assert clear_production("demo", client=client) == 2
    assert storage.list_keys("models", "demo/production/", client=client) == []


def test_benchmark_and_analysis_end_to_end(tmp_path):
    rows = run_benchmark(
        repetitions=2,
        storage_mode="memory",
        groq_runs=0,
        include_natural=False,
        output_dir=tmp_path,
    )
    # 5 cellules contrôlées * 2 répétitions * 3 pipelines = 30 lignes
    assert len(rows) == 30
    csv_path = tmp_path / "results.csv"
    assert csv_path.exists()

    df_out = pd.read_csv(csv_path)
    ag_nom = df_out[(df_out["pipeline"] == "agentic") & (df_out["scenario"] == "S-nominal")]
    assert (ag_nom["false_positive"] == False).all()
    assert (ag_nom["traceability_pct"] == 100.0).all()

    ag_faults = df_out[(df_out["pipeline"] == "agentic") & (df_out["scenario"].isin(["S-corrompu", "S-dégradé", "S-biaisé"]))]
    assert (ag_faults["issue_detected"] == True).all()

    eq_faults = df_out[(df_out["pipeline"] == "equivalent") & (df_out["scenario"].isin(["S-corrompu", "S-dégradé", "S-biaisé"]))]
    assert (eq_faults["issue_detected"] == True).all()

    naive_faults = df_out[(df_out["pipeline"] == "naive") & (df_out["scenario"].isin(["S-corrompu", "S-dégradé", "S-biaisé"]))]
    assert (naive_faults["issue_detected"] == False).all()

    analysis = analyze_file(csv_path)
    assert (tmp_path / "summary_table.md").exists()
    assert (tmp_path / "summary.json").exists()
    assert len(analysis["figures"]) == 3
    for fig in analysis["figures"]:
        assert (tmp_path / "figures" / fig.split("figures")[-1].lstrip("/\\")).exists()


def test_california_housing_fallback_works_without_local_data_or_network(tmp_path, monkeypatch):
    monkeypatch.setattr(exp_datasets, "DATA_DIR", tmp_path)
    monkeypatch.setattr(exp_datasets, "fetch_california_housing", lambda **_kw: (_ for _ in ()).throw(OSError("offline")))

    df, contract = load_local_dataset("california-housing")
    base = run_equivalent(df, contract)
    assert base["status"] == "deployed"

    deg_df = inject_scenario(df, contract, "S-dégradé", seed=42)
    deg = run_equivalent(deg_df, contract, prod_pipeline=base["trained_pipeline"], prod_metrics=base["metrics"], reference_df=df)
    assert deg["status"] == "rejected_by_gate"
    assert any("non_regression" in r for r in deg["gate_decision"]["reasons"])
