import pytest

from engine.contract import ContractError, DatasetContract
from engine.gate import GateConfig, evaluate_gate, load_gate_config


def make_contract(**overrides) -> DatasetContract:
    fields = dict(name="demo", file="demo.csv", target="y", task="classification", metric_primary="f1")
    fields.update(overrides)
    return DatasetContract(**fields)


def make_qa(delta_rel=0.0, candidate_val=0.85, drop_rel=0.01, gap=0.03, has_baseline=True, fairness_skipped=False):
    return {
        "non_regression": {
            "has_baseline": has_baseline,
            "metric": "f1",
            "candidate_value": candidate_val,
            "delta_relative": delta_rel,
        },
        "robustness": {"skipped": False, "drop_relative": drop_rel},
        "fairness": {"skipped": fairness_skipped, "gap": None if fairness_skipped else gap},
    }


def test_load_default_gate_yaml():
    cfg = load_gate_config()
    assert cfg.min_primary_metric_delta == -0.02
    assert cfg.require_human_approval is True


def test_invalid_gate_yaml_raises(tmp_path):
    bad = tmp_path / "gate.yaml"
    bad.write_text("gate:\n  unknown_key: 1\n", encoding="utf-8")
    with pytest.raises(ContractError):
        load_gate_config(bad)


def test_nominal_and_baseline_pass():
    cfg = GateConfig()
    assert evaluate_gate(make_qa(), make_contract(), cfg)["passed"] is True
    assert evaluate_gate(make_qa(has_baseline=False), make_contract(), cfg)["passed"] is True


def test_gate_blocks_degraded_biased_and_fragile_models():
    cfg = GateConfig()
    res_deg = evaluate_gate(make_qa(delta_rel=-0.05), make_contract(), cfg)
    assert res_deg["passed"] is False and any("non_regression" in r for r in res_deg["reasons"])

    res_bias = evaluate_gate(make_qa(gap=0.25), make_contract(), cfg)
    assert res_bias["passed"] is False and any("fairness" in r for r in res_bias["reasons"])

    res_rob = evaluate_gate(make_qa(drop_rel=0.10), make_contract(), cfg)
    assert res_rob["passed"] is False and any("robustness" in r for r in res_rob["reasons"])

    res_tests = evaluate_gate(make_qa(), make_contract(), cfg, tests_passed=False)
    assert res_tests["passed"] is False


def test_contract_gate_overrides_and_regression_direction():
    cfg = GateConfig()
    c_strict = make_contract(gate_overrides={"max_fairness_gap": 0.01})
    assert evaluate_gate(make_qa(gap=0.03), c_strict, cfg)["passed"] is False

    c_reg = make_contract(task="regression", metric_primary="rmse", gate_overrides={"min_primary_metric": 10.0})
    assert evaluate_gate(make_qa(candidate_val=8.0, fairness_skipped=True), c_reg, cfg)["passed"] is True
    assert evaluate_gate(make_qa(candidate_val=12.0, fairness_skipped=True), c_reg, cfg)["passed"] is False