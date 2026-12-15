"""Validation hors-ligne du workflow CI/CD GitHub Actions et de la séparation des secrets."""
from pathlib import Path

import yaml

WORKFLOW_PATH = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "mlops-pipeline.yml"


def _load_workflow() -> dict:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _job_env_keys(job: dict) -> set[str]:
    keys = set(job.get("env", {}).keys())
    for step in job.get("steps", []):
        keys.update(step.get("env", {}).keys())
    return keys


def test_workflow_triggers_and_manual_dataset_input():
    wf = _load_workflow()
    triggers = wf.get("on") or wf.get(True)
    assert "push" in triggers and "pull_request" in triggers and "workflow_dispatch" in triggers

    inputs = triggers["workflow_dispatch"]["inputs"]
    assert "dataset" in inputs and inputs["dataset"]["required"] is True


def test_quality_job_runs_lint_and_offline_unit_tests_without_secrets():
    wf = _load_workflow()
    quality = wf["jobs"]["quality"]
    raw_quality = yaml.safe_dump(quality)

    assert "secrets." not in raw_quality
    assert "ruff check" in raw_quality
    assert 'pytest -m "not integration"' in raw_quality


def test_secrets_are_strictly_separated_between_agents_and_never_root():
    raw_all = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "MINIO_ROOT_USER" not in raw_all
    assert "MINIO_ROOT_PASSWORD" not in raw_all

    wf = _load_workflow()
    pipeline_env = _job_env_keys(wf["jobs"]["run-pipeline"])
    release_env = _job_env_keys(wf["jobs"]["release-production"])

    # Le job d'orchestration (Data/Training/QA) n'a ni les secrets Release ni le kubeconfig
    assert {"AGENT_DATA_USER", "AGENT_TRAINING_USER", "AGENT_QA_USER"} <= pipeline_env
    assert "AGENT_RELEASE_USER" not in pipeline_env
    assert "AGENT_RELEASE_PASSWORD" not in pipeline_env
    assert "RELEASE_KUBECONFIG" not in pipeline_env
    assert "RELEASE_KUBECONFIG_B64" not in pipeline_env

    # Le job Release n'a aucun des secrets Data/Training/QA et est protégé par l'environnement production
    assert wf["jobs"]["release-production"]["environment"] == "production"
    assert {"AGENT_RELEASE_USER", "AGENT_RELEASE_PASSWORD", "RELEASE_KUBECONFIG_B64"} <= release_env
    assert "AGENT_DATA_USER" not in release_env
    assert "AGENT_TRAINING_USER" not in release_env
    assert "AGENT_QA_USER" not in release_env


def test_release_job_goes_through_graph_approval_not_direct_call():
    wf = _load_workflow()
    raw_release = yaml.safe_dump(wf["jobs"]["release-production"])
    assert "download-artifact" in raw_release
    assert "engine.run approve" in raw_release
    assert "--deploy" in raw_release
    assert "release.run(" not in raw_release
