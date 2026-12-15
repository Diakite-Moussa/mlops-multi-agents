"""Tests des opérations pures de l'Agent Release (sans MinIO, Docker ni Kubernetes)."""
import json

import pytest

from engine.agents.release import ops


def make_meta(**overrides) -> dict:
    base = {
        "dataset_name": "clients",
        "dataset_hash": "sha256:" + "a" * 64,
        "run_id": "run-1",
        "mlflow_run_id": "mlflow-1",
        "code_commit": "abc1234",
        "author": "nabilbdt",
        "metrics": {"f1": 0.84, "accuracy": 0.86},
        "numeric_features": ["age"],
        "categorical_features": ["gender", "city"],
    }
    base.update(overrides)
    return base


# --- approbation obligatoire ------------------------------------------------------------------

def test_require_approval_accepts_explicit_true_or_approved():
    ops.require_approval(True)
    ops.require_approval("approved")


@pytest.mark.parametrize("bad", [False, None, "", "rejected", "awaiting_approval", "true", 0, 1, {}, []])
def test_require_approval_rejects_everything_else(bad):
    with pytest.raises(ops.ReleaseError, match="approbation"):
        ops.require_approval(bad)


# --- validation des métadonnées et versionnement ----------------------------------------------

def test_validate_candidate_metadata_accepts_valid_and_rejects_broken():
    ops.validate_candidate_metadata(make_meta(), "clients", "run-1")

    with pytest.raises(ops.ReleaseError, match="appartient"):
        ops.validate_candidate_metadata(make_meta(dataset_name="autre"), "clients", "run-1")
    with pytest.raises(ops.ReleaseError, match="run_id"):
        ops.validate_candidate_metadata(make_meta(run_id="run-2"), "clients", "run-1")
    with pytest.raises(ops.ReleaseError, match="dataset_hash"):
        ops.validate_candidate_metadata(make_meta(dataset_hash=""), "clients", "run-1")
    with pytest.raises(ops.ReleaseError, match="metrics"):
        ops.validate_candidate_metadata(make_meta(metrics={}), "clients", "run-1")
    with pytest.raises(ops.ReleaseError, match="features"):
        ops.validate_candidate_metadata(make_meta(numeric_features=[], categorical_features=[]), "clients", "run-1")


def test_next_version_sequence():
    assert ops.next_version(None) == "v1"
    assert ops.next_version({}) == "v2"
    assert ops.next_version({"version": "v1"}) == "v2"
    assert ops.next_version({"version": "v9"}) == "v10"
    with pytest.raises(ops.ReleaseError, match="version"):
        ops.next_version({"version": "beta"})


# --- nommage Docker & Kubernetes --------------------------------------------------------------

def test_k8s_resource_name_and_image_tag():
    assert ops.k8s_resource_name("california-housing") == "model-california-housing"
    assert ops.k8s_resource_name("my_surprise_data") == "model-my-surprise-data"
    assert ops.image_tag("localhost:5000/mlops-serving", "california-housing", "v3") == (
        "localhost:5000/mlops-serving:california-housing-v3"
    )
    with pytest.raises(ops.ReleaseError):
        ops.image_tag("   ", "clients", "v1")


def test_build_production_metadata_preserves_lineage():
    cand = make_meta()
    prod = ops.build_production_metadata(
        cand,
        version="v2",
        image="localhost:5000/mlops-serving:clients-v2",
        promoted_at="2026-12-15T15:00:00+00:00",
        previous_version="v1",
    )
    assert "version" not in cand
    assert prod["version"] == "v2" and prod["previous_version"] == "v1"
    assert prod["author"] == "nabilbdt" and prod["code_commit"] == "abc1234"
    assert prod["numeric_features"] == ["age"]


# --- rendu manifeste K8s et rapport JSON ------------------------------------------------------

def test_render_manifest_replaces_all_placeholders_and_flags_unknown():
    tpl = "name: {{APP_NAME}}\ndataset: {{DATASET_NAME}}\nimage: {{IMAGE}}\nns: {{NAMESPACE}}\ns3: {{MINIO_ENDPOINT}}"
    out = ops.render_manifest(
        tpl,
        dataset_name="adult",
        version="v1",
        run_id="r1",
        image="reg/serving:adult-v1",
        namespace="mlops-serving",
        minio_endpoint="host.minikube.internal:9000",
    )
    assert "model-adult" in out and "{{" not in out

    with pytest.raises(ops.ReleaseError, match="UNKNOWN_KEY"):
        ops.render_manifest(
            tpl + "\n{{UNKNOWN_KEY}}",
            dataset_name="adult",
            version="v1",
            run_id="r1",
            image="reg/serving:adult-v1",
            namespace="mlops-serving",
            minio_endpoint="host.minikube.internal:9000",
        )


def test_build_release_report_is_valid_json():
    report = ops.build_release_report(
        dataset_name="clients",
        run_id="run-1",
        dataset_hash="sha256:" + "a" * 64,
        version="v1",
        previous_version=None,
        image="localhost:5000/mlops-serving:clients-v1",
        namespace="mlops-serving",
        deployment_name="model-clients",
        status="deployed",
        rolled_back=False,
        rollback_reason=None,
        production_model_uri="s3://models/clients/production/model.joblib",
        qa_report_uri="s3://reports/clients/run-1/qa_report.json",
        released_at="2026-12-15T15:00:00+00:00",
        metrics={"f1": 0.84},
    )
    json.dumps(report, allow_nan=False)
    assert report["status"] == "deployed" and report["kubernetes"]["deployment"] == "model-clients"