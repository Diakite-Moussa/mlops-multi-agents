"""Tests de l'Agent Release (unitaires avec Fakes + intégration IAM sur vrai MinIO)."""
from types import SimpleNamespace
import uuid

from minio.error import S3Error
import pytest

from engine import storage
from engine.agents.qa import agent as qa_agent
from engine.agents.release import agent, ops
from engine.agents.training import agent as training_agent
from tests.fakes import FakeClient
from tests.test_training_agent import FakeTracker, prepare
from tests.test_training_ops import make_df


class FakeBuilder:
    def __init__(self, repo="localhost:5000/mlops-serving"):
        self.repo = repo
        self.calls = []

    def build_and_push(self, dataset_name: str, version: str) -> str:
        tag = ops.image_tag(self.repo, dataset_name, version)
        self.calls.append((dataset_name, version, tag))
        return tag


class FakeDeployer:
    def __init__(self, fail_reason: str | None = None, namespace: str = "mlops-serving"):
        self.fail_reason = fail_reason
        self.namespace = namespace
        self.calls = []

    def deploy(self, *, dataset_name: str, version: str, run_id: str, image: str) -> dict:
        self.calls.append({"dataset_name": dataset_name, "version": version, "run_id": run_id, "image": image})
        deployment = ops.k8s_resource_name(dataset_name)
        if self.fail_reason:
            return {
                "deployed": False,
                "rolled_back": True,
                "namespace": self.namespace,
                "deployment": deployment,
                "reason": self.fail_reason,
            }
        return {
            "deployed": True,
            "rolled_back": False,
            "namespace": self.namespace,
            "deployment": deployment,
            "reason": None,
        }


def _prepare_candidate_and_qa(client: FakeClient, run_id: str = "r1", df=None) -> str:
    dataset_hash = prepare(client, df=make_df(300) if df is None else df)
    training_agent.run("clients", dataset_hash, run_id=run_id, client=client, tracker=FakeTracker())
    qa_agent.run("clients", dataset_hash, run_id=run_id, client=client)
    return dataset_hash


# --- 1. sécurité : refus strict sans approbation ----------------------------------------------

@pytest.mark.parametrize("bad_approval", [False, None, "rejected", "awaiting_approval", "", 0, 1])
def test_release_refuses_to_start_without_approval(bad_approval):
    client, builder, deployer = FakeClient(), FakeBuilder(), FakeDeployer()
    _prepare_candidate_and_qa(client, run_id="r1")

    with pytest.raises(ops.ReleaseError, match="approbation"):
        agent.run("clients", "r1", approval=bad_approval, client=client, builder=builder, deployer=deployer)

    assert builder.calls == []
    assert deployer.calls == []
    assert storage.list_keys("models", "clients/production/", client=client) == []
    assert not storage.exists("reports", "clients/r1/release_report.json", client=client)


# --- 2. promotion nominale v1 puis v2 ---------------------------------------------------------

def test_release_promotes_candidate_versions_and_writes_report():
    client, builder, deployer = FakeClient(), FakeBuilder(), FakeDeployer()
    _prepare_candidate_and_qa(client, run_id="r1")

    out1 = agent.run("clients", "r1", approval=True, client=client, builder=builder, deployer=deployer)
    assert out1["status"] == "deployed" and out1["version"] == "v1" and not out1["rolled_back"]
    assert out1["image"] == "localhost:5000/mlops-serving:clients-v1"
    assert out1["decision"]["agent"] == "release" and out1["decision"]["action"] == "deploy_model"

    prod_meta_1 = storage.get_json("models", "clients/production/metadata.json", client=client)
    assert prod_meta_1["version"] == "v1" and prod_meta_1["previous_version"] is None
    assert prod_meta_1["run_id"] == "r1"
    report_1 = storage.get_json("reports", "clients/r1/release_report.json", client=client)
    assert report_1["status"] == "deployed" and report_1["version"] == "v1"

    # Deuxième release : passage automatique en v2
    h = prod_meta_1["dataset_hash"]
    training_agent.run("clients", h, run_id="r2", client=client, tracker=FakeTracker())
    qa_agent.run("clients", h, run_id="r2", client=client)

    out2 = agent.run("clients", "r2", approval="approved", client=client, builder=builder, deployer=deployer)
    assert out2["version"] == "v2"
    prod_meta_2 = storage.get_json("models", "clients/production/metadata.json", client=client)
    assert prod_meta_2["version"] == "v2" and prod_meta_2["previous_version"] == "v1"
    assert storage.exists("models", "clients/production/versions/v1/model.joblib", client=client)
    assert storage.exists("models", "clients/production/versions/v2/model.joblib", client=client)


# --- 3. rollback automatique K8s + restauration MinIO en cas d'échec --------------------------

def test_release_rolls_back_and_restores_previous_production_on_deploy_failure():
    client = FakeClient()
    _prepare_candidate_and_qa(client, run_id="r1")
    agent.run("clients", "r1", approval=True, client=client, builder=FakeBuilder(), deployer=FakeDeployer())
    v1_bytes = storage.download_bytes("models", "clients/production/model.joblib", client=client)

    # Nouveau candidat r2 dont le déploiement K8s échoue au healthcheck
    h = storage.get_json("models", "clients/production/metadata.json", client=client)["dataset_hash"]
    training_agent.run("clients", h, run_id="r2", client=client, tracker=FakeTracker())
    qa_agent.run("clients", h, run_id="r2", client=client)
    # On différencie les octets du modèle candidat r2 pour vérifier la restauration exacte de v1
    storage.upload_bytes("models", "clients/candidates/r2/model.joblib", b"broken-v2-bytes", client=client)

    out = agent.run(
        "clients",
        "r2",
        approval=True,
        client=client,
        builder=FakeBuilder(),
        deployer=FakeDeployer(fail_reason="readinessProbe /health failed"),
    )
    assert out["status"] == "rolled_back" and out["rolled_back"] is True
    assert out["decision"]["action"] == "rollback_model"

    # Le modèle en production dans MinIO est revenu à v1
    restored_meta = storage.get_json("models", "clients/production/metadata.json", client=client)
    assert restored_meta["version"] == "v1" and restored_meta["run_id"] == "r1"
    assert storage.download_bytes("models", "clients/production/model.joblib", client=client) == v1_bytes

    report = storage.get_json("reports", "clients/r2/release_report.json", client=client)
    assert report["status"] == "rolled_back" and "readinessProbe" in report["rollback_reason"]


def test_release_fails_if_candidate_or_qa_report_missing():
    client = FakeClient()
    with pytest.raises(ops.ReleaseError, match="candidat introuvable"):
        agent.run("clients", "r1", approval=True, client=client, builder=FakeBuilder(), deployer=FakeDeployer())

    dataset_hash = prepare(client, df=make_df(200))
    training_agent.run("clients", dataset_hash, run_id="r1", client=client, tracker=FakeTracker())
    with pytest.raises(ops.ReleaseError, match="rapport QA introuvable"):
        agent.run("clients", "r1", approval=True, client=client, builder=FakeBuilder(), deployer=FakeDeployer())


# --- 4. KubernetesDeployer : kubeconfig dédié obligatoire + kubectl rollout undo --------------

def test_kubernetes_deployer_requires_dedicated_kubeconfig(monkeypatch, tmp_path):
    monkeypatch.delenv("RELEASE_KUBECONFIG", raising=False)
    d_empty = agent.KubernetesDeployer()
    with pytest.raises(ops.ReleaseError, match="RELEASE_KUBECONFIG"):
        d_empty.deploy(dataset_name="adult", version="v1", run_id="r1", image="img:v1")

    d_missing = agent.KubernetesDeployer(kubeconfig=tmp_path / "absent.kubeconfig")
    with pytest.raises(ops.ReleaseError, match="introuvable"):
        d_missing.deploy(dataset_name="adult", version="v1", run_id="r1", image="img:v1")


def test_kubernetes_deployer_triggers_rollout_undo_when_healthcheck_fails(monkeypatch, tmp_path):
    kc = tmp_path / "release.kubeconfig"
    kc.write_text("apiVersion: v1\nkind: Config\n", encoding="utf-8")
    tpl = tmp_path / "deployment.template.yaml"
    tpl.write_text("apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: {{APP_NAME}}\n", encoding="utf-8")

    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        if "rollout" in cmd and "status" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="timed out waiting for condition")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(agent.subprocess, "run", fake_run)
    deployer = agent.KubernetesDeployer(kubeconfig=kc, template_path=tpl)
    res = deployer.deploy(dataset_name="adult", version="v1", run_id="r1", image="reg/s:adult-v1")

    assert res["deployed"] is False and res["rolled_back"] is True
    assert any("apply" in c for c in commands)
    assert any("rollout" in c and "undo" in c and "deployment/model-adult" in c for c in commands)


# --- 5. intégration réelle : conformité stricte avec la politique IAM agent-release -----------

@pytest.mark.integration
def test_release_agent_works_with_real_least_privilege_minio_account():
    try:
        rel_client = storage.get_agent_client("release")
        list(rel_client.list_objects("models", prefix="_probe/"))
    except RuntimeError as exc:
        pytest.skip(str(exc))
    except S3Error as exc:
        if exc.code == "InvalidAccessKeyId":
            pytest.skip("compte agent-release non créé")
        raise
    except Exception as exc:
        pytest.skip(f"MinIO indisponible : {type(exc).__name__}")

    root = storage.get_client()
    storage.ensure_buckets(client=root)
    ds = f"_selftest_rel_{uuid.uuid4().hex[:8]}"
    run_id = "r1"
    h = "sha256:" + "b" * 64
    keys_to_clean = [
        ("models", f"{ds}/candidates/{run_id}/model.joblib"),
        ("models", f"{ds}/candidates/{run_id}/metadata.json"),
        ("models", f"{ds}/production/model.joblib"),
        ("models", f"{ds}/production/metadata.json"),
        ("models", f"{ds}/production/versions/v1/model.joblib"),
        ("models", f"{ds}/production/versions/v1/metadata.json"),
        ("reports", f"{ds}/{run_id}/qa_report.json"),
        ("reports", f"{ds}/{run_id}/release_report.json"),
    ]
    try:
        storage.upload_bytes("models", keys_to_clean[0][1], b"joblib-bytes", client=root)
        storage.put_json("models", keys_to_clean[1][1], {
            "dataset_name": ds, "dataset_hash": h, "run_id": run_id,
            "metrics": {"f1": 0.88}, "numeric_features": ["x1"], "categorical_features": [],
            "author": "nabilbdt", "code_commit": "1234567",
        }, client=root)
        storage.put_json("reports", keys_to_clean[6][1], {
            "dataset_name": ds, "dataset_hash": h, "run_id": run_id,
        }, client=root)

        out = agent.run(
            ds,
            run_id,
            approval=True,
            client=rel_client,
            builder=FakeBuilder(),
            deployer=FakeDeployer(),
        )
        assert out["status"] == "deployed" and out["version"] == "v1"
        assert storage.get_json("models", keys_to_clean[3][1], client=root)["version"] == "v1"
        assert storage.get_json("reports", keys_to_clean[7][1], client=root)["status"] == "deployed"
    finally:
        for bucket, key in keys_to_clean:
            try:
                root.remove_object(bucket, key)
            except Exception:
                pass