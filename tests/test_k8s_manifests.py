"""Validation hors-ligne des manifestes Kubernetes et des règles RBAC."""
from pathlib import Path

import yaml

from engine.agents.release import ops

K8S_DIR = Path(__file__).resolve().parent.parent / "k8s"


def test_rbac_is_strictly_namespace_scoped_without_wildcards():
    docs = list(yaml.safe_load_all((K8S_DIR / "rbac.yaml").read_text(encoding="utf-8")))
    kinds = {d["kind"] for d in docs}
    assert kinds == {"ServiceAccount", "Role", "RoleBinding"}
    assert "ClusterRole" not in kinds and "ClusterRoleBinding" not in kinds

    for doc in docs:
        assert doc["metadata"]["namespace"] == "mlops-serving"

    role = next(d for d in docs if d["kind"] == "Role")
    for rule in role["rules"]:
        assert "*" not in rule["resources"]
        assert "*" not in rule["verbs"]
        assert "secrets" not in rule["resources"]


def test_deployment_template_renders_valid_progressive_k8s_objects():
    raw = (K8S_DIR / "deployment.template.yaml").read_text(encoding="utf-8")
    rendered = ops.render_manifest(
        raw,
        dataset_name="california-housing",
        version="v1",
        run_id="run-42",
        image="localhost:5050/mlops-serving:california-housing-v1",
        namespace="mlops-serving",
        minio_endpoint="host.minikube.internal:9000",
    )
    docs = list(yaml.safe_load_all(rendered))
    assert [d["kind"] for d in docs] == ["Deployment", "Service"]

    dep, svc = docs
    assert dep["metadata"]["name"] == "model-california-housing"
    assert dep["spec"]["strategy"]["type"] == "RollingUpdate"
    assert dep["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] == 0

    container = dep["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == "localhost:5050/mlops-serving:california-housing-v1"
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"

    env_map = {e["name"]: e.get("value") for e in container["env"]}
    assert env_map["DATASET_NAME"] == "california-housing"
    assert svc["metadata"]["name"] == "model-california-housing"