"""Agent Release : candidat approuvé -> promotion MinIO, image Docker, déploiement K8s (+ rollback).

Droits (compte agent-release) : lit models/* et reports/*/*/qa_report.json ; écrit uniquement
dans models/*/production/* et reports/*/*/release_report.json. Seul agent détenteur de RELEASE_KUBECONFIG.
"""
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from minio.error import S3Error

from engine import storage
from engine.agents.release import ops

DEFAULT_TEMPLATE_PATH = Path("k8s/deployment.template.yaml")
DEFAULT_DOCKERFILE_PATH = Path("serving/Dockerfile")
DEFAULT_DOCKER_CONTEXT = Path("serving")


# --- adaptateurs d'infrastructure (remplacés par des Fakes dans les tests unitaires) -----------

class DockerImageBuilder:
    """Construit l'image unique FastAPI, la taggue avec la version du modèle et la pousse."""

    def __init__(
        self,
        repository: str | None = None,
        dockerfile: str | Path = DEFAULT_DOCKERFILE_PATH,
        context_dir: str | Path = DEFAULT_DOCKER_CONTEXT,
        push: bool | None = None,
    ):
        self.repository = repository or os.getenv("SERVING_IMAGE_REPO", "localhost:5050/mlops-serving")
        self.dockerfile = Path(dockerfile)
        self.context_dir = Path(context_dir)
        if push is None:
            self.push = os.getenv("SERVING_IMAGE_PUSH", "true").lower() in ("1", "true", "yes")
        else:
            self.push = push

    def build_and_push(self, dataset_name: str, version: str) -> str:
        tag = ops.image_tag(self.repository, dataset_name, version)
        build_cmd = [
            "docker", "build",
            "-t", tag,
            "-f", str(self.dockerfile),
            str(self.context_dir),
        ]
        res = subprocess.run(build_cmd, capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            raise ops.ReleaseError(f"échec docker build ({tag}) : {res.stderr.strip() or res.stdout.strip()}")

        if self.push:
            push_cmd = ["docker", "push", tag]
            res = subprocess.run(push_cmd, capture_output=True, text=True, timeout=300)
            if res.returncode != 0:
                raise ops.ReleaseError(f"échec docker push ({tag}) : {res.stderr.strip() or res.stdout.strip()}")
        return tag


class KubernetesDeployer:
    """Applique le déploiement K8s par dataset, attend les healthchecks et rollback en cas d'échec."""

    def __init__(
        self,
        kubeconfig: str | Path | None = None,
        namespace: str | None = None,
        minio_endpoint: str | None = None,
        template_path: str | Path = DEFAULT_TEMPLATE_PATH,
        rollout_timeout: str | None = None,
    ):
        raw_kc = kubeconfig if kubeconfig is not None else os.getenv("RELEASE_KUBECONFIG", "")
        self.kubeconfig = str(raw_kc).strip()
        self.namespace = namespace or os.getenv("K8S_SERVING_NAMESPACE", "mlops-serving")
        self.minio_endpoint = minio_endpoint or os.getenv("K8S_MINIO_ENDPOINT", "host.minikube.internal:9000")
        self.template_path = Path(template_path)
        self.rollout_timeout = rollout_timeout or os.getenv("K8S_ROLLOUT_TIMEOUT", "90s")

    def _require_kubeconfig(self) -> str:
        if not self.kubeconfig:
            raise ops.ReleaseError(
                "RELEASE_KUBECONFIG absent : l'Agent Release refuse d'utiliser le kubeconfig admin par défaut"
            )
        if not Path(self.kubeconfig).is_file():
            raise ops.ReleaseError(f"fichier RELEASE_KUBECONFIG introuvable : {self.kubeconfig}")
        return self.kubeconfig

    def _kubectl(self, args: list[str], *, input_text: str | None = None, timeout: int = 120):
        kc = self._require_kubeconfig()
        cmd = ["kubectl", "--kubeconfig", kc, "-n", self.namespace, *args]
        return subprocess.run(cmd, input=input_text, capture_output=True, text=True, timeout=timeout)

    def rollback(self, deployment_name: str) -> tuple[bool, str]:
        res = self._kubectl(["rollout", "undo", f"deployment/{deployment_name}"], timeout=60)
        detail = (res.stdout or res.stderr).strip()
        return res.returncode == 0, detail

    def deploy(self, *, dataset_name: str, version: str, run_id: str, image: str) -> dict[str, Any]:
        self._require_kubeconfig()
        if not self.template_path.is_file():
            raise ops.ReleaseError(f"template Kubernetes introuvable : {self.template_path}")

        deployment_name = ops.k8s_resource_name(dataset_name)
        manifest = ops.render_manifest(
            self.template_path.read_text(encoding="utf-8"),
            dataset_name=dataset_name,
            version=version,
            run_id=run_id,
            image=image,
            namespace=self.namespace,
            minio_endpoint=self.minio_endpoint,
        )

        apply_res = self._kubectl(["apply", "-f", "-"], input_text=manifest, timeout=60)
        if apply_res.returncode != 0:
            err = apply_res.stderr.strip() or apply_res.stdout.strip()
            raise ops.ReleaseError(f"échec kubectl apply ({deployment_name}) : {err}")

        status_res = self._kubectl(
            ["rollout", "status", f"deployment/{deployment_name}", f"--timeout={self.rollout_timeout}"],
            timeout=180,
        )
        if status_res.returncode != 0:
            reason = status_res.stderr.strip() or status_res.stdout.strip() or "healthcheck timeout"
            undo_ok, undo_detail = self.rollback(deployment_name)
            full_reason = f"{reason} (rollout undo: {'ok' if undo_ok else undo_detail})"
            return {
                "deployed": False,
                "rolled_back": True,
                "namespace": self.namespace,
                "deployment": deployment_name,
                "reason": full_reason,
            }

        return {
            "deployed": True,
            "rolled_back": False,
            "namespace": self.namespace,
            "deployment": deployment_name,
            "reason": None,
        }


# --- lecture sécurisée sans ListBucket sur reports/ --------------------------------------------

def _load_qa_report(dataset_name: str, run_id: str, client) -> tuple[str, dict[str, Any]]:
    key = storage.report_key(dataset_name, run_id, "qa_report.json")
    try:
        return key, storage.get_json("reports", key, client=client)
    except KeyError as exc:
        raise ops.ReleaseError(f"rapport QA introuvable : s3://reports/{key}") from exc
    except S3Error as exc:
        if exc.code in ("NoSuchKey", "NoSuchObject"):
            raise ops.ReleaseError(f"rapport QA introuvable : s3://reports/{key}") from exc
        raise


# --- exécution principale de l'Agent Release ---------------------------------------------------

def run(
    dataset_name: str,
    run_id: str,
    *,
    approval: Any = None,
    client=None,
    builder=None,
    deployer=None,
) -> dict[str, Any]:
    # 1. Règle absolue : aucune action sans approbation explicite
    ops.require_approval(approval)

    client = client or storage.get_agent_client("release")
    builder = builder or DockerImageBuilder()
    deployer = deployer or KubernetesDeployer()

    # 2. Chargement et vérification du candidat et de son rapport QA
    cand_prefix = f"candidates/{run_id}"
    cand_model_key = storage.model_key(dataset_name, cand_prefix, "model.joblib")
    cand_meta_key = storage.model_key(dataset_name, cand_prefix, "metadata.json")
    if not storage.exists("models", cand_model_key, client=client):
        raise ops.ReleaseError(f"modèle candidat introuvable : s3://models/{cand_model_key}")
    if not storage.exists("models", cand_meta_key, client=client):
        raise ops.ReleaseError(f"métadonnées du candidat introuvables : s3://models/{cand_meta_key}")

    cand_meta = storage.get_json("models", cand_meta_key, client=client)
    ops.validate_candidate_metadata(cand_meta, dataset_name, run_id)
    cand_model_bytes = storage.download_bytes("models", cand_model_key, client=client)

    qa_key, qa_report = _load_qa_report(dataset_name, run_id, client)
    if qa_report.get("dataset_hash") != cand_meta["dataset_hash"]:
        raise ops.ReleaseError("incohérence : dataset_hash différent entre le candidat et qa_report.json")

    # 3. Sauvegarde de la production courante (pour calcul de version et restauration si rollback)
    prod_model_key = storage.model_key(dataset_name, "production", "model.joblib")
    prod_meta_key = storage.model_key(dataset_name, "production", "metadata.json")
    if storage.exists("models", prod_meta_key, client=client) and storage.exists("models", prod_model_key, client=client):
        prev_meta = storage.get_json("models", prod_meta_key, client=client)
        prev_model_bytes = storage.download_bytes("models", prod_model_key, client=client)
        previous_version = prev_meta.get("version")
    else:
        prev_meta, prev_model_bytes, previous_version = None, None, None

    version = ops.next_version(prev_meta)

    # 4. Build & push de l'image Docker avant de toucher à production/
    image = builder.build_and_push(dataset_name, version)

    # 5. Promotion dans models/<nom>/production/ (+ archive sous production/versions/<version>/)
    now = datetime.now(timezone.utc).isoformat()
    prod_meta = ops.build_production_metadata(
        cand_meta,
        version=version,
        image=image,
        promoted_at=now,
        previous_version=previous_version,
    )

    ver_prefix = f"production/versions/{version}"
    storage.upload_bytes("models", storage.model_key(dataset_name, ver_prefix, "model.joblib"),
                         cand_model_bytes, client=client)
    storage.put_json("models", storage.model_key(dataset_name, ver_prefix, "metadata.json"),
                     prod_meta, client=client)

    prod_model_uri = storage.upload_bytes("models", prod_model_key, cand_model_bytes, client=client)
    prod_meta_uri = storage.put_json("models", prod_meta_key, prod_meta, client=client)

    # 6. Déploiement progressif sur Kubernetes ; en cas d'échec, rollback K8s + restauration MinIO
    deploy_out = deployer.deploy(dataset_name=dataset_name, version=version, run_id=run_id, image=image)
    rolled_back = bool(deploy_out.get("rolled_back", False))

    if not deploy_out.get("deployed", False):
        if prev_meta is not None and prev_model_bytes is not None:
            storage.upload_bytes("models", prod_model_key, prev_model_bytes, client=client)
            storage.put_json("models", prod_meta_key, prev_meta, client=client)
        status = "rolled_back"
        action = "rollback_model"
        why = f"échec rollout Kubernetes ({deploy_out.get('reason')}) : rollback automatique effectué"
    else:
        status = "deployed"
        action = "deploy_model"
        why = f"modèle {version} promu et déployé sur {deploy_out['namespace']}/{deploy_out['deployment']}"

    # 7. Publication du rapport de déploiement dans reports/<nom>/<run_id>/release_report.json
    qa_report_uri = storage.make_uri("reports", qa_key)
    report = ops.build_release_report(
        dataset_name=dataset_name,
        run_id=run_id,
        dataset_hash=cand_meta["dataset_hash"],
        version=version,
        previous_version=previous_version,
        image=image,
        namespace=deploy_out["namespace"],
        deployment_name=deploy_out["deployment"],
        status=status,
        rolled_back=rolled_back,
        rollback_reason=deploy_out.get("reason"),
        production_model_uri=prod_model_uri,
        qa_report_uri=qa_report_uri,
        released_at=now,
        metrics=cand_meta["metrics"],
    )
    release_report_key = storage.report_key(dataset_name, run_id, "release_report.json")
    release_report_uri = storage.put_json("reports", release_report_key, report, client=client)

    return {
        "dataset_name": dataset_name,
        "run_id": run_id,
        "version": version,
        "image": image,
        "status": status,
        "rolled_back": rolled_back,
        "production_model_uri": prod_model_uri,
        "production_metadata_uri": prod_meta_uri,
        "release_report": report,
        "release_report_uri": release_report_uri,
        "decision": {
            "agent": "release",
            "ts": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "why": why,
            "inputs": {
                "candidate_model_uri": storage.make_uri("models", cand_model_key),
                "qa_report_uri": qa_report_uri,
                "approval": True,
            },
            "outputs": {
                "version": version,
                "image": image,
                "status": status,
                "production_model_uri": prod_model_uri,
                "release_report_uri": release_report_uri,
            },
        },
    }