"""Opérations pures de l'Agent Release : aucun accès MinIO, Docker ou Kubernetes."""
import re
from typing import Any

_VERSION_RE = re.compile(r"^v([1-9][0-9]*)$")
_PLACEHOLDER_RE = re.compile(r"\{\{[A-Z0-9_]+\}\}")


class ReleaseError(ValueError):
    """Déploiement impossible ou refusé : le message est lisible par un humain."""


# --- 1. garde-fou d'approbation (règle de sécurité du cahier des charges) ----------------------

def require_approval(approval: Any) -> None:
    """Refuse strictement le déploiement si l'approbation n'est pas explicite."""
    # En Python, bool("rejected") == True et 1 == True : on teste donc l'identité booléenne
    # stricte (True) ou la chaîne explicite "approved".
    if not (approval is True or approval == "approved"):
        raise ReleaseError(
            f"déploiement refusé : approbation requise avant toute release (reçu : {approval!r})"
        )


# --- 2. validation du candidat et calcul de version --------------------------------------------

def validate_candidate_metadata(metadata: dict[str, Any], dataset_name: str, run_id: str) -> None:
    """Vérifie que metadata.json contient tout ce dont le serving et le registre ont besoin."""
    if not isinstance(metadata, dict):
        raise ReleaseError("métadonnées du candidat invalides (objet JSON attendu)")
    if metadata.get("dataset_name") != dataset_name:
        raise ReleaseError(
            f"le candidat appartient à {metadata.get('dataset_name')!r}, pas à {dataset_name!r}"
        )
    if metadata.get("run_id") != run_id:
        raise ReleaseError(
            f"le candidat porte run_id={metadata.get('run_id')!r}, attendu {run_id!r}"
        )
    if not metadata.get("dataset_hash"):
        raise ReleaseError("dataset_hash absent des métadonnées du candidat")
    if not isinstance(metadata.get("metrics"), dict) or not metadata["metrics"]:
        raise ReleaseError("metrics absentes ou vides dans les métadonnées du candidat")

    num = metadata.get("numeric_features")
    cat = metadata.get("categorical_features")
    if not isinstance(num, list) or not isinstance(cat, list) or (not num and not cat):
        raise ReleaseError(
            "schéma de features (numeric_features / categorical_features) absent ou vide"
        )


def next_version(current_production_meta: dict[str, Any] | None) -> str:
    """Calcule la prochaine version du modèle (v1, v2, v3...)."""
    if current_production_meta is None:
        return "v1"
    raw = current_production_meta.get("version")
    if raw is None:
        return "v2"
    match = _VERSION_RE.match(str(raw))
    if not match:
        raise ReleaseError(f"version de production existante illisible : {raw!r} (attendu v1, v2...)")
    return f"v{int(match.group(1)) + 1}"


# --- 3. nommage Docker & Kubernetes (DNS-1123 compatible même avec underscores) ----------------

def k8s_resource_name(dataset_name: str) -> str:
    """Nom Kubernetes valide (a-z, 0-9, -) pour isoler un déploiement par dataset."""
    slug = re.sub(r"[^a-z0-9-]+", "-", dataset_name.lower()).strip("-")
    if not slug:
        raise ReleaseError(f"nom de dataset incompatible avec Kubernetes : {dataset_name!r}")
    return f"model-{slug}"[:63].rstrip("-")


def image_tag(repository: str, dataset_name: str, version: str) -> str:
    """Tag d'image Docker versionné par dataset et version du modèle."""
    repo = repository.strip().rstrip(":/")
    if not repo:
        raise ReleaseError("nom du dépôt d'image Docker vide")
    slug = re.sub(r"[^a-z0-9._-]+", "-", dataset_name.lower()).strip("-")
    return f"{repo}:{slug}-{version}"


def build_production_metadata(
    candidate_meta: dict[str, Any],
    *,
    version: str,
    image: str,
    promoted_at: str,
    previous_version: str | None = None,
) -> dict[str, Any]:
    """Enrichit les métadonnées du candidat lors de sa promotion en production."""
    return {
        **candidate_meta,
        "version": version,
        "image": image,
        "promoted_at": promoted_at,
        "previous_version": previous_version,
    }


# --- 4. rendu du manifeste Kubernetes et du rapport de release ---------------------------------

def render_manifest(
    template: str,
    *,
    dataset_name: str,
    version: str,
    run_id: str,
    image: str,
    namespace: str,
    minio_endpoint: str,
    secret_name: str = "minio-serving-credentials",
) -> str:
    """Injecte les paramètres du dataset dans le template YAML Kubernetes."""
    replacements = {
        "{{APP_NAME}}": k8s_resource_name(dataset_name),
        "{{DATASET_NAME}}": dataset_name,
        "{{MODEL_VERSION}}": version,
        "{{RUN_ID}}": run_id,
        "{{IMAGE}}": image,
        "{{NAMESPACE}}": namespace,
        "{{MINIO_ENDPOINT}}": minio_endpoint,
        "{{SECRET_NAME}}": secret_name,
    }
    rendered = template
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, str(value))

    leftover = _PLACEHOLDER_RE.findall(rendered)
    if leftover:
        raise ReleaseError(f"placeholders non remplacés dans le manifeste K8s : {', '.join(sorted(set(leftover)))}")
    return rendered


def build_release_report(
    *,
    dataset_name: str,
    run_id: str,
    dataset_hash: str,
    version: str,
    previous_version: str | None,
    image: str,
    namespace: str,
    deployment_name: str,
    status: str,
    rolled_back: bool,
    rollback_reason: str | None,
    production_model_uri: str,
    qa_report_uri: str,
    released_at: str,
    metrics: dict[str, float],
) -> dict[str, Any]:
    """Construit le rapport JSON publié dans s3://reports/<nom>/<run_id>/release_report.json."""
    return {
        "dataset_name": dataset_name,
        "run_id": run_id,
        "dataset_hash": dataset_hash,
        "version": version,
        "previous_version": previous_version,
        "image": image,
        "kubernetes": {
            "namespace": namespace,
            "deployment": deployment_name,
        },
        "status": status,
        "rolled_back": rolled_back,
        "rollback_reason": rollback_reason,
        "production_model_uri": production_model_uri,
        "qa_report_uri": qa_report_uri,
        "released_at": released_at,
        "metrics": metrics,
    }