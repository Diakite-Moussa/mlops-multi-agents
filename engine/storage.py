"""Couche d'accès à MinIO.

C'est le seul module qui connaît le SDK MinIO : les agents n'importent que celui-ci.
L'organisation des buckets suit le document du projet :

    raw/<nom>/                      datasets bruts + contrat
    datasets/<nom>/<hash>/          clean.csv, quality_report.json
    models/<nom>/<version>/         model.joblib, metadata.json
    reports/<nom>/<run_id>/         qa_report.json, release_report.json
    mlflow/                         artefacts MLflow
"""
import hashlib
import io
import json
import os

from dotenv import load_dotenv
from minio import Minio

load_dotenv()

BUCKETS = ("raw", "datasets", "models", "reports", "mlflow")


# --- connexion ---------------------------------------------------------------

def get_client(user: str | None = None, password: str | None = None) -> Minio:
    """Client MinIO. Sans argument, utilise le compte root du .env.
    (Les comptes dédiés par agent arrivent avec chaque agent.)"""
    user = user or os.getenv("MINIO_ROOT_USER")
    password = password or os.getenv("MINIO_ROOT_PASSWORD")
    if not user or not password:
        raise RuntimeError("MINIO_ROOT_USER / MINIO_ROOT_PASSWORD absents : copie .env.example en .env")
    return Minio(os.getenv("MINIO_ENDPOINT", "localhost:9000"),
                 access_key=user, secret_key=password, secure=False)


def get_agent_client(agent: str) -> Minio:
    """Client MinIO avec le compte DÉDIÉ d'un agent (AGENT_<NOM>_USER / AGENT_<NOM>_PASSWORD).

    Pas de repli sur le compte root : si le compte manque, on échoue plutôt que de donner
    silencieusement tous les droits à l'agent."""
    prefix = f"AGENT_{agent.upper()}_"
    user, password = os.getenv(prefix + "USER"), os.getenv(prefix + "PASSWORD")
    if not user or not password:
        raise RuntimeError(f"{prefix}USER / {prefix}PASSWORD absents du .env : "
                           "lance scripts/setup_agent_accounts.sh après les avoir ajoutés")
    return get_client(user, password)


# --- utilitaires purs ---------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def make_uri(bucket: str, key: str) -> str:
    return f"s3://{bucket}/{key}"


def parse_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://") or "/" not in uri[5:]:
        raise ValueError(f"URI invalide : {uri!r} (attendu s3://<bucket>/<clé>)")
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


# --- chemins imposés par l'organisation du projet -----------------------------

def raw_key(name: str, filename: str) -> str:
    return f"{name}/{filename}"


def dataset_key(name: str, digest: str, filename: str = "clean.csv") -> str:
    return f"{name}/{digest.removeprefix('sha256:')}/{filename}"


def model_key(name: str, version: str, filename: str = "model.joblib") -> str:
    return f"{name}/{version}/{filename}"


def report_key(name: str, run_id: str, filename: str) -> str:
    return f"{name}/{run_id}/{filename}"


# --- lecture / écriture --------------------------------------------------------

def upload_bytes(bucket, key, data: bytes, content_type="application/octet-stream", client=None) -> str:
    client = client or get_client()
    client.put_object(bucket, key, io.BytesIO(data), length=len(data), content_type=content_type)
    return make_uri(bucket, key)


def download_bytes(bucket, key, client=None) -> bytes:
    client = client or get_client()
    resp = client.get_object(bucket, key)
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()


def list_keys(bucket, prefix="", client=None) -> list[str]:
    client = client or get_client()
    return sorted(o.object_name for o in client.list_objects(bucket, prefix=prefix, recursive=True))


def exists(bucket, key, client=None) -> bool:
    return key in list_keys(bucket, prefix=key, client=client)


def put_json(bucket, key, obj, client=None) -> str:
    data = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    return upload_bytes(bucket, key, data, content_type="application/json", client=client)


def get_json(bucket, key, client=None):
    return json.loads(download_bytes(bucket, key, client=client))


def ensure_buckets(client=None) -> list[str]:
    """Crée les buckets manquants et renvoie la liste de ceux qui viennent d'être créés."""
    client = client or get_client()
    created = []
    for bucket in BUCKETS:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
            created.append(bucket)
    return created
