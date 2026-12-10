import uuid

import pytest

from engine import storage
from tests.fakes import FakeClient


# --- utilitaires purs ---------------------------------------------------------

def test_sha256_is_stable_and_prefixed():
    assert storage.sha256_bytes(b"abc") == storage.sha256_bytes(b"abc")
    assert storage.sha256_bytes(b"abc") != storage.sha256_bytes(b"abd")
    assert storage.sha256_bytes(b"abc").startswith("sha256:")


def test_uri_roundtrip():
    uri = storage.make_uri("datasets", "clients/abc/clean.csv")
    assert uri == "s3://datasets/clients/abc/clean.csv"
    assert storage.parse_uri(uri) == ("datasets", "clients/abc/clean.csv")


@pytest.mark.parametrize("bad", ["datasets/x.csv", "s3://", "s3://bucket", "http://x/y"])
def test_parse_uri_rejects_invalid(bad):
    with pytest.raises(ValueError):
        storage.parse_uri(bad)


def test_key_layout_follows_project_spec():
    digest = "sha256:" + "ab" * 32
    assert storage.raw_key("clients", "clients.csv") == "clients/clients.csv"
    assert storage.dataset_key("clients", digest) == "clients/" + "ab" * 32 + "/clean.csv"
    assert storage.dataset_key("clients", digest, "quality_report.json").endswith("/quality_report.json")
    assert storage.model_key("clients", "v3") == "clients/v3/model.joblib"
    assert storage.report_key("clients", "run42", "qa_report.json") == "clients/run42/qa_report.json"


# --- lecture / écriture (faux client) -----------------------------------------

def test_upload_download_roundtrip():
    c = FakeClient()
    uri = storage.upload_bytes("raw", "a/b.csv", b"x,y\n1,2\n", client=c)
    assert uri == "s3://raw/a/b.csv"
    assert storage.download_bytes("raw", "a/b.csv", client=c) == b"x,y\n1,2\n"


def test_exists_is_exact_not_prefix():
    c = FakeClient()
    storage.upload_bytes("raw", "a/b.csv", b"1", client=c)
    assert storage.exists("raw", "a/b.csv", client=c)
    assert not storage.exists("raw", "a/b", client=c)          # simple préfixe : pas un objet
    assert not storage.exists("raw", "a/b.csv.bak", client=c)
    assert not storage.exists("models", "a/b.csv", client=c)   # autre bucket


def test_list_keys_filters_by_prefix_and_bucket():
    c = FakeClient()
    for bucket, key in [("raw", "a/1.csv"), ("raw", "a/2.csv"), ("raw", "b/1.csv"), ("models", "a/m.pkl")]:
        storage.upload_bytes(bucket, key, b"1", client=c)
    assert storage.list_keys("raw", "a/", client=c) == ["a/1.csv", "a/2.csv"]
    assert storage.list_keys("models", client=c) == ["a/m.pkl"]


def test_json_roundtrip_keeps_accents():
    c = FakeClient()
    storage.put_json("reports", "x/run/qa.json", {"décision": "refus", "n": 3}, client=c)
    assert storage.get_json("reports", "x/run/qa.json", client=c) == {"décision": "refus", "n": 3}


def test_ensure_buckets_is_idempotent():
    c = FakeClient()
    assert storage.ensure_buckets(client=c) == list(storage.BUCKETS)
    assert storage.ensure_buckets(client=c) == []
    assert set(storage.BUCKETS) == {"raw", "datasets", "models", "reports", "mlflow"}


def test_get_client_requires_credentials(monkeypatch):
    monkeypatch.delenv("MINIO_ROOT_USER", raising=False)
    monkeypatch.delenv("MINIO_ROOT_PASSWORD", raising=False)
    with pytest.raises(RuntimeError, match=".env"):
        storage.get_client()


# --- intégration : vrai MinIO (ignoré s'il n'est pas démarré) -------------------

@pytest.mark.integration
def test_real_minio_roundtrip():
    try:
        client = storage.get_client()
        client.list_buckets()
    except Exception as e:
        pytest.skip(f"MinIO indisponible : {type(e).__name__}")
    storage.ensure_buckets(client=client)
    key = f"_selftest/{uuid.uuid4().hex}.txt"
    try:
        storage.upload_bytes("raw", key, b"hello", client=client)
        assert storage.exists("raw", key, client=client)
        assert storage.download_bytes("raw", key, client=client) == b"hello"
        assert key in storage.list_keys("raw", "_selftest/", client=client)
    finally:
        client.remove_object("raw", key)
    assert not storage.exists("raw", key, client=client)
