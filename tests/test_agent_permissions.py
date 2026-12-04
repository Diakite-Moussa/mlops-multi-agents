import uuid

import pytest
from minio.error import S3Error

from engine import storage


def test_agent_client_requires_dedicated_account(monkeypatch):
    monkeypatch.delenv("AGENT_DATA_USER", raising=False)
    monkeypatch.delenv("AGENT_DATA_PASSWORD", raising=False)
    with pytest.raises(RuntimeError, match="AGENT_DATA_USER"):
        storage.get_agent_client("data")       # jamais de repli sur root


def _agent_data_client():
    """Client du compte agent-data, ou test ignoré si MinIO/le compte n'existent pas."""
    try:
        client = storage.get_agent_client("data")
        list(client.list_objects("raw", prefix="_probe/"))
    except RuntimeError as e:
        pytest.skip(str(e))
    except S3Error as e:
        if e.code == "InvalidAccessKeyId":
            pytest.skip("compte agent-data non créé : bash scripts/setup_agent_accounts.sh")
        raise
    except Exception as e:
        pytest.skip(f"MinIO indisponible : {type(e).__name__}")
    return client


@pytest.mark.integration
def test_agent_data_has_least_privilege():
    agent = _agent_data_client()
    root = storage.get_client()
    storage.ensure_buckets(client=root)
    key = f"_selftest/{uuid.uuid4().hex}.txt"
    try:
        # autorisé : écrire et relire dans datasets, lire raw
        storage.upload_bytes("datasets", key, b"ok", client=agent)
        assert storage.download_bytes("datasets", key, client=agent) == b"ok"
        list(agent.list_objects("raw"))

        # interdit : écrire ailleurs que dans datasets
        for bucket in ("raw", "models", "reports", "mlflow"):
            with pytest.raises(S3Error) as e:
                storage.upload_bytes(bucket, key, b"interdit", client=agent)
            assert e.value.code == "AccessDenied", bucket

        # interdit : même lire models et reports
        for bucket in ("models", "reports"):
            with pytest.raises(S3Error) as e:
                list(agent.list_objects(bucket))
            assert e.value.code == "AccessDenied", bucket
    finally:                                   # nettoyage avec le compte root
        for bucket in ("datasets", "raw", "models", "reports", "mlflow"):
            try:
                root.remove_object(bucket, key)
            except Exception:
                pass