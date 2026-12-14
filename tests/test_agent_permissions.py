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


@pytest.mark.integration
def test_agent_training_has_least_privilege():
    try:
        agent = storage.get_agent_client("training")
        list(agent.list_objects("datasets", prefix="_probe/"))
    except RuntimeError as e:
        pytest.skip(str(e))
    except S3Error as e:
        if e.code == "InvalidAccessKeyId":
            pytest.skip("compte agent-training non créé : bash scripts/setup_agent_accounts.sh")
        raise
    except Exception as e:
        pytest.skip(f"MinIO indisponible : {type(e).__name__}")

    root = storage.get_client()
    storage.ensure_buckets(client=root)
    u = uuid.uuid4().hex
    created = [("raw", f"_selftest/{u}/contract.yaml"), ("raw", f"_selftest/{u}/secret.csv"),
               ("models", f"_selftest/candidates/{u}.txt"),
               ("models", f"_selftest/production/{u}.txt"), ("datasets", f"_selftest/{u}.txt")]
    try:
        storage.upload_bytes("raw", created[0][1], b"contrat", client=root)
        storage.upload_bytes("raw", created[1][1], b"a,b", client=root)

        # autorisé : lire un contrat, écrire un candidat
        assert storage.download_bytes("raw", created[0][1], client=agent) == b"contrat"
        storage.upload_bytes("models", created[2][1], b"ok", client=agent)

        # interdit : lire un CSV brut, écrire hors candidates/, écrire un dataset
        with pytest.raises(S3Error) as e:
            storage.download_bytes("raw", created[1][1], client=agent)
        assert e.value.code == "AccessDenied"
        for bucket, key in created[3:]:
            with pytest.raises(S3Error) as e:
                storage.upload_bytes(bucket, key, b"interdit", client=agent)
            assert e.value.code == "AccessDenied", (bucket, key)
    finally:
        for bucket, key in created:
            try:
                root.remove_object(bucket, key)
            except Exception:
                pass


@pytest.mark.integration
def test_agent_qa_has_least_privilege():
    try:
        agent = storage.get_agent_client("qa")
        list(agent.list_objects("datasets", prefix="_probe/"))
    except RuntimeError as e:
        pytest.skip(str(e))
    except S3Error as e:
        if e.code == "InvalidAccessKeyId":
            pytest.skip("compte agent-qa non créé : bash scripts/setup_agent_accounts.sh")
        raise
    except Exception as e:
        pytest.skip(f"MinIO indisponible : {type(e).__name__}")

    root = storage.get_client()
    storage.ensure_buckets(client=root)
    u = uuid.uuid4().hex
    contract = ("raw", f"_selftest/{u}/contract.yaml")
    secret = ("raw", f"_selftest/{u}/secret.csv")
    model = ("models", f"_selftest/production/{u}.txt")
    dataset = ("datasets", f"_selftest/{u}.txt")
    report = ("reports", f"_selftest/{u}/qa_report.json")
    other_report = ("reports", f"_selftest/{u}/release_report.json")
    to_clean = [contract, secret, model, dataset, report, other_report]
    try:
        for bucket, key in (contract, secret, model, dataset):
            storage.upload_bytes(bucket, key, b"x", client=root)

        # autorisé : lire contrat, dataset et modèle ; écrire son rapport QA
        for bucket, key in (contract, model, dataset):
            assert storage.download_bytes(bucket, key, client=agent) == b"x"
        storage.upload_bytes(*report, b"{}", client=agent)

        # interdit : lire un CSV brut
        with pytest.raises(S3Error) as e:
            storage.download_bytes(*secret, client=agent)
        assert e.value.code == "AccessDenied"

        # interdit : écrire ailleurs que son rapport QA
        for bucket, key in (model, dataset, secret, other_report, ("mlflow", f"_selftest/{u}.txt")):
            with pytest.raises(S3Error) as e:
                storage.upload_bytes(bucket, key, b"interdit", client=agent)
            assert e.value.code == "AccessDenied", (bucket, key)
            to_clean.append((bucket, key))
    finally:
        for bucket, key in to_clean:
            try:
                root.remove_object(bucket, key)
            except Exception:
                pass


@pytest.mark.integration
def test_agent_release_has_least_privilege():
    try:
        agent = storage.get_agent_client("release")
        list(agent.list_objects("models", prefix="_probe/"))
    except RuntimeError as e:
        pytest.skip(str(e))
    except S3Error as e:
        if e.code == "InvalidAccessKeyId":
            pytest.skip("compte agent-release non créé : bash scripts/setup_agent_accounts.sh")
        raise
    except Exception as e:
        pytest.skip(f"MinIO indisponible : {type(e).__name__}")

    root = storage.get_client()
    storage.ensure_buckets(client=root)
    u = uuid.uuid4().hex
    candidate = ("models", f"_selftest/candidates/{u}/model.joblib")
    qa_report = ("reports", f"_selftest/{u}/qa_report.json")
    dataset = ("datasets", f"_selftest/{u}.txt")
    secret = ("raw", f"_selftest/{u}/secret.csv")
    production = ("models", f"_selftest/production/{u}.txt")
    release_report = ("reports", f"_selftest/{u}/release_report.json")
    evil_candidate = ("models", f"_selftest/candidates/{u}/evil.txt")
    to_clean = [candidate, qa_report, dataset, secret, production, release_report]
    try:
        for bucket, key in (candidate, qa_report, dataset, secret):
            storage.upload_bytes(bucket, key, b"x", client=root)

        # autorisé : lire le candidat et le rapport QA ; promouvoir et publier son rapport
        for bucket, key in (candidate, qa_report):
            assert storage.download_bytes(bucket, key, client=agent) == b"x"
        storage.upload_bytes(*production, b"modele", client=agent)
        storage.upload_bytes(*release_report, b"{}", client=agent)

        # interdit : lire les datasets et les données brutes
        for bucket, key in (dataset, secret):
            with pytest.raises(S3Error) as e:
                storage.download_bytes(bucket, key, client=agent)
            assert e.value.code == "AccessDenied", (bucket, key)

        # interdit : écrire ailleurs que production/ et son rapport
        for bucket, key in (evil_candidate, dataset, secret, qa_report,
                            ("mlflow", f"_selftest/{u}.txt")):
            with pytest.raises(S3Error) as e:
                storage.upload_bytes(bucket, key, b"interdit", client=agent)
            assert e.value.code == "AccessDenied", (bucket, key)
            to_clean.append((bucket, key))
    finally:
        for bucket, key in to_clean:
            try:
                root.remove_object(bucket, key)
            except Exception:
                pass
