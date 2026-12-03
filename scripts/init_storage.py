"""Crée les buckets MinIO du projet (idempotent).

Usage : python -m scripts.init_storage
"""
from engine import storage

created = storage.ensure_buckets()
for bucket in storage.BUCKETS:
    print(("créé        : " if bucket in created else "existe déjà : ") + bucket)
