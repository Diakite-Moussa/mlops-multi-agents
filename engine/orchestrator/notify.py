"""Notification en cas d'échec du pipeline (webhook optionnel + log structuré)."""
import logging
import os
from datetime import datetime, timezone

import httpx

logger = logging.getLogger(__name__)


def notify_failure(run_id: str, dataset_name: str, error: str, webhook_url: str | None = None) -> dict:
    url = webhook_url if webhook_url is not None else os.getenv("NOTIFY_WEBHOOK_URL", "")
    payload = {
        "event": "pipeline_failed",
        "run_id": run_id,
        "dataset_name": dataset_name,
        "error": error,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    logger.error("Échec pipeline run_id=%s dataset=%s : %s", run_id, dataset_name, error)
    sent = False
    delivery_error = None
    if url:
        try:
            resp = httpx.post(url, json=payload, timeout=5.0)
            resp.raise_for_status()
            sent = True
        except Exception as exc:
            delivery_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Notification webhook non envoyée : %s", delivery_error)
    return {"sent": sent, "channel": "webhook" if url else "log", "error": delivery_error, "payload": payload}