"""Client LLM extensible (Groq par défaut) avec fallback déterministe.

Le LLM sert uniquement à synthétiser et justifier les rapports :
les métriques et décisions du Quality Gate restent 100 % déterministes.
"""
import json
import os
import time
from typing import Protocol

import httpx


class LLMProvider(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> dict: ...


class GroqProvider:
    """Fournisseur Groq via API OpenAI-compatible."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = "https://api.groq.com/openai/v1/chat/completions",
        timeout: float = 10.0,
    ):
        self.api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")
        self.model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self.base_url = base_url
        self.timeout = timeout

    def generate(self, system_prompt: str, user_prompt: str) -> dict:
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY absente")
        resp = httpx.post(
            self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        usage = body.get("usage", {})
        return {
            "text": body["choices"][0]["message"]["content"].strip(),
            "provider": "groq",
            "model": self.model,
            "usage": {
                "calls": 1,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            },
        }


def get_provider() -> LLMProvider | None:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "groq":
        return GroqProvider()
    if provider in ("none", "off", "disabled"):
        return None
    raise ValueError(f"fournisseur LLM inconnu : {provider}")


def deterministic_qa_summary(dataset_name: str, qa_report: dict, gate_decision: dict) -> str:
    """Résumé structuré sans LLM (utilisé en fallback ou si aucune clé API n'est configurée)."""
    nr = qa_report["non_regression"]
    verdict = "VALIDÉ par le gate" if gate_decision["passed"] else "BLOQUÉ par le gate"
    parts = [f"[{dataset_name}] {verdict} — {nr['metric']}={nr['candidate_value']}"]
    if nr["has_baseline"]:
        parts.append(f"delta={nr['delta_relative']:+.4f}")
    else:
        parts.append("nouvelle baseline")
    if not qa_report["robustness"]["skipped"]:
        parts.append(f"robustness_drop={qa_report['robustness']['drop_relative']}")
    if not qa_report["fairness"]["skipped"]:
        parts.append(f"fairness_gap={qa_report['fairness']['gap']}")
    if gate_decision["reasons"]:
        parts.append("raisons=" + " ; ".join(gate_decision["reasons"]))
    return " | ".join(parts)


def summarize_qa(
    dataset_name: str,
    qa_report: dict,
    gate_decision: dict,
    provider: LLMProvider | None = None,
) -> dict:
    """Produit une synthèse lisible par l'humain (LLM avec repli déterministe automatique)."""
    provider = provider if provider is not None else get_provider()
    t0 = time.perf_counter()
    if provider is not None:
        system = (
            "Tu es un assistant MLOps concis. Résume en français (3 phrases max) les résultats QA "
            "et la décision du Quality Gate pour aider un valideur humain. Ne modifie aucun chiffre, "
            "ne confonds pas accuracy et precision, et ne mentionne une approbation humaine que si "
            "gate.passed vaut true."
        )
        user = json.dumps({"dataset": dataset_name, "qa_report": qa_report, "gate": gate_decision}, ensure_ascii=False)
        try:
            out = provider.generate(system, user)
            return {
                "summary": out["text"],
                "provider": out["provider"],
                "model": out["model"],
                "fallback": False,
                "duration_s": round(time.perf_counter() - t0, 6),
                "usage": out["usage"],
            }
        except Exception as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"
    else:
        fallback_reason = "LLM désactivé"

    return {
        "summary": deterministic_qa_summary(dataset_name, qa_report, gate_decision),
        "provider": "deterministic",
        "model": None,
        "fallback": True,
        "fallback_reason": fallback_reason,
        "duration_s": round(time.perf_counter() - t0, 6),
        "usage": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }