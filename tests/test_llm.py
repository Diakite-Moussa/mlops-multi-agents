from engine import llm
from tests.test_gate import make_contract, make_qa
from engine.gate import GateConfig, evaluate_gate


class FakeProvider:
    def __init__(self, text="Synthèse OK", fail=False):
        self.text, self.fail = text, fail

    def generate(self, system_prompt: str, user_prompt: str) -> dict:
        if self.fail:
            raise RuntimeError("service indisponible")
        return {
            "text": self.text,
            "provider": "groq",
            "model": "llama-3.1-8b-instant",
            "usage": {"calls": 1, "prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        }


def test_summarize_uses_provider_and_tracks_tokens():
    qa = make_qa()
    gate = evaluate_gate(qa, make_contract(), GateConfig())
    res = llm.summarize_qa("clients", qa, gate, provider=FakeProvider("Candidat sain."))
    assert res["fallback"] is False
    assert res["summary"] == "Candidat sain."
    assert res["usage"]["total_tokens"] == 70
    assert isinstance(res["duration_s"], float) and res["duration_s"] >= 0


def test_summarize_falls_back_when_provider_fails_or_no_key(monkeypatch):
    qa = make_qa(delta_rel=-0.05)
    gate = evaluate_gate(qa, make_contract(), GateConfig())

    res_err = llm.summarize_qa("clients", qa, gate, provider=FakeProvider(fail=True))
    assert res_err["fallback"] is True
    assert "BLOQUÉ" in res_err["summary"]
    assert res_err["usage"]["calls"] == 0

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    res_nokey = llm.summarize_qa("clients", qa, gate)
    assert res_nokey["fallback"] is True