"""M6 model endpoint: the API contract, checked with a stand-in model (no GPU, no weights)."""
import pytest

pytest.importorskip("fastapi", reason="the model endpoint needs FastAPI (pip install fastapi httpx)")
from fastapi.testclient import TestClient  # noqa: E402

from src.service.model_server import ANSWER_FIELDS, create_app

TOKEN = "test-token"


class FakeGenerator:
    """Answers like Generator.answer(): raw text starting with the forced prefix, p_error, repair confidence."""

    def answer(self, prompts):
        out = []
        for p in prompts:
            if "Anfiled" in p:
                out.append({"raw_text": '{"is_error": true, "error_type": "pattern", "evidence": "typo", "repair": "Anfield"}',
                            "p_error": 0.97, "seconds": 0.1, "p_repair_min": 0.99, "p_repair_gmean": 0.995})
            else:
                out.append({"raw_text": '{"is_error": false, "error_type": "none", "evidence": "ok", "repair": null}',
                            "p_error": 0.02, "seconds": 0.1, "p_repair_min": None, "p_repair_gmean": None})
        return out


def client(loader=FakeGenerator):
    return TestClient(create_app(loader=loader, token=TOKEN, load_in_background=False))


def ask(c, prompts, token=TOKEN):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return c.post("/predict", json={"prompts": prompts}, headers=headers)


def test_health_reports_the_loaded_model():
    r = client().get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["queue"] == 0


def test_predict_returns_one_answer_per_prompt_with_the_contract_fields():
    r = ask(client(), [{"id": "215:stadium", "prompt": "stadium: Anfiled"}, {"id": "3:team", "prompt": "team: Arsenal"}])
    assert r.status_code == 200
    a = r.json()["answers"]
    assert [x["id"] for x in a] == ["215:stadium", "3:team"]
    assert set(a[0]) == {"id", *ANSWER_FIELDS}
    assert a[0]["is_error"] is True and a[0]["repair"] == "Anfield" and a[0]["p_repair_min"] == 0.99
    assert a[1]["is_error"] is False and a[1]["repair"] is None and a[1]["p_repair_min"] is None


@pytest.mark.parametrize("token", [None, "wrong"])
def test_missing_or_wrong_token_gives_401(token):
    assert ask(client(), [{"id": "1", "prompt": "x"}], token=token).status_code == 401


def test_bad_body_gives_400_and_a_plain_message():
    r = client().post("/predict", json={"cells": []}, headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 400 and "error" in r.json()
    assert ask(client(), [{"id": "1", "prompt": "a"}, {"id": "1", "prompt": "b"}]).status_code == 400


def test_model_that_failed_to_load_gives_503():
    def broken():
        raise RuntimeError("no GPU")
    c = client(loader=broken)
    assert c.get("/health").json()["status"] == "failed"
    assert ask(c, [{"id": "1", "prompt": "x"}]).status_code == 503


def test_error_while_answering_gives_500():
    class Crash:
        def answer(self, prompts):
            raise RuntimeError("CUDA out of memory")
    assert ask(client(loader=lambda: Crash()), [{"id": "1", "prompt": "x"}]).status_code == 500


def test_no_token_configured_refuses_to_start(monkeypatch):
    monkeypatch.delenv("CG_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        create_app(loader=FakeGenerator, token="")
