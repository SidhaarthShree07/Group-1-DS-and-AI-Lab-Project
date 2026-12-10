"""Security tests of the M6 job API: access-code hashing, guessing limits, docs switched off, time limit for a job,
and refusal of zip bombs and oversized Parquet files.

Author: Sidhaarth Shree
"""
import io
import sys
import time
import types
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.api import auth  # noqa: E402
from app.api.main import create_app  # noqa: E402
from app.api.settings import Settings, parse_access  # noqa: E402

CSV = "a,b\n" + "".join(f"{i},x{i}\n" for i in range(20))


def test_codes_are_long_random_and_stored_only_as_scrypt():
    code = auth.new_code()
    assert len(code) == 64 and code.isalnum()
    assert auth.new_code(8) != auth.new_code(8) and len(auth.new_code(8)) == auth.MIN_LENGTH  # never shorter than 32
    stored = auth.hash_code(code)
    assert stored.startswith("scrypt$") and code not in stored and auth.valid_stored(stored)
    assert auth.matches(code, stored) and not auth.matches(code + "x", stored)
    assert auth.hash_code(code) != stored  # random salt
    assert parse_access([f"Asha:{stored}", "Bad:scrypt$1$1$1$a$b", "Old:" + "a" * 64]) == {stored: "Asha", "a" * 64: "Old"}


def test_wrong_codes_lock_out_the_address_but_not_a_known_code():
    now = [1000.0]
    code = auth.new_code()
    gate = auth.Gate({auth.hash_code(code): "me"}, clock=lambda: now[0])
    assert gate.check(code, "1.1.1.1") == "me"
    for _ in range(auth.MAX_FAILS):
        assert gate.check("wrong-" + "x" * 40, "6.6.6.6") is None
    with pytest.raises(auth.TooManyAttempts):
        gate.check(code, "6.6.6.6") if False else gate.check("another-wrong-" + "y" * 30, "6.6.6.6")
    assert gate.check(code, "6.6.6.6") == "me"           # an accepted code is remembered, never slowed down
    assert gate.check("z" * 40, "2.2.2.2") is None        # other addresses are not locked
    now[0] += auth.LOCK_S + 1
    assert gate.check("w" * 40, "6.6.6.6") is None        # the lock ends
    assert gate.check("q" * 300, "3.3.3.3") is None       # absurdly long codes are refused without hashing


def test_api_rate_limits_and_hides_docs(tmp_path):
    code = auth.new_code()
    s = Settings(jobs_dir=tmp_path / "jobs", stages="standin", access={auth.hash_code(code): "me"})
    c = TestClient(create_app(s))
    assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404
    h = {"x-forwarded-for": "9.9.9.9"}
    codes = [c.get("/me", headers={**h, "X-Access-Code": f"guess{i}" + "g" * 40}).status_code for i in range(7)]
    assert codes[:auth.MAX_FAILS] == [401] * auth.MAX_FAILS and codes[-1] == 429
    # a visitor cannot dodge the lockout by sending a made-up address in front of the tunnel's own entry
    spoof = {"x-forwarded-for": "1.2.3.4, 9.9.9.9", "cf-connecting-ip": "5.6.7.8"}
    assert c.get("/me", headers={**spoof, "X-Access-Code": "wrong-" + "z" * 40}).status_code == 429
    r = c.get("/me", headers={"X-Access-Code": code})
    assert r.status_code == 200 and r.json()["name"] == "me"
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store"
    open_api = TestClient(create_app(Settings(jobs_dir=tmp_path / "j2", stages="standin", access={})))
    assert open_api.get("/docs").status_code == 200  # docs stay on for a local, open API


def test_job_stops_at_the_time_limit(tmp_path, monkeypatch):
    from app.api import model_client

    mod = types.ModuleType("src.service.detector_stage")
    mod.prepare = lambda df, name: [{"id": f"{i}:b", "row": i, "column": "b", "prompt": "p"} for i in range(6)]
    mod.finish = lambda *a, **k: {"cells": []}
    monkeypatch.setitem(sys.modules, "src.service.detector_stage", mod)

    def slow_call(url, token, body, timeout):
        time.sleep(0.4)
        return {"answers": [{"id": p["id"], "is_error": False, "p_error": 0.1} for p in body["prompts"]]}

    monkeypatch.setattr(model_client, "_call", slow_call)
    s = Settings(jobs_dir=tmp_path / "jobs", stages="real", model_url="http://model", model_batch=1, job_max_s=1)
    c = TestClient(create_app(s))
    job_id = c.post("/jobs", files={"file": ("t.csv", io.BytesIO(CSV.encode()), "text/csv")}).json()["job_id"]
    end = time.time() + 15
    while (job := c.get(f"/jobs/{job_id}").json())["status"] not in ("done", "failed") and time.time() < end:
        time.sleep(0.05)
    assert job["status"] == "failed" and "limit" in job["error"]


def test_zip_bomb_and_huge_parquet_are_refused(monkeypatch):
    from app.api import convert

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/worksheets/sheet1.xml", b"0" * (2 * 1024 * 1024))
    monkeypatch.setattr(convert, "MAX_UNPACKED", 1024 * 1024)
    with pytest.raises(convert.ConvertError, match="unpacks to more"):
        convert.to_csv(buf.getvalue(), "bomb.xlsx", 20 * 1024 * 1024)
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pq = io.BytesIO()
    pd.DataFrame({"a": ["x" * 1000] * 2000}).to_parquet(pq)
    with pytest.raises(convert.ConvertError, match="unpacks to more"):
        convert.to_csv(pq.getvalue(), "big.parquet", 20 * 1024 * 1024)
