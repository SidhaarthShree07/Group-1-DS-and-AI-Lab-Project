"""Tests of the M6 job API (app/api): the whole flow on the stand-in stages, errors, and the real path with a fake
detector module and a fake model endpoint.

Author: Sidhaarth Shree
"""
import io
import json
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.api.main import create_app  # noqa: E402
from app.api.settings import Settings  # noqa: E402

CSV = ("match_date,home_team,stadium,city\n"
       + "".join(f"2016-08-{10 + i % 9:02d},Liverpool,Anfield,Liverpool\n" for i in range(12))
       + "".join(f"2016-09-{10 + i % 9:02d},Arsenal,Emirates Stadium,London\n" for i in range(12))
       + "2016-10-01,Liverpool,Anfeild,Liverpool\n"
       + "2016-10-02,Arsenal,Emirates Stadium,\n")


def client(tmp_path, **kw):
    s = Settings(jobs_dir=tmp_path / "jobs", stages=kw.pop("stages", "standin"), **kw)
    return TestClient(create_app(s))


def wait_done(c, job_id, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        job = c.get(f"/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {job}")


def upload(c, mode="review", rules=None, name="soccer.csv", data=CSV):
    files = {"file": (name, io.BytesIO(data.encode()), "text/csv")}
    if rules:
        files["rules"] = ("rules.yaml", io.BytesIO(rules.encode()), "application/yaml")
    return c.post("/jobs", files=files, data={"mode": mode})


def test_full_flow_on_standin(tmp_path):
    c = client(tmp_path)
    r = upload(c)
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    job = wait_done(c, job_id)
    assert job["status"] == "done" and job["progress"] == 1.0 and job["stages"] == "standin"
    assert job["counts"]["rows"] == 26 and job["counts"]["cells_checked"] == 104
    assert job["examples"]["model"]["cell"].startswith("row ")

    summary = c.get(f"/jobs/{job_id}/summary").json()
    assert summary["standin"] is True and summary["rows"] == 26 and summary["columns"] == 4
    assert summary["flagged"] == summary["repaired"] + summary["needs_review"]

    cells = c.get(f"/jobs/{job_id}/cells").json()
    assert cells["total"] == summary["flagged"]
    typo = next(x for x in cells["cells"] if x["old_value"] == "Anfeild")
    assert typo["new_value"] == "Anfield" and typo["decision"] == "pending" and typo["row_values"]["city"] == "Liverpool"

    saved = c.post(f"/jobs/{job_id}/decisions", json={"decisions": [{"row": typo["row"], "column": "stadium", "decision": "accepted"}]})
    assert saved.json() == {"saved": 1}
    cleaned = c.get(f"/jobs/{job_id}/download", params={"file": "cleaned"})
    assert cleaned.status_code == 200 and 'filename="soccer_cleaned.csv"' in cleaned.headers["content-disposition"]
    assert "Anfeild" not in cleaned.text and cleaned.text.count("\n") == 27
    changes = c.get(f"/jobs/{job_id}/download", params={"file": "changes"}).text
    assert "accepted" in changes.splitlines()[1] or "accepted" in changes
    review = c.get(f"/jobs/{job_id}/download", params={"file": "review"}).text
    assert "Anfeild" not in review  # decided cells leave the review list


def test_modes_apply_repairs(tmp_path):
    c = client(tmp_path)
    job_id = upload(c, mode="automatic").json()["job_id"]
    wait_done(c, job_id)
    cells = c.get(f"/jobs/{job_id}/cells").json()["cells"]
    assert all(x["decision"] == ("pending" if x["state"] == "needs_review" else "applied") for x in cells)
    job_id = upload(c, mode="verified", rules="table: soccer\n").json()["job_id"]
    wait_done(c, job_id)
    s = c.get(f"/jobs/{job_id}/summary").json()
    assert s["rules_file"] == "rules.yaml"
    for x in c.get(f"/jobs/{job_id}/cells").json()["cells"]:
        assert x["decision"] == ("applied" if x["state"] == "verified" else "pending")


def test_bad_uploads_and_unknown_jobs(tmp_path):
    c = client(tmp_path, max_upload_mb=0.001)
    r = upload(c, name="photo.png", data="a,b\nx,y\n")
    assert r.status_code == 400 and "not a supported file" in r.json()["error"]
    r = upload(c, data="a,b\n" + "x,y\n" * 400)
    assert r.status_code == 400 and "over" in r.json()["error"]
    c = client(tmp_path / "b")
    assert upload(c, data="only\nheader\n").status_code == 400
    assert upload(c, mode="careless").status_code == 400
    assert c.get("/jobs/000000000000").status_code == 404
    assert c.get("/jobs/../../etc").status_code == 404
    assert "error" in c.get("/jobs/abcdefabcdef/summary").json()


def test_decisions_wait_for_the_job(tmp_path, monkeypatch):
    from app.api import standin
    slow = standin.prepare
    monkeypatch.setattr(standin, "prepare", lambda df, name, rules_path=None: (time.sleep(1.0), slow(df, name))[1])
    c = client(tmp_path)
    job_id = upload(c).json()["job_id"]
    r = c.post(f"/jobs/{job_id}/decisions", json={"decisions": [{"row": 0, "column": "city", "decision": "accepted"}]})
    assert r.status_code == 409
    assert c.get(f"/jobs/{job_id}/cells").json()["cells"] == []
    wait_done(c, job_id)
    bad = c.post(f"/jobs/{job_id}/decisions", json={"decisions": [{"row": 0, "column": "city", "decision": "accepted"}]})
    assert bad.status_code == 400  # not a flagged cell


def test_cors_for_the_front_end(tmp_path):
    c = client(tmp_path, allowed_origins=["https://contextguard.example"])
    r = c.options("/jobs", headers={"Origin": "https://contextguard.example", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "https://contextguard.example"
    r = c.options("/jobs", headers={"Origin": "https://other.example", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") is None


class FakeModel(BaseHTTPRequestHandler):
    """A stand-in for the model endpoint: answers every prompt as an error with repair 'FIXED'."""
    seen = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send({"status": "ok", "model": "fake", "queue": 0})

    def do_POST(self):
        FakeModel.seen.append(self.headers.get("Authorization"))
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send({"answers": [{"id": p["id"], "raw_text": "{}", "is_error": True, "error_type": "typo", "evidence": "fake",
                                 "repair": "FIXED", "p_error": 0.95, "p_repair_min": 0.97} for p in body["prompts"]]})

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def check_plugged_in_stages(tmp_path, monkeypatch, checks_pass):
    """Runs a job through fake detector and validator stages whose table checks pass or fail; returns the summary and
    the cleaned file."""
    srv = HTTPServer(("127.0.0.1", 0), FakeModel)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    calls = {}

    def prepare(df, table_name):
        calls["prepare"] = table_name
        return [{"id": f"{r}:city", "row": r, "column": "city", "prompt": f"cell {r}"} for r in range(3)]

    def finish(df, candidates, answers, mode, rules_path=None):
        calls["finish"] = (mode, rules_path, len(answers))
        return {"cells": [{"row": c["row"], "column": c["column"], "new_value": answers[c["id"]]["repair"], "state": "not_verified",
                           "p_error": answers[c["id"]]["p_error"], "p_repair_min": answers[c["id"]]["p_repair_min"],
                           "evidence": "fake"} for c in candidates],
                "checks": {"passed": checks_pass, "error_rate": 0.1}, "timings": {"gate": 0.01, "validate": 0.02}}

    mod = types.ModuleType("src.service.detector_stage")
    mod.prepare, mod.finish = prepare, finish
    monkeypatch.setitem(sys.modules, "src.service.detector_stage", mod)
    try:
        c = client(tmp_path, stages="real", model_url=f"http://127.0.0.1:{srv.server_port}", model_token="t0k", model_batch=2)
        assert c.get("/health").json()["stages"] == "real"
        job_id = upload(c, mode="automatic").json()["job_id"]
        job = wait_done(c, job_id)
        assert job["status"] == "done", job
        assert calls["prepare"] == "soccer" and calls["finish"] == ("automatic", None, 3)
        assert FakeModel.seen and all(h == "Bearer t0k" for h in FakeModel.seen) and len(FakeModel.seen) >= 2  # batches of 2
        s = c.get(f"/jobs/{job_id}/summary").json()
        assert s["standin"] is False and s["checks"]["passed"] is checks_pass and s["stage_seconds"]["validate"] == 0.02
        cleaned = c.get(f"/jobs/{job_id}/download", params={"file": "cleaned"}).text.splitlines()
        return s, cleaned, c, job_id
    finally:
        srv.shutdown()


def test_real_path_with_plugged_in_stages(tmp_path, monkeypatch):
    summary, cleaned, _, _ = check_plugged_in_stages(tmp_path, monkeypatch, checks_pass=True)
    assert all(line.endswith(",FIXED") for line in cleaned[1:4])  # automatic mode applied them
    assert "held_by_checks" not in summary


def test_automatic_mode_is_conservative_when_the_table_checks_fail(tmp_path, monkeypatch):
    summary, cleaned, c, job_id = check_plugged_in_stages(tmp_path, monkeypatch, checks_pass=False)
    assert not any(line.endswith(",FIXED") for line in cleaned[1:4])  # nothing here is confirmed by a rule, so nothing is applied
    assert summary["held_by_checks"] is True
    assert any("table checks did not pass" in w for w in summary["warnings"])
    # the decision is the user's: "apply the repairs that passed the gate" accepts them and they reach the cleaned file
    cells = c.get(f"/jobs/{job_id}/cells", params={"state": "not_verified", "page_size": 500}).json()["cells"]
    assert cells and all(cell["decision"] == "pending" for cell in cells)
    decisions = [{"row": cell["row"], "column": cell["column"], "decision": "accepted"} for cell in cells]
    assert c.post(f"/jobs/{job_id}/decisions", json={"decisions": decisions}).json()["saved"] == len(cells)
    cleaned = c.get(f"/jobs/{job_id}/download", params={"file": "cleaned"}).text.splitlines()
    assert all(line.endswith(",FIXED") for line in cleaned[1:4])


def test_real_mode_reports_what_is_missing(tmp_path):
    c = client(tmp_path, stages="real", model_url="")
    r = upload(c)
    assert r.status_code == 503 and "CG_MODEL_URL" in r.json()["error"]
    assert c.get("/health").json()["status"] == "degraded"


def test_model_down_fails_the_job_with_a_message(tmp_path, monkeypatch):
    mod = types.ModuleType("src.service.detector_stage")
    mod.prepare = lambda df, name: [{"id": "0:city", "row": 0, "column": "city", "prompt": "p"}]
    mod.finish = lambda *a, **k: {"cells": []}
    monkeypatch.setitem(sys.modules, "src.service.detector_stage", mod)
    c = client(tmp_path, stages="real", model_url="http://127.0.0.1:9", model_timeout_s=2)
    job = wait_done(c, upload(c).json()["job_id"])
    assert job["status"] == "failed" and "not reachable" in job["error"]


def test_access_codes_and_owners(tmp_path, monkeypatch):
    from app.api import standin
    from app.api.make_code import make
    from app.api.settings import parse_access
    code_a, line_a = make("Asha")
    code_b, line_b = make("Bilal")
    access = parse_access([line_a, line_b, "# comment", "broken line"])
    assert set(access.values()) == {"Asha", "Bilal"} and code_a not in "".join(access)  # only hashes are kept
    slow = standin.prepare
    monkeypatch.setattr(standin, "prepare", lambda df, name, rules_path=None: (time.sleep(0.8), slow(df, name))[1])
    c = client(tmp_path, access=access, max_active=1)
    assert c.get("/me").status_code == 401 and "access code" in c.get("/me").json()["error"]
    assert c.get("/me", headers={"X-Access-Code": "cg-wrong"}).status_code == 401
    A, B = {"X-Access-Code": code_a}, {"X-Access-Code": code_b}
    assert c.get("/me", headers=A).json()["name"] == "Asha"
    assert c.get("/health").status_code == 200  # health stays open
    files = lambda: {"file": ("soccer.csv", io.BytesIO(CSV.encode()), "text/csv")}
    job_a = c.post("/jobs", files=files(), headers=A).json()["job_id"]
    second = c.post("/jobs", files=files(), headers=A)
    assert second.status_code == 429  # one active job each in this test
    job_b = c.post("/jobs", files=files(), headers=B).json()["job_id"]
    status = c.get(f"/jobs/{job_b}", headers=B).json()
    assert status["queue_position"] == 1 and status["eta_seconds"] > 0  # Asha's job runs first
    assert c.get(f"/jobs/{job_a}", headers=B).status_code == 404  # Bilal cannot see Asha's job
    assert [j["job_id"] for j in c.get("/jobs", headers=A).json()["jobs"]] == [job_a]
    end = time.time() + 15
    while c.get(f"/jobs/{job_b}", headers=B).json()["status"] != "done" and time.time() < end:
        time.sleep(0.05)
    done = c.get(f"/jobs/{job_b}", headers=B).json()
    assert done["status"] == "done" and done["eta_seconds"] is None and done["queue_position"] is None
    assert c.get(f"/jobs/{job_b}/download", headers=A).status_code == 404
    assert c.get(f"/jobs/{job_b}/download", headers=B).status_code == 200


def test_user_can_type_their_own_fix(tmp_path):
    import csv
    c = client(tmp_path)
    job_id = upload(c).json()["job_id"]
    wait_done(c, job_id)
    cells = c.get(f"/jobs/{job_id}/cells").json()["cells"]
    typo = next(x for x in cells if x["old_value"] == "Anfeild")
    cell = {"row": typo["row"], "column": "stadium"}
    post = lambda d: c.post(f"/jobs/{job_id}/decisions", json={"decisions": [{**cell, **d}]})

    # a value only comes with "accepted"
    assert post({"decision": "rejected", "value": "x"}).status_code == 400
    assert post({"decision": "accepted", "value": "x" * 2001}).status_code == 400
    assert post({"decision": "accepted", "value": "Anfield Road"}).json() == {"saved": 1}

    cleaned = list(csv.DictReader(io.StringIO(c.get(f"/jobs/{job_id}/download", params={"file": "cleaned"}).text)))
    assert cleaned[typo["row"]]["stadium"] == "Anfield Road"
    changes = {(int(r["row"]), r["column"]): r for r in csv.DictReader(io.StringIO(
        c.get(f"/jobs/{job_id}/download", params={"file": "changes"}).text))}
    row = changes[(typo["row"], "stadium")]
    assert (row["new_value"], row["user_value"], row["final_value"], row["decision"]) == ("Anfield", "Anfield Road", "Anfield Road", "accepted")
    assert next(x for x in c.get(f"/jobs/{job_id}/cells").json()["cells"] if x["row"] == typo["row"] and x["column"] == "stadium")["user_value"] == "Anfield Road"

    # Undo drops the user's value, and the cell is back to the old value
    assert post({"decision": "pending"}).json() == {"saved": 1}
    cleaned = list(csv.DictReader(io.StringIO(c.get(f"/jobs/{job_id}/download", params={"file": "cleaned"}).text)))
    assert cleaned[typo["row"]]["stadium"] == "Anfeild"
    row = {(int(r["row"]), r["column"]): r for r in csv.DictReader(io.StringIO(
        c.get(f"/jobs/{job_id}/download", params={"file": "changes"}).text))}[(typo["row"], "stadium")]
    assert (row["user_value"], row["final_value"]) == ("", "Anfeild")


def test_cells_filter_by_state_counts_that_state_only(tmp_path):
    c = client(tmp_path)
    job_id = upload(c).json()["job_id"]
    wait_done(c, job_id)
    summary = c.get(f"/jobs/{job_id}/summary").json()
    for state in ("verified", "not_verified", "needs_review"):
        page = c.get(f"/jobs/{job_id}/cells", params={"state": state, "page_size": 1}).json()
        assert page["total"] == summary[state] and all(x["state"] == state for x in page["cells"])


def test_unknown_decision_fields_are_refused(tmp_path):
    c = client(tmp_path)
    job_id = upload(c).json()["job_id"]
    wait_done(c, job_id)
    cell = c.get(f"/jobs/{job_id}/cells").json()["cells"][0]
    r = c.post(f"/jobs/{job_id}/decisions", json={"decisions": [{"row": cell["row"], "column": cell["column"],
                                                                  "decision": "accepted", "my_value": "x"}]})
    assert r.status_code == 400
