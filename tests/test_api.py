import importlib
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "sample.mp4"
KEY = {"X-API-Key": "test-key"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # the UI is mounted from ./ui
    monkeypatch.setenv("API_KEY_SECRET", "test-key")
    for name in ("INPUT_DIR", "OUTPUT_DIR", "JOBS_DIR"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    import api.auth
    import api.main
    importlib.reload(api.auth)
    importlib.reload(api.main)
    return TestClient(api.main.app)


def test_health(client):
    assert client.get("/healthz").json() == {"status": "ok"}


def test_jobs_require_api_key(client):
    assert client.get("/v1/jobs/j_missing").status_code == 422  # header missing
    assert client.get("/v1/jobs/j_missing", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/v1/jobs/j_missing", headers=KEY).status_code == 404


def test_invalid_options_are_rejected(client):
    with SAMPLE.open("rb") as f:
        r = client.post(
            "/v1/jobs",
            headers=KEY,
            files={"file": ("sample.mp4", f, "video/mp4")},
            data={"options": json.dumps({"blur": {"type": "sparkles"}})},
        )
    assert r.status_code == 400


def test_full_job_lifecycle(client):
    options = {"targets": ["face"], "blur": {"type": "gaussian", "strength": 15},
               "detect_every": 3, "min_persistence": 2}
    with SAMPLE.open("rb") as f:
        r = client.post(
            "/v1/jobs",
            headers=KEY,
            files={"file": ("sample.mp4", f, "video/mp4")},
            data={"options": json.dumps(options)},
        )
    assert r.status_code == 201
    body = r.json()
    # every documented option survives validation instead of being dropped
    assert body["options"]["detect_every"] == 3
    assert body["options"]["min_persistence"] == 2

    # TestClient runs background tasks before returning, so the job is finished
    job = client.get(f"/v1/jobs/{body['job_id']}", headers=KEY).json()
    assert job["status"] == "done", job.get("message")
    assert job["progress"] == 1.0
    assert job["metrics"]["frames"] == 150
    assert job["metrics"]["detect_every"] == 3
    assert job["metrics"]["blur"]["type"] == "gaussian"

    result = client.get(job["result_url"], headers=KEY)
    assert result.status_code == 200
    assert result.headers["content-type"] == "video/mp4"
    assert len(result.content) > 10_000
    assert os.path.exists(os.environ["OUTPUT_DIR"])
