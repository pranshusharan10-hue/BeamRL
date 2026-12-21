from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from beamrl import registry
from beamrl.api import server

client = TestClient(server.app)
base = "/api/v1/"
case = dict(policy="candidate", scenario="crossing", seed=510000, steps=8)


@pytest.mark.parametrize(
    "path",
    (
        "health scenarios policies models artifacts provenance "
        "benchmarks recorded training ablations traces"
    ).split(),
)
def test_endpoints(path):
    response = client.get(base + path)
    assert response.status_code == 200 and response.json()


def test_domains_and_docs():
    assert client.get(base + "benchmarks").json()["source"] == "synthetic"
    recorded = client.get(base + "recorded").json()
    assert recorded["source"] == "recorded-counterfactual" and "mbps" not in str(recorded)
    assert base + "simulate" in client.get("/openapi.json").json()["paths"]
    assert client.post(base + "train").status_code == 404


@pytest.mark.parametrize(
    "name", ["candidate", "dqn", "ppo", "hybrid", "bandit", "matched", "kalman"]
)
def test_execution_matches_trace(name):
    t = client.get(base + "traces/crossing/" + name).json()
    computed = client.post(base + "simulate", json={**case, "policy": name}).json()
    assert computed["mode"] == "computed" and t["mode"] == "replay"
    assert computed["frames"] == t["frames"][:8]
    request = dict(scenario="ring", policy=name, observation=[0.0] * 218)
    action = client.post(base + "infer", json=request).json()["action"]
    assert 0 <= action <= 66
    assert client.post(base + "infer", json={**request, "observation": [1] * 6}).status_code == 422


@pytest.mark.parametrize(
    "bad",
    [
        dict(steps=0),
        dict(steps=401),
        dict(steps=True),
        dict(seed=-1),
        dict(path="model.zip"),
        dict(policy=1),
    ],
)
def test_reject(bad):
    response = client.post(base + "simulate", json={**case, **bad})
    assert response.status_code == 422 and response.json() == {"error": "invalid_request"}


@pytest.mark.parametrize("bad", ["oracle", "unknown", "../dqn", "C:/a"])
def test_unsupported(bad):
    assert client.post(base + "simulate", json={**case, "policy": bad}).status_code == 404


def test_unavailable_and_escape(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "ASSETS", tmp_path)
    assert client.get(base + "health").status_code == 200
    assert client.post(base + "simulate", json=case).json() == {"error": "model_unavailable"}
    assert client.get(base + "recorded").status_code == 503
    with pytest.raises(ValueError):
        registry.checked(tmp_path, str(Path("README.md").resolve()), "bad")
    assert client.post(base + "simulate", json={**case, "policy": "kalman"}).status_code == 200


def test_model_mismatch(monkeypatch):
    spec = registry.metadata()
    monkeypatch.setattr(registry, "metadata", lambda: spec)
    for key, val in [("sha256", "invalid"), ("shape", [1, 2]), ("compatibility", {})]:
        saved = spec["candidate"][key]
        spec["candidate"][key] = val
        assert client.post(base + "simulate", json=case).status_code == 503
        spec["candidate"][key] = saved


def test_limits_and_cors(monkeypatch):
    request = base + "simulate"
    assert client.post(request, content=b"x" * (server.BODY + 1)).status_code == 413
    assert (
        "access-control-allow-origin"
        not in client.get(base + "health", headers={"Origin": "https://example.org"}).headers
    )
    monkeypatch.setattr(server, "SECONDS", -1)
    assert client.post(request, json=case).status_code == 504
    import threading

    monkeypatch.setattr(server, "slots", threading.Semaphore(0))
    assert client.post(request, json=case).status_code == 429
