import json

import pytest
from fastapi.testclient import TestClient

from beamrl.api.server import app
from beamrl.final.routes import ROUTES
from beamrl.paired import serving
from beamrl.paired.public import verify
from beamrl.registry import policy

client = TestClient(app)
BASE = "/api/v1/"


@pytest.mark.parametrize("name", serving.NAMES)
def test_registered_paired_trace_matches_execution(name):
    replay = client.get(BASE + f"traces/crossing/{name}")
    assert replay.status_code == 200
    computed = client.post(
        BASE + "simulate", json=dict(scenario="crossing", policy=name, seed=510000, steps=400)
    )
    assert computed.status_code == 200
    assert computed.json()["frames"] == replay.json()["frames"]
    assert computed.json()["mode"] == "computed"
    decision = client.post(
        BASE + "infer", json=dict(scenario="crossing", policy=name, observation=[0.0] * 218)
    )
    assert decision.status_code == 200 and 0 <= decision.json()["action"] <= 66


def test_paired_public_report():
    verify()
    assert len(client.get(BASE + "traces").json()) == 80
    report = client.get(BASE + "paired").json()
    assert report["source"] == "synthetic"
    assert report["recorded"]["source"] == "recorded-counterfactual"
    assert report["synthetic"]["fresh"]["episodes"] == 80
    assert report["synthetic"]["confirmation"]["episodes"] == 80
    names = {p["id"]: p["available"] for p in client.get(BASE + "policies").json()}
    assert all(names[n] for n in serving.NAMES)
    assert len(client.get(BASE + "paired/models").json()["models"]) == 15


def test_paired_missing_and_corrupt_models(monkeypatch, tmp_path):
    spec = serving.metadata()
    models = tmp_path / "models"
    models.mkdir()
    (models / "selection.json").write_text(json.dumps(spec))
    monkeypatch.setattr(serving, "ROOT", tmp_path)
    request = dict(scenario="crossing", policy="paired1", seed=510000, steps=1)
    assert client.post(BASE + "simulate", json=request).json() == {"error": "model_unavailable"}
    filename = serving.chosen_model("paired1", spec)
    (models / filename).write_text("[]")
    assert client.post(BASE + "simulate", json=request).status_code == 503
    assert client.post(BASE + "simulate", json={**request, "policy": "kalman"}).status_code == 200
    assert (
        client.post(BASE + "simulate", json={**request, "policy": "../paired1"}).status_code == 404
    )


def test_paired_configuration_guard():
    c = ROUTES[0].config()
    with pytest.raises(ValueError, match="incompatible"):
        policy("paired1", c.model_copy(update={"dt_s": 0.01}))
