import json

import pytest
from stable_baselines3.common.env_checker import check_env

from beamrl.environments import BeamEnv
from beamrl.rl import benchmark as bench
from beamrl.rl.benchmark import evaluate
from beamrl.rl.policies import Public
from beamrl.rl.settings import SPLITS, Training
from beamrl.rl.training import TrainingEnv, compatible, device_for, load_model, metadata, train


def test_sb3_compliance_and_worker_partition():
    check_env(BeamEnv())
    cfg = Training.build("ppo", "pilot")
    a, b = TrainingEnv(cfg, 0), TrainingEnv(cfg, 1)
    for i in range(4):
        a.reset()
        b.reset()
        assert a.episode_seed == SPLITS.train_base + 2 * i
        assert b.episode_seed == a.episode_seed + 1


@pytest.mark.parametrize("algorithm", ["dqn", "ppo"])
def test_train_load_resume_and_eval(tmp_path, algorithm):
    path = tmp_path / algorithm
    cfg = Training.build(algorithm, "smoke", steps=64, checkpoint=32)
    meta = train(path, cfg)
    assert meta == metadata(path)
    assert meta["updates"] > 0 and meta["steps"] == 64 and meta["device"] == "cpu"
    assert (path / "step-000000032" / "model.zip").is_file()
    if algorithm == "dqn":
        assert (path / meta["checkpoint"] / "replay.pkl").is_file()
    agent = load_model(path)
    env = BeamEnv()
    obs = env.reset(seed=3)[0]
    action = agent.predict(obs, deterministic=True)[0]
    assert env.action_space.contains(action)
    assert action == load_model(path).predict(obs, deterministic=True)[0]
    with pytest.raises(ValueError):
        train(path, cfg, resume=True)
    with pytest.raises(ValueError):
        train(path, cfg)
    with pytest.raises(ValueError):
        compatible(dict(meta, contract={}))
    with pytest.raises(ValueError):
        compatible(meta, cfg.model_copy(update={"seed": 8}))
    resumed = train(path, cfg.model_copy(update={"steps": 96}), resume=True)
    assert resumed["steps"] == 96 and resumed["updates"] > meta["updates"]
    assert resumed["next_indices"][0] > meta["next_indices"][0]
    assert evaluate(path)[algorithm]["episode_return"]["n"] == 3
    assert (path / "evaluation-validation.json").exists()
    events = [json.loads(s) for s in (path / "events.jsonl").read_text().splitlines()]
    assert [e["steps"] for e in events if e["event"] == "checkpoint"] == [32, 64, 96]


def test_enforce_budget_and_device(tmp_path, monkeypatch):
    assert device_for("auto") == "cpu"
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(ValueError):
        device_for("cuda")
    with pytest.raises(ValueError):
        Training.build("ppo", "pilot", steps=100)
    with pytest.raises(ValueError):
        Training.build("dqn", "smoke", steps=7)
    with pytest.raises(ValueError):
        Training.build("ppo", "smoke", ppo=dict(batch_size=3))
    cfg = Training.build("dqn", "smoke", seconds=1e-8)
    result = train(tmp_path, cfg)
    assert result["reason"] == "wall_limit" and result["steps"] == cfg.quantum


def test_policy_export_and_short_comparison(tmp_path, monkeypatch):
    from PIL import Image

    c = SPLITS.train[0].config().model_copy(update={"max_steps": 6})

    def tiny(self, split):
        yield split, c, 200000 if split == "validation" else 300000

    monkeypatch.setattr(type(SPLITS), "episodes", tiny)
    calibration = bench.calibrate
    monkeypatch.setattr(bench, "calibrate", lambda path: calibration(path, 1))
    runs = {algo: tmp_path / algo for algo in ("dqn", "ppo")}
    for name, path in runs.items():
        train(path, Training.build(name, "smoke", steps=32, seed=16))
    out = tmp_path / "compare"
    result = bench.benchmark(**runs, output=out, adaptive="dqn")
    assert result["episodes"] == 12
    assert len(list((out / "traces").glob("*.csv"))) == 12
    report = json.loads((out / "report.json").read_text())
    assert report["profile"] == "smoke"
    for name in ("adaptive", "no_recovery", "periodic", "dqn", "ppo", "bandit"):
        agent = bench.restore_policy(name, Public.from_config(c), out, runs)
        row, _, _ = bench.measure(agent, "test", c, 300000)
        assert row["episode_return"] == report["metrics"][name]["episode_return"]["mean"]
    for stem in ("learning", "comparison", "routes"):
        with Image.open(out / f"{stem}.png") as im:
            im.verify()


def test_completed_worker_and_auto_selection(monkeypatch):
    cfg = Training.build("dqn", "pilot", layers=[256, 256], dqn={"batch_size": 256})
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert device_for("auto", cfg) == "cuda"
    worker = TrainingEnv(cfg, 0)
    worker.reset()
    for _ in range(400):
        _, _, _, _, info = worker.step(0)
    assert "training_seed" not in info and worker.completed[1] == SPLITS.train_base
