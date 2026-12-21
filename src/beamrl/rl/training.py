"""Bounded SB3 training. Publish checkpoints only after complete optimisation cycles."""

import json
import os
import platform
import signal
import subprocess
import tempfile
import threading
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from beamrl.environments import BeamEnv
from beamrl.rl.settings import SPLITS, Training, contract

MODELS = {"dqn": DQN, "ppo": PPO}


def device_for(request: str, settings: Training | None = None) -> str:
    if request == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this PyTorch installation")
    if request not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if request == "auto":
        # A conservative heuristic for larger training jobs. Single-item inference stays on CPU.
        if (
            settings
            and max(settings.layers) >= 256
            and (
                getattr(settings, settings.algorithm).batch_size >= 256
                and torch.cuda.is_available()
            )
        ):
            return "cuda"
        return "cpu"
    return request


def provenance() -> dict:
    try:
        git = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))
    except (OSError, subprocess.CalledProcessError):
        git, dirty = None, None
    return dict(
        git=git,
        dirty=dirty,
        python=platform.python_version(),
        platform=platform.platform(),
        dependencies={
            k: version(k)
            for k in (
                "beamrl",
                "torch",
                "stable-baselines3",
                "gymnasium",
                "numpy",
                "scipy",
                "pydantic",
            )
        },
    )


def publish(path: Path, data: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, path)


def metadata(path: Path) -> dict:
    if (path / "latest.json").exists():
        path = path / json.loads((path / "latest.json").read_text())["checkpoint"]
    return json.loads((path / "metadata.json").read_text(encoding="utf8"))


def compatible(meta: dict, settings: Training | None = None):
    if meta["split_id"] != SPLITS.fingerprint() or meta["contract"] != contract(
        SPLITS.train[0].config()
    ):
        raise ValueError("checkpoint split or observation/action contract mismatch")
    if settings:
        mutable = {"steps", "seconds", "device", "checkpoint"}
        old = Training.model_validate(meta["training"])
        if old.model_dump(exclude=mutable) != settings.model_dump(exclude=mutable):
            raise ValueError("incompatible resume settings")


def load_model(path: Path, device: str = "cpu", env=None):
    meta = metadata(path)
    compatible(meta)
    folder = path / meta["checkpoint"] if (path / "latest.json").exists() else path
    algorithm = meta["training"]["algorithm"]
    model = MODELS[algorithm].load(folder / "model.zip", env=env, device=device_for(device))
    if model.num_timesteps != meta["steps"]:
        raise ValueError("checkpoint step count mismatch")
    if env is not None and algorithm == "dqn":
        model.load_replay_buffer(folder / "replay.pkl")
    return model


class TrainingEnv(gym.Env):
    """One reproducible stream per worker. Only training routes are reachable."""

    def __init__(self, settings: Training, index: int):
        self.settings = settings
        self.index = index
        self.inner = BeamEnv(SPLITS.train[0].config())
        self.action_space = self.inner.action_space
        self.observation_space = self.inner.observation_space

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        route, c, episode_seed = SPLITS.training_case(
            self.index, self.settings.randomize, self.settings.curriculum
        )
        self.index += self.settings.workers
        self.inner = BeamEnv(c)
        self.route = route
        self.episode_seed = episode_seed
        return self.inner.reset(seed=episode_seed)

    def step(self, action):
        obs, reward, ended, cut, info = self.inner.step(action)
        if ended or cut:
            self.completed = (self.route, self.episode_seed)
        return obs, reward * self.settings.reward_scale, ended, cut, info


def validate(model, short: bool) -> dict:
    rewards = []
    rates = []
    observations = []
    actions = []
    outages = []
    overhead = []
    for _, c, seed in SPLITS.episodes("validation"):
        env = BeamEnv(c)
        obs, _ = env.reset(seed=seed)
        total = 0
        for _ in range(32 if short else c.horizon):
            observations.append(obs)
            action, _ = model.predict(obs, deterministic=True)
            actions.append(int(action))
            obs, r, end, cut, _ = env.step(int(action))
            total += r
            rates.append(env.diagnostics().reward.effective_se)
            outages.append(env.diagnostics().reward.outage)
            overhead.append(env.diagnostics().budget.measurement_s / c.dt_s)
            if end or cut:
                break
        rewards.append(total)
    counts = np.bincount(actions, minlength=model.action_space.n)
    extra = {}
    if isinstance(model, PPO):
        with torch.no_grad():
            x = torch.as_tensor(np.stack(observations), device=model.device)
            dist = model.policy.get_distribution(x).distribution
            extra.update(
                sweep_probability=float(dist.probs[:, -1].mean()),
                entropy=float(dist.entropy().mean()),
            )
    return dict(
        action_counts=counts.tolist(),
        sweep_fraction=float(counts[-1] / len(actions)),
        outage=float(np.mean(outages)),
        measurement_fraction=float(np.mean(overhead)),
        **extra,
        mean_return=float(np.mean(rewards)),
        mean_se=float(np.mean(rates)),
        decisions=len(rates),
    )


class BudgetReached(Exception):
    pass


class Recorder(BaseCallback):
    def __init__(
        self, run: Path, settings: Training, workers: list[TrainingEnv], previous: dict | None
    ):
        super().__init__()
        self.run, self.settings, self.workers = run, settings, workers
        self.previous = previous or {}
        self.base = self.previous.get("steps", 0)
        self.last = self.base
        self.stop = False
        self.common = dict(
            training=settings.model_dump(mode="json"),
            split_id=SPLITS.fingerprint(),
            contract=contract(SPLITS.train[0].config()),
            source=provenance(),
            device=device_for(settings.device, settings),
        )
        self.started = perf_counter()

    def event(self, kind, **data):
        row = dict(event=kind, steps=self.model.num_timesteps, **data)
        line = json.dumps(row, allow_nan=False)
        with (self.run / "events.jsonl").open("a", encoding="utf8") as file:
            file.write(line + "\n")
        if kind != "episode":
            print(line, flush=True)

    def _on_rollout_start(self):
        if self.model.num_timesteps - self.last >= self.settings.checkpoint:
            self.save("periodic")
        if self.model.num_timesteps > self.base and (
            self.stop or perf_counter() - self.started >= self.settings.seconds
        ):
            raise BudgetReached

    def _on_step(self):
        for i, info in enumerate(self.locals["infos"]):
            if "episode" in info:
                episode = info["episode"]
                route, seed = self.workers[i].completed
                self.event(
                    "episode",
                    worker=i,
                    episode_return=episode["r"] / self.settings.reward_scale,
                    length=episode["l"],
                    route=route,
                    seed=seed,
                )
        return True

    def save(self, reason: str):
        steps = self.model.num_timesteps
        folder = self.run / f"step-{steps:09d}"
        if steps == self.last:
            # The wall limit may expire while publishing a periodic checkpoint.
            data = metadata(self.run)
            data["reason"] = reason
            publish(folder / "metadata.json", data)
            self.event("stop", reason=reason)
            return data
        stats = validate(self.model, self.settings.profile == "smoke")
        loss = {
            key: float(v)
            for key, v in self.model.logger.name_to_value.items()
            if key.startswith("train/")
            and isinstance(v, (float, int, np.number))
            and np.isfinite(v)
        }
        stage = Path(tempfile.mkdtemp(prefix=".staging-", dir=self.run))
        self.model.save(stage / "model.zip")
        if self.settings.algorithm == "dqn":
            self.model.save_replay_buffer(stage / "replay.pkl")
        meta = dict(
            **self.common,
            steps=steps,
            checkpoint=folder.name,
            reason=reason,
            duration_s=self.previous.get("duration_s", 0) + perf_counter() - self.started,
            next_indices=[w.index for w in self.workers],
            validation=stats,
            diagnostics=loss,
            updates=int(self.model._n_updates),
            previous_steps=self.base,
        )
        publish(stage / "metadata.json", meta)
        stage.rename(folder)
        publish(self.run / "latest.json", dict(checkpoint=folder.name))
        self.last = steps
        self.event(
            "checkpoint",
            reason=reason,
            validation=stats,
            diagnostics=loss,
            duration_s=meta["duration_s"],
            updates=meta["updates"],
        )
        return meta


def train(run: Path, settings: Training, resume: bool = False) -> dict:
    """Steps is the desired cumulative budget, including any restored steps."""
    torch.set_num_threads(1)
    device = device_for(settings.device, settings)
    previous = metadata(run) if resume else None
    if previous:
        compatible(previous, settings)
        if settings.steps <= previous["steps"]:
            raise ValueError("resume requires a higher cumulative step target")
    else:
        if run.exists() and any(run.iterdir()):
            raise ValueError(f"{run} already contains files, use resume or choose a new run")
        run.mkdir(parents=True, exist_ok=True)
        publish(
            run / "manifest.json",
            dict(
                splits=SPLITS.model_dump(mode="json"),
                environments={
                    r.id: r.config().model_dump(mode="json")
                    for r in SPLITS.train + SPLITS.validation + SPLITS.test
                },
            ),
        )
    indices = previous["next_indices"] if previous else range(settings.workers)
    workers = [TrainingEnv(settings, index) for index in indices]
    vec = DummyVecEnv([lambda w=w: Monitor(w) for w in workers])
    recorder = Recorder(run, settings, workers, previous)
    if previous:
        model = load_model(run, device, vec)
    else:
        params = getattr(settings, settings.algorithm).model_dump()
        model = MODELS[settings.algorithm](
            "MlpPolicy",
            vec,
            device=device,
            seed=settings.seed,
            policy_kwargs=dict(net_arch=list(settings.layers)),
            **params,
        )
    start = model.num_timesteps
    main_thread = threading.current_thread() is threading.main_thread()
    if main_thread:
        old_handler = signal.signal(signal.SIGINT, lambda *_: setattr(recorder, "stop", True))
    try:
        reason = "step_limit"
        try:
            model.learn(
                total_timesteps=settings.steps - start,
                reset_num_timesteps=not resume,
                callback=recorder,
                log_interval=None,
            )
        except BudgetReached:
            reason = "interrupted" if recorder.stop else "wall_limit"
        return recorder.save(reason)
    finally:
        if main_thread:
            signal.signal(signal.SIGINT, old_handler)
        vec.close()
