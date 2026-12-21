"""Counterfactual constant-action checks on the original validation routes."""

import numpy as np
import torch

from beamrl.environments import BeamEnv
from beamrl.research.synthetic import PILOT, ROOT
from beamrl.rl.settings import SPLITS
from beamrl.rl.training import load_model, publish


def run():
    torch.set_num_threads(1)
    models = {
        "pilot": load_model(PILOT / "ppo" / "step-000032768"),
        "scaled": load_model(ROOT / "scale-7" / "step-000032768"),
    }
    result = {}
    for policy in ("uniform", "sweep", "probe", "hold", *models):
        rewards = []
        rates = []
        overhead = []
        actions = []
        clipped = []
        signals = []
        for _, c, seed in SPLITS.episodes("validation"):
            env = BeamEnv(c)
            rng = np.random.default_rng(seed + 700000)
            obs, _ = env.reset(seed=seed)
            for _ in range(c.horizon):
                if policy in models:
                    action = int(models[policy].predict(obs, deterministic=True)[0])
                elif policy == "uniform":
                    action = int(rng.integers(env.action_space.n))
                else:
                    action = {"sweep": 66, "probe": 65, "hold": 0}[policy]
                clipped.append(np.any(abs(obs[env.layout["position"]]) >= 1))
                signals.extend(obs[env.layout["measurements"]][:64])
                obs, r, _, _, budget = env.step(action)
                rewards.append(r)
                rates.append(env.diagnostics().reward.effective_se)
                overhead.append(budget["measurement_s"] / c.dt_s)
                actions.append(action)
                assert np.isclose(
                    r,
                    env.diagnostics().reward.raw_se * budget["data_fraction"]
                    - float(env.diagnostics().reward.outage),
                )
        result[policy] = dict(
            reward=np.mean(rewards),
            se=np.mean(rates),
            scan_fraction=np.mean(overhead),
            position_saturated=np.mean(clipped),
            cache_saturated=np.mean(np.abs(signals) >= 1),
            actions=np.bincount(actions, minlength=67).tolist(),
        )
        print(
            policy,
            result[policy]["reward"],
            result[policy]["se"],
            result[policy]["position_saturated"],
            result[policy]["cache_saturated"],
        )
    publish(ROOT / "controls.json", result)


if __name__ == "__main__":
    run()
