"""Convert selected local synthetic networks to fixed shape numeric buffers."""

import numpy as np
import torch
from torch import nn

from beamrl.environments import BeamEnv
from beamrl.final.candidate import Proposal
from beamrl.final.evaluate import models
from beamrl.final.routes import ROUTES
from beamrl.registry import ROOT, SIZES, Network, sha
from beamrl.research.synthetic import PILOT
from beamrl.rl.policies import Public
from beamrl.rl.settings import contract
from beamrl.rl.training import publish


def run():
    torch.set_num_threads(1)
    c = ROUTES[0].config()
    specs = {}

    def store(name, seed, steps, arrays):
        buf = (
            np.concatenate([a.ravel() for a in arrays])
            .astype("<f8" if name == "bandit" else "<f4")
            .tobytes()
        )
        (ROOT / (name + ".bin")).write_bytes(buf)
        specs[name] = dict(
            shape=SIZES[name],
            sha256=sha(buf),
            seed=seed,
            steps=steps,
            source="synthetic",
            compatibility=contract(c),
            format="little-endian float64" if name == "bandit" else "little-endian float32",
            version=1,
        )

    with np.load(PILOT / "comparison" / "bandit.npz", allow_pickle=False) as z:
        store("bandit", 100000, 4800, [z["inverse"], z["b"]])
    used = {}
    for name, seed, model in models():
        if name in used:
            continue
        used[name] = model
        layers = (
            model.q_net.q_net
            if hasattr(model, "q_net")
            else [*model.policy.mlp_extractor.policy_net, model.policy.action_net]
        )
        store(
            name,
            seed,
            model.num_timesteps,
            [
                p.detach().numpy()
                for layer in layers
                if isinstance(layer, nn.Linear)
                for p in (layer.weight, layer.bias)
            ],
        )
    publish(ROOT / "models.json", specs)
    for name, model in used.items():
        net = Network(name, c)
        env = BeamEnv(c)
        encoder = Proposal(Public.from_config(c))
        obs, _ = env.reset(seed=200000)
        for _ in range(c.horizon):
            x = encoder.encode(obs) if name == "candidate" else obs
            action = net.predict(x)[0]
            assert action == int(model.predict(x, deterministic=True)[0])
            obs, *_ = env.step(encoder.actions[action] if name == "candidate" else action)
        print(name, "passed", c.horizon)


if __name__ == "__main__":
    run()
