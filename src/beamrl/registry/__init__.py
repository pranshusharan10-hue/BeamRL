"""Data-only inference. No training runtime, dynamic imports or serialized objects."""

import hashlib
import json
from pathlib import Path

import numpy as np

from beamrl.final.candidate import Candidate
from beamrl.final.routes import NAMES, ROUTES
from beamrl.paired.serving import NAMES as PAIRED_NAMES
from beamrl.paired.serving import controller
from beamrl.research.hybrid import Hybrid
from beamrl.rl.policies import Adaptive, Bandit, Classical, Learned, Public, Rules
from beamrl.rl.settings import contract

ROOT = Path(__file__).parent
ASSETS = Path("frontend/public/release")
MODELS = ("candidate", "dqn", "ppo", "hybrid", "bandit")
POLICY_NAMES = {**NAMES, **PAIRED_NAMES}
SIZES = {"candidate": (12, 32, 32, 4), "bandit": (5, 9)}
SIZES.update({k: (218, 64, 64, 67) for k in ("dqn", "ppo", "hybrid")})


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(root, name, digest):
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()) or path.stat().st_size > 2_000_000:
        raise ValueError("invalid asset")
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError("digest mismatch")
    return data


def metadata():
    return json.loads((ROOT / "models.json").read_bytes())


def arrays(name, c):
    if name not in MODELS:
        raise ValueError("unregistered model")
    spec = metadata()[name]
    if spec["compatibility"] != contract(c) or tuple(spec["shape"]) != SIZES[name]:
        raise ValueError("incompatible model")
    vector = np.frombuffer(
        checked(ROOT, name + ".bin", spec["sha256"]), dtype="<f8" if name == "bandit" else "<f4"
    )
    if not np.isfinite(vector).all():
        raise ValueError("non-finite weights")
    if name == "bandit":
        return vector[:405].reshape(5, 9, 9), vector[405:].reshape(5, 9)
    start = 0
    layers = []
    for a, b in zip(SIZES[name][:-1], SIZES[name][1:], strict=True):
        end = start + a * b
        layers.append((vector[start:end].reshape(b, a), vector[end : end + b]))
        start = end + b
    if start != len(vector):
        raise ValueError("bad length")
    return layers


class Network:
    def __init__(self, name, c):
        self.layers = arrays(name, c)
        self.tanh = name in ("ppo", "candidate")

    def predict(self, x, deterministic=True):
        for i, (w, b) in enumerate(self.layers):
            if i:
                x = np.tanh(x) if self.tanh else np.maximum(x, 0)
            x = w @ x + b
        return int(x.argmax()), None


def policy(name, c):
    if name in PAIRED_NAMES:
        return controller(name, c)
    p = Public.from_config(c)
    if name not in NAMES or name == "oracle":
        raise ValueError("unsupported policy")
    if name in ("kalman", "greedy", "periodic"):
        return Classical(name, p, period=6)
    if name == "bandit":
        agent = Bandit(p)
        agent.inverse, agent.b = arrays(name, c)
        return agent
    if name == "matched":
        return Candidate(p)
    if name == "proposal":
        return Candidate(p, lambda x: 1)
    if name == "rules_only":
        return Hybrid(Classical("greedy", p), p, "rules_only")
    net = Network("dqn" if name == "adaptive" else name, c)
    if name == "candidate":
        return Candidate(p, lambda x: net.predict(x)[0])
    base = Learned(name, net)
    if name == "hybrid":
        return Hybrid(base, p)
    if name == "adaptive":
        return Adaptive(base, p, Rules(weak_db=10))
    return base


def catalogue():
    for key, name in POLICY_NAMES.items():
        available = False
        if key != "oracle":
            try:
                policy(key, ROUTES[0].config())
                available = True
            except (OSError, ValueError, KeyError):
                pass
        yield dict(id=key, name=name, available=available)
