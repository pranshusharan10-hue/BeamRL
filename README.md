# BeamRL

**Intelligent mmWave beam management for high-mobility vehicular networks**

BeamRL asks how a moving receiver should divide each decision interval between measuring beams, switching beams and carrying traffic. A Gymnasium simulator supports DQN, PPO, adaptive probing, classical trackers and a contextual bandit. Phase 3 adds a separate counterfactual replay environment for recorded DeepSense 6G measurements.

**Phase 3 results** · On four new synthetic routes Kalman tracking led at 720.61 simulated Mbit/s. The motion-assisted hybrid averaged 712.81 with 3.72% measurement time. Removing the learned decision improved average throughput slightly. A separate replay DQN retained 39.02% of the strongest raw measurement on held-out scenarios 8 and 9. Replay has no calibrated throughput metric.

- [Research protocol, findings and commands](docs/research.md)
- [DeepSense sources, acquisition and replay](docs/deepsense.md)
- [Aggregate results for downstream use](docs/results.json)

**Pilot finding** · Over eight paired synthetic episodes, Kalman tracking averaged 747.43 Mbit/s, adaptive DQN 730.59 and DQN 681.91. PPO swept every interval. These estimates cover four routes and one training seed. See the [pilot report](docs/pilot.md) for variability, costs and limitations.

## Run on Windows

Use PowerShell in the repository root with [uv](https://docs.astral.sh/uv/) installed. The project targets CPython 3.12. The first installation needs network access. The local paths below keep the runtime and cache inside the project.

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) '.uv-python'
$env:MPLCONFIGDIR = Join-Path (Get-Location) 'artifacts/.mpl'
uv python install 3.12 --no-bin
uv sync --locked --managed-python
.\.venv\Scripts\beamrl.exe check --scenario random
.\.venv\Scripts\beamrl.exe simulate --scenario blockage --policy periodic --period 10 --seed 42
```

## Train and evaluate

After setup, use fresh run directories. The following short jobs check integration. [Training and benchmarking instructions](docs/training.md) cover pilot budgets, resumption, GPU setup, the [optional Kaggle notebook](notebooks/kaggle.ipynb) and algorithm details.

```powershell
.\.venv\Scripts\beamrl-rl.exe train dqn --profile smoke --run artifacts/quick/dqn
.\.venv\Scripts\beamrl-rl.exe train ppo --profile smoke --run artifacts/quick/ppo
.\.venv\Scripts\beamrl-rl.exe evaluate --run artifacts/quick/dqn --split validation
```

## Simulation outputs

The simulation CLI writes JSON event records to stdout and errors to stderr. The example produces these local files in `artifacts/blockage-periodic-42/`.

- `episode.png` shows the road, RSU, active and best beams, SNR, outage threshold, effective rate, obstruction intervals and observed recoveries.
- `report.json` includes the validated configuration, policy settings, seeds, package version and summary metrics.
- `trace.csv` contains one **privileged** evaluation row per decision. Keep this file out of policy input pipelines.

Use `--output artifacts\trial-2` for distinct trials. Reusing a directory replaces its report files. The default directory name includes the scenario, policy and environment seed. Supply a distinct directory when changing the period or policy seed. The defaults are environment seed 42, policy seed 123 and period 10. All policies pay the same costs.

## Choose a scenario

| Preset | Speed | Main conditions |
| --- | --- | --- |
| low | 30 km/h | Clear direct path, no shadowing |
| medium | 60 km/h | Direct path plus three reflection clusters |
| high | 120 km/h | 60 GHz, straight road |
| blockage | 90 km/h | Two scheduled obstructions |
| noisy | 60 km/h | 4 m GPS and 5 dB measurement standard deviations |
| random | Mixed | Random initial state, curves, acceleration, stochastic blockage and shadowing |

[Packaged TOML files](src/beamrl/configs) override [validated defaults](src/beamrl/config.py). All presets have 400 decisions at 20 ms, with 28 GHz unless specified. A path ending in `.toml` selects a custom file. For example, save this as `trial.toml` and run `.\.venv\Scripts\beamrl.exe simulate --scenario .\trial.toml --policy random --policy-seed 17`.

```toml
dt_s = 0.01
max_steps = 150

[radio]
elements = 32
beams = 16
frequency_ghz = 60
los = false
clusters = 4

[road]
start_m = [-40, 0]
rsu_m = [0, 25]
speed_kmh = 72
segments = [
  { steps = 100, acceleration_mps2 = 1.5 },
  { steps = 100, curvature_per_m = 0.005 },
]

[sensors]
features = ["active", "measurements", "position", "velocity"]
```

## Python API

```python
from beamrl.config import load_scenario
from beamrl.environments import BeamEnv

env = BeamEnv(load_scenario("medium"))
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.config.radio.beams + 2)
env.close()
```

Gymnasium users can also call `gymnasium.make("beamrl.environments:BeamRL-v0")`. See [the simulation contract](docs/model.md) for formulas, timing, observation layout, metrics and limitations.

## Verify

```powershell
uv sync --locked --check
uv pip check --python .\.venv\Scripts\python.exe
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\verify_scenarios.py
```

The script compares every complete trace twice per scenario and policy, then saves `artifacts/matrix.json`. The policies are `hold` (keep the initial beam), `random` (uniform direct selection each step) and `periodic` (sweep on step zero and every period, otherwise hold). The offline best beam is a diagnostic label. It never acts for the receiver.

## Architecture and roadmap

| Module in `src/beamrl` | Responsibility |
| --- | --- |
| `config`, `core` | Immutable settings, unit conversions and reproducible random streams |
| `mobility`, `wireless/` | Poses, cluster geometry, channel snapshots and array combining |
| `simulation`, `observations` | Action timing, reward, sensor noise and causal memory |
| `environments`, `baselines` | Gymnasium lifecycle and observation-only policy interface |
| `evaluation`, `plots`, `cli` | Offline labels, metrics, reports and command line |
| `rl/settings`, `rl/training`, `rl/cli` | Route manifests, SB3 training and checkpoint lifecycle |
| `rl/policies`, `rl/benchmark`, `rl/charts` | Trackers, frozen evaluation, validation selection and figures |
| `recordings` | Proposed interfaces for time-ordered recorded measurements |
| `research` | Source verification, native measurement replay, multi-seed studies, ablations and reporting |

1. **Phase 1** builds and verifies the simulation foundation.
2. **Phase 2** adds DQN, PPO, classical and ML comparisons and training workflows.
3. **Phase 3** integrates DeepSense 6G replay and tests generalisation, robustness and ablations. Recorded data, weights and local traces stay outside Git.
4. **Phase 4** adds FastAPI inference, Next.js visualisation, deployment, CI/CD and release documentation.

[Integration notes](docs/integration.md) describe current and future boundaries. The locked environment uses CPU PyTorch, Stable-Baselines3, SciPy, NumPy, Gymnasium, Pydantic and Matplotlib. No GPU, cloud service or credentials are required.
