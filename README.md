# BeamRL

**Intelligent mmWave beam management for high-mobility vehicular networks** · 1.0.0-rc.1

A car passes a roadside transmitter. Should its receiver keep the current beam, steer using motion, probe nearby directions or spend most of the next slot sweeping all 64 beams? BeamRL lets you watch that decision and compare the resulting airtime, outages and estimated rates.

![BeamRL overview with an actual synthetic receiver trace](docs/overview.png)

[Final experiments](docs/final.md) · [Paired-policy study](docs/paired/README.md) · [API and deployment](docs/release.md) · [Interview guide](docs/interview.md) · [Sources and licenses](docs/attribution.md) · [Machine-readable results](frontend/public/release/report.json)

## Try the lab

For a standalone demo with Node 24, run the following from the root in PowerShell. No Python environment, training or dataset download is required.

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev -- --hostname 127.0.0.1
```

Open [Simulation lab](http://127.0.0.1:3000/#lab), keep Urban crossing and compare Kalman with Candidate PPO or Paired1 with recovery. Pause at 2.00 s during the 38 dB obstruction. Watch the receiver's beam, scan time, switching delay and estimated data rate. The public demo includes 80 simulator traces, including 28 for the paired-policy study. The DeepSense tab uses aggregate recorded-power metrics.

For fresh simulations, start both services from the root with `docker compose up --build -d --wait`, or run the following in separate PowerShell terminals with uv and Node installed. Stop an existing frontend on port 3000 first.

```powershell
.\scripts\start-api.ps1
```

```powershell
.\scripts\start-web.ps1 -Connected
```

Use the same lab link and select **Run simulation**. The UI labels a newly computed episode separately from replay. [OpenAPI](http://127.0.0.1:8765/docs) covers `/api/v1`. [Operation and release checks](docs/release.md) include Unix commands, environment limits, Docker, frontend tests and the Vercel static export. Public deployment is owner-controlled.

![Comparison with a shared timeline, measured scan times and blockage windows in simulation](docs/lab.png)

## Paired-policy follow-up

The paired PPO controller uses the simulator to estimate returns for all legal first actions under matched channel conditions during training. A 28-feature actor makes causal choices at deployment. The one-step training objective optimizes immediate reward. Paired6 uses six-step returns, and an optional recovery rule reacts to past weak feedback.

| Controller | Estimated Mbps | Outage | Scan time |
|---|---:|---:|---:|
| Kalman | 731.97 | 9.54% | 5.48% |
| Validation-tuned classical rule | 739.15 | 11.05% | 0.73% |
| Paired1 | 743.08 | 9.95% | 0.93% |
| Paired6 | 744.48 | 9.91% | 1.03% |

On 80 new simulated episodes, Paired1 gained 11.11 estimated Mbps against Kalman (reported paired 95% interval 8.15–13.49, 69/80 wins). Its outage increased by 0.42 percentage points. The Paired1 versus Paired6 interval includes zero. Validation selected Paired1 for the primary study. On 80 additional channel seeds, Paired1 with recovery achieved 733.82 Mbps and 9.12% outage versus Kalman's 726.21 Mbps and 10.13% outage.

Separate replay-trained scheduling retained 93.22% of recorded power on scenarios 1–3 and 84.97% on 8–9, with a higher switching frequency than the five-row sweep-and-hold baseline. An exploratory ten-row sweep-plus-probe schedule retained more power. Both groups had appeared in previous studies. The simulator gains are conditional on the four tested geometries and shared training bank. Further independent evidence is needed for broader or hardware claims.

Verify the fifteen supplied synthetic fit files and archived comparisons, then run a live simulated demonstration from the repository root.

```powershell
uv sync --locked
uv run --locked python -m beamrl.paired verify
uv run --locked python -m beamrl.paired demo
uv run --locked python -m beamrl.paired.public
```

The registry, simulation and inference API, CLI and lab use validation-selected single fits (Paired1 seed 71, Paired6 seed 127). The benchmark tables average five fits. See the [paired study](docs/paired/README.md) for training, artifacts, protocol, measured replay, uncertainty and reproduction commands. Earlier results below retain their original evaluation protocol.

## What the experiments found

Four new synthetic routes, eight paired environment seeds, 400 decisions per episode, 13 policies and 136 runs including repeated training seeds. Throughput is an idealized 100 MHz estimate. The oracle uses privileged labels.

| Controller | Estimated Mbps | Outage | Scan time |
|---|---:|---:|---:|
| Kalman | 718.59 | 9.94% | 5.612% |
| Always accept the proposal | 712.40 | 12.19% | 0.000% |
| Candidate PPO | 711.98 | 12.23% | 0.013% |
| Candidate rules | 707.55 | 9.53% | 8.092% |
| Hybrid rules | 704.97 | 10.38% | 3.263% |
| Hybrid BeamRL | 699.82 | 10.58% | 3.891% |
| Contextual bandit | 681.67 | 11.03% | 5.468% |
| Pilot DQN | 652.16 | 13.37% | 10.372% |
| Pilot PPO | 264.54 | 8.25% | 64.000% |

**The proposal did most of the work.** PPO accepted it 99.94% of the time. The learned method beat signal-based candidate rules by 4.43 estimated Mbps but trailed unconditional acceptance by 0.41 and Kalman by 6.61. The four-choice controller retained every primitive cost. Training convergence and a statistical advantage remain unproven.

**Recorded replay tells a different story.** Across 22,828 valid DeepSense samples, scenarios 4–6 supplied training, 7 validation, 8–9 follow-up and 1–3 the newly reserved evaluation. On 6,883 new samples, supervised pre-scan ranking scored 23.77% top-1 and 54.29% top-3. Including one paid sweep every five rows raised selected-beam accuracy to 41.73%. Holding between the same sweeps achieved 39.84% accuracy and retained more power (83.38% versus 82.56%). These measurements support relative power comparisons only. See [the source and citations](docs/deepsense.md).

The simplified channel and 20 ms interval do not establish hardware fidelity or full 3GPP compliance. The synthetic 64-element and recorded 16-element codebooks are different. No live-network throughput or successful simulation-to-hardware transfer is claimed.

## Architecture and contributions

```mermaid
flowchart LR
  S[Motion and channel] --> E[Gymnasium receiver]
  E --> P[Trackers, bandits, DQN and PPO]
  P --> E
  E --> B[Paired synthetic trials]
  D[Private DeepSense arrays] --> R[Native replay and ranking]
  B --> A[Verified release artifacts]
  R -->|Aggregates only| A
  A --> W[Next.js static explorer]
  P -->|Numeric weights| F[Bounded FastAPI simulation]
  F --> E
  F -->|Computed trace| W
```

- Implemented an overhead-aware receiver, separate random streams, paired evaluation and post-action oracle diagnostics.
- Compared a causal proposal controller against rules and unconditional acceptance, then isolated the value of supervised prediction with an equal-scan replay baseline.
- Separated offline PyTorch and Stable-Baselines3 training from data-only NumPy inference. The public site uses Next.js, strict TypeScript, validated JSON, self-hosted fonts and SVG. No external inference service is required.
- Added checksummed assets, GitHub Actions, production containers and tests covering browser playback, connected execution and missing-backend recovery.

## Reproduce and verify

After the Python setup below, `python scripts/verify_release.py` in the project environment verifies the public package. [Full reproduction commands](docs/final.md) include `python -m beamrl.final.train --seconds 1500` and `python -m beamrl.final.rank --seconds 300`, with prerequisites for the private research workflow. [Verification record](docs/checks.md) lists the local checks and scope.

## Earlier experiments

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

## Python module guide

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
4. **Phase 4** adds FastAPI inference, Next.js visualisation, deployment configuration, CI and release documentation.

[Integration notes](docs/integration.md) describe current and future boundaries. The locked environment uses CPU PyTorch, Stable-Baselines3, SciPy, NumPy, Gymnasium, Pydantic and Matplotlib. No GPU, cloud service or credentials are required.
