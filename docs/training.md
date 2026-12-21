# Training, recovery and comparison

## Run locally

Start with the [README](../README.md) setup. From the repository root in PowerShell, set these variables each session. All paths are local. Use a new output directory for each independent experiment.

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) '.uv-python'
$env:MPLCONFIGDIR = Join-Path (Get-Location) 'artifacts/.mpl'
uv sync --locked --managed-python
uv pip check --python .venv/Scripts/python.exe
$rl = '.\.venv\Scripts\beamrl-rl.exe'
& $rl train dqn --run artifacts/repeat/dqn --profile pilot --device cpu --seed 7 --steps 32768 --seconds 900
& $rl train ppo --run artifacts/repeat/ppo --profile pilot --device cpu --seed 7 --steps 32768 --seconds 900
& $rl inspect --run artifacts/repeat/dqn
& $rl evaluate --run artifacts/repeat/dqn --split validation
& $rl benchmark --dqn artifacts/repeat/dqn --ppo artifacts/repeat/ppo --adaptive dqn --output artifacts/repeat/comparison --split test
```

For the original local pilot, replace `repeat` with `pilot` and skip the training and benchmark commands. Run `.\.venv\Scripts\python.exe scripts/verify_pilot.py` against that original folder to check the traces and redraw figures. The script expects eight paired test episodes and twelve methods. The CLI also accepts `python -m beamrl.rl.cli` from the project environment.

### Budgets and configurations

| Profile | Total transitions per model | Checkpoint interval | Wall budget per invocation |
| --- | ---: | ---: | ---: |
| smoke | 128 | 64 | 120 s |
| pilot | 32,768 | 8,192 | 900 s |
| research | 500,736 | 50,176 | 7,200 s |

The smoke profile reduces model update batches and scores only the first 32 decisions on each validation route. Use it to check plumbing. Research is opt-in. The wall limit is cooperative. The current collection and optimisation cycle and final validation and file writes can finish after the timer. Use modest rollout sizes. The step limit must be a multiple of workers times DQN train frequency or PPO rollout length. PPO minibatches must divide the rollout and contain at least two samples.

Use [settings.py](../src/beamrl/rl/settings.py) for all typed settings. Pass a TOML file with `--config`. Explicit CLI flags override file settings. Unknown options fail validation. For example, this pilot override changes the common hidden layers and supplies separate agent options.

```toml
layers = [128, 64]
workers = 1
randomize = true
curriculum = false
checkpoint = 4096

[dqn]
learning_rate = 0.0005
buffer_size = 30000
learning_starts = 500
batch_size = 64
gamma = 0.98
exploration_fraction = 0.4
exploration_initial_eps = 1.0
exploration_final_eps = 0.05
train_freq = 4
gradient_steps = 1
target_update_interval = 500

[ppo]
learning_rate = 0.0003
n_steps = 256
batch_size = 64
n_epochs = 4
gamma = 0.98
gae_lambda = 0.95
ent_coef = 0.01
vf_coef = 0.5
clip_range = 0.2
```

### Checkpoint lifecycle

`manifest.json` stores the split and the base configurations. `events.jsonl` records completed episodes, validation scores, elapsed time, optimisation diagnostics and update counts. The step directories contain SB3 model and optimiser state in `model.zip`, a metadata file and DQN replay in `replay.pkl`. After writing a staging directory the trainer renames it and atomically replaces `latest.json`. The checkpoint records environment dimensions, feature order, costs, device, package versions, split fingerprint, algorithm, settings, progress, worker indices, Git revision when available and termination reason. Use only trusted model and replay files.

Ctrl+C requests a stop after an update cycle. A forced process termination can lose progress since the last published checkpoint. Keep the complete run directory. Resume uses the latest published checkpoint and a higher **cumulative** target. For example, continue one original model by 32,768 steps with the following command.

```powershell
& $rl resume --run artifacts/pilot/dqn --steps 65536 --seconds 900 --device cpu
```

Algorithm, feature contract, split, seed, worker count and optimiser settings must match. Only target, checkpoint interval, wall budget and device may change. Resume restores DQN replay and model updates. It starts new episodes at the workers' next reserved indices. In-flight simulator state, partial PPO rollouts and complete RNG states are not restored. Extending the target can change SB3 exploration progress. Cross-device floating point differences are possible. A resumed run is a continuation and can differ from uninterrupted training. Preserve the original reports before extending a run.

## Decisions and learning

Start from the [Phase 1 contract](model.md). Each interval pays for every pilot and completed switch. The agent maximises remaining data fraction times log₂(1 + linear SNR), minus an outage penalty. A sweep can find the best beam while leaving very little time for traffic. Direct switching uses no fresh measurement. Every method receives the same accounting.

- **DQN** learns a score for each action from examples of what happened after previous decisions. SB3 trains a discrete Q network from replay and uses a target network for bootstrapping. Epsilon-greedy exploration decays during training. Evaluation chooses the largest predicted return. See the [SB3 DQN implementation](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html).
- **PPO** learns which actions to sample, while a critic estimates expected returns. GAE estimates advantages and a clipped probability ratio limits the incentive for large policy changes. The pilot uses two monitored environments in a synchronous DummyVecEnv. The actor and critic use the configured hidden widths. Test prediction uses the deterministic mode. See [SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html).
- **Adaptive BeamRL** starts with a paid sweep. A stale or missing active reading triggers a local probe. A weak reading or rapid decline also triggers a probe. Repeated weak feedback can trigger a full sweep after cooldown. Good, stable feedback suppresses changes, and the cooldown replaces closely repeated sweeps with probes. Other decisions pass through the network. The no-recovery ablation disables weak-signal and decline recovery while retaining acquisition, age, stability and cooldown rules. The trace stores raw and executed actions plus a reason. These are heuristic rules on observable signals. No calibrated uncertainty or hidden obstruction flag is assumed.
- **Reference methods** retain random, hold and periodic actions. Greedy ranks recent valid SNRs with a 1.5 dB per-step ageing discount after the first step, a two-dB switch margin and fallback probing. Geometry projects noisy relative position half a decision forward with observed velocity and maps direction cosine to a beam. Kalman tracking filters GPS with a planar constant-velocity model and uses covariance and weak feedback to trigger paid probes or sweeps. Position uncertainty and weak-signal thresholds are constructor options.
- **LinUCB** treats hold, geometry, greedy, probe and sweep as five arms. Each arm has a ridge linear reward model with an inverse covariance updated by the Sherman–Morrison formula. Nine features include signal, trend, coverage, age, geometry discrepancy, speed and validity. The training score adds a confidence bonus. Calibration uses immediate rewards on twelve training episodes. The saved coefficients are frozen for comparisons and evaluated without the bonus. Separate online experiments can instantiate a learning bandit and call update after each reward.
- **Oracle** reads instantaneous best-beam labels from a separate pass and requests direct switches on the same exogenous sequence. It pays switching delay and has privileged instantaneous knowledge with zero scan time. This reference has no inference latency estimate. It need not maximise sequential reward.

The `Agent` protocol uses a fresh observation and a decision index. Agents reset each episode. Classical settings and adaptive thresholds are in `selection.json`, bandit state is in `bandit.npz`, and networks stay in the referenced training directories. Use `benchmark.restore_policy` to reconstruct the selected ordinary policies. Example from the repository root follows.

```python
from pathlib import Path
from beamrl.rl.benchmark import restore_policy
from beamrl.rl.policies import Public
from beamrl.config import load_scenario

root = Path("artifacts/pilot")
agent = restore_policy(
    "adaptive",
    Public.from_config(load_scenario("medium")),
    root / "comparison",
    {k: root / k for k in ("dqn", "ppo")},
)
agent.reset()
```

## Audit and evaluation design

The existing simulator needed no changes. Reset provides no cached beam scan. Feature slices, clipping, masks, ages, time costs, lost data time, termination, truncation and privileged isolation have regression tests. Gymnasium and SB3 checkers exercise the contract. Pilot noise draws depend on requested measurements. GPS, shadow, cluster, route and obstruction streams remain independent of those draws. This pairs the latent channel across methods without promising identical sensor errors for different requests.

The [route manifest](../src/beamrl/rl/splits.json) and settings define six training routes, three validation routes and four held-out routes. Initial north coordinates separate the synthetic families. Worker i starts at episode index i and advances by the number of workers. Environment seeds start at 100000, independently of the optimiser seed. Domain randomisation varies start, speed, shadowing and measurement noise by training episode. Disable with `--no-randomize`. Optional `--curriculum` grows the available prefix of the ordered routes every three training episodes. Validation seeds start at 200000 and test seeds at 300000. Split validation rejects overlapping seed ranges and incompatible layouts or lengths.

The benchmarking command fits the bandit on training cases only. It chooses a sweep period and adaptive weak-signal threshold by mean validation return before running the requested evaluation split. The other rules are fixed. All policies receive the same episode seeds and simulator settings. Random actions use a separate seed offset of 500000. Every trace is privileged evaluation material. Keep it out of model input. The benchmark records unweighted episode averages, sample SD and counts. Recovery summaries average observed delays within each episode and omit episodes without a measured recovery. Censored events remain visible. CPU timing measures the policy call in the Python process including observation decoding. It excludes the simulator and is sensitive to machine load. Throughput is a synthetic link estimate.

## Optional CUDA and Kaggle

The uv lock selects CPU PyTorch on Windows and Linux. `auto` prefers CPU for single-item inference and small networks. With CUDA available it selects GPU for training if a hidden width and the minibatch are both at least 256. This is a heuristic. Explicit `cuda` fails clearly if unavailable.

On a compatible machine, use a separate environment and obtain the matching wheel index from the [PyTorch installation selector](https://pytorch.org/get-started/locally/). From a PowerShell session configured as above, set `$cudaIndex` to that official CUDA index URL first. This opt-in override changes the torch build in the separate environment. Record its resolved versions and avoid another CPU sync there.

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-gpu'
uv sync --locked
uv pip install --python .venv-gpu/Scripts/python.exe --index $cudaIndex --reinstall-package torch 'torch>=2.7,<3'
uv pip check --python .venv-gpu/Scripts/python.exe
.\.venv-gpu\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.\.venv-gpu\Scripts\beamrl-rl.exe train ppo --device cuda --profile smoke --run artifacts/gpu-ppo
Remove-Item Env:UV_PROJECT_ENVIRONMENT
```

For the [Kaggle notebook](../notebooks/kaggle.ipynb), export only tracked project inputs from a committed checkout.

```powershell
git archive --format=zip --output=beamrl-source.zip HEAD pyproject.toml uv.lock .python-version src README.md
```

Upload this archive privately and open the notebook separately. Enable Internet for package installation. It calls the same CLI with CPU defaults and an optional CUDA index. Choose a bounded budget. Save a version with outputs and download the exported run zip. Restore that trusted archive locally with `Expand-Archive .\beamrl-dqn.zip -DestinationPath artifacts\imported-dqn`. Use inspect and evaluate on the restored folder before continuing. Preserve a copy of the source revision because a Git archive has no .git directory. Notebook structure and CLI contracts are tested locally. Kaggle and GPU execution remain unverified.
