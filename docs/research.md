# Phase 3 research and reproducibility

## What BeamRL tests

A mobile receiver can spend time searching for a better beam or use that time to transmit. The experiment charges for both scanning and switching. A learned proposal passes through an observation-only controller that can reject an implausible beam, filter noisy motion and recover a weakening link. The rules-only control asks how much the learned component adds. In this study the rules accounted for much of the performance. The [recorded experiment](deepsense.md) answers a different question about retaining measured beam power.

## Phase 2 audit and optimisation

The original model and replay files remain under `artifacts/pilot`. The synthetic simulator, discretisation, observation layout, masks, action order and physical objective were unchanged. The default 20 ms interval permits a 12.8 ms scan and at most one 0.5 ms handover. This leaves 36% of the interval for data before switching. The scaled training environment multiplies only the optimisation reward by a constant and logs episode returns back in original units.

On the three validation routes the historical PPO requested 1,200 sweeps in 1,200 decisions. Its mean predicted sweep probability was 0.9232. Training entropy fell from 3.83 to 0.56 nats, value loss ranged from 161 to 1,169 at the four checkpoints, and terminal explained variance was 0.023. Deterministic validation efficiency stayed at 2.830 bit/s/Hz. The direct reward check matched raw efficiency times data fraction minus the outage penalty. Position saturation was zero and only 0.042% of all cached power slots including masked entries saturated on the sweep trajectory. Neither check implicated an accounting or clipping defect.

| Validation control | Mean reward per decision | Effective bit/s/Hz |
| --- | ---: | ---: |
| Hold | −0.251 | 0.601 |
| Uniform over 67 actions | 0.037 | 0.816 |
| Always sweep and original PPO | 2.777 | 2.830 |
| Always probe and scaled PPO seed 7 | 5.625 | 5.861 |

A full sweep gives immediate access to the strongest noisy candidate. There are 64 direct beam actions and very few good choices on many steps. Sweeping was consequently much more rewarding than uniform exploration. The evidence supports early concentration on an easy, suboptimal strategy. It does not prove the unique cause. PPO already normalises advantages by default. Scaling reward changes critic targets and gradient balance even with normalised advantages.

We screened two PPO variants on seed 7 for 32,768 steps. Scaling by 0.1 alone tied scaling plus a shorter discount horizon (γ = 0.9) and higher entropy coefficient (0.03). Both achieved 5.861 validation bit/s/Hz. We retained scaling alone and the original γ = 0.98, entropy coefficient 0.01, learning rate 0.0003, two workers, 256-step rollouts, batch 64 and four epochs. Seed 7's scaled value loss at 32,768 steps was 9.88 and explained variance 0.535. Loss magnitudes depend on units. All three scaled models ended with deterministic local probing on validation. Held-out results show this also failed to adapt. The remaining action collapse warrants a future structured action or exploration experiment on new validation routes.

DQN used learning rate 0.0005, a 30,000-transition buffer, 500 warmup steps, target updates every 500 steps and exploration decay over 40% of the target. A slower 0.0002 diagnostic on seed 17 ended at 6.94 validation bit/s/Hz, below the standard run's best 7.15 but above its final 1.17. Continuing a copy of the Phase 2 seed-7 model dropped from 7.24 to 1.89 and ended at 5.51. This continuation is excluded from independent seed counts. More steps alone did not ensure stability.

## Training ledger

Each primary run had an independent initialisation. Scenario streams were held common across optimiser seeds to isolate learner variation. We selected the highest mean validation return at 16,384-step boundaries, taking the earliest tie. The 32,768-step scaled seed-7 screen continued to 65,536 with the same weights. It counts once. The other five primary runs trained uninterrupted. Durations are cumulative trainer seconds including validation and checkpoint work.

| Arm | Seed | Steps trained | Selected step | Seconds |
| --- | ---: | ---: | ---: | ---: |
| DQN | 17 | 65,536 | 32,768 | 185.93 |
| DQN | 27 | 65,536 | 32,768 | 207.77 |
| DQN | 37 | 65,536 | 49,152 | 208.24 |
| PPO scaled | 7 | 65,536 | 32,768 | 161.86 |
| PPO scaled | 17 | 65,536 | 32,768 | 147.67 |
| PPO scaled | 27 | 65,536 | 32,768 | 181.01 |
| PPO short horizon | 7 | 32,768 | Diagnostic | 84.60 |
| DQN lower rate | 17 | 65,536 | Diagnostic | 222.35 |
| Pilot DQN continuation | 7 | 65,536 cumulative | Diagnostic | 102.89 additional |
| Recorded replay DQN | 41 | 16,384 | Final | 45.30 |

Total incremental trainer time was about 1,548 seconds, including concurrent CPU runs summed separately. The bounded jobs used the existing CPython 3.12 environment and CPU PyTorch. Metadata records the Phase 2 base revision plus an uncommitted working tree during development. Packaging moved from 0.2.0 to 0.3.0 after training. Neither algorithm demonstrated convergence.

## Frozen synthetic evaluation

The ordered [route definitions](../src/beamrl/research/synthetic.py) use new origins, environment seeds and trajectories. Avenue starts at 34 km/h (410000–1), serpentine at 72 (410002–3), barrier at 98 (410004–5) and motorway at 125 (410006–7). They vary in curvature, acceleration, noise, frequency, shadowing and obstruction. Speed comparisons are descriptive. Each episode covers 400 decisions over eight seconds. The original validation-selected period 6, weak-link threshold 10 dB and frozen training-only bandit are retained. Phase 2 held-out rows played no role in selection.

The hybrid starts with a paid acquisition. A constant-velocity Kalman filter estimates position from noisy GPS. Its positional standard deviation divided by range and multiplied by half the codebook size approximates uncertainty in beam bins. Below 0.7 bins the controller can switch toward a plausible geometrical candidate. It probes after stale feedback or a drop over 5 dB, holds a stable signal of at least 16 dB, and can sweep on repeated readings below 10 dB with a five-step cooldown. Otherwise it uses the DQN proposal with a local fallback for excessive sweeps or distant switches. These are fixed heuristics. No true blockage flags or future positions are used.

| Policy | Estimated Mbit/s ± episode SD | Outage % | Measurement % |
| --- | ---: | ---: | ---: |
| Tuned periodic | 567.04 ± 193.15 | 12.06 | 10.72 |
| Geometry | 584.85 ± 232.36 | 15.19 | 0 |
| Greedy | 676.90 ± 226.21 | 9.91 | 6.72 |
| Kalman | 720.61 ± 235.56 | 9.81 | 5.30 |
| Frozen bandit | 696.21 ± 215.78 | 9.88 | 5.48 |
| DQN | 579.63 ± 263.50 | 17.80 | 15.96 |
| Scaled PPO | 331.76 ± 109.36 | 37.06 | 4.71 |
| Phase 2 adaptive with historical weights | 703.48 ± 226.67 | 8.84 | 6.14 |
| Phase 2 wrapper with new DQNs | 687.43 ± 229.85 | 8.94 | 7.24 |
| Hybrid | 712.81 ± 231.83 | 9.91 | 3.72 |
| Disable proactive probing | 689.97 ± 241.88 | 10.28 | 6.40 |
| Disable weak-link recovery | 713.66 ± 230.50 | 10.62 | 1.72 |
| Disable motion assistance | 704.39 ± 232.22 | 9.78 | 4.35 |
| Hybrid rules with hold proposal | 716.61 ± 230.36 | 10.03 | 3.19 |
| Privileged oracle | 760.52 ± 221.80 | 7.41 | 0 |

Disabling probing removes the proactive overrides. Learned and emergency probes remain possible. Disabling recovery removes the explicit weak-link branch. All methods retain the same paid action contract. The hybrid saved measurement time but had higher outage than the Phase 2 wrapper. It beat that wrapper with the same new DQNs by 25.38 Mbit/s on average (paired SD 8.11, eight of eight pairs). It trailed Kalman by 7.80 (SD 35.70, two wins) and rules alone by 3.81 (SD 3.22, one win). The learned proposal did not demonstrate a positive throughput contribution. The hybrid and Kalman recovered on the first sampled clear interval in observed recoveries. Censored events remain in the trace summaries.

Each RL policy's primary estimate first averages its three fits within a route and seed, then averages across eight paired episodes. Training-seed SD of per-fit throughput was 82.50 Mbit/s for DQN, zero for deterministic scaled PPO, 17.70 for the older wrapper and 0.24 for the hybrid. Only four route families and three fits were sampled. Adjacent steps, repeated model evaluations and two channel draws per fixed road are dependent. No population confidence interval or significance claim is justified.

**Interval stress test** · A separate eight-second barrier run used identical physical event times, fixed per-pilot and switch seconds, no shadow innovations and a periodic scan every 120 ms. At 5 / 10 / 20 ms, Kalman achieved 738.23 / 727.03 / 737.49 simulated Mbit/s. Periodic achieved 43.29 / 42.38 / 563.29. A 12.8 ms sweep cannot finish in the smaller slots. The simulator discards incomplete work and may have no switching time. This is a budget stress test with changing sensor sample rates and fixed step-based memories. It cannot establish hardware fidelity or fully resolved fading.

## Reproduce

Use the README environment and the original Phase 2 pilot in `artifacts/pilot`. On a clean clone first run the [Phase 2 commands](training.md) with output root `artifacts/pilot` in place of `artifacts/repeat`. They generate the historical model dependencies and calibrated bandit. Local training reuses compatible completed steps. The example reproduces the original screen and extension order. Run only missing experiments. Timings and retraining may vary by hardware and library.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/study_train.py scale --seeds 7 --steps 32768
& $py scripts/study_train.py short --seeds 7 --steps 32768
& $py scripts/study_train.py continuation --seeds 7
& $py scripts/study_train.py dqn --seeds 17 27 37
& $py scripts/study_train.py scale --seeds 7 17 27
& $py scripts/study_train.py slow --seeds 17
& $py scripts/diagnose_ppo.py
& $py -m beamrl.research.synthetic classical
foreach ($s in 17,27,37) { & $py -m beamrl.research.synthetic dqn --seed $s }
foreach ($s in 7,17,27) { & $py -m beamrl.research.synthetic scale --seed $s }
& $py -m beamrl.research.acquire
& $py -m beamrl.research.measured
& $py -m beamrl.research.report
& $py scripts/verify_study.py
```

Training accepts `--seconds` per seed and invocation, default 300. Repeating an interrupted arm resumes toward the cumulative step target. The original measured DQN run has its own 180-second cap and a reusable model. Synthetic scores are cached by arm and seed. Preserve the entire study folder separately before changing the protocol. The [Kaggle notebook](../notebooks/kaggle.ipynb) can execute individual synthetic jobs with a 65,536-step target and the PPO scaling override. Its cells were validated locally only. CPU was sufficient. Keep measurement data off shared services.

## Phase 4 artifact guide

- [results.json](results.json) is the portable `beamrl.aggregate.v1` summary. `simulation` uses estimated Mbit/s and fractions. `replay` uses native power, dimensionless retention and assumed timing. Show these in separate views. Do not infer a replay data rate.
- Under `artifacts/study`, `summary.json` (`beamrl.study.v1`) lists validated model directories, route configurations, seeds, sample statistics, paired differences and sensitivity. `episodes.csv` contains one row per policy, fit and environment seed. `training_seed=0` labels fixed controls including the historical adaptive model trained with seed 7. Timing fields use seconds or explicitly suffixed units.
- `traces/{route}-{seed}-{policy}-{training_seed}.csv` contains positions, measurements, action, proposal, override reason, beam labels, temporal costs and offline diagnostics. Never feed evaluation traces to live policies. `learning.png`, `synthetic.png` and `recorded.png` are derived locally.
- Each training folder stores `events.jsonl`, manifest and step directories. For synthetic inference load a selected directory through `beamrl.rl.training.load_model`, wrap deterministic prediction with `Learned` and initialise a separate `Hybrid` per session. Reset between episodes. Preserve the versioned action, observation and normalisation contracts.
- The replay path uses `measured/dqn.json` plus `dqn.zip`, a native codebook identifier, training scale, split hash and independent compatibility check. Its `quality.json`, `results.json` and private `decisions.csv` provide separate provenance, summaries and trace data. The [replay guide](deepsense.md) defines metrics. See the [Phase 4 release guide](release.md) for the API and frontend.
