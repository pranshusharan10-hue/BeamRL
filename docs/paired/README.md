# BeamRL · learned beam control

This follow-up to release `bad78628` adds a PPO-Clip variant, a signal recovery rule, and a separate recorded-power study. The unified project preserves the original simulator, Kalman baseline and historical release traces. The new controllers are available through the registry, CLI, FastAPI and simulation lab.

**Recommendation.** Use the controller with recovery for the main comparison against Kalman. It improved both throughput and outage on the second set of simulated episodes, at a cost of 0.70 percentage points more scan airtime. Use the unguarded policy when reducing scan time is the priority.

## Run without training

From the extracted repository root with Python 3.12 and uv, run these commands in PowerShell or a terminal. The first invocation may need to install the locked dependencies. An existing locked environment can use its Python executable directly.

```powershell
uv run --locked python -m beamrl.paired verify
uv run --locked python -m beamrl.paired demo
```

Verification checks the synthetic weights, reconstructs the comparisons and reconciles 24 historical baseline runs. The demo runs one episode using the validation-selected seed 71. The tables below average five independently trained models. Each model makes its own decisions. No voting or selection on the best test seed is involved.

The fifteen synthetic JSON model files and selection record are committed in [models](models). Serving chooses one fit per variant by validation throughput (Paired1 seed 71, Paired6 seed 127, Sampled seed 127). Recovery wraps seed 71 with the saved rule. The frontend's additional 28 replay traces use the existing four lab routes and their first historical channel seeds. They support direct comparisons with the original traces. The benchmark page presents the separate 80-episode evaluation and recovery comparisons.

Run `python -m beamrl.paired.public` to verify the derived public report and traces. Use `--build` to regenerate those lightweight historical demonstrations from the registered models. The private recorded-data actors require the reproduction workflow below.

## 1. Can the controller beat Kalman?

The original candidate PPO scored **711.98 Mbps** on eight historical episodes, compared with **712.40** for always accepting the proposal and **718.59** for Kalman. The release contains one candidate checkpoint, seed 43. It reproduced the 712.40 Mbps proposal score. The three-seed candidate result comes from the original report. On those same eight episodes, the new one-step policy averaged **728.72 Mbps** and won all eight comparisons against Kalman. These episodes were already known.

### Main test · 80 new episodes

| Policy | Estimated Mbps | Outage | Scan time | Alignment |
|---|---:|---:|---:|---:|
| Release Kalman | 731.97 | 9.54% | 5.48% | 81.64% |
| Candidate PPO, seed 43 | 727.17 | 11.51% | 0.00% | 76.72% |
| Always steer to filtered position | 733.86 | 11.40% | 0.00% | 77.63% |
| Validation-tuned classical rule | 739.15 | 11.05% | 0.73% | 81.57% |
| Sampled PPO with the new features | 738.18 | 10.39% | 1.17% | 80.66% |
| **One-step paired PPO** | **743.08** | **9.95%** | **0.93%** | **82.93%** |
| Six-step paired PPO | 744.48 | 9.91% | 1.03% | 83.50% |

The one-step policy won 69 of 80 paired comparisons against Kalman. Mean gain was **11.11 Mbps** with a paired 95% bootstrap interval of **8.15 to 13.49 Mbps**. Outage increased by 0.42 percentage points. The gain over the tuned rule was 3.94 Mbps (1.06 to 6.03). The gain over sampled PPO was 4.90 Mbps (1.93 to 7.95). Validation selected one step at 769.82 Mbps over six steps at 769.46 Mbps. The higher test mean for six steps did not change the selection.

### Recovery study · 80 additional episodes

The first test exposed an outage tradeoff. We kept those results intact, chose a recovery rule on validation and evaluated it with new channel seeds on the same four route geometries. If the last observed signal was below 2 dB, probe locally. Sweep instead when it was below −3 dB or the two most recent readings were both below 2 dB. Otherwise use the learned decision.

| Policy | Estimated Mbps | Outage | Scan time | Alignment |
|---|---:|---:|---:|---:|
| Release Kalman | 726.21 | 10.13% | 5.77% | 82.25% |
| Tuned classical rule | 733.04 | 11.48% | 0.75% | 81.54% |
| Tuned rule with identical recovery | 730.49 | 9.63% | 7.04% | 86.03% |
| One-step paired PPO | 736.07 | 10.60% | 0.98% | 82.60% |
| **One-step paired PPO with recovery** | **733.82** | **9.12%** | **6.47%** | **85.52%** |

The hybrid won 65 of 80 throughput comparisons against Kalman. Its gain was **7.62 Mbps** (95% interval 5.90 to 9.31). Outage fell by **1.01 percentage points** (0.77 to 1.28). Compared with the tuned rule using the same recovery, the learned version gained 3.33 Mbps (2.09 to 4.44) and reduced outage by 0.51 points. Its throughput difference against the tuned rule without recovery was inconclusive (−0.56 to +1.97 Mbps).

## 2. What changed in training?

The original candidate often accepted the proposed beam regardless of context. The new actor observes 28 features, including past signal changes, the filtered beam's fractional position relative to a boundary, projected uncertainty, velocity and previous operations. It can steer directly, hold, probe locally or sweep. Equivalent holds are masked. The receiver gets no current unmeasured power or future trajectory.

Training tries every distinct allowed first action from a sampled state under the same channel realization. It estimates returns over one or six steps, subtracts the old policy's probability-weighted return, then uses a probability-weighted clipped PPO objective. The one-step version optimizes immediate reward, effectively a contextual bandit with a PPO-style update. It does not demonstrate long-horizon reasoning. The six-step version samples follow-up actions under the frozen policy with discount 0.94. The sampled control uses a separate learned value function and generalized advantage estimation. These custom NumPy implementations differ from the original Stable-Baselines3 models.

- Each fit uses 384,000 on-policy decisions on a reusable bank of 144 training episodes. The one-step variant adds roughly 306,000 simulated branch steps per fit and the six-step variant adds about 1.82 million. The comparison is not compute-matched.
- Five training seeds (71, 83, 97, 109, 127) share the training bank. Checkpoints and the horizon were chosen by validation throughput over 24 episodes. The classical comparison searched 180 parameter combinations. The recovery study tested 45 validation settings and sought at least a 0.25-point outage reduction while improving throughput.
- Final scoring uses the unchanged Gymnasium rollout with 400 decisions per episode, scan and switching costs, the same 100 MHz rate model and matched channels. The four routes each have 20 seeds per evaluation set. The first set uses seeds 610000–610079 and the second 710000–710079. The gains apply to those route families. They do not establish real radio throughput or universal superiority.
- The bootstrap uses 10,000 draws over fit seeds and paired channel episodes within each fixed route. It preserves repeated measurements across policies and fits. Intervals are marginal, conditional on the routes and training bank, with no multiple-comparison correction.

## 3. DeepSense 6G recorded-power replay

The real measurements use a different antenna and lack calibrated physical SNR. A separate three-action policy trained on scenarios 4–6 and selected checkpoints on 7. It allocates 64 pilots per five rows, starting with a paid sweep, and can save unused pilots. On every prefix it stays within the pilot count of the release's five-row sweep-and-hold baseline. Switching has its own time cost. The actor gets only prior paid observations. All methods use the same recorded-power replay for final evaluation.

| Scenarios | Policy | Power retained | Exact best beam after action | Scan time | Beam changed |
|---|---|---:|---:|---:|---:|
| 1–3 | Five-row sweep and hold | 83.38% | 39.84% | 2.44% | 19.13% |
| 1–3 | Learned scheduling | 93.22% | 74.80% | 1.52% | 51.75% |
| 1–3 | Ten-row sweep plus local probes | 93.92% | 76.75% | 2.03% | 59.60% |
| 8–9 | Five-row sweep and hold | 70.42% | 33.22% | 2.46% | 20.15% |
| 8–9 | Learned scheduling | 84.97% | 52.82% | 1.59% | 70.37% |
| 8–9 | Ten-row sweep plus local probes | 91.86% | 61.22% | 2.03% | 75.25% |

The learned policy improved retention versus sweep-and-hold by 9.84 and 14.55 percentage points, with more switching and less scanning. The ten-row schedule illustrates a stronger alternative for raw retention. Its comparison is exploratory. The complete fixed-cadence grid is in [measured.json](measured.json). Validation favored the five-row baseline among the fixed schedules. Four of five learned fits tied that schedule on validation.

The evaluation groups contain 6,883 and 10,007 samples respectively. Both had already been used in earlier BeamRL work. These are replay results, not fresh field trials. Retention means selected power divided by the strongest recorded power, averaged over rows. The best-beam metric includes paid scans. The row-weighted bootstrap groups source sequences within each scenario. See [dataset attribution and limits](../deepsense.md). Raw recordings, derived tracks and measured-data weights are excluded.

## Reproduce or inspect

[Selection and model hashes](models/selection.json) · [Main runs](episodes.json) · [Main analysis](summary.json) · [Recovery grid](recovery.json) · [Follow-up runs](confirmation.json) · [Follow-up analysis](confirmation_summary.json) · [Source](../../src/beamrl/paired)

The following optional commands use different output paths to preserve the supplied evidence. Evaluation scores saved models. Retraining includes another evaluation. Neither is required for the quick check.

```powershell
uv run --locked python -m beamrl.paired evaluate --out artifacts/paired-evaluation --jobs 2
uv run --locked python -m beamrl.paired retrain --out artifacts/paired-refit --jobs 2
```

To reproduce measured aggregates locally, review the dataset terms and run the commands below. The first two download the pinned author arrays if missing. The final experiment refits the separate recorded-data actors.

```powershell
uv run --locked python -m beamrl.research.acquire
uv run --locked python -m beamrl.final.external
uv run --locked python -m beamrl.paired.measured --out artifacts/paired-measured.json --jobs 2
uv run --locked pytest -q
```

The independently supplied implementation passed 160 tests with the data available. The unified project includes those tests and API/asset integration checks. Two optional tests skip in a clean checkout without the recorded files. Results can vary across numerical libraries.

### Method references

[Schulman et al., PPO](https://arxiv.org/abs/1707.06347) · [Petit et al., all-action policy gradients](https://arxiv.org/abs/1910.09093) · [Dimitrakakis and Lagoudakis, rollout sampling](https://arxiv.org/abs/0805.2027) · [Agarwal et al., evaluation under uncertainty](https://arxiv.org/abs/2108.13264)

## Unified integration verification

The integration started from release commit `bad78628a1e538579c2222103c66c9dd8cdc4e66` on Windows. The dedicated branch is `feature/paired-policy-integration`. The original physics, Gymnasium wrapper, SB3 models, dataset splits, release reports and 52 original traces were preserved. The existing Python lock and frontend dependency lock required no changes.

The integrated `beamrl.paired` package includes the training bank, vectorized transitions, actor updates, recovery and recorded scheduling. `paired.serving` adapts the frozen JSON models to the existing policy registry using the original 64-beam, 20 ms observation and action contract. `paired.public` generates and checks the separate browser report and 28 lightweight replay traces. The existing benchmark API continues to expose the historical research through `/api/v1/benchmarks`. Access the follow-up through `/api/v1/paired`, `/api/v1/paired/models` and `/api/v1/paired/artifacts`. Simulate paired controllers through the existing simulation and inference endpoints.

Verification performed locally:

- Locked offline environment synchronization and dependency consistency checks passed using the existing CPU environment.
- All fifteen source model files have identical SHA-256 hashes in the integrated Git index. The saved synthetic summaries and bootstrap comparisons were reconstructed by the supplied verifier. It also reconciled the 24 old baseline trials.
- Independent source and target executions matched all 6,000 actions across fifteen fits on validation case 9. Twenty historical runs on seed 510000, twenty fresh runs on seed 610000 and thirteen recovery runs on seed 710020 matched the supplied episode metrics with relative tolerance 1e-10 and absolute tolerance 1e-9. The demo reproduced 684.9392, 693.8125 and 690.1557 estimated Mbps for Kalman, Paired1 and Paired1 with recovery respectively.
- Both five-row and ten-row fixed schedules reproduced the saved recorded-replay metrics across the 6,883 and 10,007 available rows. The learned measured actors are excluded from the supplied distribution, so their stored aggregates were preserved and no refitting was performed.
- Python passed 170 tests (140 original, 20 supplied paired tests, 10 integration tests) with the local data. Ruff lint and format checks passed. The original release verifier, 18 deterministic simulator pairs, Gymnasium environment check and a new Paired1 CLI simulation passed.
- Frontend lint, strict type checking, four unit tests and both production builds passed. Nine connected browser tests passed. Six standalone browser tests passed, with three connected-only tests skipped. Both locally built Docker containers became healthy, and paired playback and recovery execution passed in the containerized application.
- Staged artifact and credential hygiene checks passed. The Git history, existing release tag and original dataset/model assets remain available. No models were retrained or paid services invoked during this integration.

Re-run core verification using the commands under [Run without training](#run-without-training) and the [release guide](../release.md). To reproduce the complete independently supplied synthetic evaluation, run the optional evaluate command with a new output directory. The source-versus-target checks sampled the specified cases; the full 80-episode evaluation sets were verified from their saved records.
