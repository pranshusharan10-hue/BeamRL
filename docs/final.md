# Final experiments · 1.0.0-rc.1

**What helps?** A filtered, causal steering proposal carried most of the value. The four-choice policy almost always accepted it. A separate supervised predictor improved exact beam matches over a periodic hold policy on newly reserved measurements, with slightly lower retained power. Neither result establishes a learned advantage across objectives.

## Audit and controls

- The [channel](../src/beamrl/wireless/channel.py) uses a one-metre reference path loss, linear thermal noise with noise figure and coherent distance-dependent phase. Doppler follows from changing path length. A second Doppler phase term would double count motion. Normalized steering, combining gain, free-space checks and unit conversions are covered by the wireless tests. [Model assumptions](model.md) still apply.
- Observations precede the action. The simulator then charges pilots and any completed switch, scores the same snapshot and updates the receiver for the next step. Motion, channel, shadow, blockage, GPS, feedback and pilot noise use separate streams. Policies see receiver memory only. An offline two-pass oracle gets privileged labels and pays switching costs. It is a reference, not an optimized sequence with foresight.
- Historical verification reproduced 18 deterministic pairs and reconciled 248 traces and 40,028 recorded decisions with the Phase 3 aggregates. Final verification checks all 54,400 new synthetic steps for scan, switch, rate and alignment accounting and matched channel labels. It reconciles 61,312 new replay decisions with original sample indices and power vectors. Public checks recompute table means, action proportions and episode SD from trial summaries and check trace hashes. The first seed on each route is included for playback. Multi-fit demonstrations use the first specified training seed.
- The [pinned author tree](https://github.com/jmoraispk/Position-Beam-Prediction/tree/a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf/Gathered_data_DEV) supplies Git object IDs and sizes. Local downloads are compared to those IDs including the Git blob header. SHA-256 values in local acquisition manifests are independently computed here. These are not publisher signatures. Keep the raw files, row-level derivatives and recorded models private. See [citations and usage conditions](deepsense.md).
- Sequence order follows the export. Processing rejects invalid GPS, nonpositive or nonfinite power, and duplicate GPS/power pairs. A sequence boundary, invalid row or position jump over 6 m breaks a track. No source timestamps are available. The 9.2 Hz rate and pilot/switch durations are assumptions. The recorded log transform uses a training-only median. Selection metrics use the original positive values.
- No change to the historical scoring protocol was needed. The 20 ms snapshot is a model choice. Millimeter-wave fading can evolve within that interval. The receiver cannot resolve arbitrary front/back ambiguity. The illustrated lobe uses a forward half-plane and enlarged width. Channel, overhead and hardware timing have not been validated against a deployed radio.

## Synthetic experiment

[Four fixed routes](../src/beamrl/final/routes.py) use new lateral origins and environment seeds 510000–510007. Each route has two seeds and each episode has 400 decisions. All 13 policies share those episodes. A training-seed mean is computed within each episode before averaging the eight episodes. SD below describes episode variation, with no independence or significance claim. Repeated routes and a small sample limit generalization. The estimates assume 100 MHz, Shannon spectral efficiency and remaining airtime.

| Policy | Mbps | Episode SD | bit/s/Hz | Outage | Scan | Aligned |
|---|---:|---:|---:|---:|---:|---:|
| Kalman | 718.59 | 203.46 | 7.186 | 9.94% | 5.612% | 81.50% |
| Candidate PPO | 711.98 | 203.31 | 7.120 | 12.23% | 0.013% | 76.99% |
| Candidate rules | 707.55 | 207.61 | 7.076 | 9.53% | 8.092% | 81.66% |
| Always propose | 712.40 | 203.68 | 7.124 | 12.19% | 0.000% | 77.03% |
| Hybrid BeamRL | 699.82 | 204.43 | 6.998 | 10.58% | 3.891% | 77.71% |
| Hybrid rules | 704.97 | 203.15 | 7.050 | 10.38% | 3.263% | 77.50% |
| Adaptive BeamRL | 687.28 | 206.65 | 6.873 | 10.03% | 6.237% | 79.47% |
| Contextual bandit | 681.67 | 188.15 | 6.817 | 11.03% | 5.468% | 76.12% |
| DQN | 652.16 | 208.69 | 6.522 | 13.37% | 10.372% | 81.84% |
| PPO | 264.54 | 71.30 | 2.645 | 8.25% | 64.000% | 89.19% |
| Greedy | 654.92 | 196.77 | 6.549 | 10.97% | 6.922% | 70.81% |
| Periodic sweep | 553.97 | 168.50 | 5.540 | 13.91% | 10.720% | 62.97% |
| Oracle (privileged) | 747.16 | 196.89 | 7.472 | 7.59% | 0.000% | 100.00% |

[Machine-readable report](../frontend/public/release/report.json) includes per-trial switch counts, time fractions, action mix, histories and seed variability. These trials are separate from [Phase 3](research.md).

The original pilot DQN and PPO and original adaptive policy use seed 7 at step 32,768. Periodic scans every six steps. Frozen LinUCB uses 12 training episodes. Hybrid uses validation-selected DQNs from seeds 17, 27 and 37. Its training-seed SD was 1.75 Mbps. Motion rules alone performed better. All costs and the 67 primitive actions remain available.

The previous DQN study showed 82.50 Mbps SD across training seeds. Seed 17 validation efficiency dropped from 7.15 to 0.85 between steps 32,768 and 49,152. Lower learning rate and continuation had already been examined. We retained validation-based selection and avoided another DQN sweep. Pilot PPO swept on all 1,200 diagnostic decisions. Reward scaling changed the failure mode to 1,200 local probes. See [training controls](research.md).

The new controller uses the same motion filter as the controls. Fresh cached measurements can replace its geometric proposal if the age-discounted signal beats the active beam by over 3 dB and exceeds 8 dB. Twelve normalized features include recent signal, trend, uncertainty, proposal distance and velocity. The actor alone chooses hold, direct selection, local probe or full sweep. No forced recovery is added. Two controls use the identical proposal generator, one with signal/uncertainty rules and one always accepting the proposal.

Three CPU PPO runs used seeds 43, 53 and 63, 32,768 steps each, two 32-unit hidden layers, a 0.1 optimization reward multiplier, γ = 0.94 and entropy coefficient 0.02 to encourage exploration. Validation used unscaled mean reward every 8,192 steps, with the earliest checkpoint winning ties. All three selected step 8,192. Some later policies switched to almost 100% probing. On final evaluation 99.94% of decisions selected the proposal, including selections of the active beam. Training-seed SD was 0.43 Mbps. Low variability here is consistent with collapse.

Candidate PPO minus each comparator, in paired estimated Mbps (mean ± sample SD of eight differences), was +4.43 ± 6.03 against candidate rules, −0.41 ± 0.57 against always proposing, and −6.61 ± 4.60 against Kalman. Scan savings came with higher outage. No convergence or learned superiority is established.

## DeepSense 6G replay

Training remained on scenarios 4–6 (5,082 samples), validation on 7 (856) and follow-up on 8–9 (10,007 across 219 tracks sharing a base-station site). Scenarios 1–3 added 6,883 samples in 123 tracks, reserved for final scoring. They were new to BeamRL, from the same export, with no claim of independent sites or a separate measurement campaign. The native 16-element receiver's 64 beams differ from the simulated array. No transferred weights are used.

A seed-73 MLP maps 69 inputs through a 96-unit ReLU layer to 64 logits. Features are current relative GPS, causal velocity, a one-hot beam from the last completed paid sweep and elapsed phase. Training labels come from completed rows. The same feature history is available with a hold policy between sweeps. The first decision has no anchor. AdamW ran for 40 epochs, with epoch 18 selected by validation top-1 (8.29%). Both anchor policies pay for a sweep starting at row zero and every fifth row in each track. The MLP selects its first choice between sweeps. Strongest-beam labels never enter policy inputs except through authorized pilot observations.

| Evaluation | Policy | Top-1 | Retention | Scan time | Changed beam | Prior top-1 | Prior top-3 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1-3 | MLP + sweep | 41.73% | 82.56% | 2.44% | 43.64% | 23.77% | 54.29% |
| 1-3 | Hold + sweep | 39.84% | 83.38% | 2.44% | 19.13% | n/a | n/a |
| 1-3 | Bandit | 5.17% | 45.86% | 0.67% | 48.71% | n/a | n/a |
| 1-3 | DQN | 1.92% | 35.46% | 0.01% | 13.51% | n/a | n/a |
| 1-3 | Greedy | 19.80% | 65.99% | 0.47% | 29.89% | n/a | 20.16% |
| 1-3 | Full sweep | 100.00% | 100.00% | 11.78% | 59.81% | n/a | n/a |
| 8-9 | MLP + sweep | 29.14% | 67.69% | 2.46% | 43.91% | 10.40% | 27.85% |
| 8-9 | Hold + sweep | 33.22% | 70.42% | 2.46% | 20.15% | n/a | n/a |
| 8-9 | Bandit | 26.17% | 57.17% | 1.03% | 71.07% | n/a | n/a |
| 8-9 | DQN | 4.01% | 39.02% | 0.00% | 16.35% | n/a | n/a |
| 8-9 | Greedy | 7.60% | 39.28% | 0.43% | 21.37% | n/a | 9.94% |
| 8-9 | Full sweep | 100.00% | 100.00% | 11.78% | 73.12% | n/a | n/a |

Metrics weight each sample equally. Top-1 is the selected beam after measurement. Retention is the mean selected-to-strongest power ratio. Prior top-k scores precede the current action, including sweep rows. Greedy's top-3 is conditional on enough history, with denominators in the report. Full sweeps observe every entry without extra simulated sensor noise. No power calibration supports real Mbps, SNR or hardware outage. The matched hold baseline retained more power in both sets. The ranker beating DQN does not isolate learning because their scan budgets differ.

## Reproduce locally

The default planning budget is 1,500 seconds divided across three PPO seeds plus 300 seconds for ranking. Training ran for 124.08, 130.95, 98.10 and 10.76 seconds respectively, about 364 summed CPU-run wall seconds. Setup, validation granularity, data acquisition and evaluation add time. No cloud job was launched.

Use the locked environment in the README. For a fresh research reproduction first follow [pilot training](training.md) with `artifacts/pilot` as the root, then the [Phase 3 reproduction sequence](research.md). Those longer historical dependencies are unnecessary for the demo. Only restore trusted local checkpoints. Review dataset terms before acquisition.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m beamrl.final.external
& $py -m beamrl.final.train --seconds 1500
& $py -m beamrl.final.rank --seconds 300
& $py -m beamrl.final.evaluate
& $py -m beamrl.final.export
& $py -m beamrl.final.package
& $py -m beamrl.final.package --check
```

On Unix use `uv run --locked python` in place of `& $py`. The external acquisition checks all 12 extra files. Fitting reuses completed manifests. Evaluation reuses local trace files. Keep `artifacts/final` together for the fixed protocol and use a separate workspace for changed configurations. Export writes five numeric buffers and checks 1,600 decisions against SB3. Packaging writes 52 trace files, report and manifest. The check flag compares regenerated bytes to the published assets for the same local records. Independent retraining can change timing, weights and metrics. Never treat reused test cases as untouched again.
