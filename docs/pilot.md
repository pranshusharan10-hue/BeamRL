# Phase 2 synthetic pilot

**Kalman tracking had the highest mean simulated throughput among ordinary policies.** Adaptive DQN improved mean throughput over plain DQN in this pilot and reduced outages. It had slightly lower alignment accuracy. The instantaneous oracle receives privileged labels and is a separate reference.

## Experiment

The local Windows CPU run used Python 3.12.14, PyTorch 2.16.0+cpu and Stable-Baselines3 2.9.2. Each algorithm trained with seed 7 on the Phase 2 working tree based on bdd520e. The checkpoint provenance records the base revision and dirty flag. Later edits added logging, restoration, tests and documentation. Training ended on the configured step budget.

| Model | Steps | Workers | Updates | Elapsed seconds | Validation effective bit/s/Hz at 8,192 / 16,384 / 24,576 / 32,768 |
| --- | ---: | ---: | ---: | ---: | --- |
| DQN | 32,768 | 1 | 8,067 | 80.02 | 2.830 / 6.160 / 6.610 / 7.237 |
| PPO | 32,768 | 2 | 256 | 68.65 | 2.830 / 2.830 / 2.830 / 2.830 |

Elapsed time includes model setup, validation and checkpoint work within the trainer. Update counters use each algorithm's own SB3 definition. Reloading the final checkpoints reproduced the final scores on validation seeds 200000–200002. Based on validation, the adaptive comparison used DQN. Validation return selected period 6 from {3, 6, 10, 20} and a 10 dB recovery threshold from {3, 6, 10}. LinUCB trained on 12 episodes starting at seed 100000 and was frozen.

Test routes were town (300000–300001), curve (300002–300003), blocked (300004–300005) and express (300006–300007). Each method ran 400 decisions per episode at 20 ms over 100 MHz. These routes vary in several ways at once. Trends with speed cannot isolate a causal speed effect. All 96 traces were checked for matching latent oracle signals, trajectories and obstructions within each pair of route and seed.

## Held-out episode averages

Mbit/s is an ideal link estimate with sample SD over eight episode means. Scan and switch are percentages of elapsed time. Outage and alignment are percentages of decisions. Return is the sum of rewards in an episode. The reported means weight episodes equally.

| Policy | Mbit/s ± SD | Return | Scan % | Switch % | Outage % | Aligned % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hold | 65.49 ± 39.07 | −70.40 | 0 | 0 | 83.09 | 0.72 |
| Random | 79.20 ± 33.17 | −1.70 | 0 | 2.46 | 79.62 | 1.88 |
| Periodic | 586.97 ± 188.39 | 2304.88 | 10.72 | 0.26 | 10.75 | 63.12 |
| Greedy | 709.39 ± 217.08 | 2800.42 | 6.35 | 0.54 | 9.28 | 75.50 |
| Geometry | 598.50 ± 156.39 | 2338.74 | 0 | 1.31 | 13.81 | 49.88 |
| Kalman | 747.43 ± 195.87 | 2953.35 | 5.25 | 0.55 | 9.09 | 81.94 |
| Frozen bandit | 718.54 ± 195.28 | 2836.79 | 4.91 | 0.60 | 9.34 | 77.56 |
| DQN | 681.91 ± 206.99 | 2677.50 | 10.06 | 0.53 | 12.53 | 83.31 |
| PPO | 278.33 ± 72.89 | 1082.82 | 64.00 | 0.61 | 7.62 | 90.19 |
| DQN wrapper without recovery | 664.96 ± 234.63 | 2594.08 | 4.66 | 0.40 | 16.44 | 74.00 |
| Adaptive DQN | 730.59 ± 216.62 | 2888.22 | 5.54 | 0.52 | 8.53 | 82.31 |
| Privileged oracle | 785.22 ± 202.90 | 3111.26 | 0 | 0.54 | 7.41 | 100.00 |

## Interpretation

- Adaptive DQN gained 48.68 Mbit/s on average over DQN and improved throughput in seven of eight pairs. Its recovery rules reduced outage by 7.91 percentage points relative to the wrapper without recovery. The wrapper held for 1,857 stable decisions and triggered 98 persistent-loss sweeps. Both the network and hand-written rules contributed to decisions. Further experiments should include a rules-only control.
- PPO requested 3,200 full sweeps in 3,200 test decisions. Its high alignment came at a measurement cost of 12.8 ms per 20 ms interval. The deterministic policy settled on an expensive strategy. Changes to exploration, rollout length and training duration need independent validation.
- Adaptive DQN recovered by the first clear interval in 13 observed outage events across five episodes. One event was censored. This measures time from clearance at a 20 ms resolution. Plain DQN had 12 measured recoveries and three censored events. Its average within-episode recovery delay across six eligible episodes was 9.17 ms. Censoring and different outage exposure limit these comparisons.
- Mean policy-call latencies in this run were approximately 561 μs for Kalman, 567 μs for DQN, 989 μs for PPO and 753 μs for adaptive DQN. These depend on the Windows process and machine load. They are excluded from the simulated air-interface time budget.

A working implementation can train, resume and predict. This pilot demonstrates those behaviours and provides preliminary weights. Establishing convergence needs stable learning curves over larger budgets and repeated training seeds. A scientifically supported improvement needs more independent routes, replicated comparisons and uncertainty estimates accounting for route clustering. Four routes with two seeds each and one trained model per algorithm are too few for a reliable population confidence interval. Individual steps are temporally dependent.

Next work should freeze a fresh test partition before further model selection, repeat training on multiple seeds and check independent recorded trajectories in Phase 3. The simplified sampled narrowband model can miss fast fading. No real-world, hardware, deployment or full standards validation has been performed.

## Local evidence

Under `artifacts/pilot/`, each algorithm directory holds its manifest, events, checkpoints and validation evaluation. `comparison/` holds selection.json, report.json, episodes.csv, bandit.npz, traces, learning.png, routes.png and comparison.png. Generated data and weights stay outside Git. See the [reproduction commands](training.md).
