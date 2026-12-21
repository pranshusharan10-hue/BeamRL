# BeamRL interview guide

**One-minute explanation.** A car moves past a roadside transmitter. The receiver gets a stronger signal when its narrow beam points in the right direction. Finding that direction costs time. I built a simulator and a separate measurement replay to ask when it is worth scanning. The strongest deployable synthetic baseline was a Kalman tracker. My most useful experiment was removing the learned controller while keeping its proposed beam. The simpler version preserved the result.

## Demonstrate it in three minutes

1. Open Simulation lab, choose Urban crossing, Kalman and Candidate PPO. Pause at 2.00 s to see 38 dB blockage. Compare the scan budget, selected beams and throughput during recovery. Say whether the display shows a fixed replay or a newly computed seed.
2. Open Benchmarks and select Candidate PPO, then Always propose. Explain the 0.41 Mbps paired deficit for PPO and why both matter more than a comparison with a weak baseline.
3. In Research, choose DQN seed 17 to show its validation drop. In DeepSense, switch from new scenarios to follow-up. Explain why pre-scan ranking and post-scan selection differ.

## Likely questions

**Why mmWave?** Directional combining helps offset propagation loss. A moving receiver changes bearing quickly near the transmitter. Reflected paths and blockage can make geometry misleading.

**Why try reinforcement learning?** Scanning spends airtime now and improves future information. The receiver observes a noisy history. DQN learns discounted action values using experience replay and a target network. PPO collects fresh rollouts and clips policy updates. Neither guarantees stable behavior.

**What does the agent optimize?** Effective spectral efficiency equals the remaining airtime fraction times log₂(1 + linear SNR). A below-threshold link incurs an outage penalty. A full sweep uses 64 × 0.2 ms of a 20 ms slot, leaving 36% before switching. A switch costs another 0.5 ms.

**Why was Kalman strong?** The simulator supplies relative position and motion is smooth over short intervals. Filtering reduces position noise. A tracker can use cheap geometry for routine updates and request measurements after degradation. Adaptive BeamRL uses signal thresholds, recent scans and recovery triggers. The motion hybrid also guards implausible DQN actions.

**What failed?** Original PPO repeatedly swept. A scaled policy repeatedly probed. DQN was sensitive to checkpoint and training seed. Reducing the problem to hold, accept a filtered candidate, probe or sweep yielded 99.94% acceptance. A controller without learning reached 712.40 estimated Mbps versus 711.98 for candidate PPO. Hybrid rules also exceeded the hybrid network.

**How did you control leakage?** Training and validation routes and seeds were separate from four final routes. Observation construction precedes the action. Only evaluation uses the privileged best-beam label. All policies pay the same costs and face matched exogenous paths. Training seeds are averaged inside episodes. Eight related episodes are insufficient to claim significance.

**What was real?** DeepSense supplied native beam power, position and sequence arrays. Separate replay uses causal receiver history. Training used scenarios 4–6, validation 7, follow-up 8–9, and newly reserved evaluation 1–3. Ranking scored 23.77% top-1 before scanning and 41.73% selected-beam accuracy including scans. The matched hold baseline retained more power. The recorded and synthetic arrays differ. No real throughput, hardware demonstration or sim-to-real transfer is claimed.

**How does it ship?** A checked manifest connects static Next.js replay to the same frame schema as bounded FastAPI execution. The API loads hash-checked numeric weights and accepts no client file paths. Private data and large checkpoints are absent from both images. Public replay is deployable separately. Actual public hosting remains an owner decision.

**What next?** Pre-register a study across independent sites, vary decision time with continuous scan accounting and test measurement uncertainty against calibrated hardware. Revisit RL only with more evidence of useful state-dependent trade-offs.

## Quantified resume suggestions

- Built a reproducible 64-beam vehicular mmWave simulator and compared 13 policies across 136 final runs and 54,400 decisions, including three independent candidate-PPO training seeds.
- Evaluated beam ranking on 6,883 newly reserved DeepSense samples, achieving 54.29% pre-scan top-3 accuracy and 82.56% power retention with 2.44% assumed scan time. Identified a simpler baseline retaining 83.38%.
- Delivered FastAPI inference and a Next.js explorer with 52 portable simulation traces, dual-mode playback, Docker Compose and browser regression coverage. Verified 140 Python tests with local measurement assets.
