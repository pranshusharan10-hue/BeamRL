# DeepSense 6G · measured replay

## Provenance and use

Start with the [DeepSense site](https://www.deepsense6g.net/), [position task](https://www.deepsense6g.net/position-aided-beam-prediction/), [Scenario 6](https://www.deepsense6g.net/scenarios/Scenarios%201-9/scenario-6), [collection description](https://deepsense6g.net/data-collection) and [citation instructions](https://www.deepsense6g.net/citations). The public [paper authors' repository](https://github.com/jmoraispk/Position-Beam-Prediction) includes a compact NumPy export and [source loader](https://github.com/jmoraispk/Position-Beam-Prediction/blob/a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf/1-loader.py). We used its [pinned measurement directory](https://github.com/jmoraispk/Position-Beam-Prediction/tree/a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf/Gathered_data_DEV), acquired on 2026-12-21. Counts apply to this revision. Earlier figures or separate releases may have different counts.

Cite both publications for this position-based use.

1. Ahmed Alkhateeb, Gouranga Charan, Tawfik Osman, Andrew Hredzak, João Morais, Umut Demirhan and Nikhil Srinivas, [DeepSense 6G: A Large-Scale Real-World Multi-Modal Sensing and Communication Dataset](https://arxiv.org/abs/2211.09769), IEEE Communications Magazine, 2023.
2. João Morais, Arash Behboodi, Hamed Pezeshki and Ahmed Alkhateeb, [Position Aided Beam Prediction in the Real World: How Useful GPS Locations Actually Are?](https://doi.org/10.1109/ICC45041.2023.10279641), ICC 2023, pp. 1824–1829. [Open paper](https://arxiv.org/abs/2205.09054).

The repository identifies its code package as CC BY-NC-SA 4.0. Retain attribution and review the original terms before reuse. No separate permission for redistribution or commercial use of the measurement files is assumed. The project tracks checksums and aggregates only. Keep raw arrays, derived samples, coordinates, replay traces and trained weights private.

## Acquire and verify

After the README setup, run in the repository root.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m beamrl.research.acquire --budget 2000000000
& $py -m beamrl.research.data
& $py -m pytest -q tests/test_recorded.py
& $py -m beamrl.research.measured
```

The public subset required no login. Only 24 files totalling 8,804,712 bytes were requested. The host had over 127 GB free. The downloader starts with scenario 6, checks space and budget, verifies pinned Git blob IDs and sizes in [files.json](../src/beamrl/research/files.json), and publishes each verified file by rename. Rerun to reuse completed files. If a file is corrupt, quarantine that file before retrying. In an offline installation, copy the exact listed filenames from the pinned directory into `data/deepsense/` and rerun acquisition to verify them. The official multimodal archives are unnecessary.

`data/deepsense/source.json` records acquisition times, original URLs and SHA-256 per file. The immutable `partition-v1.json` binds original one-based row IDs and digests to ordered tracks. This run's partition SHA-256 was `e8356a758a9a825a697aa2fbc2c6c8cc207deee339d5ecb251d55acb829ccf24`. A different export needs a new protocol version. `artifacts/study/measured/quality.json` includes source information, units context, aggregate counts and value ranges.

## Data audit

Each sample aligns one unit 1 receiver power vector of 64 positive values, unit 1 base GPS, unit 2 mobile GPS and an integer sequence ID. GPS uses latitude and longitude in degrees. No additional camera, radar, LiDAR or calibrated GPS files were downloaded. The adapter validates shapes, finite coordinates, fixed BS, positive power and sequence order. Repeated GPS with different powers is valid. Exact repeated mobile GPS and power pairs within a scenario are dropped after the first. A gap or rejected row starts another segment. No interpolation is applied.

| Scenario | Partition | Valid rows | Original sequences | Segments | Raw power range |
| --- | --- | ---: | ---: | ---: | --- |
| 4 | Train | 1,867 | 72 | 75 | 0.05840–0.81552 |
| 5 | Train | 2,300 | 29 | 29 | 0.04921–0.72132 |
| 6 | Train | 915 | 12 | 12 | 0.02122–0.23733 |
| 7 | Validation | 856 | 62 | 102 | 0.06412–0.36784 |
| 8 | Test | 4,043 | 83 | 83 | 0.00671–0.05351 |
| 9 | Test | 5,964 | 136 | 136 | 0.00680–1.05077 |

All 15,945 rows were retained. No missing, duplicate or invalid rows were detected. The 394 original sequences yielded 437 contiguous segments. We conservatively split GPS jumps above six metres in one nominal interval, including three in scenario 4 and forty in scenario 7. This heuristic can fragment short trajectories and makes calibration sensitive to restart frequency. Held-out scenarios 8 and 9 share their BS location. They provide two unseen scenarios at a single held-out site. Neither adjacent samples nor multiple passes here establish independent-site replication.

There are no timestamps in the export. We preserve index order within sequence and estimate 108.696 ms per sample from the documented 9.2 Hz receiver rate. The position paper describes approximately ten sweeps per second. Timing gaps within a sequence cannot be recovered. Each track starts a new episode. The local displacement is Earth radius times longitude difference in radians scaled by cosine of base latitude for east, and Earth radius times latitude difference for north. A causal filtered finite difference gives estimated velocity with zero start. No sensor noise is added.

## Replay semantics and compatibility

The [dataset paper, section III](https://arxiv.org/pdf/2211.09769) describes a 60 GHz 16-element BS receiver, 64 azimuth beams over 90 degrees and a mobile transmitter. Use file columns 0–63 without reversing or reordering. Absolute array orientation and the mapping to the synthetic receiver have not been established. The synthetic ULA has 64 elements, a different directional grid, a mobile receiver and SNR-based features. Matching tensor dimensions cannot establish compatibility. We therefore exclude synthetic zero-shot transfer and absolute geometry or Kalman codeword selection in recorded replay.

The files and author loader identify received power, with no verified absolute calibration in this export. Retain the positive native scale. We compute ratios of recorded values, including their noise baseline. No noise subtraction, conversion to watts or dBm, physical SNR, throughput or outage inference is justified. The older calibrated-dBm protocol is separate.

At reset, the agent receives position and empty history. On step t the receiver knows current GPS and past selected measurements. It requests hold, direct selection, local probe or full sweep. The backend charges 0.2 ms per requested pilot and 0.5 ms per completed switch using the Phase 1 budget contract. Only completed pilots compete. Data time permits one selected-beam feedback reading. Scans are treated as contemporaneous within each row even though the physical receiver swept serially. These charges are hypothetical. The environment updates validity, ages, history and trend, advances to GPS at the next decision and ends at the last row. Privileged diagnostics are read after action commitment.

The fixed feature scale is `u(p) = clip(log1p(p / m) / 6, 0, 1)`, with m = 0.0798057, the median of training powers only. The receiver's existing 60-unit conversion is cancelled before building the vector. The scalar reward is `available_data_fraction × u(selected)`. It never uses the current unmeasured maximum. Held-out site differences remain visible.

## Recorded comparison

A fresh CPU DQN used seed 41, 16,384 steps, 64×64 MLP, discount 0.9, learning rate 0.0005, batch 64 and a 20,000-entry buffer. Training segments are sampled uniformly at reset. A separate frozen LinUCB fitted hold, probe and sweep using observable feedback on training tracks. Greedy uses age-discounted valid powers and probes on sparse or falling feedback. Validation mean utility selected a periodic interval of one from 1, 2, 4 and 8. A full scan then chooses the recorded maximum by construction. Top-1 here is **post-action selection**, including information purchased within the step.

| Policy | Top-1 | Mean retention | ≥90% retention | Assumed measurement time | Mean utility after costs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every-row sweep | 100% | 100% | 100% | 11.776% | 0.10378 |
| Greedy | 7.60% | 39.28% | 10.81% | 0.429% | 0.03996 |
| Frozen bandit | 26.17% | 57.17% | 32.70% | 1.028% | 0.06000 |
| Replay DQN | 4.01% | 39.02% | 7.12% | 0% | 0.04417 |

These are sample-weighted descriptive results across 10,007 held-out rows. Giving each of the 219 trajectories equal weight gives mean retention of 38.96% for greedy, 56.47% for the bandit and 38.77% for DQN. DQN retained 47.66% on scenario 8 and 33.17% on scenario 9. The greedy policy's top-three **prior** candidates contained the strongest beam on 9.94% of 8,832 eligible rows. Only this tracker offers a prior beam ranking. The other action outputs include acquisition operations and are unsuitable for beam ranking.

Offline recovery measures the time after falling below 50% retention to first reaching 90%, with unfinished events censored. These transitions have no verified blockage labels. The large number of censored events limits interpretation. `results.json` gives observed counts, delays, per-scenario metrics, raw selected means, timing and switches. `decisions.csv` holds private evaluation rows. The replay model and its compatibility contract live in `dqn.zip` and `dqn.json`. No live hardware interaction took place.
