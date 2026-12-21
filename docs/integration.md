# Integration contracts

## Policy and experiment boundary

Pass a fresh `BeamEnv(config)` to each worker. A policy consumes a flat float32 observation and returns a discrete integer action. The default mapping is 218 inputs and 67 actions. Obtain sizes from the spaces and feature offsets from `env.layout`. Keep feature order, history length, codebook, time step and cost settings fixed when comparing checkpoints. Give every method the same reset distribution and charge acquisition from step zero.

The lightweight evaluator calls `policy(obs, step_index)`. The Phase 2 `Agent` protocol adds reset, name and a decision reason. `Learned` wraps deterministic Stable-Baselines3 prediction. Training uses SB3 monitored vector environments and retains Gymnasium termination and truncation semantics. Fit learned preprocessing only on training data. [Training details](training.md) cover the benchmark and checkpoint contracts.

```python
from beamrl.baselines import reference
from beamrl.config import load_scenario
from beamrl.evaluation import rollout, summarize

cfg = load_scenario("random")
policy = reference("periodic", cfg.radio.beams, seed=123, period=10)
rows = rollout(cfg, policy, seed=42)
metrics = summarize(rows, cfg.dt_s)
```

## Splits, workers and checkpoints

- Assign each physical route, scene or recording to one split before slicing episodes. Separate train, development and held-out manifests should record scenario versions, trajectory identifiers and disjoint episode seeds. Different noise seeds on an identical road do not establish route generalisation.
- Pair evaluation seeds across methods, and vary training and policy seeds independently. Report distributions and uncertainty across independent episodes. The small verification matrix only checks repeatability.
- Keep simulation on CPU. Introduce framework and GPU dependencies in a separate training environment for local or optional Kaggle runs. Export checkpoint, normalisation state, configuration, observation layout, action mapping, library versions, split manifest, seeds and Git revision together. Validate predictions on a fixed observation fixture before serving.

## Replay and future services

The proposed `recordings.RecordedTrajectory` protocol identifies the scenario, trajectory and partition. Its ordered `RecordedFrame` samples pair times and positions with dBm vectors and availability masks. The sample method intersects the paid request with recorded availability. Missing values are NaN at the adapter boundary. Convert these to masked finite observations before policy use. Check the checkpoint contract and map units, codebook order and sensor noise explicitly. No DeepSense schema has been inspected. Use separate recorded-data manifests and reports.

Currently `BeamEnv.reset` builds poses and a synthetic `Channel`, and `step` queries `snapshot(t, pose)`. A replay adapter can supply aligned, timestamped poses and beam measurements at that boundary. Check array orientation, beam IDs, calibration, units and temporal alignment first. Use recorded sensor errors once. Only expose measurements after paying for the requested probes. Sparse recordings cannot establish counterfactual rewards or oracle labels for unobserved actions. Restrict evaluation to supported actions or mark these metrics unavailable. Keep synthetic and recorded results separate.

For more vehicles or RSUs, index poses by vehicle and channel state by link. Add explicit resource allocation, interference and handover rules before sharing an interval. The current decision budget applies to one receiver.

A future FastAPI service can load the versioned preprocessing and checkpoint, validate observation dimensions and return an action. Keep per-session receiver history separate. Next.js can display time-aligned evaluation traces and config metadata through an offline endpoint. Exclude oracle labels, latent channel data and future events from the inference endpoint. No services are started by this package.
