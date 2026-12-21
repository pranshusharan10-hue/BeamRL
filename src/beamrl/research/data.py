"""DeepSense V2I author export. Preserve author row and sequence order."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from beamrl.research.acquire import FILES, REV, ROOT, verify

PARTS = {"train": (4, 5, 6), "validation": (7,), "test": (8, 9)}
DT = 1 / 9.2
OUT = Path("artifacts/study/measured")
SCHEMA = "deepsense-morais-v1"
COLUMNS = ("seq_index", "unit1_loc", "unit1_pwr_60ghz", "unit2_loc")


@dataclass(frozen=True)
class Track:
    scenario: int
    seq: int
    rows: np.ndarray
    xy: np.ndarray
    power: np.ndarray

    @property
    def key(self):
        return f"{self.scenario}-{self.seq}-{self.rows[0]}"


def local_xy(gps, base):
    """Small-area east/north in metres about the fixed base station."""
    lat, lon = np.radians(gps - base).T
    return 6371008.8 * np.column_stack([lon * np.cos(np.deg2rad(base[0])), lat])


def parse(scenario, seq, base, power, gps, times=None):
    n = len(seq)
    if (
        not n
        or seq.shape != (n,)
        or base.shape != (n, 2)
        or gps.shape != (n, 2)
        or power.shape != (n, 64)
    ):
        raise ValueError("incompatible DeepSense arrays")
    if not np.isfinite(seq).all() or (seq != np.floor(seq)).any() or (np.diff(seq) < 0).any():
        raise ValueError("invalid sequence order")
    same = seq[1:] == seq[:-1]
    if times is not None and (
        times.shape != (n,) or not np.isfinite(times).all() or np.any(np.diff(times)[same] <= 0)
    ):
        raise ValueError("invalid timestamps")
    missing = ~np.isfinite(np.column_stack([power, gps, base])).all(axis=1)
    bad_power = ~np.isfinite(power).all(axis=1) | (power <= 0).any(axis=1)
    bad_gps = ((abs(gps) > [90, 180]) | (abs(base) > [90, 180])).any(axis=1)
    valid = ~(bad_power | bad_gps | missing)
    if not valid.any():
        raise ValueError("no valid observations")
    origin = base[valid][0]
    if not np.allclose(base[valid], origin, atol=1e-6, rtol=0):
        raise ValueError("moving BS or corrupted origin")
    xy = local_xy(gps, origin)
    seen = set()
    duplicates = 0
    for i in np.flatnonzero(valid):
        key = (gps[i].tobytes(), power[i].tobytes())
        if key in seen:
            valid[i] = False
            duplicates += 1
        seen.add(key)
    jumps = same & valid[1:] & valid[:-1] & (np.linalg.norm(np.diff(xy, axis=0), axis=1) > 6)
    # Never bridge a discarded row, sequence change or implausible position jump.
    groups = np.split(np.arange(n), np.flatnonzero(~same | jumps | ~valid[1:] | ~valid[:-1]) + 1)
    tracks = [
        Track(scenario, int(seq[g[0]]), g + 1, xy[g], power[g]) for g in groups if valid[g[0]]
    ]
    stats = dict(
        scenario=scenario,
        rows=n,
        accepted=int(valid.sum()),
        rejected=int((~valid).sum()),
        missing=int(missing.sum()),
        invalid_power=int(bad_power.sum()),
        duplicates=duplicates,
        invalid_gps=int(bad_gps.sum()),
        sequences=len(np.unique(seq)),
        tracks=len(tracks),
        jumps=int(jumps.sum()),
        beams=64,
        raw_min=float(power[valid].min()),
        raw_max=float(power[valid].max()),
        timestamps=times is not None,
        nominal_interval_s=DT,
    )
    return tracks, stats


def verify_partitions(parts):
    seen = set()
    for group, tracks in parts.items():
        for track in tracks:
            keys = {(track.scenario, int(i)) for i in track.rows}
            if track.scenario not in PARTS[group] or seen & keys or len(keys) != len(track.rows):
                raise ValueError("cross-partition or repeated measurement")
            seen.update(keys)


def fit(tracks):
    if not tracks or any(t.scenario not in PARTS["train"] for t in tracks):
        raise ValueError("normalisation requires training tracks only")
    return float(np.median(np.concatenate([t.power for t in tracks])))


def ingest():
    source = json.loads((ROOT / "source.json").read_text())
    parts = {}
    quality = []
    checksums = {}
    for group, ids in PARTS.items():
        parts[group] = []
        for scenario in ids:
            arrays = []
            for field in COLUMNS:
                prefix = f"scenario{scenario}_{field}_1-"
                (name,) = [s for s in FILES if s.startswith(prefix)]
                path = ROOT / name
                checksums[name] = verify(name, path.read_bytes())
                arrays.append(np.load(path, allow_pickle=False))
            tracks, stats = parse(scenario, *arrays)
            parts[group].extend(tracks)
            quality.append(stats)
    if source["revision"] != REV or checksums != {e["name"]: e["sha256"] for e in source["files"]}:
        raise ValueError("provenance mismatch")
    verify_partitions(parts)
    manifest = dict(
        revision=REV,
        files=checksums,
        schema=SCHEMA,
        partitions={
            group: {t.key: t.rows.tolist() for t in tracks} for group, tracks in parts.items()
        },
    )
    encoded = json.dumps(manifest, sort_keys=True).encode()
    path = ROOT / "partition-v1.json"
    if path.exists() and path.read_bytes() != encoded:
        raise ValueError("immutable split differs, version the protocol")
    if not path.exists():
        path.write_bytes(encoded)
    info = dict(
        source="recorded",
        quality=quality,
        split_id=hashlib.sha256(encoded).hexdigest(),
        schema=SCHEMA,
        training_median=fit(parts["train"]),
        provenance=source,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "quality.json").write_text(json.dumps(info, indent=2))
    return parts, info


if __name__ == "__main__":
    print(ingest()[1]["quality"])
