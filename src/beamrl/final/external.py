"""Separate immutable external sample set. Never feed these tracks into calibration."""

import json
import shutil
from pathlib import Path

import numpy as np

from beamrl.research.acquire import CITATIONS, REV, fetch, verify
from beamrl.research.data import COLUMNS, parse

DIRECTORY = Path("data/external")
FILES = json.loads(Path(__file__).with_name("external.json").read_text())


def acquire(budget=2_000_000_000):
    size = sum(f[0] for f in FILES.values())
    if size > budget or size * 2 > shutil.disk_usage(".").free:
        raise ValueError("acquisition exceeds budget")
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    files = [fetch(name, DIRECTORY, FILES) for name in FILES]
    (DIRECTORY / "source.json").write_text(
        json.dumps(dict(files=files, revision=REV, citations=CITATIONS, bytes=size), indent=2)
    )


def external():
    manifest = json.loads((DIRECTORY / "source.json").read_bytes())
    if manifest["revision"] != REV:
        raise ValueError("unexpected external source")
    hashes = {f["name"]: f["sha256"] for f in manifest["files"]}
    items = []
    quality = []
    for i in (1, 2, 3):
        arrays = []
        for key in COLUMNS:
            (name,) = [n for n in FILES if n.startswith(f"scenario{i}_{key}_1-")]
            path = DIRECTORY / name
            if verify(name, path.read_bytes(), FILES) != hashes[name]:
                raise ValueError("external checksum mismatch")
            arrays.append(np.load(path, allow_pickle=False))
        tracks, stats = parse(i, *arrays)
        items.extend(tracks)
        quality.append(stats)
    return items, quality


if __name__ == "__main__":
    acquire()
    print(external()[1])
