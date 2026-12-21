"""Only public, author-published arrays. Pin Git object identities and check before reuse."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

REV = "a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf"
BASE = (
    f"https://raw.githubusercontent.com/jmoraispk/Position-Beam-Prediction/{REV}/Gathered_data_DEV/"
)
FILES = json.loads(Path(__file__).with_name("files.json").read_text())
ROOT = Path("data/deepsense")
CITATIONS = [
    "DeepSense 6G, Alkhateeb et al., IEEE Communications Magazine (2023)",
    "Morais, Behboodi, Pezeshki and Alkhateeb, ICC 2023, doi:10.1109/ICC45041.2023.10279641",
]


def verify(name: str, blob: bytes, files=FILES):
    size, expected = files[name]
    digest = hashlib.sha1(f"blob {size}\0".encode() + blob).hexdigest()
    if size != len(blob) or digest != expected:
        raise ValueError(f"unexpected content for {name}")
    return hashlib.sha256(blob).hexdigest()


def fetch(name, root=ROOT, files=FILES):
    path = root / name
    if not path.exists():
        with urlopen(BASE + name, timeout=45) as response:
            data = response.read(files[name][0] + 1)
        verify(name, data, files)
        temp = path.with_suffix(".part")
        temp.write_bytes(data)
        temp.replace(path)
    return dict(
        name=name,
        url=BASE + name,
        bytes=path.stat().st_size,
        sha256=verify(name, path.read_bytes(), files),
        acquired_utc=datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
    )


def acquire(budget=2_000_000_000):
    total = sum(a[0] for a in FILES.values())
    if total > budget or shutil.disk_usage(".").free < 2 * total:
        raise ValueError("dataset exceeds budget or available space")
    ROOT.mkdir(exist_ok=True, parents=True)
    names = sorted(FILES, key=lambda name: not name.startswith("scenario6_"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(fetch, names))
    manifest = dict(
        files=files,
        revision=REV,
        total_bytes=total,
        citations=CITATIONS,
        source="https://www.deepsense6g.net/position-aided-beam-prediction/",
        license_note="Author repository labels code CC BY-NC-SA 4.0. No dataset redistribution.",
        description="DeepSense scenarios 4-9, V2I BS 60 GHz power, BS and UE GPS, sequence ID",
    )
    (ROOT / "source.json").write_text(json.dumps(manifest, indent=2))
    print(f"Verified {len(files)} files, {total} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=2_000_000_000)
    acquire(parser.parse_args().budget)
