"""Reject common credential patterns, private data and undeployable files in the index."""

import re
import subprocess
from pathlib import Path

PRIVATE = {
    ".npy",
    ".npz",
    ".zip",
    ".pkl",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".pem",
    ".key",
    ".har",
    ".whl",
    ".h5",
    ".pyc",
    ".csv",
}
TOKENS = re.compile(
    rb"gh[pousr]_[a-zA-Z0-9]{30,}|github_pat_\w{40,}|AKIA[A-Z0-9]{16}|"
    rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|sk-[\w-]{38,}"
)


def main():
    files = subprocess.check_output(["git", "ls-files", "-z"]).decode().strip("\0").split("\0")
    for name in files:
        p = Path(name)
        assert not p.is_symlink() and p.stat().st_size < 2_000_000, name
        assert not set(p.parts) & {"data", "artifacts", ".aws", "node_modules", ".venv", ".next"}, (
            name
        )
        assert p.suffix.lower() not in PRIVATE and p.name != "kaggle.json", name
        assert not p.name.startswith(".env") or p.name == ".env.example", name
        if p.suffix == ".bin":
            assert p.parent == Path("src/beamrl/registry") and p.stat().st_size <= 100000, name
        raw = p.read_bytes()
        assert not TOKENS.search(raw), name
        if name.startswith(("frontend/", "src/", "deployment/", ".github/")):
            assert not re.search(rb"(?i)[a-z]:[\\/]+users[\\/]|/home/\w+/", raw), name
    print(f"Checked {len(files)} tracked paths and file contents.")


if __name__ == "__main__":
    main()
