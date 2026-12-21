import json
from pathlib import Path

import numpy as np
import pytest

from beamrl.recordings import RecordedFrame
from beamrl.rl.cli import parser


def test_notebook_structure_and_cli():
    path = Path(__file__).parents[1] / "notebooks/kaggle.ipynb"
    doc = json.loads(path.read_text(encoding="utf8"))
    assert (doc["nbformat"], doc["nbformat_minor"]) == (4, 5)
    assert len(doc["cells"]) == len({c["id"] for c in doc["cells"]})
    for cell in doc["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            compile("".join(cell["source"]), str(path), "exec")
        else:
            assert cell["cell_type"] == "markdown"
    for command in (
        "train dqn --profile pilot --steps 32768 --seed 7 --seconds 900 --device cpu",
        "resume --steps 65536 --seconds 900 --device cpu",
        "inspect",
        "evaluate --split validation",
    ):
        assert parser().parse_args([*command.split(), "--run", "run"]).run == Path("run")


def test_sparse_recording_mask():
    frame = RecordedFrame(0, (0, 0), np.array([-12, -30, -80]), np.array([True, False, True]))
    np.testing.assert_equal(frame.sample(np.array([False, True, True])), [np.nan, np.nan, -80])
    with pytest.raises(ValueError):
        frame.sample(np.array([True]))
