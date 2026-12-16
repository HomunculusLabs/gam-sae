"""The example in the README runs and shows what it claims."""

import runpy
from pathlib import Path


def test_quickstart() -> None:
    result = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "quickstart.py"))
    assert result["sae"].explained_variance > 0.99
    assert len(result["found"]) > 0.95 * (result["feature"] == 0).sum()
    assert abs(result["moved_by"] - 3.0) < 0.2
