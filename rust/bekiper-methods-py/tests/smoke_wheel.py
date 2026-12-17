"""Exercise the installed wheel using only its runtime dependencies."""

import sys
import tomllib
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bekiper_methods import Recipe, ingest, run


def main() -> None:
    assert sys.prefix != sys.base_prefix
    assert find_spec("polars") is None
    fixtures = Path(__file__).with_name("fixtures")
    pose = fixtures / "pose.h5"
    np.testing.assert_array_equal(ingest(pose)["nose_x"], [100.0, 110.0, 120.0])
    with TemporaryDirectory() as temp:
        out = Path(temp) / "results"
        result = run(Recipe.from_path(fixtures / "h5.toml"), pose, out=out)
        np.testing.assert_array_equal(result.augmented["frame"], [0, 1, 2])
        assert result.behaviour
        assert result.native["result"]["task_type"] == "open_field"
        assert result.native == tomllib.loads((out / "result.toml").read_text())
        assert sorted(p.name for p in out.iterdir()) == ["augmented.parquet", "behaviour.parquet", "result.toml"]
    print("Installed wheel: HDF5 recipe, masked tables and native export OK")


if __name__ == "__main__":
    main()
