import hashlib
import math
import os
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import bekiper_methods as methods

FIXTURES = Path(__file__).with_name("fixtures")


def check_table(actual, path):
    expected = pq.read_table(path)
    assert list(actual) == expected.column_names
    for field in expected.schema:
        col = expected[field.name]
        values = actual[field.name]
        assert isinstance(values, np.ma.MaskedArray)
        np.testing.assert_array_equal(values.mask, col.is_null().to_numpy())
        # Object-array values compare directly to Arrow scalars. Arrow's
        # filter kernel does not support Polars' string_view/binary_view.
        if (
            pa.types.is_dictionary(col.type)
            or pa.types.is_string(col.type)
            or pa.types.is_large_string(col.type)
            or pa.types.is_string_view(col.type)
            or pa.types.is_binary(col.type)
            or pa.types.is_large_binary(col.type)
            or pa.types.is_binary_view(col.type)
            or pa.types.is_nested(col.type)
            or pa.types.is_null(col.type)
        ):
            assert values.dtype == object, field.name
            assert values.compressed().tolist() == [item for item in col.to_pylist() if item is not None], field.name
        else:
            valid = col.drop_null()
            assert values.dtype == valid.to_numpy().dtype, field.name
            np.testing.assert_array_equal(values.compressed(), valid.to_numpy(), err_msg=field.name)


def check_native(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            check_native(actual[key], expected[key])
    elif isinstance(expected, list):
        for left, right in zip(actual, expected, strict=True):
            check_native(left, right)
    elif isinstance(expected, float) and math.isnan(expected):
        assert math.isnan(actual)
    else:
        assert actual == expected  # Includes the sign of infinities.


def run_cli(pose, recipe, out):
    subprocess.run(
        [
            os.environ.get("BEKIPER_METHODS_CLI", "bekiper-methods"),
            "run",
            "--recipe",
            recipe,
            "--pose",
            pose,
            "--out",
            out,
        ],
        check=True,
    )


@pytest.mark.parametrize("name,extension", [("parquet", "parquet"), ("h5", "h5"), ("ymaze", "parquet")])
def test_run_matches_rust(name, extension, tmp_path):
    pose = FIXTURES / f"pose.{extension}"
    recipe = FIXTURES / f"{name}.toml"
    rust, python = tmp_path / "rust", tmp_path / "python"
    run_cli(pose, recipe, rust)
    result = methods.run(methods.Recipe.from_path(recipe), pose, out=python)
    for table in ("augmented", "behaviour"):
        check_table(getattr(result, table), rust / f"{table}.parquet")
        check_table(getattr(result, table), python / f"{table}.parquet")
    expected = tomllib.loads((rust / "result.toml").read_text())
    check_native(result.native, expected)
    check_native(result.native, tomllib.loads((python / "result.toml").read_text()))
    if name == "ymaze":
        assert result.ymaze is not None
        for root in (rust, python):
            check_native(result.ymaze, tomllib.loads((root / "ymaze.toml").read_text()))
    else:
        assert result.ymaze is None
        assert not (python / "ymaze.toml").exists()
    if extension == "parquet":
        restored = result.augmented["nan_null_inf"]
        np.testing.assert_array_equal(restored.mask, [False, True, False])
        assert np.isnan(restored[0])
        assert restored[2] == np.inf
        for name in ("category", "enum"):
            assert result.augmented[name].tolist() == ["α", None, "null"]
        assert result.augmented["all_null"].mask.all()
    else:
        raw = methods.ingest(pose)
        np.testing.assert_array_equal(raw["nose_x"], [100.0, 110.0, 120.0])
    transformed = methods.transform(methods.Recipe.from_toml(recipe.read_text()), pose)
    methods.export(transformed, tmp_path / "staged")
    check_table(transformed.augmented, rust / "augmented.parquet")
    check_native(transformed.native, expected)


def test_native_nonfinite(tmp_path):
    # Large finite coordinates in an extra column bypass pose filtering and
    # overflow the existing squared-distance metric when selected for scoring.
    table = pq.read_table(FIXTURES / "pose.parquet")
    table = table.append_column("diagnostic_horizontal", pa.array([0.1, 1e200, 0.12]))
    pose = tmp_path / "pose.parquet"
    pq.write_table(table, pose)
    recipe = tmp_path / "recipe.toml"
    text = (FIXTURES / "parquet.toml").read_text()
    text = text.replace('x = "mouse_center_x"', 'x = "diagnostic_horizontal"')
    digest = tomllib.loads(text)["input_sha256"]["pose"]
    recipe.write_text(text.replace(digest, hashlib.sha256(pose.read_bytes()).hexdigest()))
    rust = tmp_path / "rust"
    run_cli(pose, recipe, rust)
    expected = tomllib.loads((rust / "result.toml").read_text())
    assert "= inf\n" in (rust / "result.toml").read_text()
    check_native(methods.run(methods.Recipe.from_path(recipe), pose).native, expected)
    check_native(tomllib.loads("a = [nan, inf, -inf]"), tomllib.loads("a = [nan, inf, -inf]"))


def test_invalid_recipe_and_pose_digest(tmp_path):
    text = (FIXTURES / "h5.toml").read_text()
    with pytest.raises(ValueError, match="format version"):
        methods.Recipe.from_toml(text.replace("format_version = 1", "format_version = 2"))
    pose = FIXTURES / "pose.h5"
    bad = methods.Recipe.from_toml(text.replace(hashlib.sha256(pose.read_bytes()).hexdigest(), "0" * 64))
    with pytest.raises(ValueError, match="SHA-256"):
        methods.run(bad, pose, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("window", ["-1.0", "nan", "+inf"])
def test_invalid_oft_window(window):
    text = (FIXTURES / "h5.toml").read_text()
    with pytest.raises(ValueError, match="oft_window_seconds"):
        methods.Recipe.from_toml(text.replace("oft_window_seconds = 0.0", f"oft_window_seconds = {window}"))


def test_io_errors(tmp_path):
    recipe = methods.Recipe.from_path(FIXTURES / "h5.toml")
    missing = tmp_path / "missing.h5"
    with pytest.raises(FileNotFoundError):
        methods.run(recipe, missing)
    with pytest.raises(FileNotFoundError):
        methods.ingest(missing)
    with pytest.raises(FileExistsError):
        methods.run(recipe, FIXTURES / "pose.h5", out=tmp_path)
