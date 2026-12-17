from pathlib import Path

from bekiper_methods import Recipe, run


def test_synthetic_open_field(tmp_path):
    fixtures = Path(__file__).with_name("fixtures")
    recipe = Recipe.from_path(fixtures / "h5.toml")
    out = tmp_path / "rerun"  # The output directory must not exist yet.
    result = run(recipe, fixtures / "pose.h5", out=out)
    assert len(result.augmented["nose_x"]) == 3
    assert result.ymaze is None  # This fixture is an open-field trial.
    assert (out / "result.toml").is_file()
