"""Regenerate synthetic poses and recipe digests with h5py, NumPy and PyArrow."""

import hashlib
import pickle
import re
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

tests = Path(__file__).resolve().parent
out = tests / "fixtures"
recipe = (tests.parents[1] / "bekiper-methods/tests/fixtures/recipe.toml").read_text()
labels = ["nose", "center_ear", "mouse_center", "tail_base"]
coords = ("x", "y", "likelihood")
xs, ys, likelihood = [100.0, 110.0, 120.0], [100.0] * 3, [1.0, 1.0, 0.1]
columns = {"frame": [0, 1, 2]}
for part in labels:
    for coord, values in zip(coords, (xs, ys, likelihood), strict=True):
        columns[f"{part}_{coord}"] = values
columns.update(
    nan_null_inf=[float("nan"), None, float("inf")],
    string_nullable=["first", None, ""],
    all_null=pa.nulls(3),
    int_nullable=pa.array([2**63 + 7, None, 13], type=pa.uint64()),
    bool_nullable=[False, None, True],
    binary_nullable=[b"\xff", None, b""],
    list_nullable=[[1, None], None, [2, 3]],
)

# Arrow dictionaries without Polars metadata can be read back as String.
# Write the Polars tags explicitly so this fixture exercises both Rust dtypes.
table = pa.table(columns)
dictionary = pa.DictionaryArray.from_arrays(pa.array([0, None, 1], type=pa.uint32()), ["α", "null"])
table = table.append_column(pa.field("category", dictionary.type, metadata={"_PL_CATEGORICAL": ""}), dictionary)
table = table.append_column(pa.field("enum", dictionary.type, metadata={"_PL_ENUM_VALUES2": "2;α4;null"}), dictionary)
pq.write_table(table, out / "pose.parquet")

with h5py.File(out / "pose.h5", "w") as f:
    group = f.create_group("df_with_missing")
    fields = [("DLC_scorer", part, coord) for part in labels for coord in coords]
    group.attrs["non_index_axes"] = np.bytes_(pickle.dumps([(1, fields)], protocol=0))
    rows = np.zeros(3, dtype=[("index", "<i8"), ("values_block_0", "<f8", (12,))])
    rows["index"] = columns["frame"]
    rows["values_block_0"] = np.tile(np.array([xs, ys, likelihood]).T, (1, len(labels)))
    group.create_dataset("table", data=rows, track_times=False)


def maze_perimeter(header, x_scale, y_scale):
    center = [(90, 90), (105, 90), (105, 110), (90, 110)]
    arms = [
        [(105, 90), (160, 90), (160, 110), (105, 110)],
        [(90, 90), (105, 90), (105, 30), (90, 30)],
        [(90, 110), (105, 110), (105, 160), (90, 160)],
    ]

    def scaled(points):
        return [[x * x_scale, y * y_scale] for x, y in points]

    return f"""[[{header}]]
shape = "radial_maze"
label = "maze"
center_vertices = {scaled(center)}
arms = {[scaled(arm) for arm in arms]}

"""


ymaze = recipe.replace('task_type = "open_field"', 'task_type = "y_maze"')
ymaze = ymaze.replace("ymaze_policy_was_explicit = false", "ymaze_policy_was_explicit = true")
ymaze = ymaze.replace(
    "ymaze = { __absent = true }",
    """ymaze = { temporal_policy = { min_duration_seconds = 0.0, max_gap_seconds = 0.0, duration_comparison = "at_least", gap_density_threshold = 0.0 }, threshold_geometry = "imen_radial_vertex_span_v1", proximal_threshold = 0.0, principal_thresholds = [], start_mode = "video_start", apply_dwell_filter = false, arm_membership_hysteresis = false, latch_through_missing_pose = false, center_exclusivity = true, zone_max_gap_seconds = 0.0, pose_gap_fill_seconds = 0.0, zone_occupancy = "raw" }""",
)
for group in ("rearing", "grooming", "oft_bouts"):
    ymaze = re.sub(rf"(?m)^{group} = .*$", f"{group} = {{ __absent = true }}", ymaze)
ymaze = ymaze.replace("[input_sha256]", maze_perimeter("pixel_perimeters", 1.0, 1.0) + "[input_sha256]")
ymaze = ymaze.replace("[scoring.params]", maze_perimeter("scoring.perimeters", 0.001, 0.002) + "[scoring.params]")

for name, ext, template in [("h5", "h5", recipe), ("parquet", "parquet", recipe), ("ymaze", "parquet", ymaze)]:
    digest = hashlib.sha256((out / f"pose.{ext}").read_bytes()).hexdigest()
    (out / f"{name}.toml").write_text(re.sub(r'(?m)^pose = "[0-9a-f]{64}"$', f'pose = "{digest}"', template))
