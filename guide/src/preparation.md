# Pose, timing and preparation

## Inputs and coordinates

The pose reader normalizes landmark columns to `<label>_x`, `<label>_y` and
`<label>_likelihood`. Input coordinates are pixels. A recipe carries the original
pose SHA-256, ordered landmark labels, the crop offset (or its recorded absence),
ordered pixel perimeters and resolved metric scoring geometry. The recorded offset
is added once to return cropped coordinates to the source-image coordinate
system. The rerun never reads a crop sidecar or recovers geometry from a video.

The horizontal and vertical metres-per-pixel factors may differ. With Y
inversion, the metric coordinate is `(source_height − y_px) × metres_per_pixel_y`;
the geometry uses the same scale and reflection. The recipe stores resolved
values, not instructions for finding a calibration target.

## Crop rate, sample timing and scorer rate

The recorded source clock, if present, is indexed by original frame keys and
attached before slicing. If absent, the reader's existing `elapsed_s`, if any,
is kept. Crop bounds use the recorded `preparation.crop_fps`, a separate input.
When resampling is enabled and `elapsed_s` is absent, preparation constructs
it before slicing as `frame / crop_fps`, using original row positions if no
frame column exists. For scoring, the library uses the prepared table's
`elapsed_s` (the uniform grid when resampled), otherwise the recorded cached
timing, otherwise constant-rate timing from the recorded manual fps.
An `elapsed_s` column must contain finite, strictly increasing timestamps.
It is not silently replaced when invalid.

Replay passes the resolved sample clock to the scorer but keeps
`scoring.params.fps` from the recipe, even with resampling. The OFT window
and bout durations, NORT exploration bouts and Y-maze dwell use half-open
sample support: a sample runs from its timestamp to the next boundary. The
final timestamped sample gets one nominal period of the resolved clock
unless clipped (`1 / resample_hz` on the uniform grid). NORT posture-run
duration filters, Y-maze sequence gaps and default cumulative-path freezing
still use frame counts at the recorded scorer fps. When `resample_hz` differs
from the scorer fps, these frame-count rules, the default single-step posture
speed and the NORT nose speed no longer span their nominal seconds. The opt-in
displacement and posture speed windows use timestamps when available; see
[scoring and endpoints](assays.md#posture-diagnostics).

## Preparation order

1. Slice the recording if the recipe specifies a temporal crop or target length.
2. Set coordinates below the likelihood threshold to null. Optionally trim
   leading and trailing rows to the first and last frames that meet the
   all-landmark likelihood condition.
3. If a pixel arena is recorded, use the first listed landmark as the
   confinement reference; null the coordinate columns when it is outside.
4. Derive the recorded midpoints in order, such as `center_ear` from the two ears.
5. If a skeleton is resolved, fit it to the prepared rows and apply its repair
   and constraint rules. Recipes requesting video redetection are rejected.
6. Apply the high-velocity filter. By default it uses `max_velocity` in
   pixels per frame. `max_jump_px_per_second` replaces that limit with
   `rate × Δt` pixels for each step, using adjacent `elapsed_s` values or
   `1 / crop_fps` if the column is absent. The optional sigma gate still
   uses per-step displacement.
7. Smooth on the source rows. A resolved skeleton selects the skeleton
   kinematic Kalman smoother; otherwise the recorded settings select a
   median or confidence Kalman smoother. When resampling is enabled, any X/Y
   pair not finite before smoothing is set back to null after smoothing.
8. Convert coordinates to metres, applying the recorded Y inversion if any.
   If `resample_hz` is set, resample the metric X/Y pairs onto a uniform
   grid at that rate. Compute the requested snout and ear directions last,
   on the grid when resampling is enabled.

The grid starts at the first retained timestamp and does not extend beyond
the last, apart from floating-point tolerance. X/Y pairs are interpolated
only between finite poses on consecutive source frame keys at most 0.25 s
apart. If a coarse grid would skip a gap and join two observed runs, the
resampler emits a null pair to keep them separate. Other source columns,
including `frame`, come from the nearest original row (earlier on a tie).
`elapsed_s` is replaced by grid time and
`__bk_resample_hz` records the grid rate. Source keys entering the resampler
must be nonnegative, unique and increasing. Resampled `frame` keys may
repeat but never decrease: they identify source video frames for inspection,
not distinct scoring samples.

The Neo/Imen body centroid (`body_center`) is the nose–tail midpoint and is
missing when either source is missing at midpoint calculation, before smoothing.
The NORT head direction points from the inter-ear midpoint (`center_ear`) to the nose.

Preparation may remove unreliable observations or estimate coordinates where
the recorded repair and smoothing permit it. A coordinate still missing after
preparation is not zero. Exports preserve Parquet nulls separately from valid
floating-point NaNs; in the Python frame tables a NumPy mask denotes null, not
NaN. Assay predicates and gap policies then determine how missing observations
affect visits and bouts. See [scoring and endpoints](assays.md).
