# Parameter reference

Paths below are logical dotted field paths in a resolved v1 recipe. `task_params` and
`pipeline` are upstream project configuration keys, not additional inputs to
`bekiper-methods`. Options recorded as absent are not invitations to resolve
the latest project defaults.

In TOML, a populated `scoring.overrides` is stored under `[scoring.overrides.some]`;
an absent group inside that table is written as, for example,
`ymaze = { __absent = true }`. If the entire overrides option is absent, it is
written as `overrides = "none"` under `[scoring]`.

The FPS-aware opt-ins below are literal keys under `[preparation]` or
`[scoring.params]`, not `__absent` sentinels or nested posture overrides.
An OFT recipe also copies the speed windows into
`scoring.overrides.rearing` and `scoring.overrides.grooming`
(`speed_window_seconds`); that copy is a record only, and replay reads
`scoring.params`.
The four numeric opt-ins must be finite and positive when present.
For `freezing_displacement_mode`, write `"net_displacement"` to opt in;
omit the key for `"cumulative_path"` (the resolved v1 encoding omits the
default). Neo/Imen leaves all five at their legacy defaults.

| Recipe path or upstream key | Method affected | Source in the export |
| --- | --- | --- |
| `input_sha256.pose`, `crop_offset`, `source_clock` | Verify the pose bytes, restore uncropped coordinates, and attach time by original frame key | [Runner][run], [ingest][ingest] |
| `preparation.crop_fps`, `crop_start_seconds`, `crop_end_seconds`, `target_trial_length_seconds` (under `preparation`) | Temporal crop before filtering | [Preparation plan][plan] |
| `scoring_timing.cached`, `scoring_timing.manual_fps` | Fallbacks when there is no prepared sample clock | [Timing resolver][timing] |
| `scoring.params.fps` | Recorded scorer rate for frame-count rules and per-frame conversions, separate from the sample clock | [Replay runner][run], [scoring contract][scoring] |
| `preparation.likelihood_threshold`, `likelihood_trim`, `pixel_arena`, `midpoint_groups` (under `preparation`; upstream `pipeline.likelihood_threshold` and `pipeline.midpoint_groups`) | Null low-confidence or out-of-arena pose, optionally trim edges, derive landmarks | [Preparation plan][plan] |
| `preparation.skeleton`, `max_velocity`, `high_velocity_iterations`, `displacement_sigma_threshold` (under `preparation`) | Fit/repair tracked geometry and remove high-velocity outliers | [Skeleton application][apply], [post-preparation steps][post] |
| `preparation.max_jump_px_per_second` (upstream `pipeline.max_jump_px_per_second`) | Replaces the jump limit with a time-scaled px/s limit. Omitted by default: legacy `max_velocity` in px/frame (50.0 for Neo/Imen) | [Preparation spec][prep], [jump filter][velocity] |
| `preparation.use_kalman`, `smoothing_window`, `kalman_*` (under `preparation`) | Select or tune smoothing; a recorded skeleton selects the kinematic smoother | [Post-preparation steps][post] |
| `preparation.resample_hz` (upstream `pipeline.resample_hz`) | Uniform sample grid after metric conversion, before directions. Omitted by default: legacy source rows and sampling | [Preparation application][apply], [resampler][resample], [frame keys][frame-keys] |
| `pixel_perimeters`, `scoring.perimeters`, `meters_per_pixel`, `meters_per_pixel_y`, `source_height` | Ordered pixel and metric geometry, with its recorded calibration and source height | [Recipe contract][recipe], [ingest][ingest] |
| `preparation.meters_per_pixel`, `preparation.meters_per_pixel_y`, `preparation.invert_y_source_height` | Pose transform: X scale, optional Y scale, and optional source height for Y inversion | [Post-preparation steps][post], [coordinate transform][transform] |
| `scoring.params.{centroid,nose,head,tail}_coords`, `preparation.snout_direction`, `preparation.ear_directions` | Landmarks and direction columns used in scoring | [Scoring contract][scoring], [preparation plan][plan] |
| `scoring.params.{oft_window_seconds,min_dwell_seconds,peripheral_band_fraction}` (upstream `task_params`) | OFT window, zone dwell and fallback centre geometry | [OFT scorer][oft] |
| `scoring.params.freezing_window_seconds`, `scoring.params.freezing_displacement_threshold` | Trailing immobility window (at least one frame after rounding) and inclusive displacement limit in metres in either mode | [Freezing heuristic][freezing] |
| `scoring.params.freezing_displacement_mode` (upstream `task_params.freezing_displacement_mode`) | `"net_displacement"` uses the distance between window endpoints. Default `"cumulative_path"` keeps the legacy rolling sum of step distances in scorer frames | [Recipe contract][recipe], [freezing heuristic][freezing], [trailing motion][trailing] |
| `scoring.params.rearing_speed_window_seconds`, `scoring.params.grooming_speed_window_seconds` (upstream `task_params.rearing.speed_window_seconds` and `task_params.grooming.speed_window_seconds`) | OFT/NORT proxy-specific windows for trailing net-displacement speed. Each is omitted by default: legacy single-step displacement and scorer-fps speed conversion | [Recipe contract][recipe], [rearing][rearing], [grooming][grooming], [trailing motion][trailing] |
| `scoring.overrides.{rearing,grooming,oft_bouts,nort_posture}` | Posture proxies and their duration policies | [Scoring overrides][overrides], [rearing][rearing], [grooming][grooming] |
| `scoring.object_protocol`, `scoring.overrides.exploration.{window_mode,min_total_exploration}` | NORT protocol, observation window and exploration reporting threshold | [NORT scoring][nort], [NORT indices][indices] |
| `scoring.overrides.exploration.{nose_max_distance,contact_distance,max_angle_deg,angle_filter_mode,exclude_posture,perimeter_erosion_meters}` (upstream `task_params.exploration`) | NORT footprint, proximity, orientation and posture gates. `exclude_posture` also screens proxy frames out of bout-level contact rescue (`any_non_posture_nose_or_whisker_contact` with the fan on; `any_non_posture_nose_contact` with it off) | [Frame candidates][candidate], [bout filters][bout-filter], [contact policy][contact] |
| `scoring.overrides.exploration.{min_bout_seconds,max_gap_seconds,gap_density_threshold,strict_boundaries,max_nose_speed,speed_filter_mode}` | Same-object gap merging, minimum bout duration, boundaries and optional speed filter | [Bout selection][bout-select], [bout filters][bout-filter] |
| `scoring.overrides.exploration.whisker.{enabled,apex_fraction,half_angle_deg,length}` | Fan geometry and radius or head scaling | [Whisker settings][whisker-settings], [whisker heuristic][whiskers] |
| `scoring.overrides.ymaze.{threshold_geometry,proximal_threshold,start_mode,apply_dwell_filter,temporal_policy,zone_max_gap_seconds,arm_membership_hysteresis,pose_gap_fill_seconds,zone_occupancy}` (upstream `task_params.ymaze` and variant overrides) | Y-maze geometry, analysis start, dwell, sequence bridging and occupancy | [Cross-line geometry][crossline], [Y-maze scorer][ymaze] |
| Y-maze `raw` and `scored` export projections (not recipe settings) | Triad denominators and QC flags | [Endpoint projection][endpoints], [export][export] |

[run]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-methods/src/lib.rs
[ingest]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-methods/src/ingest.rs
[prep]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-methods/src/preparation.rs
[plan]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-methods/src/preparation/plan.rs
[timing]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-methods/src/scoring.rs
[apply]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-methods/src/preparation/apply.rs
[post]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-methods/src/preparation/post_steps.rs
[velocity]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-pose/src/steps/velocity.rs
[resample]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-pose/src/steps/resample.rs
[frame-keys]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-methods/src/frame_keys.rs
[recipe]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-methods/src/recipe.rs
[transform]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-pose/src/steps/transform.rs
[scoring]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-behaviour/src/scoring.rs
[oft]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-behaviour/src/open_field/openfieldtest.rs
[freezing]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-feature/src/heuristic/solo/freezing.rs
[trailing]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-feature/src/heuristic/solo/trailing_motion.rs
[overrides]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-behaviour/src/scoring/overrides.rs
[rearing]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-feature/src/heuristic/solo/rearing.rs
[grooming]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-feature/src/heuristic/solo/grooming.rs
[nort]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-behaviour/src/object_recognition/objectrecognition/full_analyze_inner.rs
[indices]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-behaviour/src/nort.rs
[candidate]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-feature/src/heuristic/combined/exploration/heuristic_evaluation.rs
[bout-filter]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-feature/src/heuristic/combined/exploration/bout_filters.rs
[contact]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-feature/src/heuristic/combined/exploration.rs
[bout-select]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-feature/src/heuristic/combined/exploration/bout_selection.rs
[whisker-settings]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-feature/src/heuristic/solo/whisker_config.rs
[whiskers]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-feature/src/heuristic/solo/whiskers.rs
[crossline]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-perimeter/src/radial_maze.rs
[ymaze]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-behaviour/src/radial_arm/ymaze.rs
[endpoints]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-behaviour/src/ymaze/endpoints.rs
[export]: https://github.com/caniko/bekiper/blob/methods/rust/bekiper-methods/src/export.rs
