# Changelog

## 0.2.0 (2026-11-26)

- First standalone `bekiper-methods` release: Rust pose preparation,
  behavioural scoring and native exports for Neo/Imen OFT, NORT and Y-maze.
- Resolved recipe format v1 and `bekiper-methods run` rerun a trial variant from
  its original pose file and export typed TOML and per-frame Parquet tables.
- The Python wheel exposes the same rerun and export path, with frame tables
  available as NumPy masked arrays.
- With NORT `exclude_posture` on, grooming and rearing proxy frames no longer
  rescue a bout by nose contact (`any_non_posture_nose_or_whisker_contact` with
  the fan enabled). Results archived under the earlier `any_observed_*`
  policies are not guaranteed to reproduce in this release when posture
  exclusion is on; rerun them with the source revision that produced them.
- Opt-in FPS-aware settings: `freezing_displacement_mode` defaults to the
  legacy `cumulative_path`; `rearing_speed_window_seconds` and
  `grooming_speed_window_seconds` default to single-step motion.
  `max_jump_px_per_second` and `resample_hz` default to unset, retaining the
  pixels-per-frame jump limit and source sampling.
- This is a library release, not yet tied to a published Neo/Imen run.
  That run's recipes and pose files will be deposited with the paper.
