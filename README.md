# Bekiper behavioural methods

Reproduce open-field, novel object recognition and Y-maze scores from a saved
pose file and the trial's analysis recipe. The recipe records the calibration,
geometry, preparation steps and scoring rules. The outputs include per-frame
measurements and trial summaries.

This repository contains the scientific methods, not the Bekiper platform.
It does not estimate poses from video, annotate recordings or run a study
registry. The examples use synthetic data.

## Try a trial

With the [Rust and HDF5 prerequisites](guide/src/installation.md) installed,
run this from the repository root with a new output directory:

```sh
cargo run --locked -p bekiper-methods --example tutorial -- \
  rust/bekiper-methods-py/tests/fixtures/h5.toml \
  rust/bekiper-methods-py/tests/fixtures/pose.h5 synthetic-rust
```

See the [methods guide](guide/src/SUMMARY.md) for assay definitions, Python
bindings and [how to reproduce a trial](guide/src/rerun.md). Build the guide
locally with `mdbook build guide`.

Licensed under [EUPL-1.2](LICENSE). To cite, use [CITATION.cff](CITATION.cff)
and record the source revision in [PROVENANCE.md](PROVENANCE.md).
