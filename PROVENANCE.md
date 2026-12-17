# Source provenance

- Source revision: `97bcaf8f24bcc2b73169681cef509e8dd243fe53`
- Profile revision: `97bcaf8f24bcc2b73169681cef509e8dd243fe53`

The methods crates, including `bekiper-design`, the Pkl evaluator used by
`bekiper-core`, are EUPL-1.2.
`Cargo.lock` contains only the standalone dependencies. The export excludes
model inference and video decoding from `bekiper-pose`. It starts with saved
pose estimates. No study recordings or platform lockfile are included.

Build the native rerun CLI with `cargo build --release -p bekiper-methods --features cli`.
