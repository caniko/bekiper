# Synthetic tutorial

These examples use the same three-sample open-field fixture: a synthetic
DeepLabCut HDF5 pose file and its v1 recipe. The files contain no study
measurements. Both examples run the recipe on the original pose bytes.

## Rust

From the standalone source root, pass a fresh output directory:

```sh
cargo run --locked -p bekiper-methods --example tutorial -- \
  rust/bekiper-methods-py/tests/fixtures/h5.toml \
  rust/bekiper-methods-py/tests/fixtures/pose.h5 \
  synthetic-rust
```

The example parses the recipe, calls the native rerun, then writes its
outputs. `cargo test --locked -p bekiper-methods` exercises the same Rust
example function with the native test suite's synthetic Parquet fixture.

```rust
{{#include ../../rust/bekiper-methods/examples/tutorial.rs}}
```

## Python

With the wheel and pytest installed in the same Python environment, run
from the standalone source root:

```sh
python -m pytest -q rust/bekiper-methods-py/tests/test_tutorial.py
```

The test writes to a fresh directory under pytest's temporary location.
In your own script, replace `tmp_path / "rerun"` with a fresh path under
an existing parent.

```python
{{#include ../../rust/bekiper-methods-py/tests/test_tutorial.py}}
```
