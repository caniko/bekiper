# Rerunning a trial and citing the software

The Neo/Imen pose-and-recipe deposit does not yet have a DOI. Once available,
obtain the original pose file and the `methods-recipe.toml` for the exact trial
variant you want to reproduce. A staged or older run without a native recipe
cannot be replayed this way. Do not reconstruct the recipe from a spreadsheet,
the project configuration or an effective-parameters report.

1. Use the software version and source revision associated with the recipe.
   Check `code_revision` against the intended source revision recorded in
   the export's `PROVENANCE.md`. A version number alone is not a revision match.
2. Give the original pose file, without converting or re-saving it, and pass
   a new output directory under an existing parent. The library checks
   `input_sha256.pose`; other digests are provenance, not inputs reread by
   the library.
3. Compare decoded per-frame values, schema, row and column order, nulls,
   and native endpoint definitions against the retained outputs. Different
   Parquet writers or compression settings can produce different file bytes.

From the standalone source root, with the [CLI built](installation.md):

```sh
target/release/bekiper-methods run \
  --recipe methods-recipe.toml --pose pose.h5 --out rerun-cli
```

The equivalent Python call, using a separate output directory:

```python
from bekiper_methods import Recipe, run

result = run(Recipe.from_path("methods-recipe.toml"), "pose.h5", out="rerun-python")
```

Both write `augmented.parquet` (prepared pose), `behaviour.parquet`
(scored frame table), and `result.toml` (typed native summaries and assay
detail). Y-maze also writes `ymaze.toml`, the raw and scored sequence
projection. These are not the engine's inspection exports or cohort tables.

## Citation

Cite **Can H. Tartanoglu, bekiper-methods**, with the exact software version
and source revision used. Citation metadata is in the exported `CITATION.cff`;
`PROVENANCE.md` records the source and export-profile revisions. Cite the
software DOI for the specific release once it exists and cite the study deposit
separately once it is available. The full **bekiper** engine is separate:
[engine concept DOI 10.5281/zenodo.23857526](https://doi.org/10.5281/zenodo.23857526).
