use polars::prelude::*;

use bekiper_pose::pipeline::{AugmentedBuilder, PipelineStep};

struct AddOneStep;

impl PipelineStep for AddOneStep {
    fn name(&self) -> &str {
        "add_one"
    }

    fn apply(&self, lf: LazyFrame) -> LazyFrame {
        lf.with_column((col("x") + lit(1.0)).alias("x"))
    }
}

struct DoubleStep;

impl PipelineStep for DoubleStep {
    fn name(&self) -> &str {
        "double"
    }

    fn apply(&self, lf: LazyFrame) -> LazyFrame {
        lf.with_column((col("x") * lit(2.0)).alias("x"))
    }
}

#[test]
fn builder_empty_passthrough() {
    let builder = AugmentedBuilder::new();
    let df = df! { "x" => &[1.0, 2.0, 3.0] }.unwrap();
    let result = builder.build_and_collect(df.lazy()).unwrap();
    let x = result.column("x").unwrap().f64().unwrap();
    assert!((x.get(0).unwrap() - 1.0).abs() < 1e-10);
}

#[test]
fn builder_single_step() {
    let builder = AugmentedBuilder::new().add_step(AddOneStep);
    let df = df! { "x" => &[1.0, 2.0] }.unwrap();
    let result = builder.build_and_collect(df.lazy()).unwrap();
    let x = result.column("x").unwrap().f64().unwrap();
    assert!((x.get(0).unwrap() - 2.0).abs() < 1e-10);
    assert!((x.get(1).unwrap() - 3.0).abs() < 1e-10);
}

#[test]
fn builder_chained_steps() {
    let builder = AugmentedBuilder::new()
        .add_step(AddOneStep)
        .add_step(DoubleStep);
    let df = df! { "x" => &[1.0] }.unwrap();
    let result = builder.build_and_collect(df.lazy()).unwrap();
    let x = result.column("x").unwrap().f64().unwrap();
    // (1 + 1) * 2 = 4
    assert!((x.get(0).unwrap() - 4.0).abs() < 1e-10);
}

#[test]
fn builder_lazy_returns_lazyframe() {
    let builder = AugmentedBuilder::new().add_step(AddOneStep);
    let df = df! { "x" => &[5.0] }.unwrap();
    let lf = builder.build(df.lazy());
    let result = lf.collect().unwrap();
    let x = result.column("x").unwrap().f64().unwrap();
    assert!((x.get(0).unwrap() - 6.0).abs() < 1e-10);
}

#[test]
fn builder_sink_parquet() {
    let builder = AugmentedBuilder::new().add_step(AddOneStep);
    let df = df! { "x" => &[10.0, 20.0] }.unwrap();

    let tmp = std::env::temp_dir().join("bekiper_test_sink.parquet");
    builder.build_and_sink_parquet(df.lazy(), &tmp).unwrap();

    // Read back
    assert!(tmp.exists());
    std::fs::remove_file(&tmp).ok();
}

#[test]
fn builder_default() {
    let _builder = AugmentedBuilder::default();
}

fn trace_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("bekiper_trace_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn traced_build_records_each_step_and_reports_unwritable_outputs() {
    let df = || df! { "frame" => &[0i64, 1], "x" => &[1.0, 2.0] }.unwrap();
    let builder = AugmentedBuilder::new().add_step(AddOneStep);

    let dir = trace_dir("ok");
    builder.build_and_collect_traced(df().lazy(), &dir).unwrap();
    assert!(dir.join("00/decisions.parquet").is_file());
    assert!(dir.join("stages.json").is_file());

    // The stage index cannot be written over a directory.
    let blocked = trace_dir("stages");
    std::fs::create_dir(blocked.join("stages.json")).unwrap();
    assert!(
        builder
            .build_and_collect_traced(df().lazy(), &blocked)
            .is_err()
    );

    // A snapshot file cannot be created over a directory.
    let blocked = trace_dir("snapshot");
    std::fs::create_dir_all(blocked.join("00/input.parquet")).unwrap();
    assert!(
        builder
            .build_and_collect_traced(df().lazy(), &blocked)
            .is_err()
    );
}

#[test]
fn trace_requires_unambiguous_original_frame_indices() {
    use bekiper_pose::pipeline::record_transition;
    let good = df! { "frame" => &[0i64, 1] }.unwrap();
    let error = |frames: DataFrame| {
        record_transition(&frames, &good, "op", &trace_dir("frames"))
            .unwrap_err()
            .to_string()
    };
    let missing = df! { "frame" => &[Some(0i64), None] }.unwrap();
    assert!(error(missing).contains("non-null original frame indices"));
    let repeated = df! { "frame" => &[3i64, 3] }.unwrap();
    assert!(error(repeated).contains("ambiguous source frames"));
}
