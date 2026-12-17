use polars::prelude::*;

/// A single transformation step in the augmented data pipeline.
///
/// Each step receives a LazyFrame and returns a transformed LazyFrame.
/// Steps are composable — the pipeline chains them via `fold`.
/// Polars optimizes the entire chain as a single lazy plan before execution.
pub trait PipelineStep: Send + Sync {
    /// Human-readable name for logging / progress reporting.
    fn name(&self) -> &str;

    /// Apply this transformation to the lazy frame.
    fn apply(&self, lf: LazyFrame) -> LazyFrame;
}

/// Builder that chains `PipelineStep`s into a full augmentation pipeline.
///
/// All steps are lazy — Polars fuses them into a single optimized plan,
/// parallelizing across columns and partitions automatically.
pub struct AugmentedBuilder {
    steps: Vec<Box<dyn PipelineStep>>,
}

impl AugmentedBuilder {
    pub fn new() -> Self {
        Self { steps: Vec::new() }
    }

    /// Add a step to the pipeline. Steps execute in insertion order.
    pub fn add_step(mut self, step: impl PipelineStep + 'static) -> Self {
        self.steps.push(Box::new(step));
        self
    }

    /// Build the augmented LazyFrame by chaining all steps.
    /// Does NOT collect — returns a lazy plan for further composition.
    pub fn build(&self, raw: LazyFrame) -> LazyFrame {
        self.steps.iter().fold(raw, |lf, step| {
            tracing::debug!(step = step.name(), "applying pipeline step");
            step.apply(lf)
        })
    }

    /// Build and collect to a materialized DataFrame.
    pub fn build_and_collect(&self, raw: LazyFrame) -> bekiper_core::error::Result<DataFrame> {
        Ok(self.build(raw).collect()?)
    }

    /// Execute the same steps with producer-side snapshots and per-coordinate decisions.
    pub fn build_and_collect_traced(
        &self,
        raw: LazyFrame,
        directory: &std::path::Path,
    ) -> bekiper_core::error::Result<DataFrame> {
        std::fs::create_dir_all(directory)?;
        let mut before = raw.collect()?;
        let mut steps = Vec::new();
        for (index, step) in self.steps.iter().enumerate() {
            let after = step.apply(before.clone().lazy()).collect()?;
            let target = directory.join(format!("{index:02}"));
            record_transition(&before, &after, step.name(), &target)?;
            steps.push(serde_json::json!({"index":index,"operation":step.name(),"directory":format!("{index:02}")}));
            before = after;
        }
        std::fs::write(
            directory.join("stages.json"),
            serde_json::to_vec_pretty(&serde_json::json!({"schema_version":1,"steps":steps}))
                .map_err(|e| bekiper_core::error::BekiperError::Data(e.to_string()))?,
        )?;
        Ok(before)
    }

    /// Build and sink directly to a Parquet file (streaming, low memory).
    pub fn build_and_sink_parquet(
        &self,
        raw: LazyFrame,
        path: &std::path::Path,
    ) -> bekiper_core::error::Result<()> {
        let lf = self.build(raw);
        let mut df = lf.collect()?;
        let mut file = std::fs::File::create(path)?;
        ParquetWriter::new(&mut file).finish(&mut df)?;
        Ok(())
    }
}

/// Record the operative stage, not an inference from the final augmented output.
pub fn record_transition(
    before: &DataFrame,
    after: &DataFrame,
    operation: &str,
    directory: &std::path::Path,
) -> bekiper_core::error::Result<()> {
    use std::collections::{BTreeMap, BTreeSet};
    std::fs::create_dir_all(directory)?;
    for (name, df) in [("input", before), ("output", after)] {
        let mut df = df.clone();
        ParquetWriter::new(std::fs::File::create(
            directory.join(format!("{name}.parquet")),
        )?)
        .finish(&mut df)?;
    }
    let positions = |df: &DataFrame| -> bekiper_core::error::Result<BTreeMap<i64, usize>> {
        let frame = df.column("frame")?.cast(&DataType::Int64)?;
        let mut values = BTreeMap::new();
        for (index, value) in frame.i64()?.into_iter().enumerate() {
            let value = value.ok_or_else(|| {
                bekiper_core::error::BekiperError::Data(
                    "trace requires non-null original frame indices".into(),
                )
            })?;
            if values.insert(value, index).is_some() {
                return Err(bekiper_core::error::BekiperError::Data(
                    "ambiguous source frames in trace".into(),
                ));
            }
        }
        Ok(values)
    };
    let left = positions(before)?;
    let right = positions(after)?;
    let frames: BTreeSet<_> = left.keys().chain(right.keys()).copied().collect();
    let columns: BTreeSet<_> = before
        .get_column_names()
        .into_iter()
        .chain(after.get_column_names())
        .map(|n| n.to_string())
        .filter(|n| n.ends_with("_x") || n.ends_with("_y"))
        .collect();
    let mut source_frames = Vec::new();
    let mut names = Vec::new();
    let mut input = Vec::new();
    let mut output = Vec::new();
    let mut input_valid = Vec::new();
    let mut output_valid = Vec::new();
    let mut decisions = Vec::new();
    let mut previous = Vec::new();
    let mut following = Vec::new();
    for name in columns {
        let a = before.column(&name).ok().and_then(|s| s.f64().ok());
        let b = after.column(&name).ok().and_then(|s| s.f64().ok());
        let anchors: BTreeSet<i64> = left
            .iter()
            .filter_map(|(frame, index)| {
                a.and_then(|s| s.get(*index))
                    .filter(|v| v.is_finite())
                    .map(|_| *frame)
            })
            .collect();
        for frame in &frames {
            let av = left.get(frame).and_then(|i| a.and_then(|s| s.get(*i)));
            let bv = right.get(frame).and_then(|i| b.and_then(|s| s.get(*i)));
            let va = av.is_some_and(f64::is_finite);
            let vb = bv.is_some_and(f64::is_finite);
            let decision = if !right.contains_key(frame) {
                "dropped_frame"
            } else if a.is_none() {
                "derived_coordinate"
            } else if va && !vb {
                "masked_by_operation"
            } else if !va && vb {
                "state_estimated_by_operation"
            } else if av == bv || (!va && !vb) {
                "unchanged"
            } else {
                "value_changed_by_operation"
            };
            source_frames.push(*frame);
            names.push(name.clone());
            input.push(av);
            output.push(bv);
            input_valid.push(va);
            output_valid.push(vb);
            decisions.push(decision);
            previous.push(anchors.range(..*frame).next_back().copied());
            following.push(
                anchors
                    .range((
                        std::ops::Bound::Excluded(*frame),
                        std::ops::Bound::Unbounded,
                    ))
                    .next()
                    .copied(),
            );
        }
    }
    let mut ledger = df! {"source_frame"=>source_frames,"coordinate"=>names,"input_value"=>input,"output_value"=>output,"input_valid"=>input_valid,"output_valid"=>output_valid,"decision"=>decisions,"previous_observed_frame"=>previous,"next_observed_frame"=>following}?;
    ParquetWriter::new(std::fs::File::create(directory.join("decisions.parquet"))?)
        .finish(&mut ledger)?;
    std::fs::write(directory.join("operation.json"),serde_json::to_vec_pretty(&serde_json::json!({"schema_version":1,"operation":operation,"input_rows":before.height(),"output_rows":after.height(),"decision_rows":ledger.height(),"anchors":"nearest finite input observations; context for state estimators, not claimed linear-interpolation weights"})).map_err(|e|bekiper_core::error::BekiperError::Data(e.to_string()))?)?;
    Ok(())
}

impl Default for AugmentedBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod trace_tests {
    use super::*;
    #[test]
    fn traces_actual_masking_with_original_frame_indices() {
        let dir = std::env::temp_dir().join(format!("bekiper-trace-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let raw=df!{"frame"=>[10i64,11,12],"nose_x"=>[1.,2.,3.],"nose_y"=>[2.,3.,4.],"nose_likelihood"=>[0.99,0.1,0.99]}.unwrap();
        let pipeline =
            AugmentedBuilder::new().add_step(crate::steps::likelihood::LikelihoodFilter::new(
                0.8,
                vec!["nose_likelihood".into()],
                vec!["nose_x".into(), "nose_y".into()],
            ));
        let normal = pipeline.build_and_collect(raw.clone().lazy()).unwrap();
        let traced = pipeline.build_and_collect_traced(raw.lazy(), &dir).unwrap();
        assert!(normal.equals_missing(&traced));
        let ledger =
            ParquetReader::new(std::fs::File::open(dir.join("00/decisions.parquet")).unwrap())
                .finish()
                .unwrap();
        assert_eq!(ledger.height(), 6);
        assert_eq!(
            ledger.column("output_valid").unwrap().bool().unwrap().sum(),
            Some(4)
        );
        assert_eq!(
            ledger.column("source_frame").unwrap().i64().unwrap().min(),
            Some(10)
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
