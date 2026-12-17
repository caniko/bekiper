/// Run the resolved preparation without requesting video-based redetection.
pub fn apply_augmentation(raw: LazyFrame, spec: &PreparationSpec) -> Result<LazyFrame> {
    if spec.redetect && spec.skeleton.is_some() {
        tracing::warn!("redetection requested but no redetection hook was supplied");
    }
    apply_augmentation_with(raw, spec, None, |_, _, _, _, _| Ok(()))
}

/// Run the resolved preparation with an engine-supplied redetection hook and
/// optional pose transition trace. The engine owns the trace root and ledger.
pub fn apply_augmentation_with<F>(
    raw_lf: LazyFrame,
    spec: &PreparationSpec,
    trace: Option<&std::path::Path>,
    mut redetect: F,
) -> Result<LazyFrame>
where
    F: FnMut(
        &FittedSkeletonRepair,
        &[FrameSkeletonViolations],
        &mut DataFrame,
        &mut SkeletonViolationEvaluation,
        &mut BTreeSet<usize>,
    ) -> Result<()>,
{
    use bekiper_pose::pipeline::record_transition;

    let (pre, post, resample) = augmentation_plan(spec)?;
    let raw_lf = if resample.is_some() {
        let mut source = raw_lf.collect()?;
        // Keep the pose-table frame schema used by skeleton diagnostics.
        let keys = crate::frame_keys::source_frame_indices(&source)?
            .into_iter()
            .map(i64::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| BekiperError::Data("source frame key exceeds Int64 range".into()))?;
        if source.column("elapsed_s").is_err() {
            if !spec.crop_fps.is_finite() || spec.crop_fps <= 0.0 {
                return Err(BekiperError::Config(
                    "pipeline.resample_hz requires source timestamps or positive FPS".into(),
                ));
            }
            let times = keys
                .iter()
                .map(|&key| key as f64 / spec.crop_fps)
                .collect::<Vec<_>>();
            source.with_column(Column::new("elapsed_s".into(), times))?;
        }
        source.with_column(Column::new("frame".into(), keys))?;
        source.lazy()
    } else {
        raw_lf
    };
    let finish = |lf| {
        let mut augmented = match trace {
            Some(trace) => post
                .build_and_collect_traced(lf, &trace.join("post"))?
                .lazy(),
            None => post.build(lf),
        };
        if let Some(resample) = resample {
            let source = augmented.collect()?;
            let before = trace.map(|_| source.clone());
            let mut after = resample.resample(source)?;
            let directions = add_directions(AugmentedBuilder::new(), spec);
            if let Some((trace, mut before)) = trace.zip(before) {
                // Resampling is not one-to-one in video frame keys. Preserve both
                // clocks in the snapshots instead of writing a frame-keyed ledger.
                let root = trace.join("resample");
                std::fs::create_dir_all(&root)?;
                bekiper_pose::io::write_parquet(&mut before, &root.join("input.parquet"))?;
                bekiper_pose::io::write_parquet(&mut after, &root.join("output.parquet"))?;
            }
            augmented = directions.build(after.lazy());
        }
        Ok(augmented)
    };
    if let Some(repair_step) = &spec.skeleton {
        let prepared_df = match trace {
            Some(trace) => pre.build_and_collect_traced(raw_lf, &trace.join("pre"))?,
            None => pre.build_and_collect(raw_lf)?,
        };
        let fitted = repair_step.fit(&prepared_df)?;
        let initial_eval = fitted.evaluate(&prepared_df)?;
        let requests = initial_eval.flagged_rows(&prepared_df)?;
        let mut final_eval = initial_eval.clone();
        let mut redetected_rows = BTreeSet::new();
        let mut repaired_df = if let Some(trace) = trace {
            let masked = fitted.apply(prepared_df.clone(), &initial_eval, &BTreeSet::new())?;
            record_transition(
                &prepared_df,
                &masked,
                "skeleton_initial_mask",
                &trace.join("skeleton_initial"),
            )?;
            masked
        } else {
            fitted.apply(prepared_df, &initial_eval, &BTreeSet::new())?
        };

        if spec.redetect && !requests.is_empty() {
            let before = trace.map(|_| repaired_df.clone());
            redetect(
                &fitted,
                &requests,
                &mut repaired_df,
                &mut final_eval,
                &mut redetected_rows,
            )?;
            if let Some((trace, before)) = trace.zip(before) {
                record_transition(
                    &before,
                    &repaired_df,
                    "model_redetection",
                    &trace.join("redetection"),
                )?;
            }
        }

        let final_df = if let Some(trace) = trace {
            let constrained = fitted.apply(repaired_df.clone(), &final_eval, &redetected_rows)?;
            record_transition(
                &repaired_df,
                &constrained,
                "skeleton_final_constraints",
                &trace.join("skeleton_final"),
            )?;
            constrained
        } else {
            fitted.apply(repaired_df, &final_eval, &redetected_rows)?
        };
        finish(final_df.lazy())
    } else if let Some(trace) = trace {
        finish(
            pre.build_and_collect_traced(raw_lf, &trace.join("pre"))?
                .lazy(),
        )
    } else {
        finish(pre.build(raw_lf))
    }
}
