use bekiper_behaviour::{BehaviouralTask, TaskOverrides, TaskParams};
use bekiper_core::error::{BekiperError, Result};
use bekiper_core::types::TaskType;
use bekiper_core::video::{FpsConfig, FrameTiming};
use bekiper_pose::steps::resample::RESAMPLE_HZ_COLUMN;
use bekiper_pose::steps::timestamp::frame_timing_from_elapsed_seconds;
use polars::prelude::{DataType, LazyFrame, Schema, col};

pub use bekiper_behaviour::scoring::{ScoringOverrides, ScoringSpec};

/// Build any supported task with the resolved scoring inputs and geometry.
pub fn build_task(spec: &ScoringSpec) -> Result<Box<dyn BehaviouralTask>> {
    bekiper_behaviour::factory::build_task(
        spec.task_type,
        &spec.perimeters,
        spec.params.clone(),
        spec.object_protocol,
        spec.trial_start_perimeter.as_deref(),
        spec.overrides.as_ref().map(|o| o as &dyn TaskOverrides),
    )
}

/// Validate scoring coordinates before calling scorers that expect Float64.
pub fn validate_behaviour_columns(
    schema: &Schema,
    task_type: TaskType,
    params: &TaskParams,
) -> Result<()> {
    let mut required = vec![
        &params.centroid_coords.x,
        &params.centroid_coords.y,
        &params.nose_coords.x,
        &params.nose_coords.y,
        &params.head_coords.x,
        &params.head_coords.y,
    ];
    match task_type {
        TaskType::ObjectRecognition | TaskType::OpenField | TaskType::YMaze => {
            required.extend([&params.tail_coords.x, &params.tail_coords.y]);
        }
        TaskType::Cheeseboard => {}
    }
    required.sort();
    required.dedup();
    let missing = required
        .iter()
        .filter(|column| !schema.contains(column.as_str()))
        .map(|column| column.as_str())
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(BekiperError::Data(format!(
            "missing required column(s): {}",
            missing.join(", ")
        )));
    }
    for column in required {
        if let Some(dtype) = schema.get(column.as_str())
            && *dtype != DataType::Float64
        {
            return Err(BekiperError::Data(format!(
                "required coordinate column '{column}' must be Float64, got {dtype}"
            )));
        }
    }
    Ok(())
}

/// Prefer validated elapsed timestamps over cached timing and CFR.
pub fn resolve_behaviour_timing_and_fps(
    cached_timing: Option<&FrameTiming>,
    fps_config: &FpsConfig,
    lf: &LazyFrame,
) -> Result<(FrameTiming, f64)> {
    let fallback_fps = fallback_behaviour_fps(cached_timing, fps_config);
    let timing = timing_from_augmented_elapsed(lf, fallback_fps)?
        .or_else(|| cached_timing.cloned())
        .unwrap_or_else(|| FrameTiming::cfr(fallback_fps.unwrap_or(0.0)));
    let fps = if timing.fps.is_finite() && timing.fps > 0.0 {
        timing.fps
    } else if let Some(fps) = fallback_fps.filter(|fps| fps.is_finite() && *fps > 0.) {
        fps
    } else {
        return Err(BekiperError::Config(
            "behaviour timing requires either probed video timing, manual fps, or augmented elapsed_s"
                .into(),
        ));
    };

    Ok((timing, fps))
}

fn fallback_behaviour_fps(
    cached_timing: Option<&FrameTiming>,
    fps_config: &FpsConfig,
) -> Option<f64> {
    cached_timing
        .map(|timing| timing.fps)
        .or(match *fps_config {
            FpsConfig::Manual(fps) => Some(fps),
            FpsConfig::FromVideo => None,
        })
}

fn timing_from_augmented_elapsed(
    lf: &LazyFrame,
    fallback_fps: Option<f64>,
) -> Result<Option<FrameTiming>> {
    let schema = lf.clone().collect_schema()?;
    if !schema.iter_names().any(|name| name.as_str() == "elapsed_s") {
        return Ok(None);
    }

    let resampled = schema.contains(RESAMPLE_HZ_COLUMN);
    let mut columns = vec![col("elapsed_s")];
    if resampled {
        columns.push(col(RESAMPLE_HZ_COLUMN));
    }
    let elapsed_df = lf.clone().select(columns).collect()?;
    let elapsed = elapsed_df.column("elapsed_s")?.f64()?;
    if elapsed.is_empty()
        || elapsed.null_count() != 0
        || elapsed.into_no_null_iter().any(|t| !t.is_finite())
    {
        return Err(BekiperError::Data(
            "recorded elapsed_s must contain a finite timestamp for every evaluated row".into(),
        ));
    }
    let values = elapsed.into_no_null_iter().collect::<Vec<_>>();
    if values.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(BekiperError::Data(
            "recorded elapsed_s must be strictly increasing".into(),
        ));
    }
    if resampled {
        let rates = elapsed_df.column(RESAMPLE_HZ_COLUMN)?.f64()?;
        let fps = rates
            .get(0)
            .filter(|fps| fps.is_finite() && *fps > 0.0)
            .filter(|fps| rates.into_iter().all(|rate| rate == Some(*fps)))
            .ok_or_else(|| BekiperError::Data("invalid resampled scoring FPS".into()))?;
        return Ok(Some(FrameTiming {
            fps,
            timestamps: values,
            is_vfr: false,
        }));
    }
    Ok(frame_timing_from_elapsed_seconds(elapsed, fallback_fps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ymaze_requires_tail_but_cheeseboard_does_not() {
        let params = TaskParams::new(30.0);
        let schema = [
            &params.centroid_coords.x,
            &params.centroid_coords.y,
            &params.nose_coords.x,
            &params.nose_coords.y,
            &params.head_coords.x,
            &params.head_coords.y,
        ]
        .into_iter()
        .map(|name| (name.as_str().into(), DataType::Float64))
        .collect();
        validate_behaviour_columns(&schema, TaskType::Cheeseboard, &params).unwrap();
        let error = validate_behaviour_columns(&schema, TaskType::YMaze, &params).unwrap_err();
        assert!(
            error.to_string().contains(params.tail_coords.x.as_str()),
            "{error}"
        );
    }

    use polars::prelude::IntoLazy;

    #[test]
    fn resolve_behaviour_timing_uses_augmented_elapsed_without_video_probe() {
        let lf = polars::df! {
            "frame" => &[0i64, 1, 2],
            "elapsed_s" => &[0.0f64, 0.10, 0.24],
        }
        .unwrap()
        .lazy();

        let (timing, fps) =
            resolve_behaviour_timing_and_fps(None, &FpsConfig::FromVideo, &lf).unwrap();

        assert!((fps - (2.0 / 0.24)).abs() < 1e-9);
        assert!(timing.is_vfr);
        assert_eq!(timing.timestamps, vec![0.0, 0.10, 0.24]);
    }

    #[test]
    fn resolve_behaviour_timing_prefers_augmented_elapsed_over_cached_video_timing() {
        let timing = FrameTiming::cfr(30.0);
        let lf = polars::df! {
            "frame" => &[0i64, 1, 2],
            "elapsed_s" => &[0.0f64, 0.20, 0.40],
        }
        .unwrap()
        .lazy();

        let (timing, fps) =
            resolve_behaviour_timing_and_fps(Some(&timing), &FpsConfig::FromVideo, &lf).unwrap();

        assert!((fps - 5.0).abs() < 1e-9);
        assert!(!timing.is_vfr);
        assert_eq!(timing.timestamps, vec![0.0, 0.20, 0.40]);
    }

    #[test]
    fn resolve_behaviour_timing_falls_back_to_manual_fps_without_elapsed_column() {
        let lf = polars::df! {
            "frame" => &[0i64, 1, 2],
            "nose_x" => &[0.0f64, 1.0, 2.0],
        }
        .unwrap()
        .lazy();

        let (timing, fps) =
            resolve_behaviour_timing_and_fps(None, &FpsConfig::Manual(25.0), &lf).unwrap();

        assert!((fps - 25.0).abs() < 1e-9);
        assert!(!timing.is_vfr);
        assert!(timing.timestamps.is_empty());
    }
}
