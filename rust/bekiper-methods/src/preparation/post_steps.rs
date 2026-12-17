/// Per-row receipt for the smoother selected and run by preparation.
pub const SMOOTHING_APPLIED_COLUMN: &str = "__bk_smoothing_applied";

struct ScoringSmoother {
    smoother: Box<dyn PipelineStep>,
    applied: &'static str,
    observed_pairs: Vec<(String, String)>,
}

impl PipelineStep for ScoringSmoother {
    fn name(&self) -> &str {
        self.smoother.name()
    }

    fn apply(&self, mut lf: LazyFrame) -> LazyFrame {
        let masks = (0..self.observed_pairs.len())
            .map(|i| format!("__bk_resample_observed_{i}"))
            .collect::<Vec<_>>();
        if !masks.is_empty() {
            lf = lf.with_columns(
                self.observed_pairs
                    .iter()
                    .zip(&masks)
                    .map(|((x, y), mask)| col(x).is_finite().and(col(y).is_finite()).alias(mask))
                    .collect::<Vec<_>>(),
            );
        }
        lf = self.smoother.apply(lf);
        if !masks.is_empty() {
            lf = lf
                .with_columns(
                    self.observed_pairs
                        .iter()
                        .zip(&masks)
                        .flat_map(|((x, y), mask)| {
                            [x, y].map(|axis| {
                                when(col(mask))
                                    .then(col(axis))
                                    .otherwise(lit(NULL))
                                    .alias(axis)
                            })
                        })
                        .collect::<Vec<_>>(),
                )
                .drop(cols(masks));
        }
        lf.with_column(lit(self.applied).alias(SMOOTHING_APPLIED_COLUMN))
    }
}

fn build_post_augment_pipeline(
    x_cols: &[String],
    y_cols: &[String],
    spec: &PreparationSpec,
) -> AugmentedBuilder {
    let builder = AugmentedBuilder::new().add_step(
        HighVelocityFilter {
            max_velocity: spec.max_velocity,
            x_columns: x_cols.to_vec(),
            y_columns: y_cols.to_vec(),
            max_iterations: spec.high_velocity_iterations,
            sigma_threshold: spec.displacement_sigma_threshold,
        }
        .with_max_jump_px_per_second(spec.max_jump_px_per_second, Some(spec.crop_fps)),
    );

    let kalman_columns = || {
        x_cols
            .iter()
            .zip(y_cols.iter())
            .map(|(x_col, y_col)| {
                let label = x_col
                    .strip_suffix("_x")
                    .unwrap_or(x_col.as_str())
                    .to_string();
                KalmanSmootherColumns {
                    likelihood_col: Some(format!("{label}_likelihood")),
                    label,
                    x_col: x_col.clone(),
                    y_col: y_col.clone(),
                }
            })
            .collect()
    };

    let (smoother, applied): (Box<dyn PipelineStep>, _) = if let Some(repair) = &spec.skeleton {
        (
            Box::new(SkeletonKinematicSmoother {
                skeleton: repair.skeleton.clone(),
                columns: kalman_columns(),
                process_noise: spec.kalman_process_noise,
                measurement_noise: spec.kalman_measurement_noise,
                min_likelihood: spec.kalman_min_likelihood,
                max_gap_frames: spec.kalman_max_gap_frames,
                constraint_iterations: 2,
                constraint_strength: 0.75,
            }),
            "skeleton_kinematic_smoother",
        )
    } else {
        match spec.use_kalman {
            false => (
                Box::new(MedianSmoother {
                    window_size: spec.smoothing_window,
                    columns: x_cols.iter().chain(y_cols.iter()).cloned().collect(),
                }),
                "median",
            ),
            true => (
                Box::new(ConfidenceKalmanSmoother {
                    columns: kalman_columns(),
                    process_noise: spec.kalman_process_noise,
                    measurement_noise: spec.kalman_measurement_noise,
                    min_likelihood: spec.kalman_min_likelihood,
                    max_gap_frames: spec.kalman_max_gap_frames,
                }),
                "confidence_kalman",
            ),
        }
    };

    builder
        .add_step(ScoringSmoother {
            smoother,
            applied,
            observed_pairs: if spec.resample_hz.is_some() {
                x_cols.iter().cloned().zip(y_cols.iter().cloned()).collect()
            } else {
                Vec::new()
            },
        })
        .add_step(CoordinateTransform {
            meters_per_pixel: spec.meters_per_pixel,
            meters_per_pixel_y: spec.meters_per_pixel_y,
            invert_y: spec.invert_y_source_height.is_some(),
            y_height: spec.invert_y_source_height.unwrap_or(0) as f64,
            x_columns: x_cols.to_vec(),
            y_columns: y_cols.to_vec(),
        })
}
