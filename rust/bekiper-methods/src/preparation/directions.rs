/// Compute `snout_dx`/`snout_dy` = `nose - head` (head direction vector) from the
/// configured `nose_coords`/`head_coords`; defaults are the `nose`/`center_ear` labels.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnoutDirectionStep {
    pub nose: bekiper_core::types::CoordinateColumns,
    pub head: bekiper_core::types::CoordinateColumns,
}

impl Default for SnoutDirectionStep {
    fn default() -> Self {
        use bekiper_core::types::CoordinateColumns as C;
        Self {
            nose: C::new("nose_x", "nose_y"),
            head: C::new("center_ear_x", "center_ear_y"),
        }
    }
}

impl bekiper_pose::pipeline::PipelineStep for SnoutDirectionStep {
    fn name(&self) -> &str {
        "snout_direction"
    }
    fn apply(&self, lf: polars::prelude::LazyFrame) -> polars::prelude::LazyFrame {
        use polars::prelude::*;
        lf.with_columns([
            (col(&*self.nose.x) - col(&*self.head.x)).alias("snout_dx"),
            (col(&*self.nose.y) - col(&*self.head.y)).alias("snout_dy"),
        ])
    }
}

/// Compute `left_ear_dx`/`left_ear_dy` and `right_ear_dx`/`right_ear_dy`
/// as direction vectors from `center_ear` through each ear. Needed by
/// `WhiskerHeuristic` for ray-based whisker interaction detection.
struct EarDirectionStep;

impl bekiper_pose::pipeline::PipelineStep for EarDirectionStep {
    fn name(&self) -> &str {
        "ear_direction"
    }
    fn apply(&self, lf: polars::prelude::LazyFrame) -> polars::prelude::LazyFrame {
        use polars::prelude::*;
        lf.with_columns([
            (col("left_ear_x") - col("center_ear_x")).alias("left_ear_dx"),
            (col("left_ear_y") - col("center_ear_y")).alias("left_ear_dy"),
            (col("right_ear_x") - col("center_ear_x")).alias("right_ear_dx"),
            (col("right_ear_y") - col("center_ear_y")).alias("right_ear_dy"),
        ])
    }
}

/// Resolve the direction steps against the labels available after midpoint expansion.
pub fn resolve_directions(
    available_labels: &[String],
    nose_coords: Option<&CoordinateColumns>,
    head_coords: Option<&CoordinateColumns>,
) -> Result<(Option<SnoutDirectionStep>, bool)> {
    let (x_cols, y_cols, _) = label_columns(available_labels);
    // Directions must use the same smoothed metric-space positions and axis
    // transform as their origins. This applies to recorded and virtual heads.
    let has = |label: &str| available_labels.iter().any(|candidate| candidate == label);
    let snout = if has("center_ear") && has("nose") {
        let mut step = SnoutDirectionStep::default();
        let known = |c: &bekiper_core::types::CoordinateColumns| {
            x_cols.contains(&c.x) && y_cols.contains(&c.y)
        };
        for (configured, slot, name) in [
            (nose_coords, &mut step.nose, "nose_coords"),
            (head_coords, &mut step.head, "head_coords"),
        ] {
            if let Some(columns) = configured {
                if !known(columns) {
                    return Err(BekiperError::Config(format!(
                        "task_params.{name} ({}, {}) are not augmented position columns; \
                             snout_dx/snout_dy cannot be derived from them",
                        columns.x, columns.y
                    )));
                }
                *slot = columns.clone();
            }
        }
        Some(step)
    } else {
        None
    };
    Ok((
        snout,
        has("center_ear") && has("left_ear") && has("right_ear"),
    ))
}

#[cfg(test)]
mod direction_tests {
    use super::*;
    use bekiper_pose::pipeline::PipelineStep;

    #[test]
    fn direction_step_names() {
        assert_eq!(SnoutDirectionStep::default().name(), "snout_direction");
        assert_eq!(EarDirectionStep.name(), "ear_direction");
    }
}
