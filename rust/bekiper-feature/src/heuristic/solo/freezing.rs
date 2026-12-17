use polars::prelude::*;
use serde::{Deserialize, Serialize};

use bekiper_core::inspection::HeuristicDecompositionSpec;
use bekiper_math::velocity::velocity_expr;

use crate::heuristic::Heuristic;
use crate::heuristic::{coordinate_label_from_xy, decomposition_component, diag_column_name};

// ── Freezing defaults ─────────────────────────────────────────────────────
// Canonical defaults; task layer re-exports them via `TaskParams`.

/// Rolling-window duration (s) over which cumulative displacement is summed.
pub const DEFAULT_WINDOW_SECONDS: f64 = 1.0;

/// Maximum cumulative displacement (m) within the rolling window for a
/// frame to be classified as frozen. 5 mm is the standard mouse default.
pub const DEFAULT_DISPLACEMENT_THRESHOLD: f64 = 0.005;

/// How to measure displacement over the trailing freezing window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FreezingDisplacementMode {
    #[default]
    CumulativePath,
    NetDisplacement,
}

/// Marks freezing when displacement over a trailing window is at or below
/// the configured threshold. Minimum bout duration is applied separately.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreezingHeuristic {
    /// Coordinate columns to compute displacement from (e.g. center_ear).
    pub x_col: String,
    pub y_col: String,
    /// Window size for frame-based scoring or when source timestamps are absent.
    pub window_frames: u32,
    #[serde(default = "default_window_seconds")]
    pub window_seconds: f64,
    #[serde(default)]
    pub displacement_mode: FreezingDisplacementMode,
    /// Maximum displacement (meters) within the window
    /// for the frame to be classified as frozen.
    pub displacement_threshold: f64,
}

fn default_window_seconds() -> f64 {
    DEFAULT_WINDOW_SECONDS
}

impl FreezingHeuristic {
    /// Create from physical parameters (seconds and meters).
    pub fn new(
        x_col: impl Into<String>,
        y_col: impl Into<String>,
        window_seconds: f64,
        displacement_threshold: f64,
        fps: f64,
    ) -> Self {
        Self {
            x_col: x_col.into(),
            y_col: y_col.into(),
            window_frames: (window_seconds * fps).round() as u32,
            window_seconds,
            displacement_mode: FreezingDisplacementMode::default(),
            displacement_threshold,
        }
    }

    pub fn with_displacement_mode(mut self, mode: FreezingDisplacementMode) -> Self {
        self.displacement_mode = mode;
        self
    }

    /// Convenience: default window and displacement threshold.
    pub fn default_for(x_col: impl Into<String>, y_col: impl Into<String>, fps: f64) -> Self {
        Self::new(
            x_col,
            y_col,
            DEFAULT_WINDOW_SECONDS,
            DEFAULT_DISPLACEMENT_THRESHOLD,
            fps,
        )
    }
}

impl FreezingHeuristic {
    /// Rolling sum of per-frame displacement (meters) over the window. It is the
    /// critical value of the threshold: a frame is frozen iff it is `<=` the
    /// threshold, so a threshold family shares this one column.
    pub fn rolling_displacement_expr(&self) -> Expr {
        let window = self.window_frames as usize;
        if window == 0 {
            return lit(NULL).cast(DataType::Float64);
        }
        let observed = col(&self.x_col)
            .is_finite()
            .and(col(&self.y_col).is_finite())
            .fill_null(lit(false));
        // An observed segment starts at zero distance. Missing rows still
        // invalidate every rolling window that contains them.
        let displacement = when(observed.clone())
            .then(
                when(observed.shift(lit(1)).fill_null(lit(false)))
                    .then(velocity_expr(&self.x_col, &self.y_col))
                    .otherwise(lit(0.0)),
            )
            .otherwise(lit(NULL));
        let rolling_opts = RollingOptionsFixedWindow {
            window_size: window,
            min_periods: window,
            ..Default::default()
        };
        displacement.rolling_sum(rolling_opts)
    }

    /// Displacement before thresholding; net mode may attach a computed column.
    pub fn displacement_expr(&self, lf: &mut LazyFrame, timestamps: &[f64]) -> Expr {
        match self.displacement_mode {
            FreezingDisplacementMode::CumulativePath => self.rolling_displacement_expr(),
            FreezingDisplacementMode::NetDisplacement => super::trailing_motion::trailing_motion(
                lf,
                &self.x_col,
                &self.y_col,
                self.window_seconds,
                self.window_frames as usize,
                timestamps,
                None,
            ),
        }
    }

    /// Names of the columns [`Heuristic::evaluate`] writes for the verdict.
    pub fn output_columns(&self) -> [String; 2] {
        [
            diag_column_name(self.name(), "thresholded_rolling_displacement"),
            self.name().to_string(),
        ]
    }
}

impl Heuristic for FreezingHeuristic {
    fn name(&self) -> &str {
        "freezing"
    }

    fn evaluate(&self, lf: LazyFrame) -> LazyFrame {
        self.evaluate_with_timestamps(lf, &[])
    }

    fn evaluate_with_timestamps(&self, mut lf: LazyFrame, timestamps: &[f64]) -> LazyFrame {
        let frozen = self
            .displacement_expr(&mut lf, timestamps)
            .lt_eq(lit(self.displacement_threshold))
            .fill_null(lit(false));
        let component_col = diag_column_name(self.name(), "thresholded_rolling_displacement");
        lf.with_columns([
            frozen.clone().alias(&component_col),
            frozen.alias(self.name()),
        ])
    }

    fn decomposition(&self) -> Option<HeuristicDecompositionSpec> {
        Some(HeuristicDecompositionSpec {
            heuristic_name: self.name().to_string(),
            result_column: self.name().to_string(),
            coordinate_labels: vec![coordinate_label_from_xy(&self.x_col)],
            perimeter_label: None,
            components: vec![decomposition_component(
                "thresholded_rolling_displacement",
                diag_column_name(self.name(), "thresholded_rolling_displacement"),
                vec![coordinate_label_from_xy(&self.x_col)],
                None,
            )],
            show_final_result: false,
        })
    }
}
