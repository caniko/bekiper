use std::collections::{BTreeSet, HashMap};

use bekiper_core::error::{BekiperError, Result};
use bekiper_core::inspection::PerimeterSpec;
use bekiper_core::types::{CoordinateColumns, MidpointGroup};
use bekiper_perimeter::object_shape::ObjectShape;
use bekiper_pose::pipeline::{AugmentedBuilder, PipelineStep};
use bekiper_pose::steps::confinement::ConfinementNuller;
use bekiper_pose::steps::crop::TemporalCrop;
use bekiper_pose::steps::likelihood::{LikelihoodFilter, LikelihoodTrimmer};
use bekiper_pose::steps::midpoint::MidpointComputer;
use bekiper_pose::steps::resample::TrajectoryResampler;
use bekiper_pose::steps::skeleton::{
    FittedSkeletonRepair, FrameSkeletonViolations, SkeletonRepairStep, SkeletonViolationEvaluation,
};
use bekiper_pose::steps::smoothing::{
    ConfidenceKalmanSmoother, KalmanSmootherColumns, MedianSmoother, SkeletonKinematicSmoother,
};
use bekiper_pose::steps::transform::CoordinateTransform;
use bekiper_pose::steps::velocity::HighVelocityFilter;
use polars::prelude::{Column, DataFrame, IntoLazy, LazyFrame, NULL, col, cols, lit, when};
use serde::{Deserialize, Serialize};

/// Resolved inputs for the pose preparation pipeline, in source label order.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparationSpec {
    pub labels: Vec<String>,
    pub midpoint_groups: Vec<MidpointGroup>,
    pub crop_fps: f64,
    pub crop_start_seconds: f64,
    pub crop_end_seconds: f64,
    pub target_trial_length_seconds: f64,
    pub likelihood_threshold: f64,
    pub likelihood_trim: bool,
    #[serde(with = "crate::recipe::explicit_option")]
    pub pixel_arena: Option<ObjectShape>,
    #[serde(with = "crate::recipe::explicit_option")]
    pub skeleton: Option<SkeletonRepairStep>,
    /// Invoke the supplied engine hook before interpolation of flagged points.
    pub redetect: bool,
    pub max_velocity: f64,
    /// Optional time-based jump limit; otherwise `max_velocity` is pixels/frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_jump_px_per_second: Option<f64>,
    /// Optional uniform scoring rate; source frame keys are retained for inspection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resample_hz: Option<f64>,
    pub high_velocity_iterations: u32,
    pub displacement_sigma_threshold: f64,
    /// Use confidence Kalman instead of median when no skeleton resolves.
    pub use_kalman: bool,
    pub smoothing_window: usize,
    pub kalman_process_noise: f64,
    pub kalman_measurement_noise: f64,
    pub kalman_min_likelihood: f64,
    pub kalman_max_gap_frames: usize,
    pub meters_per_pixel: f64,
    #[serde(with = "crate::recipe::explicit_option")]
    pub meters_per_pixel_y: Option<f64>,
    #[serde(with = "crate::recipe::explicit_option")]
    pub invert_y_source_height: Option<u32>,
    #[serde(with = "crate::recipe::explicit_option")]
    pub snout_direction: Option<SnoutDirectionStep>,
    pub ear_directions: bool,
}

include!("preparation/directions.rs");
include!("preparation/midpoints.rs");
include!("preparation/plan.rs");
include!("preparation/apply.rs");
include!("preparation/post_steps.rs");
