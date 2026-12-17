//! Versioned, resolved inputs for a single analysis variant.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use bekiper_behaviour::TaskParams;
use bekiper_core::error::{BekiperError, Result};
use bekiper_core::inspection::PerimeterSpec;
use bekiper_core::types::{CoordinateColumns, ObjectRecognitionProtocol, TaskType};
use bekiper_core::video::FrameTiming;
use bekiper_feature::heuristic::solo::freezing::FreezingDisplacementMode;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::preparation::PreparationSpec;
use crate::scoring::{ScoringOverrides, ScoringSpec};
pub(crate) mod explicit_option;
mod strict_overrides;

pub const FORMAT_VERSION: u32 = 1;
pub const FILE_NAME: &str = "methods-recipe.toml";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub format_version: u32,
    pub code_revision: String,
    #[serde(with = "explicit_option")]
    pub code_dirty: Option<bool>,
    pub input_sha256: InputDigests,
    #[serde(with = "explicit_option")]
    pub crop_offset: Option<CropOffset>,
    /// Explicit source-indexed timestamps; absent means preserve the pose file's own clock, if any.
    #[serde(with = "explicit_option")]
    pub source_clock: Option<Vec<f64>>,
    pub scoring_timing: ScoringTiming,
    pub pixel_perimeters: Vec<PerimeterSpec>,
    pub meters_per_pixel: f64,
    pub meters_per_pixel_y: f64,
    #[serde(with = "explicit_option")]
    pub source_height: Option<u32>,
    pub preparation: PreparationSpec,
    #[serde(with = "StrictScoringSpec")]
    pub scoring: ScoringSpec,
    /// Keep native dwell provenance without falling back to a build default on replay.
    pub ymaze_policy_was_explicit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputDigests {
    pub pose: String,
    /// Provenance for other inputs used by the engine; they are never reread on rerun.
    pub other: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CropOffset {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoringTiming {
    #[serde(with = "explicit_option")]
    pub cached: Option<RecordedTiming>,
    #[serde(with = "explicit_option")]
    pub manual_fps: Option<f64>,
}

/// Unlike the engine config's `FrameTiming`, an empty timestamp list must be recorded.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedTiming {
    pub fps: f64,
    pub timestamps: Vec<f64>,
    pub is_vfr: bool,
}

impl From<FrameTiming> for RecordedTiming {
    fn from(value: FrameTiming) -> Self {
        let FrameTiming {
            fps,
            timestamps,
            is_vfr,
        } = value;
        Self {
            fps,
            timestamps,
            is_vfr,
        }
    }
}

impl From<RecordedTiming> for FrameTiming {
    fn from(value: RecordedTiming) -> Self {
        let RecordedTiming {
            fps,
            timestamps,
            is_vfr,
        } = value;
        Self {
            fps,
            timestamps,
            is_vfr,
        }
    }
}

impl Recipe {
    pub fn from_toml(text: &str) -> Result<Self> {
        let recipe: Self = toml::from_str(text).map_err(config_error)?;
        recipe.validate()?;
        // Some shared config/geometry types accept unknown keys or fill defaults.
        // Require the same shape as their typed serialization, even inside arrays and tables.
        let provided: toml::Value = toml::from_str(text).map_err(config_error)?;
        let resolved = toml::Value::try_from(&recipe).map_err(config_error)?;
        require_fields(&provided, &resolved, "recipe")?;
        Ok(recipe)
    }

    pub fn to_toml(&self) -> Result<String> {
        self.validate()?;
        toml::to_string_pretty(self).map_err(config_error)
    }

    pub fn validate(&self) -> Result<()> {
        if self.format_version != FORMAT_VERSION {
            return Err(config_error(format!(
                "unsupported format version {}",
                self.format_version
            )));
        }
        if self.preparation.redetect {
            return Err(config_error("keypoint redetection requires the engine"));
        }
        if !supports_task(self.scoring.task_type) {
            return Err(config_error("only OFT, NORT and Y-maze are supported"));
        }
        if self.scoring.task_type == TaskType::ObjectRecognition
            && !self
                .scoring
                .object_protocol
                .is_some_and(supports_object_protocol)
        {
            return Err(config_error(
                "object recognition recipes require a resolved NORT training or novelty protocol",
            ));
        }
        let params = &self.scoring.params;
        for (name, value) in [
            (
                "params.rearing_speed_window_seconds",
                params.rearing_speed_window_seconds,
            ),
            (
                "params.grooming_speed_window_seconds",
                params.grooming_speed_window_seconds,
            ),
            (
                "preparation.max_jump_px_per_second",
                self.preparation.max_jump_px_per_second,
            ),
            ("preparation.resample_hz", self.preparation.resample_hz),
        ] {
            if value.is_some_and(|value| !value.is_finite() || value <= 0.0) {
                return Err(config_error(format!("{name} must be finite and positive")));
            }
        }
        for (name, value) in [
            ("freezing_window_seconds", params.freezing_window_seconds),
            (
                "freezing_displacement_threshold",
                params.freezing_displacement_threshold,
            ),
            ("min_dwell_seconds", params.min_dwell_seconds),
            ("oft_window_seconds", params.oft_window_seconds),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(config_error(format!(
                    "params.{name} must be finite and nonnegative"
                )));
            }
        }
        for (name, fps) in [
            ("params.fps", Some(params.fps)),
            ("scoring_timing.manual_fps", self.scoring_timing.manual_fps),
            (
                "scoring_timing.cached.fps",
                self.scoring_timing.cached.as_ref().map(|t| t.fps),
            ),
        ] {
            if fps.is_some_and(|v| !v.is_finite() || v <= 0.0 || !v.recip().is_finite()) {
                return Err(config_error(format!(
                    "{name} must specify a finite, positive frame rate and period"
                )));
            }
        }
        if !(0.0..=0.5).contains(&params.peripheral_band_fraction) {
            return Err(config_error(
                "params.peripheral_band_fraction must be in [0, 0.5]",
            ));
        }
        let (mpp, mpp_y) = (self.meters_per_pixel, self.meters_per_pixel_y);
        if !(mpp.is_finite() && mpp > 0.0 && mpp_y.is_finite() && mpp_y > 0.0) {
            return Err(config_error(
                "meters_per_pixel and meters_per_pixel_y must be finite and positive",
            ));
        }
        let prep = &self.preparation;
        if mpp != prep.meters_per_pixel || mpp_y != prep.meters_per_pixel_y.unwrap_or(mpp) {
            return Err(config_error("scales do not match preparation"));
        }
        if self.source_height != prep.invert_y_source_height {
            return Err(config_error("source height does not match preparation"));
        }
        if crate::ingest::metric_perimeters(
            &self.pixel_perimeters,
            mpp,
            mpp_y,
            self.source_height.map(f64::from),
        ) != self.scoring.perimeters
        {
            return Err(config_error(
                "pixel perimeters do not yield the scoring perimeters",
            ));
        }
        if prep.pixel_arena != crate::preparation::find_arena_shape(&self.pixel_perimeters) {
            return Err(config_error("pixel arena does not match preparation"));
        }
        strict_overrides::validate_effective(&self.scoring).map_err(config_error)?;
        Ok(())
    }
}

pub fn supports_task(task: TaskType) -> bool {
    matches!(
        task,
        TaskType::OpenField | TaskType::ObjectRecognition | TaskType::YMaze
    )
}

pub fn supports_object_protocol(protocol: ObjectRecognitionProtocol) -> bool {
    matches!(
        protocol,
        ObjectRecognitionProtocol::NortTraining | ObjectRecognitionProtocol::NortNovelty
    )
}

pub fn sha256(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

fn config_error(error: impl std::fmt::Display) -> BekiperError {
    BekiperError::Config(format!("methods recipe: {error}"))
}

fn require_fields(given: &toml::Value, resolved: &toml::Value, path: &str) -> Result<()> {
    match (given, resolved) {
        (toml::Value::Table(given), toml::Value::Table(resolved)) => {
            for (key, expected) in resolved {
                let field = format!("{path}.{key}");
                let actual = given
                    .get(key)
                    .ok_or_else(|| config_error(format!("missing field {field}")))?;
                require_fields(actual, expected, &field)?;
            }
            if let Some(extra) = given.keys().find(|key| !resolved.contains_key(*key)) {
                return Err(config_error(format!("unknown field {path}.{extra}")));
            }
        }
        (toml::Value::Array(given), toml::Value::Array(resolved)) => {
            for (index, (given, resolved)) in given.iter().zip(resolved).enumerate() {
                require_fields(given, resolved, &format!("{path}[{index}]"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ScoringSpec", deny_unknown_fields)]
struct StrictScoringSpec {
    task_type: TaskType,
    perimeters: Vec<PerimeterSpec>,
    #[serde(with = "StrictTaskParams")]
    params: TaskParams,
    #[serde(with = "strict_overrides")]
    overrides: Option<ScoringOverrides>,
    #[serde(with = "explicit_option")]
    object_protocol: Option<ObjectRecognitionProtocol>,
    #[serde(with = "explicit_option")]
    trial_start_perimeter: Option<String>,
}

// Do not use the ordinary input-config deserializer, which defaults OFT's window.
#[derive(Serialize, Deserialize)]
#[serde(remote = "TaskParams", deny_unknown_fields)]
struct StrictTaskParams {
    fps: f64,
    freezing_window_seconds: f64,
    freezing_displacement_threshold: f64,
    #[serde(default, skip_serializing_if = "is_cumulative_path")]
    freezing_displacement_mode: FreezingDisplacementMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rearing_speed_window_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    grooming_speed_window_seconds: Option<f64>,
    min_dwell_seconds: f64,
    oft_window_seconds: f64,
    centroid_coords: CoordinateColumns,
    nose_coords: CoordinateColumns,
    head_coords: CoordinateColumns,
    tail_coords: CoordinateColumns,
    peripheral_band_fraction: f64,
}

fn is_cumulative_path(mode: &FreezingDisplacementMode) -> bool {
    *mode == FreezingDisplacementMode::CumulativePath
}
