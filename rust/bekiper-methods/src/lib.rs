//! Native pose preparation and behavioural scoring, without a video or inference runtime.

pub mod export;
pub mod frame_keys;
pub mod ingest;
pub mod preparation;
pub mod recipe;
pub mod scoring;

use std::path::Path;

use bekiper_core::error::{BekiperError, Result};
use bekiper_core::video::{FpsConfig, FrameTiming};
use bekiper_feature::tolerance::BoutTiming;
use polars::prelude::IntoLazy;

use crate::export::{NativeResult, Outputs};
use crate::recipe::Recipe;

/// Rerun one variant from the raw pose file, without configuration, video, or sidecars.
pub fn run(recipe: &Recipe, pose_path: &Path) -> Result<Outputs> {
    recipe.validate()?;
    verify_pose(pose_path, &recipe.input_sha256.pose)?;
    let (mut raw, pose) = ingest::load_pose(pose_path)?;
    if pose.labels != recipe.preparation.labels {
        return Err(BekiperError::Data(
            "raw pose labels do not match the recipe".into(),
        ));
    }
    if let Some(offset) = recipe.crop_offset {
        raw = ingest::apply_dlc_crop_offset(raw, &pose.labels, offset.x, offset.y);
    }
    let raw = ingest::attach_source_clock(raw, recipe.source_clock.clone(), None)?;
    let augmented = preparation::apply_augmentation(raw, &recipe.preparation)?.collect()?;
    // Parquet scans are lazy; verify after the source rows have been materialized.
    verify_pose(pose_path, &recipe.input_sha256.pose)?;
    let frame = augmented.clone().lazy();
    let cached = recipe.scoring_timing.cached.clone().map(FrameTiming::from);
    let fps = recipe
        .scoring_timing
        .manual_fps
        .map_or(FpsConfig::FromVideo, FpsConfig::Manual);
    let (timing, _) = scoring::resolve_behaviour_timing_and_fps(cached.as_ref(), &fps, &frame)?;
    // OFT and NORT assume the resolved clock covers every scored sample.
    BoutTiming::frames(&timing, augmented.height()).map_err(BekiperError::Data)?;
    scoring::validate_behaviour_columns(
        augmented.schema(),
        recipe.scoring.task_type,
        &recipe.scoring.params,
    )?;
    let (result, detail) =
        bekiper_behaviour::factory::replay_task(&recipe.scoring, recipe.ymaze_policy_was_explicit)?
            .analyze_detailed(frame, &timing);
    Ok(Outputs {
        augmented,
        native: NativeResult { result, detail },
    })
}

fn verify_pose(path: &Path, expected: &str) -> Result<()> {
    if recipe::sha256(path)? != expected {
        return Err(BekiperError::Data(
            "raw pose SHA-256 does not match the recipe".into(),
        ));
    }
    Ok(())
}
