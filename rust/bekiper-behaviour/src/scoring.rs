use std::collections::HashMap;

use bekiper_core::inspection::PerimeterSpec;
use bekiper_core::types::{ObjectRecognitionProtocol, TaskType};
use bekiper_feature::heuristic::combined::exploration::BoutFilterMode;
use bekiper_feature::heuristic::helper::posture_bouts::NortPostureSettings;
use bekiper_feature::tolerance::OftBoutSettings;
use serde::{Deserialize, Serialize};

use crate::object_recognition::NortWindowMode;
use crate::{TaskOverrides, TaskParams};

/// Resolved inputs to the generic behaviour factory for one analysis variant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoringSpec {
    pub task_type: TaskType,
    /// Metric geometry in factory input order.
    pub perimeters: Vec<PerimeterSpec>,
    pub params: TaskParams,
    pub overrides: Option<ScoringOverrides>,
    pub object_protocol: Option<ObjectRecognitionProtocol>,
    pub trial_start_perimeter: Option<String>,
}

/// Task-specific options not covered by the shared `TaskParams`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScoringOverrides {
    pub exploration: Option<ExplorationOverrides>,
    pub ymaze: Option<YMazeOverrides>,
    pub rearing: Option<RearingOverrides>,
    pub grooming: Option<GroomingOverrides>,
    pub oft_bouts: Option<OftBoutSettings>,
    pub nort_posture: Option<NortPostureSettings>,
}

include!("scoring/overrides.rs");

include!("scoring/effective.rs");
