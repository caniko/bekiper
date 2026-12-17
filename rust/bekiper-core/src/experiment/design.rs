//! Experiment authoring in Pkl; numerical kernels remain native Rust.

use std::path::Path;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::ExperimentDescriptor;
use crate::error::{BekiperError, Result};
use crate::types::{ObjectRecognitionProtocol, TaskType};

/// Version of the portable, evaluated experiment-definition contract.
pub const DESIGN_SCHEMA_VERSION: u32 = 1;
/// Pinned evaluator recorded with resolved definitions.
pub const DESIGN_EVALUATOR: &str = "pklr 5.2.3";

/// Where built-in presentation descriptors come from.
///
/// `toml` (the default) reads the embedded compatibility snapshots, exactly as
/// before Pkl designs existed; `pkl` evaluates the bundled `.pkl` designs. A
/// project selects it with `--designs`, `BEKIPER_DESIGNS` or `[designs] source`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DesignSource {
    /// Embedded `experiments/*.toml` descriptors.
    #[default]
    Toml,
    /// Bundled `experiments/*.pkl` designs, evaluated by `pklr`.
    Pkl,
}

impl DesignSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Toml => "toml",
            Self::Pkl => "pkl",
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::Toml => 1,
            Self::Pkl => 2,
        }
    }

    fn from_code(code: u8) -> Self {
        if code == 2 { Self::Pkl } else { Self::Toml }
    }
}

impl std::str::FromStr for DesignSource {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "toml" => Ok(Self::Toml),
            "pkl" => Ok(Self::Pkl),
            other => Err(format!(
                "unknown design source {other:?}; expected `toml` or `pkl`"
            )),
        }
    }
}

// Process-wide: one run reads one descriptor source. A CLI flag or
// `BEKIPER_DESIGNS` wins over a project file, which wins over the default.
// ponytail: one process reads one source, so a multi-dataset registry reports
// the last-loaded dataset's source; take the source per call if that matters.
static SOURCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static OVERRIDDEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The active descriptor source (`toml` until selected otherwise).
///
/// `BEKIPER_DESIGNS` wins over a project selection even when no command has run
/// the startup override, so children and Python callers inherit the variable.
pub fn design_source() -> DesignSource {
    resolve_source(
        OVERRIDDEN.load(std::sync::atomic::Ordering::Relaxed),
        DesignSource::from_code(SOURCE.load(std::sync::atomic::Ordering::Relaxed)),
        design_source_from_env(),
    )
}

/// CLI/env beats the stored project or default selection.
fn resolve_source(
    overridden: bool,
    stored: DesignSource,
    from_env: Option<DesignSource>,
) -> DesignSource {
    if overridden {
        return stored;
    }
    from_env.unwrap_or(stored)
}

/// Select the source from a project config; ignored after a CLI/env override.
pub fn set_design_source(source: DesignSource) {
    if !OVERRIDDEN.load(std::sync::atomic::Ordering::Relaxed) {
        SOURCE.store(source.code(), std::sync::atomic::Ordering::Relaxed);
    }
}

/// Select the source from a CLI flag or `BEKIPER_DESIGNS`; wins over config.
pub fn override_design_source(source: DesignSource) {
    OVERRIDDEN.store(true, std::sync::atomic::Ordering::Relaxed);
    SOURCE.store(source.code(), std::sync::atomic::Ordering::Relaxed);
}

/// `BEKIPER_DESIGNS` when it names a known source. Command startup uses this so
/// every subcommand honours the variable, not only those that load a project.
pub fn design_source_from_env() -> Option<DesignSource> {
    std::env::var("BEKIPER_DESIGNS")
        .ok()
        .and_then(|value| value.parse().ok())
}

const MODULES: &[(&str, &str)] = &[
    (
        "Experiment.pkl",
        include_str!("../../experiments/Experiment.pkl"),
    ),
    (
        "open_field.pkl",
        include_str!("../../experiments/open_field.pkl"),
    ),
    (
        "object_recognition.pkl",
        include_str!("../../experiments/object_recognition.pkl"),
    ),
    ("y_maze.pkl", include_str!("../../experiments/y_maze.pkl")),
    (
        "cheeseboard.pkl",
        include_str!("../../experiments/cheeseboard.pkl"),
    ),
    ("generic.pkl", include_str!("../../experiments/generic.pkl")),
];

/// A reusable scientific definition, independent of recordings or output paths.
/// This value, not executable source or a Python object, survives run capture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperimentDesign {
    pub schema_version: u32,
    pub descriptor: ExperimentDescriptor,
    pub analysis: Option<AnalysisDefinition>,
}

/// Selection and configuration of an existing native analysis kernel.
/// `task_type` identifies a kernel, not a new experiment's public identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalysisDefinition {
    pub task_type: TaskType,
    #[serde(default = "empty_parameters")]
    pub task_params: serde_json::Value,
    #[serde(default)]
    pub object_recognition_protocol: Option<ObjectRecognitionProtocol>,
    #[serde(default)]
    pub variants: Vec<AnalysisVariant>,
}

/// Independent parameter contexts of one experiment. The native config adapter
/// translates these to its existing flattened variant tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalysisVariant {
    pub name: String,
    #[serde(default = "empty_parameters")]
    pub task_params: serde_json::Value,
}

fn empty_parameters() -> serde_json::Value {
    serde_json::json!({})
}

fn invalid(message: impl std::fmt::Display) -> BekiperError {
    BekiperError::Config(format!("experiment design: {message}"))
}

fn identifier(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

impl ExperimentDesign {
    /// Validate evaluated or restored definitions without re-reading any source.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != DESIGN_SCHEMA_VERSION {
            return Err(invalid(format!(
                "unsupported schema version {}",
                self.schema_version
            )));
        }
        if !identifier(&self.descriptor.id) || !identifier(&self.descriptor.key) {
            return Err(invalid("id and key must be nonempty safe identifiers"));
        }
        if self.descriptor.render_cost == 0 {
            return Err(invalid("descriptor.render_cost must be positive"));
        }
        if let Some(analysis) = &self.analysis {
            if !analysis.task_params.is_object() {
                return Err(invalid("analysis.task_params must be an object"));
            }
            if analysis.task_params.get("design").is_some() {
                return Err(invalid("recursive design parameters are not allowed"));
            }
            let mut names = std::collections::BTreeSet::new();
            for variant in &analysis.variants {
                if !identifier(&variant.name)
                    || !names.insert(&variant.name)
                    || !variant.task_params.is_object()
                    || variant.task_params.get("design").is_some()
                {
                    return Err(invalid(
                        "variants need unique safe names and nonrecursive parameter objects",
                    ));
                }
            }
            if analysis.object_recognition_protocol.is_some()
                && analysis.task_type != TaskType::ObjectRecognition
            {
                return Err(invalid(
                    "object-recognition protocol needs the object-recognition kernel",
                ));
            }
        }
        Ok(())
    }

    /// Content identity of the complete evaluated definition, independent of
    /// paths and JSON object insertion order. Effective run overrides are
    /// recorded separately in `effective_parameters`.
    pub fn fingerprint(&self) -> Result<String> {
        self.validate()?;
        let mut value = serde_json::to_value(self).map_err(invalid)?;
        value.sort_all_objects();
        let bytes = serde_json::to_vec(&value).map_err(invalid)?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}

fn decode(value: serde_json::Value) -> Result<ExperimentDesign> {
    let design: ExperimentDesign = serde_json::from_value(value).map_err(invalid)?;
    design.validate()?;
    Ok(design)
}

/// Evaluate local Pkl with bundled modules importable as `bekiper/*.pkl`.
/// No external Pkl executable, Python interpreter, environment reads or network.
pub fn evaluate_pkl(path: &Path) -> Result<serde_json::Value> {
    bekiper_design::evaluate_file(path, MODULES).map_err(invalid)
}

/// Evaluate and capture the same bounded entry source for provenance hashing.
pub fn evaluate_pkl_with_source(path: &Path) -> Result<(serde_json::Value, String)> {
    bekiper_design::evaluate_file_with_source(path, MODULES).map_err(invalid)
}

/// Capture entry bytes under the evaluator's input budget, without evaluation.
pub fn read_pkl_source(path: &Path) -> Result<String> {
    bekiper_design::read_source(path).map_err(invalid)
}

/// Load a custom design and validate its portable contract.
pub fn load_design(path: &Path) -> Result<ExperimentDesign> {
    decode(evaluate_pkl(path)?)
}

/// Built-ins use exactly the same Pkl evaluator and schema as contributed designs.
pub fn designs() -> &'static [ExperimentDesign] {
    designs_for(DesignSource::Pkl)
}

/// Built-in designs from the selected source.
///
/// The TOML descriptors are compatibility snapshots without an analysis kernel,
/// so they present an experiment but cannot be named as an executable design.
pub fn designs_for(source: DesignSource) -> &'static [ExperimentDesign] {
    static TOML: OnceLock<Vec<ExperimentDesign>> = OnceLock::new();
    static PKL: OnceLock<Vec<ExperimentDesign>> = OnceLock::new();
    match source {
        DesignSource::Toml => TOML.get_or_init(|| {
            let mut all: Vec<_> = super::TOML_SOURCES
                .iter()
                .map(|(name, source)| ExperimentDesign {
                    schema_version: DESIGN_SCHEMA_VERSION,
                    descriptor: super::ExperimentDescriptor::parse(source)
                        .unwrap_or_else(|e| panic!("built-in descriptor {name}: {e}")),
                    analysis: None,
                })
                .collect();
            all.sort_by_key(|d| d.descriptor.order);
            all
        }),
        DesignSource::Pkl => PKL.get_or_init(|| {
            let mut all: Vec<_> = MODULES
                .iter()
                .filter(|(name, _)| *name != "Experiment.pkl")
                .map(|(name, _)| {
                    let value = bekiper_design::evaluate_embedded(name, MODULES)
                        .unwrap_or_else(|e| panic!("built-in experiment {name}: {e}"));
                    decode(value).unwrap_or_else(|e| panic!("built-in experiment {name}: {e}"))
                })
                .collect();
            all.sort_by_key(|d| d.descriptor.order);
            all
        }),
    }
}

/// A built-in definition by id, assay key, canonical task name or legacy alias.
pub fn design(name: &str) -> Option<&'static ExperimentDesign> {
    designs().iter().find(|d| {
        d.descriptor.id == name || d.descriptor.key == name || d.descriptor.matches_task_type(name)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_source_wins_over_a_project_selection_but_not_over_an_override() {
        // Injected values only: the process environment stays untouched.
        let toml = DesignSource::Toml;
        let pkl = DesignSource::Pkl;
        assert_eq!(resolve_source(false, toml, None), toml);
        assert_eq!(resolve_source(false, toml, Some(pkl)), pkl);
        assert_eq!(resolve_source(false, pkl, Some(toml)), toml);
        // A CLI flag or startup env override already stored the winner.
        assert_eq!(resolve_source(true, pkl, Some(toml)), pkl);
        assert_eq!(resolve_source(true, toml, Some(pkl)), toml);
    }
}
