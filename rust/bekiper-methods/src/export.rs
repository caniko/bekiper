//! Native results and frame tables, before any engine inspection adapters.

use std::fs::{self, File};
use std::path::Path;

use bekiper_behaviour::ymaze::YMazeAnalysis;
use bekiper_behaviour::ymaze::endpoints::{TriadEndpoints, entry_difference, project_triads};
use bekiper_behaviour::{AnalysisResult, TaskDetail};
use bekiper_core::error::{BekiperError, Result};
use polars::prelude::{DataFrame, ParquetWriter};
use serde::{Deserialize, Serialize};

/// Native summary and assay-specific detail. Serde omits evaluated DataFrames.
#[derive(Debug, Serialize, Deserialize)]
pub struct NativeResult {
    pub result: AnalysisResult,
    #[serde(with = "detail_toml", default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<TaskDetail>,
}

// Y-maze scoring provenance is already a JSON tree in the native result. Its
// nulls (e.g. no dwell rejection reason) have no TOML scalar equivalent. Only
// bridge this existing metadata field; all measurements use their native serde.
mod detail_toml {
    use bekiper_behaviour::TaskDetail;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use serde_json::{Value, json};

    const NULL: &str = "__bekiper_null";

    fn provenance(detail: &mut Option<TaskDetail>) -> Option<&mut Value> {
        match detail {
            Some(TaskDetail::YMaze(detail)) => detail.scoring_provenance.as_mut(),
            _ => None,
        }
    }

    fn walk(value: &mut Value, replace: &mut impl FnMut(&mut Value) -> bool) {
        if replace(value) {
            return;
        }
        match value {
            Value::Array(items) => items.iter_mut().for_each(|v| walk(v, replace)),
            Value::Object(fields) => fields.values_mut().for_each(|v| walk(v, replace)),
            _ => {}
        }
    }

    pub fn serialize<S: Serializer>(
        detail: &Option<TaskDetail>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut detail = detail.clone();
        if let Some(provenance) = provenance(&mut detail) {
            walk(provenance, &mut |value| {
                if !value.is_null() {
                    return false;
                }
                *value = json!({NULL: true});
                true
            });
        }
        detail.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<TaskDetail>, D::Error> {
        let mut detail = Option::deserialize(deserializer)?;
        if let Some(provenance) = provenance(&mut detail) {
            walk(provenance, &mut |value| {
                if !value
                    .as_object()
                    .is_some_and(|map| map.len() == 1 && map.get(NULL) == Some(&Value::Bool(true)))
                {
                    return false;
                }
                *value = Value::Null;
                true
            });
        }
        Ok(detail)
    }
}

#[derive(Debug)]
pub struct Outputs {
    pub augmented: DataFrame,
    pub native: NativeResult,
}

/// Both views use the same numeric endpoint projection as the engine's aggregate rows.
#[derive(Debug, Serialize, Deserialize)]
pub struct YMazeProjection {
    pub raw_entries: i64,
    pub scored_entries: i64,
    pub entry_difference: i64,
    pub raw: TriadEndpoints,
    pub scored: TriadEndpoints,
}

impl YMazeProjection {
    pub fn from_analysis(analysis: &YMazeAnalysis) -> Self {
        let raw_entries = analysis.raw_arm_sequence.len() as i64;
        let scored_entries = analysis.arm_sequence.len() as i64;
        Self {
            raw_entries,
            scored_entries,
            entry_difference: entry_difference(Some(raw_entries), Some(scored_entries)).unwrap(),
            raw: project_triads(
                Some(raw_entries),
                Some(analysis.raw_correct_alternations.into()),
                Some(analysis.raw_incorrect_alternations.into()),
                Some(analysis.raw_neutral_triads.into()),
                analysis.raw_spontaneous_alternation_pct,
            ),
            scored: project_triads(
                Some(scored_entries),
                Some(analysis.correct_alternations.into()),
                Some(analysis.incorrect_alternations.into()),
                Some(analysis.neutral_triads.into()),
                analysis.spontaneous_alternation_pct,
            ),
        }
    }
}

impl Outputs {
    /// The Y-maze sidecar's projection, if this result is for that task.
    pub fn ymaze(&self) -> Option<YMazeProjection> {
        match &self.native.detail {
            Some(TaskDetail::YMaze(detail)) => {
                Some(YMazeProjection::from_analysis(&detail.analysis))
            }
            _ => None,
        }
    }

    /// Write the typed result, optional Y-maze projection, and both frame tables.
    /// Requires a fresh output directory, so an existing result cannot be overwritten.
    pub fn write_to(&self, out: &Path) -> Result<()> {
        let native = encode(&self.native)?;
        let projection = self.ymaze().as_ref().map(encode).transpose()?;
        let behaviour = self.native.result.evaluated_df.as_ref().ok_or_else(|| {
            BekiperError::Data("scorer returned no per-frame behaviour table".into())
        })?;
        fs::create_dir(out)?;
        for (name, table) in [
            ("augmented.parquet", &self.augmented),
            ("behaviour.parquet", behaviour),
        ] {
            ParquetWriter::new(File::create(out.join(name))?).finish(&mut table.clone())?;
        }
        if let Some(projection) = projection {
            fs::write(out.join("ymaze.toml"), projection)?;
        }
        fs::write(out.join("result.toml"), native)?;
        Ok(())
    }
}

fn encode<T: Serialize>(value: &T) -> Result<String> {
    toml::to_string_pretty(value)
        .map_err(|err| BekiperError::Data(format!("methods export: {err}")))
}
