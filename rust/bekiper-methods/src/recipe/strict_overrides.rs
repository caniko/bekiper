//! Shared override structs must keep accepting partial engine configs. Only the
//! recipe wire spells out absence for every override, without changing serde on those types.

use std::collections::BTreeMap;

use bekiper_core::types::TaskType;
use serde::{Deserializer, Serializer};
use toml::{Table, Value};

use super::{ScoringOverrides, ScoringSpec, explicit_option};

const GROUPS: &[(&str, &str)] = &[
    (
        "exploration",
        "nose_max_distance contact_distance max_angle_deg max_nose_speed speed_filter_mode angle_filter_mode min_bout_seconds max_gap_seconds strict_boundaries min_total_exploration analysis_window_seconds window_mode gap_density_threshold perimeter_erosion_meters exclude_posture enable_qualia qualia_body_proximity_distance qualia_whisker_distance qualia_whisker_angle qualia_olfaction_distance qualia_olfaction_angle merge_rules whisker",
    ),
    (
        "nort_posture",
        "freezing_min_bout_seconds rearing_max_speed rearing_max_body_length rearing_min_bout_seconds grooming_max_speed grooming_min_body_length grooming_max_body_length grooming_min_bout_seconds",
    ),
    (
        "ymaze",
        "temporal_policy threshold_geometry proximal_threshold principal_thresholds start_mode apply_dwell_filter arm_membership_hysteresis latch_through_missing_pose center_exclusivity zone_max_gap_seconds pose_gap_fill_seconds zone_occupancy",
    ),
    (
        "rearing",
        "max_speed max_body_length_ratio max_body_length forepaw_proximity",
    ),
    (
        "grooming",
        "max_speed max_body_length min_body_length forepaw_proximity",
    ),
    (
        "oft_bouts",
        "rearing_min_bout_seconds grooming_min_bout_seconds freezing_min_bout_seconds duration_comparison max_gap_seconds gap_density_threshold",
    ),
];
const WHISKER: &str = "enabled apex_fraction half_angle_deg length age_days length_source";
const TEMPORAL_POLICY: &str =
    "min_duration_seconds duration_comparison max_gap_seconds gap_density_threshold";

pub(super) fn validate_effective(scoring: &ScoringSpec) -> Result<(), String> {
    let required = match scoring.task_type {
        TaskType::ObjectRecognition => &GROUPS[..2],
        TaskType::YMaze => &GROUPS[2..3],
        TaskType::OpenField => &GROUPS[3..],
        TaskType::Cheeseboard => return Err("unsupported scoring overrides".into()),
    };
    let overrides = scoring
        .overrides
        .as_ref()
        .ok_or("missing effective scoring overrides")?;
    let table = Table::try_from(overrides).map_err(|e| e.to_string())?;
    for (group, keys) in required {
        let group = table
            .get(*group)
            .and_then(Value::as_table)
            .ok_or_else(|| format!("missing effective {group} settings"))?;
        for key in keys.split_whitespace() {
            if !group.contains_key(key) {
                return Err(format!("missing effective setting {key}"));
            }
        }
        if let Some(whisker) = group.get("whisker") {
            match whisker.get("enabled").and_then(Value::as_bool) {
                Some(false) => {}
                Some(true)
                    if ["apex_fraction", "half_angle_deg", "length"]
                        .iter()
                        .all(|key| whisker.get(key).is_some())
                        && whisker
                            .get("length")
                            .and_then(|length| length.get("method"))
                            .and_then(Value::as_str)
                            != Some("age_table") => {}
                _ => return Err("missing effective whisker settings".into()),
            }
        }
    }
    match scoring.task_type {
        TaskType::OpenField => {
            let bouts = overrides
                .oft_bouts
                .ok_or("missing effective oft_bouts settings")?;
            for (path, seconds) in [
                (
                    "oft_bouts.rearing_min_bout_seconds",
                    bouts.rearing_min_bout_seconds,
                ),
                (
                    "oft_bouts.grooming_min_bout_seconds",
                    bouts.grooming_min_bout_seconds,
                ),
                (
                    "oft_bouts.freezing_min_bout_seconds",
                    bouts.freezing_min_bout_seconds,
                ),
                ("params.min_dwell_seconds", scoring.params.min_dwell_seconds),
            ] {
                bouts.policy(seconds).validate().map_err(|error| {
                    if let Some(reason) = error.strip_prefix("min_duration_seconds") {
                        format!("{path}{reason}")
                    } else {
                        format!("oft_bouts.{error}")
                    }
                })?;
            }
        }
        TaskType::ObjectRecognition => {
            let posture = overrides
                .nort_posture
                .ok_or("missing effective nort_posture settings")?;
            for (name, value) in [
                (
                    "freezing_min_bout_seconds",
                    posture.freezing_min_bout_seconds,
                ),
                ("rearing_max_speed", posture.rearing_max_speed),
                ("rearing_max_body_length", posture.rearing_max_body_length),
                ("rearing_min_bout_seconds", posture.rearing_min_bout_seconds),
                ("grooming_max_speed", posture.grooming_max_speed),
                ("grooming_min_body_length", posture.grooming_min_body_length),
                ("grooming_max_body_length", posture.grooming_max_body_length),
                (
                    "grooming_min_bout_seconds",
                    posture.grooming_min_bout_seconds,
                ),
            ] {
                if !value.is_finite() || value < 0.0 {
                    return Err(format!(
                        "nort_posture.{name} must be finite and nonnegative"
                    ));
                }
            }
            if posture.grooming_max_body_length < posture.grooming_min_body_length {
                return Err("nort_posture.grooming_max_body_length must be at least grooming_min_body_length".into());
            }
        }
        _ => {}
    }
    Ok(())
}

fn fields(table: &mut Table, encode: bool) -> Result<(), String> {
    let is_present = |table: &&mut Table| table.get("__absent") != Some(&Value::Boolean(true));
    fn visit(table: &mut Table, keys: &str, encode: bool) -> Result<(), String> {
        for key in keys.split_whitespace() {
            if encode {
                // Empty table sentinel (no valid override record has this key).
                table.entry(key.to_owned()).or_insert_with(|| {
                    Value::Table(
                        [(String::from("__absent"), Value::Boolean(true))]
                            .into_iter()
                            .collect(),
                    )
                });
            } else {
                let value = table
                    .get(key)
                    .ok_or_else(|| format!("missing field {key}"))?;
                if value.as_table().is_some_and(|t| {
                    t.len() == 1 && t.get("__absent") == Some(&Value::Boolean(true))
                }) {
                    table.remove(key);
                }
            }
        }
        Ok(())
    }
    for (group, keys) in GROUPS {
        visit(table, group, encode)?;
        if let Some(group) = table
            .get_mut(*group)
            .and_then(Value::as_table_mut)
            .filter(is_present)
        {
            visit(group, keys, encode)?;
            if !encode
                && let Some(policy) = group.get("temporal_policy").and_then(Value::as_table)
                && policy.get("__absent") != Some(&Value::Boolean(true))
            {
                for key in TEMPORAL_POLICY.split_whitespace() {
                    if !policy.contains_key(key) {
                        return Err(format!("missing temporal_policy field {key}"));
                    }
                }
            }
            if let Some(whisker) = group
                .get_mut("whisker")
                .and_then(Value::as_table_mut)
                .filter(is_present)
            {
                visit(whisker, WHISKER, encode)?;
            }
        }
    }
    Ok(())
}

pub(super) fn serialize<S: Serializer>(
    value: &Option<ScoringOverrides>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let table = value
        .as_ref()
        .map(|value| -> Result<_, S::Error> {
            let mut table = Table::try_from(value).map_err(serde::ser::Error::custom)?;
            if let Some(rules) = table
                .get_mut("exploration")
                .and_then(|group| group.get_mut("merge_rules"))
                .and_then(Value::as_table_mut)
            {
                *rules = std::mem::take(rules)
                    .into_iter()
                    .collect::<BTreeMap<_, _>>()
                    .into_iter()
                    .collect();
            }
            fields(&mut table, true).map_err(serde::ser::Error::custom)?;
            Ok(table)
        })
        .transpose()?;
    explicit_option::serialize(&table, serializer)
}

pub(super) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<ScoringOverrides>, D::Error> {
    explicit_option::deserialize(deserializer)?
        .map(|mut table: Table| {
            fields(&mut table, false).map_err(serde::de::Error::custom)?;
            Value::Table(table)
                .try_into()
                .map_err(serde::de::Error::custom)
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::Recipe;
    use bekiper_behaviour::factory::build_task_recorded;
    use bekiper_core::inspection::PerimeterSpec;

    #[test]
    fn rejects_invalid_recorded_posture_and_bout_settings() {
        let text = include_str!("../../tests/fixtures/recipe.toml");
        for (value, replacement, field) in [
            (
                "gap_density_threshold = 0.0",
                "gap_density_threshold = 1.1",
                "gap_density_threshold",
            ),
            (
                "grooming_min_bout_seconds = 1.0",
                "grooming_min_bout_seconds = -1.0",
                "grooming_min_bout_seconds",
            ),
        ] {
            let error = Recipe::from_toml(&text.replace(value, replacement)).unwrap_err();
            assert!(error.to_string().contains(field), "{error}");
        }

        let mut recipe = Recipe::from_toml(text).unwrap();
        recipe.scoring.task_type = TaskType::ObjectRecognition;
        recipe.scoring.object_protocol =
            Some(bekiper_core::types::ObjectRecognitionProtocol::NortTraining);
        build_task_recorded(&mut recipe.scoring).unwrap();
        let posture = recipe
            .scoring
            .overrides
            .as_mut()
            .unwrap()
            .nort_posture
            .as_mut()
            .unwrap();
        let valid = *posture;
        posture.rearing_max_speed = f64::INFINITY;
        let invalid_speed = toml::to_string(&recipe).unwrap();
        let posture = recipe
            .scoring
            .overrides
            .as_mut()
            .unwrap()
            .nort_posture
            .as_mut()
            .unwrap();
        *posture = valid;
        posture.grooming_max_body_length = posture.grooming_min_body_length / 2.0;
        let invalid_bounds = toml::to_string(&recipe).unwrap();
        for (text, field) in [
            (invalid_speed, "nort_posture.rearing_max_speed"),
            (invalid_bounds, "nort_posture.grooming_max_body_length"),
        ] {
            let error = Recipe::from_toml(&text).unwrap_err();
            assert!(error.to_string().contains(field), "{error}");
        }
    }

    #[test]
    fn effective_override_keys_match_wire_lists() {
        let mut recipe =
            Recipe::from_toml(include_str!("../../tests/fixtures/recipe.toml")).unwrap();
        // Each group and nested whisker is built by a struct literal without
        // ..Default in the factory's effective settings capture.
        recipe.scoring.overrides = None;
        build_task_recorded(&mut recipe.scoring).unwrap();
        let mut effective = recipe.scoring.overrides.take().unwrap();
        recipe.scoring.task_type = TaskType::ObjectRecognition;
        build_task_recorded(&mut recipe.scoring).unwrap();
        validate_effective(&recipe.scoring).unwrap();
        assert!(
            validate_effective(&ScoringSpec {
                task_type: TaskType::Cheeseboard,
                ..recipe.scoring.clone()
            })
            .is_err()
        );
        let mut partial = recipe.scoring.overrides.take().unwrap();
        effective.nort_posture = partial.nort_posture;
        partial
            .exploration
            .as_mut()
            .unwrap()
            .whisker
            .as_mut()
            .unwrap()
            .enabled = Some(true);
        assert!(
            validate_effective(&ScoringSpec {
                overrides: Some(partial),
                ..recipe.scoring.clone()
            })
            .unwrap_err()
            .contains("whisker")
        );
        recipe.scoring.overrides = Some(
            toml::from_str(
                r#"
            [exploration.whisker]
            enabled = true
            age_days = 100.0
            length_source = "fixture"
            length = { meters = 0.02 }
            [exploration.merge_rules.z]
            require = ["olfaction"]
            [exploration.merge_rules.a]
            require = ["whisker_interaction"]
        "#,
            )
            .unwrap(),
        );
        build_task_recorded(&mut recipe.scoring).unwrap();
        effective.exploration = recipe.scoring.overrides.take().unwrap().exploration;
        recipe.scoring.overrides = Some(ScoringOverrides {
            exploration: effective.exploration.clone(),
            nort_posture: effective.nort_posture,
            ..Default::default()
        });
        let encoded = recipe.to_toml().unwrap();
        assert!(encoded.find(".merge_rules.a").unwrap() < encoded.find(".merge_rules.z").unwrap());
        Recipe::from_toml(&encoded).unwrap();
        // Exercise the head-scaled factory extraction, independently of the wire layout.
        recipe.scoring.overrides.as_mut().unwrap().exploration.as_mut().unwrap().whisker = Some(toml::from_str("enabled = true\nlength = { method = \"head_scaled\", reference_meters = 0.02, reference_head_meters = 0.016 }").unwrap());
        build_task_recorded(&mut recipe.scoring).unwrap();
        let head_scaled = recipe.to_toml().unwrap();
        assert!(head_scaled.contains("reference_head_meters"));
        Recipe::from_toml(&head_scaled).unwrap();

        recipe.scoring.task_type = TaskType::YMaze;
        recipe.scoring.perimeters = vec![PerimeterSpec::RadialMaze {
            label: "maze".into(),
            center_vertices: vec![(0., 0.), (1., 0.), (0., 1.)],
            arms: vec![],
        }];
        build_task_recorded(&mut recipe.scoring).unwrap();
        effective.ymaze = recipe.scoring.overrides.unwrap().ymaze;

        let keys = |table: &Table| {
            table
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
        };
        let expected = |list: &str| {
            list.split_whitespace()
                .map(str::to_owned)
                .collect::<std::collections::BTreeSet<_>>()
        };
        let table = Table::try_from(effective).unwrap();
        assert_eq!(
            keys(&table),
            GROUPS.iter().map(|(name, _)| (*name).to_owned()).collect()
        );
        for (name, list) in GROUPS {
            assert_eq!(
                keys(table[*name].as_table().unwrap()),
                expected(list),
                "{name}"
            );
        }
        assert_eq!(
            keys(table["exploration"]["whisker"].as_table().unwrap()),
            expected(WHISKER)
        );
        assert_eq!(
            keys(table["ymaze"]["temporal_policy"].as_table().unwrap()),
            expected(TEMPORAL_POLICY)
        );
        let mut incomplete = table;
        fields(&mut incomplete, true).unwrap();
        incomplete["ymaze"]["temporal_policy"]
            .as_table_mut()
            .unwrap()
            .remove("duration_comparison");
        assert!(
            fields(&mut incomplete, false)
                .unwrap_err()
                .contains("duration_comparison")
        );
    }
}
