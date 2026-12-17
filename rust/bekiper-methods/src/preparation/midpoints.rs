fn midpoint_groups_equal(left: &MidpointGroup, right: &MidpointGroup) -> bool {
    left.output_label == right.output_label && left.source_labels == right.source_labels
}

fn validate_midpoint_shape(group: &MidpointGroup, owner: &str) -> Result<()> {
    if group.output_label.is_empty() {
        return Err(BekiperError::Config(format!(
            "{owner} midpoint group output_label cannot be empty"
        )));
    }
    if group.source_labels.is_empty() {
        return Err(BekiperError::Config(format!(
            "{owner} midpoint group '{}' must define at least one source label",
            group.output_label
        )));
    }
    let mut sources = BTreeSet::new();
    for source in &group.source_labels {
        if source.is_empty() {
            return Err(BekiperError::Config(format!(
                "{owner} midpoint group '{}' contains an empty source label",
                group.output_label
            )));
        }
        if !sources.insert(source.as_str()) {
            return Err(BekiperError::Config(format!(
                "{owner} midpoint group '{}' contains duplicate source label '{}'",
                group.output_label, source
            )));
        }
    }
    Ok(())
}

pub fn resolve_midpoint_groups(
    labels: &[String],
    model_groups: &[MidpointGroup],
    user_groups: &[MidpointGroup],
) -> Result<Vec<MidpointGroup>> {
    let raw_labels: BTreeSet<&str> = labels.iter().map(String::as_str).collect();
    let mut available_labels: BTreeSet<String> = labels.iter().cloned().collect();
    let mut model_by_output = HashMap::new();
    let mut merged = Vec::new();

    for group in model_groups {
        validate_midpoint_shape(group, "model-required")?;
        if raw_labels.contains(group.output_label.as_str()) {
            return Err(BekiperError::Config(format!(
                "model-required midpoint group '{}' duplicates a raw pose label",
                group.output_label
            )));
        }
        if model_by_output.contains_key(&group.output_label) {
            return Err(BekiperError::Config(format!(
                "model-required midpoint group '{}' is defined more than once",
                group.output_label
            )));
        }
        let missing: Vec<_> = group
            .source_labels
            .iter()
            .filter(|source| !available_labels.contains(source.as_str()))
            .cloned()
            .collect();
        if !missing.is_empty() {
            return Err(BekiperError::Config(format!(
                "model-required midpoint group '{}' missing source label(s): {}",
                group.output_label,
                missing.join(", ")
            )));
        }
        available_labels.insert(group.output_label.clone());
        model_by_output.insert(group.output_label.clone(), group.clone());
        merged.push(group.clone());
    }

    for group in user_groups {
        validate_midpoint_shape(group, "user")?;
        if let Some(model_group) = model_by_output.get(&group.output_label) {
            if midpoint_groups_equal(group, model_group) {
                tracing::debug!(
                    output_label = %group.output_label,
                    "skipping user midpoint group because it duplicates a model-required group"
                );
                continue;
            }
            return Err(BekiperError::Config(format!(
                "user midpoint group '{}' conflicts with model-required midpoint group",
                group.output_label
            )));
        }
        if raw_labels.contains(group.output_label.as_str()) {
            return Err(BekiperError::Config(format!(
                "user midpoint group '{}' duplicates a raw pose label",
                group.output_label
            )));
        }
        if let Some(existing) = merged
            .iter()
            .find(|existing| existing.output_label == group.output_label)
        {
            if midpoint_groups_equal(existing, group) {
                tracing::debug!(
                    output_label = %group.output_label,
                    "skipping duplicate user midpoint group"
                );
                continue;
            }
            return Err(BekiperError::Config(format!(
                "user midpoint group '{}' is defined more than once with different sources",
                group.output_label
            )));
        }

        let missing: Vec<_> = group
            .source_labels
            .iter()
            .filter(|source| !available_labels.contains(source.as_str()))
            .cloned()
            .collect();
        if !missing.is_empty() {
            tracing::debug!(
                output_label = %group.output_label,
                sources = ?group.source_labels,
                missing = ?missing,
                "skipping user midpoint group: not all source keypoints are available"
            );
            continue;
        }

        available_labels.insert(group.output_label.clone());
        merged.push(group.clone());
    }

    Ok(merged)
}

#[cfg(test)]
mod midpoint_tests {
    use super::*;

    #[test]
    fn resolve_midpoint_groups_validates_shapes_and_deduplicates() {
        let group = |output: &str, sources: &[&str]| bekiper_core::types::MidpointGroup {
            output_label: output.into(),
            source_labels: sources.iter().map(|s| (*s).into()).collect(),
        };
        let labels: Vec<String> = ["left_ear", "right_ear", "tail"].map(String::from).to_vec();
        let ears = group("center_ear", &["left_ear", "right_ear"]);
        let error = |model: &[bekiper_core::types::MidpointGroup],
                     user: &[bekiper_core::types::MidpointGroup]| {
            resolve_midpoint_groups(&labels, model, user)
                .unwrap_err()
                .to_string()
        };
        for (bad, message) in [
            (group("", &["tail"]), "output_label cannot be empty"),
            (group("mid", &[]), "at least one source label"),
            (group("mid", &["tail", ""]), "empty source label"),
            (
                group("mid", &["tail", "tail"]),
                "duplicate source label 'tail'",
            ),
        ] {
            assert!(
                error(std::slice::from_ref(&bad), &[]).contains(message),
                "model {message}"
            );
            assert!(error(&[], &[bad]).contains(message), "user {message}");
        }
        assert!(
            error(&[group("tail", &["left_ear"])], &[]).contains("duplicates a raw pose label")
        );
        assert!(error(&[ears.clone(), ears.clone()], &[]).contains("defined more than once"));
        assert!(
            error(&[], &[group("tail", &["left_ear"])]).contains("duplicates a raw pose label")
        );
        assert!(
            error(
                &[],
                &[ears.clone(), group("center_ear", &["tail", "left_ear"])]
            )
            .contains("defined more than once with different sources")
        );
        // Identical user duplicates collapse; groups with unavailable sources are skipped.
        let merged = resolve_midpoint_groups(
            &labels,
            &[],
            &[
                ears.clone(),
                ears.clone(),
                group("nose_tail", &["nose", "tail"]),
            ],
        )
        .unwrap();
        assert_eq!(merged.len(), 1);
        assert!(midpoint_groups_equal(&merged[0], &ears));
    }
}
