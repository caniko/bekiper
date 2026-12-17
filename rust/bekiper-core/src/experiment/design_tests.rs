use super::*;

#[test]
fn pkl_designs_preserve_every_existing_descriptor() {
    for (name, source) in [
        (
            "open_field",
            include_str!("../../experiments/open_field.toml"),
        ),
        (
            "object_recognition",
            include_str!("../../experiments/object_recognition.toml"),
        ),
        ("y_maze", include_str!("../../experiments/y_maze.toml")),
        (
            "cheeseboard",
            include_str!("../../experiments/cheeseboard.toml"),
        ),
        ("generic", include_str!("../../experiments/generic.toml")),
    ] {
        let expected = ExperimentDescriptor::parse(source).unwrap();
        assert_eq!(design(name).unwrap().descriptor, expected, "{name}");
    }
}

#[test]
fn native_kernels_and_legacy_aliases_resolve_to_the_same_design() {
    for task in ["open_field", "object_recognition", "y_maze", "cheeseboard"] {
        let definition = design(task).unwrap();
        assert_eq!(
            definition.analysis.as_ref().unwrap().task_type.as_str(),
            task
        );
        assert_eq!(definition.fingerprint().unwrap().len(), 64);
        for alias in &definition.descriptor.aliases {
            assert_eq!(design(alias).unwrap(), definition);
        }
    }
    assert!(design("generic").unwrap().analysis.is_none());
    assert!(design("unknown").is_none());
}

#[test]
fn design_validation_rejects_unknown_versions_and_invalid_parameters() {
    let mut definition = design("oft").unwrap().clone();
    definition.schema_version = 2;
    assert!(definition.validate().is_err());
    definition.schema_version = 1;
    definition.analysis.as_mut().unwrap().task_params = serde_json::json!([]);
    assert!(definition.validate().is_err());
    definition.analysis.as_mut().unwrap().task_params = serde_json::json!({});
    definition.descriptor.id = "../escape".into();
    assert!(definition.validate().is_err());
    definition.descriptor.id = "open_field".into();
    // Cost metadata drives scheduler admission; zero would silently mean free.
    definition.descriptor.render_cost = 0;
    let err = definition.validate().unwrap_err();
    assert!(err.to_string().contains("render_cost"), "{err}");
}

/// A descriptor available only as a recorded value: no Pkl source or module.
fn recorded(source: &str, change: impl FnOnce(&mut ExperimentDescriptor)) -> ExperimentDescriptor {
    let mut descriptor = design(source).unwrap().descriptor.clone();
    change(&mut descriptor);
    serde_json::from_value(serde_json::to_value(&descriptor).unwrap()).unwrap()
}

#[test]
fn recorded_descriptor_presentation_needs_no_source() {
    let descriptor = recorded("open_field", |d| {
        d.id = "open_field_short".into();
        d.display_name = "Open field (240 s)".into();
        d.short_name = "OFT-240".into();
        d.steps[1].label = "Short open field".into();
        d.sections[0].title = "Short protocol".into();
        for endpoint in &mut d.endpoints {
            endpoint.criteria = false;
        }
        d.endpoints
            .iter_mut()
            .find(|e| e.name == "mean_speed_m_per_s")
            .unwrap()
            .criteria = true;
    });
    let trial = |id: &str, task: &str| TrialFacts {
        id: id.into(),
        task_type: task.into(),
        timepoint: Some("pre".into()),
        phase: Some("B".into()),
        experiment_descriptor: (task == "open_field").then(|| descriptor.clone()),
        ..Default::default()
    };

    let r = resolve(
        &CorpusFacts {
            trials: vec![trial("oft_1", "open_field")],
        },
        &PresentationOverrides::default(),
    )
    .unwrap();
    let e = &r.experiments[0];
    assert_eq!(
        (e.key.as_str(), e.title.as_str(), e.short_name.as_str()),
        ("oft", "Open field (240 s)", "OFT-240")
    );
    assert_eq!(e.descriptor.id, "open_field_short");
    assert_eq!(
        e.steps.iter().find(|s| s.id == "open_field").unwrap().label,
        "Short open field"
    );
    assert_eq!(e.endpoints, ["mean_speed_m_per_s"]);
    let p = &r.trials["oft_1"];
    assert_eq!(
        (p.step.as_deref(), p.heading.as_str(), p.section.as_str()),
        (
            Some("open_field"),
            "Pre-treatment: Short protocol",
            "open_field"
        )
    );
    assert_eq!(p.session_label, "Pre · Short open field · batch B");

    // A cross-experiment section (`nort_protocol`, owned by the built-in NORT
    // descriptor) still resolves when the recorded descriptor does not define it.
    let r = resolve(
        &CorpusFacts {
            trials: vec![
                trial("oft_1", "open_field"),
                TrialFacts {
                    id: "t1".into(),
                    task_type: "object_recognition".into(),
                    phase: Some("training".into()),
                    timepoint: Some("pre".into()),
                    experiment_descriptor: Some(recorded("object_recognition", |d| {
                        d.id = "object_recognition_custom".into();
                    })),
                    ..Default::default()
                },
            ],
        },
        &PresentationOverrides::default(),
    )
    .unwrap();
    let p = &r.trials["oft_1"];
    assert_eq!(p.step.as_deref(), Some("habituation"));
    assert_eq!(p.heading, "Pre-treatment: NORT protocol");
}

#[test]
fn conflicting_recorded_descriptors_with_one_key_are_rejected() {
    let one = recorded("open_field", |d| {
        d.id = "open_field_a".into();
        d.display_name = "Open field A".into();
    });
    let two = recorded("open_field", |d| {
        d.id = "open_field_b".into();
        d.display_name = "Open field B".into();
    });
    let facts = |id: &str, descriptor: &ExperimentDescriptor| TrialFacts {
        id: id.into(),
        task_type: "open_field".into(),
        experiment_descriptor: Some(descriptor.clone()),
        ..Default::default()
    };
    let corpus = CorpusFacts {
        trials: vec![facts("a", &one), facts("b", &two)],
    };
    let err = resolve(&corpus, &PresentationOverrides::default()).unwrap_err();
    assert!(
        err.to_string()
            .contains("conflicting experiment descriptors"),
        "{err}"
    );
    assert!(err.to_string().contains("oft"), "{err}");
}

#[test]
fn missing_or_conflicting_active_sections_are_rejected() {
    // A step naming a section nobody defines is an error, not a panic.
    let missing = recorded("open_field", |d| d.steps[1].section = "missing".into());
    let corpus = CorpusFacts {
        trials: vec![TrialFacts {
            id: "oft".into(),
            task_type: "open_field".into(),
            experiment_descriptor: Some(missing),
            ..Default::default()
        }],
    };
    let err = resolve(&corpus, &PresentationOverrides::default()).unwrap_err();
    assert!(err.to_string().contains("unknown section missing"), "{err}");

    // Two active descriptors cannot present one section id with different content.
    let mut section = design("open_field").unwrap().descriptor.sections[0].clone();
    section.id = "nort_protocol".into();
    section.title = "OFT protocol".into();
    let oft = recorded("open_field", |d| d.sections.push(section.clone()));
    let nort = recorded("object_recognition", |d| {
        d.sections[0].title = "NORT protocol (custom)".into();
    });
    let facts = |id: &str, task: &str, descriptor: &ExperimentDescriptor| TrialFacts {
        id: id.into(),
        task_type: task.into(),
        experiment_descriptor: Some(descriptor.clone()),
        ..Default::default()
    };
    let corpus = CorpusFacts {
        trials: vec![
            facts("oft", "open_field", &oft),
            facts("n1", "object_recognition", &nort),
        ],
    };
    let err = resolve(&corpus, &PresentationOverrides::default()).unwrap_err();
    assert!(err.to_string().contains("defined differently"), "{err}");
}
