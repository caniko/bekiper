use bekiper_methods::recipe::Recipe;

#[path = "../examples/tutorial.rs"]
mod tutorial;

const RECIPE: &str = include_str!("fixtures/recipe.toml");

#[test]
fn rejects_invalid_oft_window() {
    for value in ["-1.0", "nan", "+inf"] {
        let source = RECIPE.replace(
            "oft_window_seconds = 0.0",
            &format!("oft_window_seconds = {value}"),
        );
        let error = Recipe::from_toml(&source).unwrap_err();
        assert!(error.to_string().contains("oft_window_seconds"), "{error}");
    }
}

#[test]
fn rejects_invalid_scorer_frame_rate_and_band_fraction() {
    for (valid, invalid, field) in [
        (
            "fps = 10.0\nfreezing_window_seconds",
            "fps = 0.0\nfreezing_window_seconds",
            "params.fps",
        ),
        (
            "manual_fps = { some = 10.0 }",
            "manual_fps = { some = nan }",
            "scoring_timing.manual_fps",
        ),
        (
            "peripheral_band_fraction = 0.2",
            "peripheral_band_fraction = 0.6",
            "params.peripheral_band_fraction",
        ),
    ] {
        let error = Recipe::from_toml(&RECIPE.replace(valid, invalid)).unwrap_err();
        assert!(error.to_string().contains(field), "{error}");
    }
}

#[test]
fn rejects_non_positive_scale() {
    for value in ["0.0", "-0.001"] {
        let source = RECIPE.replace(
            "meters_per_pixel = 0.001",
            &format!("meters_per_pixel = {value}"),
        );
        let error = Recipe::from_toml(&source).unwrap_err();
        assert!(error.to_string().contains("meters_per_pixel"), "{error}");
    }
}

#[test]
fn strict_recipe_round_trip() {
    let recipe = Recipe::from_toml(RECIPE).unwrap();
    let encoded = recipe.to_toml().unwrap();
    let decoded = Recipe::from_toml(&encoded).unwrap();
    assert!(decoded.preparation.max_velocity.is_infinite());
    assert!(decoded.preparation.displacement_sigma_threshold.is_nan());
    assert_eq!(encoded, decoded.to_toml().unwrap());
}

#[test]
fn strict_recipe_preserves_opt_in_motion_and_sampling_settings() {
    use bekiper_feature::heuristic::solo::freezing::FreezingDisplacementMode;
    let mut recipe = Recipe::from_toml(RECIPE).unwrap();
    recipe.preparation.max_jump_px_per_second = Some(120.0);
    recipe.preparation.resample_hz = Some(7.5);
    recipe.scoring.params.freezing_displacement_mode = FreezingDisplacementMode::NetDisplacement;
    recipe.scoring.params.rearing_speed_window_seconds = Some(0.5);
    recipe.scoring.params.grooming_speed_window_seconds = Some(0.75);
    let encoded = recipe.to_toml().unwrap();
    let decoded = Recipe::from_toml(&encoded).unwrap();
    assert_eq!(decoded.preparation.max_jump_px_per_second, Some(120.0));
    assert_eq!(decoded.preparation.resample_hz, Some(7.5));
    assert_eq!(
        decoded.scoring.params.freezing_displacement_mode,
        FreezingDisplacementMode::NetDisplacement
    );
    assert_eq!(
        decoded.scoring.params.rearing_speed_window_seconds,
        Some(0.5)
    );
    assert_eq!(
        decoded.scoring.params.grooming_speed_window_seconds,
        Some(0.75)
    );
}

#[test]
fn rejects_incomplete_unknown_or_unsupported_recipes() {
    for source in [
        RECIPE.replace("oft_window_seconds = 0.0", ""),
        RECIPE.replace("rearing_min_bout_seconds = 0.5, ", ""),
        RECIPE.replace("crop_offset = \"none\"", ""),
        RECIPE.replace("fps = 10.0", "fps = 10.0\nextra = 1"),
        RECIPE.replace("redetect = false", "redetect = true"),
        RECIPE.replace("format_version = 1", "format_version = 2"),
        RECIPE.replace("task_type = \"open_field\"", "task_type = \"cheeseboard\""),
        RECIPE.replace("x = \"nose_x\"", "extra = 1, x = \"nose_x\""),
    ] {
        assert!(Recipe::from_toml(&source).is_err());
    }
}

#[test]
fn rejects_tampered_pixel_perimeter() {
    let mut recipe = Recipe::from_toml(RECIPE).unwrap();
    recipe.pixel_perimeters.clear();
    assert!(
        recipe
            .validate()
            .unwrap_err()
            .to_string()
            .contains("perimeters")
    );
}

#[test]
fn rejects_inconsistent_geometry_and_unsupported_protocol() {
    let mut no_arena = Recipe::from_toml(RECIPE).unwrap();
    no_arena.preparation.pixel_arena = None;
    assert!(
        no_arena
            .validate()
            .unwrap_err()
            .to_string()
            .contains("pixel arena")
    );
    for (source, field) in [
        (
            RECIPE.replacen(
                "meters_per_pixel_y = 0.002",
                "meters_per_pixel_y = 0.001",
                1,
            ),
            "scales",
        ),
        (
            RECIPE.replace(
                "\nsource_height = \"none\"",
                "\nsource_height = { some = 42 }",
            ),
            "source height",
        ),
        (
            RECIPE.replace(
                "task_type = \"open_field\"",
                "task_type = \"object_recognition\"",
            ),
            "NORT",
        ),
        (
            RECIPE
                .replace(
                    "task_type = \"open_field\"",
                    "task_type = \"object_recognition\"",
                )
                .replace(
                    "object_protocol = \"none\"",
                    "object_protocol = { some = \"oul_test\" }",
                ),
            "NORT",
        ),
    ] {
        let error = Recipe::from_toml(&source).unwrap_err().to_string();
        assert!(error.contains(field), "expected {field}: {error}");
    }
}

#[test]
fn rejects_missing_effective_override() {
    let source = RECIPE.replace("max_speed = 0.01", "max_speed = { __absent = true }");
    assert!(
        Recipe::from_toml(&source)
            .unwrap_err()
            .to_string()
            .contains("max_speed")
    );
}

#[test]
fn synthetic_pose_rerun_exports_null_and_nan_without_reading_sidecar() {
    use polars::prelude::*;
    use std::{fs, time::SystemTime};

    let dir = std::env::temp_dir().join(format!(
        "bekiper-methods-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    fs::create_dir(&dir).unwrap();
    let pose = dir.join("pose.parquet");
    let mut recipe = Recipe::from_toml(RECIPE).unwrap();
    let mut frame = df!("frame" => [0i64, 1, 2]).unwrap();
    for label in &recipe.preparation.labels {
        frame
            .with_column(Column::new(
                format!("{label}_x").into(),
                [100.0, 110.0, 120.0],
            ))
            .unwrap();
        frame
            .with_column(Column::new(
                format!("{label}_y").into(),
                [100.0, 100.0, 100.0],
            ))
            .unwrap();
        frame
            .with_column(Column::new(
                format!("{label}_likelihood").into(),
                [1.0, 1.0, 0.1],
            ))
            .unwrap();
    }
    frame
        .with_column(Column::new(
            "unmasked".into(),
            [Some(f64::NAN), None, Some(f64::INFINITY)],
        ))
        .unwrap();
    ParquetWriter::new(fs::File::create(&pose).unwrap())
        .finish(&mut frame)
        .unwrap();
    fs::write(pose.with_extension("dlc_crop.toml"), "must never be read").unwrap();
    assert!(
        bekiper_methods::run(&recipe, &pose)
            .unwrap_err()
            .to_string()
            .contains("SHA-256")
    );
    recipe.input_sha256.pose = bekiper_methods::recipe::sha256(&pose).unwrap();
    recipe.preparation.labels.reverse();
    assert!(
        bekiper_methods::run(&recipe, &pose)
            .unwrap_err()
            .to_string()
            .contains("labels")
    );
    recipe.preparation.labels.reverse();
    recipe.scoring_timing.cached = Some(bekiper_core::video::FrameTiming::cfr(10.0).into());
    recipe.crop_offset = Some(bekiper_methods::recipe::CropOffset { x: 10.0, y: 0.0 });
    let mut mistyped = recipe.clone();
    mistyped.scoring.params.centroid_coords.x = "centroid_typo_x".into();
    let error = bekiper_methods::run(&mistyped, &pose)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("missing required column(s): centroid_typo_x"),
        "{error}"
    );
    mistyped.scoring.params.centroid_coords.x = "frame".into();
    let error = bekiper_methods::run(&mistyped, &pose)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("frame") && error.contains("Float64"),
        "{error}"
    );

    let mut ymaze = recipe.clone();
    ymaze.scoring.task_type = bekiper_core::types::TaskType::YMaze;
    ymaze.pixel_perimeters = vec![bekiper_core::inspection::PerimeterSpec::RadialMaze {
        label: "maze".into(),
        center_vertices: vec![(0., 0.), (1., 0.), (0., 1.)],
        arms: vec![],
    }];
    ymaze.scoring.perimeters = bekiper_methods::ingest::metric_perimeters(
        &ymaze.pixel_perimeters,
        ymaze.meters_per_pixel,
        ymaze.meters_per_pixel_y,
        None,
    );
    ymaze.preparation.pixel_arena =
        bekiper_methods::preparation::find_arena_shape(&ymaze.pixel_perimeters);
    bekiper_behaviour::factory::build_task_recorded(&mut ymaze.scoring).unwrap();
    ymaze.scoring.params.tail_coords.x = "frame".into();
    let error = bekiper_methods::run(&ymaze, &pose).unwrap_err().to_string();
    assert!(
        error.contains("frame") && error.contains("Float64"),
        "{error}"
    );

    let recipe_path = dir.join("recipe.toml");
    fs::write(&recipe_path, recipe.to_toml().unwrap()).unwrap();
    let mut outputs = tutorial::rerun(&recipe_path, &pose, &dir.join("out")).unwrap();
    let in_memory = dir.join("in-memory");
    bekiper_methods::run(&recipe, &pose)
        .unwrap()
        .write_to(&in_memory)
        .unwrap();
    assert_eq!(
        fs::read(in_memory.join("result.toml")).unwrap(),
        fs::read(dir.join("out/result.toml")).unwrap()
    );
    let augmented = ParquetReader::new(fs::File::open(dir.join("out/augmented.parquet")).unwrap())
        .finish()
        .unwrap();
    let x = augmented.column("nose_x").unwrap().f64().unwrap();
    assert_eq!(x.get(0), Some(0.11));
    assert_eq!(x.get(2), None);
    let unmasked = augmented.column("unmasked").unwrap().f64().unwrap();
    assert!(unmasked.get(0).unwrap().is_nan());
    assert_eq!(unmasked.get(1), None);
    let behaviour = ParquetReader::new(fs::File::open(dir.join("out/behaviour.parquet")).unwrap())
        .finish()
        .unwrap();
    assert!(behaviour.width() > augmented.width());
    let native = fs::read_to_string(dir.join("out/result.toml")).unwrap();
    let native: bekiper_methods::export::NativeResult = toml::from_str(&native).unwrap();
    assert!(matches!(
        native.detail,
        Some(bekiper_behaviour::TaskDetail::OpenField(_))
    ));
    outputs.native.result.evaluated_df = None;
    assert!(
        outputs
            .write_to(&dir.join("missing"))
            .unwrap_err()
            .to_string()
            .contains("no per-frame")
    );
    #[cfg(feature = "cli")]
    {
        let cli_out = dir.join("cli");
        let status = std::process::Command::new(env!("CARGO_BIN_EXE_bekiper-methods"))
            .args(["run", "--recipe"])
            .arg(recipe_path)
            .arg("--pose")
            .arg(pose)
            .arg("--out")
            .arg(&cli_out)
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(
            fs::read(cli_out.join("result.toml")).unwrap(),
            fs::read(dir.join("out/result.toml")).unwrap()
        );
    }
    fs::remove_dir_all(dir).unwrap();
}
