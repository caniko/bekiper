use bekiper_core::inspection::PerimeterSpec;
use bekiper_methods::preparation::{PreparationSpec, apply_augmentation, find_arena_shape};
use bekiper_perimeter::object_shape::ObjectShape;
use bekiper_pose::skeleton::{Edge, Node, Skeleton};
use bekiper_pose::steps::skeleton::SkeletonRepairStep;
use polars::prelude::*;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tracing_subscriber::prelude::*;

fn spec() -> PreparationSpec {
    PreparationSpec {
        labels: vec!["nose".into(), "tail".into()],
        midpoint_groups: vec![],
        crop_fps: 2.0,
        crop_start_seconds: 0.5,
        crop_end_seconds: 0.0,
        target_trial_length_seconds: 0.0,
        likelihood_threshold: 0.9,
        likelihood_trim: false,
        pixel_arena: None,
        skeleton: None,
        redetect: false,
        max_velocity: 100.0,
        max_jump_px_per_second: None,
        resample_hz: None,
        high_velocity_iterations: 3,
        displacement_sigma_threshold: 0.0,
        use_kalman: false,
        smoothing_window: 1,
        kalman_process_noise: 1.0,
        kalman_measurement_noise: 1.0,
        kalman_min_likelihood: 0.1,
        kalman_max_gap_frames: 0,
        meters_per_pixel: 0.5,
        meters_per_pixel_y: Some(0.25),
        invert_y_source_height: Some(20),
        snout_direction: None,
        ear_directions: false,
    }
}

fn input() -> DataFrame {
    df! {
        "frame" => [0i64, 1, 2],
        "nose_x" => [2.0, 4.0, 6.0],
        "nose_y" => [4.0, 8.0, 12.0],
        "nose_likelihood" => [1.0; 3],
        "tail_x" => [1.0, 3.0, 5.0],
        "tail_y" => [4.0, 8.0, 12.0],
        "tail_likelihood" => [1.0; 3],
    }
    .unwrap()
}

#[test]
fn standalone_preparation_runs_without_an_engine_callback() {
    let out = apply_augmentation(input().lazy(), &spec())
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(out.height(), 2);
    assert_eq!(out.column("frame").unwrap().i64().unwrap().get(0), Some(1));
    assert_eq!(
        out.column("nose_x").unwrap().f64().unwrap().get(0),
        Some(2.0)
    );
    assert_eq!(
        out.column("nose_y").unwrap().f64().unwrap().get(0),
        Some(3.0)
    );
}

#[test]
fn standalone_preparation_rejects_empty_labels() {
    let spec = PreparationSpec {
        labels: vec![],
        ..spec()
    };
    assert!(apply_augmentation(input().lazy(), &spec).is_err());
}

#[test]
fn preparation_records_the_smoother_that_ran() {
    use bekiper_methods::preparation::SMOOTHING_APPLIED_COLUMN;
    let repair = SkeletonRepairStep {
        skeleton: Skeleton::new(
            "fixture",
            vec![Node::new("nose"), Node::new("tail")],
            vec![Edge::new("nose", "tail")],
        ),
        relative_tolerance: 0.2,
        mad_multiplier: 3.0,
        min_baseline_frames: 2,
    };
    for (use_kalman, skeleton, expected) in [
        (false, None, "median"),
        (true, None, "confidence_kalman"),
        (false, Some(repair), "skeleton_kinematic_smoother"),
    ] {
        let spec = PreparationSpec {
            use_kalman,
            skeleton,
            ..spec()
        };
        let out = apply_augmentation(input().lazy(), &spec)
            .unwrap()
            .collect()
            .unwrap();
        assert_eq!(out.height(), 2);
        assert!(
            out.column(SMOOTHING_APPLIED_COLUMN)
                .unwrap()
                .str()
                .unwrap()
                .into_iter()
                .eq([Some(expected); 2])
        );
    }
}

#[test]
fn traced_resampling_retains_repeated_source_video_keys() {
    use bekiper_methods::preparation::apply_augmentation_with;

    let directory =
        std::env::temp_dir().join(format!("bekiper-methods-resample-{}", std::process::id()));
    let spec = PreparationSpec {
        resample_hz: Some(4.0),
        ..spec()
    };
    let out = apply_augmentation_with(input().lazy(), &spec, Some(&directory), |_, _, _, _, _| {
        Ok(())
    })
    .unwrap()
    .collect()
    .unwrap();
    assert_eq!(
        bekiper_methods::frame_keys::source_frame_indices(&out).unwrap(),
        [1, 1, 2]
    );
    assert!(directory.join("resample/input.parquet").is_file());
    assert!(directory.join("resample/output.parquet").is_file());
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn standalone_preparation_warns_only_for_redetection_with_a_skeleton() {
    struct Warnings(Arc<AtomicUsize>);
    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Warnings {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let metadata = event.metadata();
            if *metadata.level() == tracing::Level::WARN
                && metadata.target() == "bekiper_methods::preparation"
            {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    let mut spec = PreparationSpec {
        redetect: true,
        ..spec()
    };
    let warnings = Arc::<AtomicUsize>::default();
    let subscriber = tracing_subscriber::registry().with(Warnings(warnings.clone()));
    tracing::subscriber::with_default(subscriber, || {
        let run = |spec: &PreparationSpec| {
            apply_augmentation(input().lazy(), spec)
                .unwrap()
                .collect()
                .unwrap()
        };
        run(&spec);
        assert_eq!(warnings.load(Ordering::Relaxed), 0);
        spec.skeleton = Some(SkeletonRepairStep {
            skeleton: Skeleton::new(
                "fixture",
                vec![Node::new("nose"), Node::new("tail")],
                vec![Edge::new("nose", "tail")],
            ),
            relative_tolerance: 0.2,
            mad_multiplier: 3.0,
            min_baseline_frames: 2,
        });
        run(&spec);
        assert_eq!(warnings.load(Ordering::Relaxed), 1);
        spec.redetect = false;
        run(&spec);
        assert_eq!(warnings.load(Ordering::Relaxed), 1);
    });
}

#[test]
fn finds_the_labeled_arena_in_each_supported_shape() {
    let circle = |label: &str| PerimeterSpec::Circle {
        label: label.into(),
        center_x: 0.0,
        center_y: 0.0,
        radius: 1.0,
    };
    let vertices = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)];
    assert!(find_arena_shape(&[circle("object")]).is_none());
    assert!(matches!(
        find_arena_shape(&[circle("object"), circle("arena")]),
        Some(ObjectShape::Circle(_))
    ));
    assert!(matches!(
        find_arena_shape(&[PerimeterSpec::Polygon {
            label: "arena".into(),
            vertices: vertices.to_vec(),
        }]),
        Some(ObjectShape::Polygon(_))
    ));
    assert!(matches!(
        find_arena_shape(&[PerimeterSpec::Triangle {
            label: "arena".into(),
            vertices,
        }]),
        Some(ObjectShape::Triangle(_))
    ));
}
