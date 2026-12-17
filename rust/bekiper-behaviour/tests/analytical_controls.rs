//! Hand-computed controls exercising production code, not prebuilt result files.
use bekiper_behaviour::open_field::OpenFieldTest;
use bekiper_behaviour::radial_arm::{YMaze, YMazeStartMode};
use bekiper_core::types::CoordinateColumns;
use bekiper_feature::heuristic::Heuristic;
use bekiper_feature::heuristic::solo::freezing::FreezingHeuristic;
use bekiper_perimeter::{perimeter::Perimeter, polygon::Polygon, radial_maze::RadialMaze};
use polars::prelude::*;

fn flags(df: &DataFrame, name: &str) -> Vec<bool> {
    df.column(name)
        .unwrap()
        .bool()
        .unwrap()
        .into_no_null_iter()
        .collect()
}

#[test]
fn freezing_requires_observed_positions_not_missing_as_zero() {
    let freezing = FreezingHeuristic::new("x", "y", 1.0, 0.005, 2.0);
    for missing in [None, Some(f64::NAN)] {
        let df =
            df!("x" => [Some(0.0), missing, missing, missing, Some(0.0), Some(0.0), Some(0.0)],
                     "y" => [Some(0.0); 7])
            .unwrap();
        let result = freezing.evaluate(df.lazy()).collect().unwrap();
        assert_eq!(
            flags(&result, "freezing"),
            [false, false, false, false, false, true, true]
        );
    }
    let moving = df!("x" => [0.0, 0.01, 0.02, 0.03], "y" => [0.0; 4]).unwrap();
    assert_eq!(
        flags(
            &freezing.evaluate(moving.lazy()).collect().unwrap(),
            "freezing"
        ),
        [false; 4]
    );
    let stationary = df!("x" => [0.0; 4], "y" => [0.0; 4]).unwrap();
    assert_eq!(
        flags(
            &freezing.evaluate(stationary.lazy()).collect().unwrap(),
            "freezing"
        ),
        [false, true, true, true]
    );
}

#[test]
fn posture_length_and_speed_boundaries_are_closed() {
    use bekiper_feature::heuristic::solo::{
        grooming::GroomingHeuristic, rearing::RearingHeuristic,
    };
    for (length, rear, groom) in [
        (0.039, true, false),
        (0.04, true, true),
        (0.05, true, true),
        (0.051, false, true),
        (0.08, false, true),
        (0.081, false, false),
    ] {
        let input = |step| {
            df!("nose_x"=>[length;2], "nose_y"=>[0.0;2], "tail_base_x"=>[0.0;2], "tail_base_y"=>[0.0;2], "mouse_center_x"=>[0.0,step], "mouse_center_y"=>[0.0;2]).unwrap().lazy()
        };
        for factor in [1.0, 1.01] {
            let rearing = RearingHeuristic::new(10.0);
            let grooming = GroomingHeuristic::new(10.0);
            let r = rearing
                .evaluate(input(rearing.max_speed * factor))
                .collect()
                .unwrap();
            let g = grooming
                .evaluate(input(grooming.max_speed * factor))
                .collect()
                .unwrap();
            assert_eq!(flags(&r, "rearing"), [false, rear && factor == 1.0]);
            assert_eq!(flags(&g, "grooming"), [false, groom && factor == 1.0]);
        }
    }
}

fn oft_input(body_length: f64, offset: (f64, f64)) -> DataFrame {
    df!("frame" => (100_u64..130).collect::<Vec<_>>(),
        "body_x" => [offset.0; 30], "body_y" => [offset.1; 30],
        "nose_x" => [offset.0 + body_length; 30], "nose_y" => [offset.1; 30],
        "tail_x" => [offset.0; 30], "tail_y" => [offset.1; 30])
    .unwrap()
}

fn oft(offset: (f64, f64)) -> OpenFieldTest {
    let mut task = OpenFieldTest::standard(offset, 0.4, 0.08, 10.0);
    task.params.centroid_coords = CoordinateColumns::new("body_x", "body_y");
    task.params.head_coords = CoordinateColumns::new("nose_x", "nose_y");
    task.params.tail_coords = CoordinateColumns::new("tail_x", "tail_y");
    task
}

#[test]
fn oft_postures_and_translation_have_exact_expected_endpoints() {
    for offset in [(0.0, 0.0), (0.5, -0.25)] {
        for (length, rearing, grooming) in [(0.03, 2.9, 0.0), (0.06, 0.0, 2.9), (0.12, 0.0, 0.0)] {
            let result = oft(offset).full_analyze(oft_input(length, offset).lazy());
            assert_eq!(result.center_summary.entries, 1);
            assert_eq!(result.center_summary.duration_seconds, 3.0);
            assert_eq!(result.periphery_summary.duration_seconds, 0.0);
            assert_eq!(result.total_distance_meters, 0.0);
            // First speed is unavailable; the remaining 29 samples are stationary.
            assert_eq!(result.rearing_seconds, rearing);
            assert_eq!(result.grooming_seconds, grooming);
            // Ten consecutive observed positions fill the one-second window.
            assert_eq!(result.freezing_seconds, 2.1);
        }
    }
}

#[test]
fn oft_missing_interval_cannot_become_a_freezing_bout() {
    let mut data = oft_input(0.12, (0.0, 0.0));
    let xs: Vec<Option<f64>> = (0..30)
        .map(|i| {
            if [10, 11].contains(&i) {
                None
            } else {
                Some(0.0)
            }
        })
        .collect();
    data.with_column(Series::new("body_x".into(), xs).into_column())
        .unwrap();
    let result = oft((0.0, 0.0)).full_analyze(data.lazy());
    assert_eq!(
        result.freezing_seconds, 0.0,
        "the remaining observed freezing islands are both shorter than one second"
    );
}

#[test]
fn oft_trims_only_leading_missing_rows_and_preserves_source_frames() {
    let mut data = oft_input(0.12, (0.0, 0.0));
    data.with_column(
        Series::new(
            "body_x".into(),
            (0..30).map(|i| (i >= 3).then_some(0.0)).collect::<Vec<_>>(),
        )
        .into_column(),
    )
    .unwrap();
    let result = oft((0.0, 0.0)).full_analyze(data.lazy());
    assert_eq!(result.total_duration_seconds, 2.7);
    assert_eq!(
        result
            .evaluated_df
            .unwrap()
            .column("frame")
            .unwrap()
            .u64()
            .unwrap()
            .get(0),
        Some(103)
    );
}

fn ymaze_control() -> (YMaze, DataFrame) {
    let polygon = |points: &[(f64, f64)]| Polygon::new(points.to_vec());
    let maze = RadialMaze {
        center: polygon(&[(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]),
        arms: vec![
            polygon(&[(1.0, -0.5), (3.0, -0.5), (3.0, 0.5), (1.0, 0.5)]),
            polygon(&[(-0.5, 1.0), (0.5, 1.0), (0.5, 3.0), (-0.5, 3.0)]),
            polygon(&[(-3.0, -0.5), (-1.0, -0.5), (-1.0, 0.5), (-3.0, 0.5)]),
        ],
    };
    let mut task = YMaze::new(Perimeter::new("maze", maze), 2.0);
    task.params.head_coords = CoordinateColumns::new("head_x", "head_y");
    task.params.tail_coords = CoordinateColumns::new("tail_x", "tail_y");
    task.params.centroid_coords = task.params.head_coords.clone();
    task.params.nose_coords = task.params.head_coords.clone();
    task.start_mode = YMazeStartMode::VideoStart;
    task.proximal_threshold = 0.0;
    task.pose_gap_fill_seconds = 0.0;
    task.zone_max_gap_seconds = 0.0;
    task.arm_membership_hysteresis = false;
    let df = df!("head_x" => [2.,2.,2.,2.,0.,0.,0.,0.,0.,0.,-2.,-2.],
                 "head_y" => [0.,0.,0.,0.,0.,0.,2.,2.,0.,0.,0.,0.],
                 "tail_x" => [0.,0.,1.5,1.5,0.,0.,0.,0.,0.,0.,-1.5,-1.5],
                 "tail_y" => [0.,0.,0.,0.,0.,0.,1.5,1.5,0.,0.,0.,0.])
    .unwrap();
    (task, df)
}

#[test]
fn ymaze_requires_both_landmarks_and_counts_one_complete_triad() {
    let (task, df) = ymaze_control();
    let result = task.full_analyze(df.lazy());
    assert_eq!(result.analysis.arm_sequence, ["A", "B", "C"]);
    assert_eq!(result.analysis.correct_alternations, 1);
    let evaluated = result.evaluated_df.unwrap();
    assert_eq!(
        &flags(&evaluated, "in_arm_A")[0..4],
        &[false, false, true, true]
    );
}

#[test]
fn principal_ymaze_provenance_records_effective_and_requested_mitigations() {
    use bekiper_behaviour::BehaviouralTask;
    let (mut task, _) = ymaze_control();
    // The principal rule is forced only under the archived radial geometry.
    task.threshold_geometry =
        bekiper_behaviour::radial_arm::YMazeThresholdGeometry::ImenRadialVertexSpanV1;
    task.apply_dwell_filter = true;
    task.arm_membership_hysteresis = true;
    task.zone_max_gap_seconds = 0.1;
    task.pose_gap_fill_seconds = 0.2;
    for threshold in [0.25, 0.45, 0.65] {
        task.proximal_threshold = threshold;
        let settings = task.provenance_settings();
        assert_eq!(
            settings["policy_version"],
            "bekiper_ymaze_principal_2026_10_04_v1"
        );
        assert_eq!(settings["entry_rule"], "dual_landmark_false_to_true_v1");
        assert_eq!(settings["apply_dwell_filter"], false);
        assert_eq!(settings["arm_membership_hysteresis"], false);
        for field in [
            "min_dwell_seconds",
            "zone_max_gap_seconds",
            "pose_gap_fill_seconds",
        ] {
            assert_eq!(settings[field], 0.0);
        }
        assert_eq!(
            settings["configured_mitigations"]["apply_dwell_filter"],
            true
        );
        assert_eq!(
            settings["configured_mitigations"]["pose_gap_fill_seconds"],
            0.2
        );
    }
    task.proximal_threshold = 0.35;
    let comparison = task.provenance_settings();
    assert_eq!(comparison["apply_dwell_filter"], true);
    assert_eq!(
        comparison["min_dwell_seconds"],
        task.params.min_dwell_seconds
    );
    assert_eq!(comparison["arm_membership_hysteresis"], true);
    assert_eq!(comparison["zone_max_gap_seconds"], 0.1);
    assert_eq!(comparison["pose_gap_fill_seconds"], 0.2);
    assert_eq!(
        comparison["policy_version"],
        "ymaze-exclusive-center-main-line-v1"
    );
    task.center_exclusivity = false;
    let legacy = task.provenance_settings();
    assert_eq!(
        legacy["policy_version"],
        "ymaze-legacy-center-overlap-main-line-v1"
    );
    assert_eq!(legacy["center_policy"], "legacy_center_overlap");
}

#[test]
fn ymaze_first_detection_requires_a_finite_coordinate_pair() {
    for missing in [None, Some(f64::NAN)] {
        let (mut task, mut df) = ymaze_control();
        task.start_mode = YMazeStartMode::FirstDetection;
        let mut ys: Vec<Option<f64>> = df
            .column("head_y")
            .unwrap()
            .f64()
            .unwrap()
            .into_iter()
            .collect();
        ys[..2].fill(missing);
        df.with_column(Series::new("head_y".into(), ys).into_column())
            .unwrap();
        let result = task.full_analyze(df.lazy());
        assert_eq!(result.evaluated_df.unwrap().height(), 10);
    }
}

#[test]
fn ymaze_latch_does_not_count_unobserved_pose_as_arm_occupancy() {
    let (mut task, mut df) = ymaze_control();
    task.arm_membership_hysteresis = true;
    // Main-line hysteresis latches through missing pose by default
    // (start_tests::hysteresis_latches_through_missing_pose_only_when_enabled);
    // the control rule is the explicit opt-out.
    task.latch_through_missing_pose = false;
    let mut xs: Vec<Option<f64>> = df
        .column("head_x")
        .unwrap()
        .f64()
        .unwrap()
        .into_iter()
        .collect();
    xs[3] = None;
    df.with_column(Series::new("head_x".into(), xs).into_column())
        .unwrap();
    let result = task.full_analyze(df.lazy());
    assert!(!flags(&result.evaluated_df.unwrap(), "in_arm_A")[3]);
}
