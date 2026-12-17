use polars::prelude::*;

use bekiper_core::types::CoordinateColumns;
use bekiper_core::video::FrameTiming;
use bekiper_feature::heuristic::Heuristic;
use bekiper_feature::heuristic::combined::exploration::{
    BoutFilterMode, BoutFilterSpec, ExplorationHeuristic, object_exploration_with_timing,
};
use bekiper_feature::heuristic::diag_column_name;
use bekiper_feature::heuristic::solo::whiskers::{
    WhiskerFanHeuristic, WhiskerFanParams, WhiskerFanSpec,
};
use bekiper_feature::tolerance::BoutTiming;
use bekiper_perimeter::circle::Circle;
use bekiper_perimeter::object_shape::ObjectShape;
use bekiper_perimeter::perimeter::Perimeter;

const FPS: f64 = 10.0;
const N: usize = 12;

/// Object: 2 cm-radius disc at the origin. The animal heads +x at y = -3 cm, so
/// the left fan (apex 80% to the nose, 11.7 mm) opens toward the object. The
/// nose is within 3 cm but the head points along the object, outside 30 degrees.
fn frames(centroid_x: f64, centroid_y: f64, posture: bool) -> DataFrame {
    let c = |v: f64| vec![v; N];
    df! {
        "nose_x" => c(0.006), "nose_y" => c(-0.03),
        "center_ear_x" => c(-0.004), "center_ear_y" => c(-0.03),
        "mouse_center_x" => c(centroid_x), "mouse_center_y" => c(centroid_y),
        "snout_dx" => c(1.0), "snout_dy" => c(0.0),
        "posture" => vec![posture; N],
    }
    .unwrap()
}

fn heuristic(whisker: bool) -> ExplorationHeuristic<Circle> {
    let mut h = ExplorationHeuristic::new(
        Perimeter::new("obj", Circle::new(0.0, 0.0, 0.02)),
        "novel",
        (0.0, 0.0),
        FPS,
    );
    h.speed_filter_mode = BoutFilterMode::Disabled;
    h.min_bout_seconds = 0.5;
    if whisker {
        h.whisker = Some(WhiskerFanSpec::new(
            WhiskerFanParams::default(),
            &ObjectShape::Circle(Circle::new(0.0, 0.0, 0.02)),
        ));
    }
    h
}

fn raw_count(h: &ExplorationHeuristic<Circle>, df: DataFrame) -> usize {
    let out = h.evaluate(df.lazy()).collect().unwrap();
    out.column("exploring_novel_raw")
        .unwrap()
        .bool()
        .unwrap()
        .sum()
        .unwrap() as usize
}

#[test]
fn whisker_only_frames_count_and_disabled_is_unchanged() {
    assert_eq!(raw_count(&heuristic(false), frames(-0.05, -0.03, false)), 0);
    assert_eq!(raw_count(&heuristic(true), frames(-0.05, -0.03, false)), N);
    let off = heuristic(false)
        .evaluate(frames(-0.05, -0.03, false).lazy())
        .collect()
        .unwrap();
    assert!(
        off.column(&diag_column_name("exploring_novel", "whisker_hit"))
            .is_err()
    );
    let on = heuristic(true)
        .evaluate(frames(-0.05, -0.03, false).lazy())
        .collect()
        .unwrap();
    let side = on
        .column(&diag_column_name("exploring_novel", "whisker_side"))
        .unwrap();
    assert_eq!(side.str().unwrap().get(0), Some("left"));
}

#[test]
fn posture_frames_and_inside_centroid_are_not_rescued_by_whisker() {
    let mut h = heuristic(true);
    h.posture_col = Some("posture".into());
    assert_eq!(raw_count(&h, frames(-0.05, -0.03, true)), 0);
    assert_eq!(raw_count(&h, frames(-0.05, -0.03, false)), N);
    // Body centroid inside the object: climbing, never observation.
    assert_eq!(raw_count(&heuristic(true), frames(0.0, 0.0, false)), 0);
}

#[test]
fn any_whisker_frame_rescues_a_bout_from_the_median_angle_filter() {
    let mut h = heuristic(true);
    h.angle_filter_mode = BoutFilterMode::PerBoutMedian;
    let df = h
        .evaluate(frames(-0.05, -0.03, false).lazy())
        .collect()
        .unwrap();
    // Head angle is ~100 degrees, so only the whisker rescue can accept the bout.
    let summary = h.summary(&df, &FrameTiming::cfr(FPS));
    assert_eq!(summary.true_frames, N as u64);

    let clock = BoutTiming::cfr(FPS, N).unwrap();
    let angle = df
        .column(&diag_column_name("exploring_novel", "within_angle_deg"))
        .unwrap()
        .f64()
        .unwrap();
    let nose_contact = df
        .column(&diag_column_name("exploring_novel", "nose_contact"))
        .unwrap()
        .bool()
        .unwrap();
    let filters = |contact| BoutFilterSpec {
        angle_mode: BoutFilterMode::PerBoutMedian,
        angle_deg: Some(angle),
        nose_contact: contact,
        max_angle_deg: 45.0,
        ..BoutFilterSpec::unfiltered()
    };
    let run = |contact| {
        object_exploration_with_timing(
            &df,
            "exploring_novel_raw",
            &clock,
            0.5,
            1.0,
            0.0,
            filters(contact),
        )
        .1
    };
    assert_eq!(
        run(Some(nose_contact)),
        0,
        "nose contact alone does not rescue"
    );
    let bout_contact = df
        .column(&diag_column_name("exploring_novel", "bout_contact"))
        .unwrap()
        .bool()
        .unwrap();
    assert_eq!(run(Some(bout_contact)), 1);
}

#[test]
fn posture_contact_cannot_rescue_a_bout_from_its_median_angle() {
    for whisker in [false, true] {
        for (contact, points_in, posture_proxy) in
            [(1, true, true), (4, false, true), (4, false, false)]
        {
            for exclude_posture in [false, true] {
                let mut h = heuristic(whisker);
                h.max_angle_deg = 45.0;
                h.max_gap_seconds = 1.0;
                h.angle_filter_mode = BoutFilterMode::PerBoutMedian;
                h.posture_col = exclude_posture.then(|| "posture".into());
                let toward = |i| i == 0 || i == N - 1 || i == contact && points_in;
                let nose = |i| {
                    if i == contact {
                        0.022
                    } else if toward(i) {
                        0.03
                    } else {
                        0.06
                    }
                };
                let dx = |i| if toward(i) { -1.0 } else { 1.0 };
                let samples = df! {
                    "nose_x" => (0..N).map(nose).collect::<Vec<_>>(), "nose_y" => vec![0.0; N],
                    "center_ear_x" => (0..N).map(|i| nose(i) - 0.01 * dx(i)).collect::<Vec<_>>(),
                    "center_ear_y" => vec![0.0; N],
                    // For the non-proxy gap control an inside centroid blocks frame admission.
                    "mouse_center_x" => (0..N).map(|i| if i == contact && !posture_proxy { 0.0 } else { 0.10 }).collect::<Vec<_>>(),
                    "mouse_center_y" => vec![0.0; N],
                    "snout_dx" => (0..N).map(dx).collect::<Vec<_>>(), "snout_dy" => vec![0.0; N],
                    "posture" => (0..N).map(|i| i == contact && posture_proxy).collect::<Vec<_>>(),
                }.unwrap();
                let mut df = h.evaluate(samples.lazy()).collect().unwrap();
                let raw_col = "exploring_novel_raw";
                let raw = df.column(raw_col).unwrap().bool().unwrap();
                let rescued = !exclude_posture || !posture_proxy;
                assert_eq!(
                    raw.get(contact),
                    Some(posture_proxy && (points_in || !exclude_posture))
                );
                let diag = |key| diag_column_name("exploring_novel", key);
                let nose_contact = df.column(&diag("nose_contact")).unwrap().bool().unwrap();
                assert_eq!(nose_contact.get(contact), Some(true));
                assert_eq!(nose_contact.sum(), Some(1));
                let contacts = df.column(&h.bout_contact_col()).unwrap().bool().unwrap();
                let clock = BoutTiming::cfr(FPS, N).unwrap();
                let (seconds, bouts, mut mask) = object_exploration_with_timing(
                    &df,
                    raw_col,
                    &clock,
                    h.min_bout_seconds,
                    h.max_gap_seconds,
                    0.0,
                    BoutFilterSpec {
                        angle_mode: h.angle_filter_mode,
                        max_angle_deg: h.max_angle_deg,
                        angle_deg: Some(
                            df.column(&diag("within_angle_deg")).unwrap().f64().unwrap(),
                        ),
                        nose_contact: Some(contacts),
                        ..BoutFilterSpec::unfiltered()
                    },
                );
                let expected = u32::from(rescued);
                assert_eq!(bouts, expected);
                assert_eq!(contacts.get(contact), Some(rescued));
                assert_eq!(
                    df.column(&diag("bout_contact")).is_ok(),
                    whisker || exclude_posture
                );
                let timing = FrameTiming::cfr(FPS);
                let summary = h.summary(&df, &timing);
                assert_eq!(summary.true_frames, if rescued { N as u64 } else { 0 });
                assert_eq!(summary.seconds, seconds);
                mask.rename(h.final_toleranced_col().into());
                df.with_column(mask.into_column()).unwrap();
                let a = h.attribution_summary(&df, &timing);
                assert_eq!(a.frames_nose_contact, 1);
                assert_eq!(a.bouts_post_merge, 1);
                assert_eq!(a.bouts_rescued_by_contact_override, expected);
                assert_eq!(a.bouts_removed_by_angle_filter, 1 - expected);
                assert_eq!(a.final_valid_bouts, expected);
                assert_eq!(a.frames_after_tolerance, summary.true_frames);
            }
        }
    }
}

#[test]
fn only_non_posture_fan_hit_in_bridged_gap_rescues_high_angle_bout() {
    const HIT: usize = 4;
    let toward = |i| !(2..N - 2).contains(&i);
    let nose_x = |i| {
        if i == HIT {
            0.006
        } else if toward(i) {
            0.03
        } else {
            0.06
        }
    };
    let y = |i| if i == HIT { -0.03 } else { 0.0 };
    let dx = |i| if toward(i) { -1.0 } else { 1.0 };
    let mut h = heuristic(true);
    h.max_angle_deg = 45.0;
    h.max_gap_seconds = 1.0;
    h.angle_filter_mode = BoutFilterMode::PerBoutMedian;
    h.posture_col = Some("posture".into());
    for proxy in [false, true] {
        let samples = df! {
            "nose_x" => (0..N).map(nose_x).collect::<Vec<_>>(),
            "nose_y" => (0..N).map(y).collect::<Vec<_>>(),
            "center_ear_x" => (0..N).map(|i| nose_x(i) - 0.01 * dx(i)).collect::<Vec<_>>(),
            "center_ear_y" => (0..N).map(y).collect::<Vec<_>>(),
            // The inside centroid keeps the hit in the gap in both cases.
            "mouse_center_x" => (0..N).map(|i| if i == HIT { 0.0 } else { 0.10 }).collect::<Vec<_>>(),
            "mouse_center_y" => [0.0; N],
            "snout_dx" => (0..N).map(dx).collect::<Vec<_>>(),
            "snout_dy" => [0.0; N],
            "posture" => (0..N).map(|i| i == HIT && proxy).collect::<Vec<_>>(),
        }.unwrap();
        let mut df = h.evaluate(samples.lazy()).collect().unwrap();
        let raw_col = "exploring_novel_raw";
        let raw = df.column(raw_col).unwrap().bool().unwrap();
        let diag = |key| diag_column_name("exploring_novel", key);
        let hits = df.column(&diag("whisker_hit")).unwrap().bool().unwrap();
        for i in 0..N {
            assert_eq!(raw.get(i), Some(toward(i)));
            assert_eq!(hits.get(i), Some(i == HIT));
        }
        let timing = FrameTiming::cfr(FPS);
        let rescued = u32::from(!proxy);
        let (_, bouts, mut mask) = object_exploration_with_timing(
            &df,
            raw_col,
            &BoutTiming::cfr(FPS, N).unwrap(),
            h.min_bout_seconds,
            h.max_gap_seconds,
            0.0,
            BoutFilterSpec {
                angle_mode: h.angle_filter_mode,
                max_angle_deg: h.max_angle_deg,
                angle_deg: Some(df.column(&diag("within_angle_deg")).unwrap().f64().unwrap()),
                nose_contact: Some(df.column(&h.bout_contact_col()).unwrap().bool().unwrap()),
                ..BoutFilterSpec::unfiltered()
            },
        );
        assert_eq!(bouts, rescued);
        mask.rename(h.final_toleranced_col().into());
        df.with_column(mask.into_column()).unwrap();
        let a = h.attribution_summary(&df, &timing);
        assert_eq!(a.frames_nose_contact, 0);
        assert_eq!(a.bouts_post_merge, 1);
        assert_eq!(a.final_valid_bouts, rescued);
        assert_eq!(a.bouts_rescued_by_contact_override, rescued);
        assert_eq!(a.bouts_removed_by_angle_filter, 1 - rescued);
        if !proxy {
            assert!(a.median_head_angle_per_bout[0] > h.max_angle_deg);
        }
    }
}

#[test]
fn whisker_component_joins_the_decomposition_only_when_enabled() {
    let labels = |whisker| {
        heuristic(whisker)
            .decomposition()
            .unwrap()
            .components
            .into_iter()
            .map(|c| c.label)
            .collect::<Vec<_>>()
    };
    assert!(!labels(false).contains(&"whisker_hit".to_string()));
    assert_eq!(labels(true).last().unwrap(), "whisker_hit");
}

#[test]
fn invalid_params_explain_the_valid_ranges() {
    let bad = WhiskerFanParams {
        apex_fraction: 2.0,
        ..Default::default()
    };
    assert!(
        bad.validate()
            .unwrap_err()
            .contains("apex_fraction in [0,1]")
    );
    let bad = WhiskerFanParams {
        half_angle_deg: 90.0,
        ..WhiskerFanParams::default()
    };
    let error = bad.validate().unwrap_err();
    assert!(error.contains("half_angle_deg"), "{error}");
    WhiskerFanParams::default().validate().unwrap();
}

#[test]
fn fan_heuristic_reports_its_name() {
    let shape = ObjectShape::Circle(Circle::new(0.0, 0.0, 0.02));
    let h = WhiskerFanHeuristic {
        spec: WhiskerFanSpec::new(WhiskerFanParams::default(), &shape),
        ear_coords: CoordinateColumns::new("ex", "ey"),
        nose_coords: CoordinateColumns::new("nx", "ny"),
        name: "fan_a".into(),
        result_column: None,
        shared: None,
    };
    assert_eq!(h.name(), "fan_a");
}

#[test]
fn fan_heuristic_marks_hits_sides_and_treats_missing_pose_as_a_miss() {
    let spec = WhiskerFanSpec::new(
        WhiskerFanParams::default(),
        &ObjectShape::Circle(Circle::new(0.0, 0.0, 0.02)),
    );
    let fan = WhiskerFanHeuristic {
        spec,
        ear_coords: CoordinateColumns::new("center_ear_x", "center_ear_y"),
        nose_coords: CoordinateColumns::new("nose_x", "nose_y"),
        name: "fan".into(),
        result_column: None,
        shared: None,
    };
    assert_eq!(fan.name(), "fan");
    assert_eq!(fan.result_column(), "fan");
    assert_eq!(diag_column_name("fan", "side"), fan.side_col());
    assert_eq!(
        diag_column_name("fan", "nearest_hit_distance_m"),
        fan.distance_col()
    );
    // Frame 0 hits; frame 1 lacks the nose pose.
    let df = df! {
        "nose_x" => [Some(0.006), None], "nose_y" => [Some(-0.03), Some(-0.03)],
        "center_ear_x" => [Some(-0.004), Some(-0.004)], "center_ear_y" => [Some(-0.03), Some(-0.03)],
    }
    .unwrap();
    let out = fan.evaluate(df.clone().lazy()).collect().unwrap();
    let hit = out.column("fan").unwrap().bool().unwrap();
    assert_eq!(
        hit.into_iter().collect::<Vec<_>>(),
        [Some(true), Some(false)]
    );
    let side = out.column(&fan.side_col()).unwrap().str().unwrap();
    assert_eq!((side.get(0), side.get(1)), (Some("left"), None));
    let distance = out.column(&fan.distance_col()).unwrap().f64().unwrap();
    assert!(distance.get(0).unwrap() > 0.0 && distance.get(1).is_none());

    let renamed = WhiskerFanHeuristic {
        result_column: Some("fan_hit".into()),
        ..fan
    };
    assert_eq!(renamed.result_column(), "fan_hit");
    let out = renamed.evaluate(df.lazy()).collect().unwrap();
    assert!(out.column("fan_hit").is_ok() && out.column("fan").is_err());
}

#[test]
fn explicit_enabled_wins_over_the_environment() {
    use bekiper_feature::heuristic::solo::whisker_config::WhiskerEnv;
    let lookup = |key: &str| (key == "BEKIPER_NORT_WHISKER_ENABLED").then(|| "garbage".to_string());
    let env = WhiskerEnv {
        enabled: Some(false),
        ..Default::default()
    }
    .with_env(lookup)
    .unwrap();
    assert_eq!(env.enabled, Some(false));
    assert!(WhiskerEnv::default().with_env(lookup).is_err());
}

#[test]
fn head_scaled_fan_uses_one_median_head_length_per_recording() {
    // Ear midpoint to nose is 0.02 m in frames 0-1 and 0.1 m in frame 3; the
    // missing and NaN noses are skipped, so the median head length is 0.02 m
    // and the scaled radius 0.01 * 0.02 / 0.01.
    let df = df! {
        "center_ear_x" => [Some(0.0), Some(0.0), Some(0.0), Some(1.0), Some(0.0)],
        "center_ear_y" => [Some(0.0), Some(0.0), Some(0.0), Some(1.0), Some(0.0)],
        "nose_x" => [Some(0.02), Some(0.02), None, Some(1.1), Some(f64::NAN)],
        "nose_y" => [Some(0.0), Some(0.0), Some(0.0), Some(1.0), Some(0.0)],
    }
    .unwrap();
    // Apex (0.018, 0); the object sits 0.014 m away in the left fan.
    let object = ObjectShape::Circle(Circle::new(0.018, 0.015, 0.001));
    let fan = |head_reference_m| WhiskerFanHeuristic {
        spec: WhiskerFanSpec::new(
            WhiskerFanParams {
                length_m: 0.01,
                head_reference_m,
                ..WhiskerFanParams::default()
            },
            &object,
        ),
        ear_coords: CoordinateColumns::new("center_ear_x", "center_ear_y"),
        nose_coords: CoordinateColumns::new("nose_x", "nose_y"),
        name: "fan".into(),
        result_column: None,
        shared: None,
    };
    let hits = |out: &DataFrame| {
        out.column("fan")
            .unwrap()
            .bool()
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>()
    };
    let scaled = fan(Some(0.01));
    let out = scaled.evaluate(df.clone().lazy()).collect().unwrap();
    assert_eq!(
        hits(&out),
        [
            Some(true),
            Some(true),
            Some(false),
            Some(false),
            Some(false)
        ]
    );
    let length = out.column(&scaled.length_col()).unwrap().f64().unwrap();
    assert!(
        length
            .into_iter()
            .all(|l| (l.unwrap() - 0.02).abs() < 1e-12)
    );

    let fixed = fan(None);
    let out = fixed.evaluate(df.lazy()).collect().unwrap();
    assert_eq!(hits(&out), [Some(false); 5]);
    assert!(out.column(&fixed.length_col()).is_err());
}
