use bekiper_feature::heuristic::{
    Heuristic,
    solo::{
        freezing::{FreezingDisplacementMode, FreezingHeuristic},
        grooming::GroomingHeuristic,
        rearing::RearingHeuristic,
    },
};
use polars::prelude::*;

fn active_seconds(h: &dyn Heuristic, poses: &DataFrame, fps: f64) -> f64 {
    let scored = h.evaluate(poses.clone().lazy()).collect().unwrap();
    scored
        .column(h.name())
        .unwrap()
        .bool()
        .unwrap()
        .sum()
        .unwrap() as f64
        / fps
}

#[test]
fn decimating_jittery_poses_preserves_net_motion_scores() {
    let mut legacy = Vec::new();
    let mut windowed = Vec::new();
    for stride in [1, 2, 4] {
        let fps = 30.0 / stride as f64;
        let (times, xs): (Vec<_>, Vec<_>) = (0..360)
            .step_by(stride)
            .map(|i| {
                let t = i as f64 / 30.0;
                let drift = 0.03 * (t - 4.0).clamp(0.0, 4.0);
                // Sub-millimetre localization jitter; subsample the same observations.
                let jitter = if i % 2 == 0 { 0.0004 } else { -0.0004 }
                    + if i % 8 < 4 { 0.0003 } else { -0.0003 };
                (t, drift + jitter)
            })
            .unzip();
        let n = times.len();
        let poses = df! {
            "elapsed_s" => times, "mouse_center_x" => xs, "mouse_center_y" => vec![0.0; n],
            // 4.5 cm satisfies both posture proxies' body-length predicates.
            "nose_x" => vec![0.045; n], "nose_y" => vec![0.0; n],
            "tail_base_x" => vec![0.0; n], "tail_base_y" => vec![0.0; n],
        }
        .unwrap();
        let freezing = FreezingHeuristic::default_for("mouse_center_x", "mouse_center_y", fps);
        let mut rearing = RearingHeuristic::new(fps);
        let mut grooming = GroomingHeuristic::new(fps);
        legacy.push(
            [&freezing as &dyn Heuristic, &rearing, &grooming]
                .map(|h| active_seconds(h, &poses, fps)),
        );
        let freezing = freezing.with_displacement_mode(FreezingDisplacementMode::NetDisplacement);
        rearing.speed_window_seconds = Some(1.0);
        grooming.speed_window_seconds = Some(1.0);
        windowed.push(
            [&freezing as &dyn Heuristic, &rearing, &grooming]
                .map(|h| active_seconds(h, &poses, fps)),
        );
    }
    for (column, metric) in ["freezing", "rearing", "grooming"].into_iter().enumerate() {
        assert!(
            windowed[0][column] > 5.0 && windowed[0][column] < 8.0,
            "{metric}: {windowed:?}"
        );
        for row in &windowed[1..] {
            assert!(
                (row[column] - windowed[0][column]).abs() <= 0.25,
                "{metric}: {windowed:?}"
            );
        }
        assert!(
            (legacy[2][column] - legacy[0][column]).abs() > 1.0,
            "{metric}: {legacy:?}"
        );
    }
}

#[test]
fn windowed_posture_speed_uses_elapsed_seconds_and_recovers_after_a_gap() {
    let poses = df! {
        "elapsed_s" => [0.0, 0.5, 1.0, 1.2, 1.6, 2.6],
        "mouse_center_x" => [Some(0.0), Some(0.003), Some(0.006), None, Some(0.002), Some(0.002)],
        "mouse_center_y" => [0.0; 6],
        "nose_x" => [0.045; 6], "nose_y" => [0.0; 6],
        "tail_base_x" => [0.0; 6], "tail_base_y" => [0.0; 6],
    }
    .unwrap();
    let mut rearing = RearingHeuristic::new(30.0);
    let mut grooming = GroomingHeuristic::new(30.0);
    rearing.speed_window_seconds = Some(1.0);
    grooming.speed_window_seconds = Some(1.0);
    for (h, expected) in [
        (
            &rearing as &dyn Heuristic,
            [false, false, true, false, false, true],
        ),
        (
            &grooming as &dyn Heuristic,
            [false, false, false, false, false, true],
        ),
    ] {
        let out = h.evaluate(poses.clone().lazy()).collect().unwrap();
        assert_eq!(
            out.column(h.name())
                .unwrap()
                .bool()
                .unwrap()
                .into_no_null_iter()
                .collect::<Vec<_>>(),
            expected,
            "{}",
            h.name()
        );
    }
}

#[test]
fn fractional_nominal_fps_uses_an_exact_posture_window_but_rounded_freezing() {
    let poses = df! {
        "mouse_center_x" => [0.0, 0.008, 0.006, 0.006, 0.006, 0.006, 0.006, 0.006, 0.006],
        "mouse_center_y" => [0.0; 9],
        "nose_x" => [0.045; 9], "nose_y" => [0.0; 9],
        "tail_base_x" => [0.0; 9], "tail_base_y" => [0.0; 9],
    }
    .unwrap();
    let mut grooming = GroomingHeuristic::new(7.5);
    grooming.speed_window_seconds = Some(1.0);
    // The target is halfway between the first two poses, giving 2 mm/s.
    let out = grooming.evaluate(poses.clone().lazy()).collect().unwrap();
    assert_eq!(
        out.column("grooming").unwrap().bool().unwrap().get(7),
        Some(false)
    );
    assert_eq!(
        out.column("grooming").unwrap().bool().unwrap().get(8),
        Some(true)
    );

    let freezing = FreezingHeuristic::default_for("mouse_center_x", "mouse_center_y", 7.5)
        .with_displacement_mode(FreezingDisplacementMode::NetDisplacement);
    // With no timestamps, freezing compares against the pose eight frames ago.
    let out = freezing.evaluate(poses.lazy()).collect().unwrap();
    assert_eq!(
        out.column("freezing").unwrap().bool().unwrap().get(8),
        Some(false)
    );
}
