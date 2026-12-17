#[test]
fn brief_mid_bout_dropout_is_latched_when_hysteresis_is_on() {
    let mut ymaze = synthetic_ymaze();
    ymaze.apply_dwell_filter = false;
    ymaze.zone_max_gap_seconds = 0.0;
    ymaze.start_mode = super::YMazeStartMode::VideoStart;

    let result = ymaze.full_analyze(mid_bout_tail_drop_input());

    assert_eq!(in_arm_a_values(&result), vec![true; 11]);
    assert_eq!(result.analysis.arm_sequence, ["A"]);
}

#[test]
fn brief_mid_bout_dropout_releases_without_hysteresis() {
    let mut ymaze = synthetic_ymaze();
    ymaze.apply_dwell_filter = false;
    ymaze.arm_membership_hysteresis = false;
    ymaze.zone_max_gap_seconds = 0.0;
    ymaze.start_mode = super::YMazeStartMode::VideoStart;

    let result = ymaze.full_analyze(mid_bout_tail_drop_input());

    assert_eq!(
        in_arm_a_values(&result),
        vec![
            true, true, true, true, true, false, true, true, true, true, true
        ]
    );
    assert_eq!(result.analysis.arm_sequence, ["A", "A"]);
}

#[test]
fn genuine_exit_still_releases_with_hysteresis() {
    let mut ymaze = synthetic_ymaze();
    ymaze.apply_dwell_filter = false;
    ymaze.zone_max_gap_seconds = 0.0;
    ymaze.start_mode = super::YMazeStartMode::VideoStart;

    let result = ymaze.full_analyze(genuine_exit_input());

    assert_eq!(
        in_arm_a_values(&result),
        vec![
            true, true, true, true, true, false, false, false, false, false, false
        ]
    );
    assert_eq!(result.analysis.arm_sequence, ["A"]);
}

#[test]
fn polygon_exit_releases_even_when_threshold_is_still_satisfied() {
    let mut ymaze = synthetic_ymaze();
    ymaze.apply_dwell_filter = false;
    ymaze.zone_max_gap_seconds = 0.0;
    ymaze.start_mode = super::YMazeStartMode::VideoStart;

    let result = ymaze.full_analyze(polygon_exit_input());

    assert_eq!(
        in_arm_a_values(&result),
        vec![true, true, true, true, true, false, true, true]
    );
    assert_eq!(result.analysis.arm_sequence, ["A", "A"]);
}

/// Head retreats to the proximal region while the tail stays past the line:
/// the arm stays latched, and the frame must not also count as centre.
fn latched_arm_retreat_input() -> LazyFrame {
    df! {
        "center_ear_x" => [0.9, 0.3, 0.0],
        "center_ear_y" => [0.0, 0.0, 0.0],
        "tail_base_x" => [0.9, 0.9, 0.0],
        "tail_base_y" => [0.0, 0.0, 0.0],
        "mouse_center_x" => [0.9, 0.6, 0.0],
        "mouse_center_y" => [0.0, 0.0, 0.0],
    }
    .unwrap()
    .lazy()
}

fn in_center_values(result: &super::YMazeResult) -> Vec<bool> {
    let column = result.evaluated_df.as_ref().unwrap().column("in_center");
    column
        .unwrap()
        .bool()
        .unwrap()
        .into_iter()
        .map(|value| value.unwrap_or(false))
        .collect()
}

fn centre_values(ymaze: &YMaze) -> Vec<bool> {
    let result = ymaze.full_analyze(latched_arm_retreat_input());
    assert_eq!(in_arm_a_values(&result), vec![true, true, false]);
    in_center_values(&result)
}

#[test]
fn latched_arm_frames_are_not_counted_as_center() {
    let mut ymaze = synthetic_three_arm_ymaze();
    ymaze.apply_dwell_filter = false;
    ymaze.zone_max_gap_seconds = 0.0;
    ymaze.start_mode = super::YMazeStartMode::VideoStart;
    assert!(ymaze.center_exclusivity, "exclusive_center is the default");
    assert_eq!(centre_values(&ymaze), vec![false, false, true]);
}

#[test]
fn legacy_center_overlap_policy_keeps_latched_arm_frames_in_center() {
    use crate::BehaviouralTask;
    let mut ymaze = synthetic_three_arm_ymaze();
    ymaze.apply_dwell_filter = false;
    ymaze.zone_max_gap_seconds = 0.0;
    ymaze.start_mode = super::YMazeStartMode::VideoStart;
    ymaze.select_replay_policy("legacy_center_overlap").unwrap();
    assert_eq!(centre_values(&ymaze), vec![false, true, true]);
    ymaze.select_replay_policy("exclusive_center").unwrap();
    assert_eq!(centre_values(&ymaze), vec![false, false, true]);
    assert!(ymaze.select_replay_policy("other").is_err());
}

#[test]
fn center_exclusivity_is_inert_without_hysteresis() {
    let mut ymaze = synthetic_three_arm_ymaze();
    ymaze.apply_dwell_filter = false;
    ymaze.arm_membership_hysteresis = false;
    ymaze.zone_max_gap_seconds = 0.0;
    ymaze.start_mode = super::YMazeStartMode::VideoStart;
    let on = ymaze.full_analyze(latched_arm_retreat_input());
    ymaze.center_exclusivity = false;
    let off = ymaze.full_analyze(latched_arm_retreat_input());
    assert_eq!(in_center_values(&on), in_center_values(&off));
}
