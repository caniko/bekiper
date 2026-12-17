use bekiper_feature::heuristic::solo::whisker_config::{
    HeadScaledMethod, HeadScaledSpec, MetersSpec, WhiskerLengthSpec, WhiskerOverrides,
};

impl crate::object_recognition::ObjectRecognition {
    pub(crate) fn effective_exploration(&self) -> ExplorationOverrides {
        let fan = self.whisker_fan.as_ref();
        ExplorationOverrides {
            nose_max_distance: Some(self.nose_max_distance),
            contact_distance: Some(self.contact_distance),
            max_angle_deg: Some(self.max_angle_deg),
            max_nose_speed: Some(self.max_nose_speed),
            speed_filter_mode: Some(self.speed_filter_mode),
            angle_filter_mode: Some(self.angle_filter_mode),
            min_bout_seconds: Some(self.min_bout_seconds),
            max_gap_seconds: Some(self.max_gap_seconds),
            strict_boundaries: Some(self.strict_boundaries),
            min_total_exploration: Some(self.min_total_exploration),
            analysis_window_seconds: Some(self.analysis_window_seconds),
            window_mode: Some(self.window_mode),
            gap_density_threshold: Some(self.gap_density_threshold),
            perimeter_erosion_meters: Some(self.perimeter_erosion_meters),
            exclude_posture: Some(self.exclude_posture),
            enable_qualia: Some(self.enable_qualia),
            qualia_body_proximity_distance: Some(self.qualia_body_proximity_distance),
            qualia_whisker_distance: Some(self.qualia_whisker_distance),
            qualia_whisker_angle: Some(self.qualia_whisker_angle),
            qualia_olfaction_distance: Some(self.qualia_olfaction_distance),
            qualia_olfaction_angle: Some(self.qualia_olfaction_angle),
            merge_rules: Some(self.merge_rules.clone()),
            whisker: Some(WhiskerOverrides {
                enabled: Some(fan.is_some()),
                apex_fraction: fan.map(|p| p.apex_fraction),
                half_angle_deg: fan.map(|p| p.half_angle_deg),
                length: fan.map(|p| match p.head_reference_m {
                    Some(reference_head_meters) => WhiskerLengthSpec::HeadScaled(HeadScaledSpec {
                        method: HeadScaledMethod::HeadScaled,
                        reference_meters: p.length_m,
                        reference_head_meters,
                    }),
                    None => WhiskerLengthSpec::Meters(MetersSpec { meters: p.length_m }),
                }),
                age_days: self.whisker_age_days,
                length_source: self.whisker_length_source.clone(),
                age_table: None,
            }),
        }
    }
}

impl crate::radial_arm::YMaze {
    pub(crate) fn effective_overrides(&self) -> YMazeOverrides {
        YMazeOverrides {
            temporal_policy: Some(self.effective_temporal_policy()),
            threshold_geometry: Some(self.threshold_geometry),
            proximal_threshold: Some(self.proximal_threshold),
            principal_thresholds: Some(self.principal_thresholds.clone()),
            start_mode: Some(self.start_mode),
            apply_dwell_filter: Some(self.apply_dwell_filter),
            arm_membership_hysteresis: Some(self.arm_membership_hysteresis),
            latch_through_missing_pose: Some(self.latch_through_missing_pose),
            center_exclusivity: Some(self.center_exclusivity),
            zone_max_gap_seconds: Some(self.zone_max_gap_seconds),
            pose_gap_fill_seconds: Some(self.pose_gap_fill_seconds),
            zone_occupancy: Some(self.zone_occupancy),
        }
    }
}

impl crate::open_field::OpenFieldTest {
    pub(crate) fn effective_posture(&self) -> (RearingOverrides, GroomingOverrides) {
        (
            RearingOverrides {
                speed_window_seconds: self.params.rearing_speed_window_seconds,
                max_speed: Some(self.rearing_max_speed),
                max_body_length_ratio: Some(self.rearing_max_body_length_ratio),
                max_body_length: Some(self.rearing_max_body_length),
                forepaw_proximity: Some(self.rearing_forepaw_proximity),
            },
            GroomingOverrides {
                speed_window_seconds: self.params.grooming_speed_window_seconds,
                max_speed: Some(self.grooming_max_speed),
                max_body_length: Some(self.grooming_max_body_length),
                min_body_length: Some(self.grooming_min_body_length),
                forepaw_proximity: Some(self.grooming_forepaw_proximity),
            },
        )
    }
}
