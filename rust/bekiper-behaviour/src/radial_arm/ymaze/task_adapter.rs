impl BehaviouralTask for YMaze {
    fn select_replay_policy(&mut self, policy: &str) -> std::result::Result<(), String> {
        self.center_exclusivity = match policy {
            "exclusive_center" => true,
            "legacy_center_overlap" => false,
            _ => return Err(format!("unknown Y-maze policy {policy}")),
        };
        Ok(())
    }
    fn provenance_settings(&self) -> serde_json::Value {
        let principal = self.uses_principal_entry_rule();
        let apply_dwell = !principal && self.apply_dwell_filter;
        serde_json::json!({
            "policy_version": if principal { "bekiper_ymaze_principal_2026_10_04_v1" }
                else if self.center_exclusivity { "ymaze-exclusive-center-main-line-v1" }
                else { "ymaze-legacy-center-overlap-main-line-v1" },
            "entry_rule": if principal { "dual_landmark_false_to_true_v1" } else { "configured_comparison_v1" },
            "center_policy": if self.center_exclusivity { "exclusive_center" } else { "legacy_center_overlap" },
            "center_exclusivity_effective": self.center_exclusivity && !principal && self.arm_membership_hysteresis,
            "latch_through_missing_pose": self.latch_through_missing_pose,
            "threshold_geometry": self.threshold_geometry,
            "params": self.params,
            "proximal_threshold": self.proximal_threshold,
            "apply_dwell_filter": apply_dwell,
            "min_dwell_seconds": if apply_dwell { self.params.min_dwell_seconds } else { 0.0 },
            "start_mode": self.start_mode,
            "arm_membership_hysteresis": !principal && self.arm_membership_hysteresis,
            "zone_max_gap_seconds": if principal { 0.0 } else { self.zone_max_gap_seconds },
            "pose_gap_fill_seconds": if principal { 0.0 } else { self.pose_gap_fill_seconds },
            "configured_mitigations": {
                "apply_dwell_filter": self.apply_dwell_filter,
                "min_dwell_seconds": self.params.min_dwell_seconds,
                "arm_membership_hysteresis": self.arm_membership_hysteresis,
                "latch_through_missing_pose": self.latch_through_missing_pose,
                "center_exclusivity": self.center_exclusivity,
                "zone_max_gap_seconds": self.zone_max_gap_seconds,
                "pose_gap_fill_seconds": self.pose_gap_fill_seconds,
            },
        })
    }
    fn task_type(&self) -> TaskType {
        TaskType::YMaze
    }

    fn effective_parameters(&self) -> Option<serde_json::Value> {
        let mut value = self.params.effective_parameters();
        value["ymaze"] = serde_json::json!({
            "temporal_policy": self.effective_temporal_policy(),
            "threshold_geometry": self.threshold_geometry,
            "proximal_threshold": self.proximal_threshold,
            "principal_thresholds": self.principal_thresholds,
            "start_mode": self.start_mode,
            "apply_dwell_filter": self.apply_dwell_filter,
            "arm_membership_hysteresis": self.arm_membership_hysteresis,
            "latch_through_missing_pose": self.latch_through_missing_pose,
            "center_exclusivity": self.center_exclusivity,
            "zone_max_gap_seconds": self.zone_max_gap_seconds,
            "pose_gap_fill_seconds": self.pose_gap_fill_seconds,
            "zone_occupancy": self.zone_occupancy,
        });
        Some(value)
    }

    fn heuristics(&self) -> Vec<Box<dyn Heuristic>> {
        self.heuristics_with_hysteresis(self.arm_membership_hysteresis)
    }

    fn analyze_detailed(
        &self,
        lf: LazyFrame,
        timing: &bekiper_core::video::FrameTiming,
    ) -> (crate::AnalysisResult, Option<TaskDetail>) {
        let heuristics = self.heuristics();
        let decompositions = crate::decompositions_from_heuristics(&heuristics);
        let result = self.full_analyze_timed(lf, timing);
        let mut col_names: Vec<String> = self.arm_col_names();
        col_names.push("in_center".to_string());
        col_names.push("freezing".to_string());
        let col_refs: Vec<&str> = col_names.iter().map(|s| s.as_str()).collect();
        let summaries = crate::summaries_from_df(
            result
                .evaluated_df
                .as_ref()
                .expect("evaluated_df is always Some after full_analyze"),
            &col_refs,
            timing,
        );
        let analysis = crate::AnalysisResult {
            task_type: self.task_type(),
            summaries,
            decompositions,
            evaluated_df: result.evaluated_df.clone(),
        };
        (analysis, Some(TaskDetail::YMaze(result)))
    }
}
