//! Tiered review visualizations: which figures an article and a reviewer
//! package show, and at what depth (1 essential, 2 supporting, 3 detailed; an
//! absent class rank means that class cannot show the item).
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::{ExperimentDescriptor, TrialFacts, experiment_key};
use crate::error::{BekiperError, Result};

/// Where a visualization lives: the experiment pages or one trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualizationScope {
    Experiment,
    Trial,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualizationKind {
    Endpoint,
    Distribution,
    Overview,
    Decisions,
    Timelines,
    States,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualizationItem {
    pub id: String,
    pub title: String,
    pub scope: VisualizationScope,
    pub kind: VisualizationKind,
    /// 1 essential, 2 supporting, 3 detailed; `None` unavailable in an article.
    pub article_tier: Option<u8>,
    /// 1 essential, 2 supporting, 3 detailed; `None` unavailable in the review.
    pub review_tier: Option<u8>,
    /// Recorded endpoint the figure plots.
    pub endpoint: Option<String>,
}

fn every_tier() -> u8 {
    3
}

/// `[review.visualizations]` and `[review.trial_visualizations.<analysis_id>]`.
/// A tier of 0 disables that class; explicit `include`/`exclude` ids beat the
/// tier limits, and `exclude` beats `include`. The default selects every tier
/// (what review packages emitted before tiers existed), so narrowing is an
/// explicit opt-in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisualizationSelection {
    #[serde(default = "every_tier")]
    pub article_tier: u8,
    #[serde(default = "every_tier")]
    pub review_tier: u8,
    #[serde(default)]
    pub include: Vec<String>,
    #[serde(default)]
    pub exclude: Vec<String>,
}

impl Default for VisualizationSelection {
    fn default() -> Self {
        Self {
            article_tier: 3,
            review_tier: 3,
            include: Vec::new(),
            exclude: Vec::new(),
        }
    }
}

fn invalid(message: String) -> BekiperError {
    BekiperError::Config(format!("review.visualizations: {message}"))
}

impl VisualizationSelection {
    /// Whether a catalog item is shown; the article and review tiers are
    /// independent and their selections are unioned.
    pub fn selects(&self, item: &VisualizationItem) -> bool {
        if self.exclude.iter().any(|id| id == &item.id) {
            return false;
        }
        if self.include.iter().any(|id| id == &item.id) {
            return true;
        }
        let article = self.article_tier > 0
            && item
                .article_tier
                .is_some_and(|tier| tier <= self.article_tier);
        let review = self.review_tier > 0
            && item
                .review_tier
                .is_some_and(|tier| tier <= self.review_tier);
        article || review
    }

    /// Tiers are 0..=3 and every include/exclude id must name a catalog item.
    pub fn validate(&self, catalog: &[VisualizationItem]) -> Result<()> {
        for (name, tier) in [
            ("article_tier", self.article_tier),
            ("review_tier", self.review_tier),
        ] {
            if tier > 3 {
                return Err(invalid(format!("{name} {tier} is outside 0..=3")));
            }
        }
        let ids: BTreeSet<&str> = catalog.iter().map(|item| item.id.as_str()).collect();
        for (name, list) in [("include", &self.include), ("exclude", &self.exclude)] {
            if let Some(id) = list.iter().find(|id| !ids.contains(id.as_str())) {
                return Err(invalid(format!("{name} names unknown visualization {id}")));
            }
        }
        Ok(())
    }
}

fn endpoint_label(name: &str, label: Option<&str>) -> String {
    label.map_or_else(|| name.replace('_', " "), str::to_string)
}

fn push_endpoint_pair(
    items: &mut Vec<VisualizationItem>,
    name: &str,
    label: String,
    article: u8,
    review: u8,
) {
    items.push(VisualizationItem {
        id: format!("endpoint.{name}"),
        title: label.clone(),
        scope: VisualizationScope::Experiment,
        kind: VisualizationKind::Endpoint,
        article_tier: Some(article),
        review_tier: Some(review),
        endpoint: Some(name.to_string()),
    });
    items.push(VisualizationItem {
        id: format!("distribution.{name}"),
        title: format!("Distribution of {label}"),
        scope: VisualizationScope::Experiment,
        kind: VisualizationKind::Distribution,
        article_tier: Some(3),
        review_tier: Some(3),
        endpoint: Some(name.to_string()),
    });
}

/// Experiment-level figure catalog: declared endpoints plus the endpoints a
/// recording actually observed.
pub trait ExperimentVisualizations {
    fn visualizations(&self, endpoints: &[String]) -> Vec<VisualizationItem>;
}

impl ExperimentVisualizations for ExperimentDescriptor {
    fn visualizations(&self, endpoints: &[String]) -> Vec<VisualizationItem> {
        let mut items = Vec::with_capacity(2 * (self.endpoints.len() + endpoints.len()));
        let mut seen = BTreeSet::new();
        for e in &self.endpoints {
            if !seen.insert(e.name.as_str()) {
                continue;
            }
            push_endpoint_pair(
                &mut items,
                &e.name,
                endpoint_label(&e.name, e.label.as_deref()),
                e.article_rank(),
                e.review_rank(),
            );
        }
        for name in endpoints {
            if name.is_empty() || !seen.insert(name.as_str()) {
                continue;
            }
            push_endpoint_pair(&mut items, name, endpoint_label(name, None), 3, 3);
        }
        items
    }
}

/// The per-trial figures an inspection manifest can offer. A kind is only
/// catalogued when the manifest recorded evidence for it.
pub trait TrialVisualizations {
    fn visualizations(&self) -> Vec<VisualizationItem>;
}

impl TrialVisualizations for TrialFacts {
    fn visualizations(&self) -> Vec<VisualizationItem> {
        let descriptor = self.descriptor();
        let name = if descriptor.task_type.is_empty() && !self.task_type.is_empty() {
            experiment_key(&self.task_type)
        } else {
            descriptor.short_name.clone()
        };
        let has = |kinds: &[&str]| kinds.iter().any(|kind| self.feature_kinds.contains(*kind));
        let item = |id: &str,
                    title: String,
                    kind: VisualizationKind,
                    article_tier: Option<u8>,
                    review_tier: Option<u8>| VisualizationItem {
            id: id.into(),
            title,
            scope: VisualizationScope::Trial,
            kind,
            article_tier,
            review_tier,
            endpoint: None,
        };

        let mut items = vec![item(
            "trial.overview",
            format!("{name} overview"),
            VisualizationKind::Overview,
            Some(2),
            Some(1),
        )];
        if has(&["heuristic_decomposition", "heuristic"]) {
            items.push(item(
                "trial.decisions",
                "Method decisions".into(),
                VisualizationKind::Decisions,
                None,
                Some(2),
            ));
        }
        if has(&[
            "time_series",
            "heuristic",
            "heuristic_decomposition",
            // The renderer draws a scored band per variant from these too.
            "heuristic_cloud",
            "zone",
            "arm_sequence",
        ]) {
            items.push(item(
                "trial.timelines",
                "Trial timelines".into(),
                VisualizationKind::Timelines,
                Some(2),
                Some(2),
            ));
        }
        if has(&["state_distribution"]) {
            items.push(item(
                "trial.states",
                "Behavioural states".into(),
                VisualizationKind::States,
                None,
                Some(3),
            ));
        }
        items
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiment::{descriptor, descriptors};

    fn item(
        id: &str,
        scope: VisualizationScope,
        article: Option<u8>,
        review: Option<u8>,
    ) -> VisualizationItem {
        VisualizationItem {
            id: id.into(),
            title: id.into(),
            scope,
            kind: VisualizationKind::Endpoint,
            article_tier: article,
            review_tier: review,
            endpoint: None,
        }
    }

    fn selection(article: u8, review: u8) -> VisualizationSelection {
        VisualizationSelection {
            article_tier: article,
            review_tier: review,
            ..Default::default()
        }
    }

    fn facts(task_type: &str, kinds: &[&str]) -> TrialFacts {
        TrialFacts {
            task_type: task_type.into(),
            feature_kinds: kinds.iter().map(|k| (*k).to_string()).collect(),
            ..Default::default()
        }
    }

    fn trial_item(
        items: &[VisualizationItem],
        kind: VisualizationKind,
    ) -> Option<&VisualizationItem> {
        items.iter().find(|i| i.kind == kind)
    }

    #[test]
    fn selection_tiers_are_cumulative_and_zero_disables_a_class() {
        let one = item("one", VisualizationScope::Experiment, Some(1), None);
        let two = item("two", VisualizationScope::Experiment, Some(2), None);
        let three = item("three", VisualizationScope::Experiment, Some(3), None);

        let sel = selection(2, 0);
        assert!(sel.selects(&one));
        assert!(sel.selects(&two));
        assert!(!sel.selects(&three));

        let sel = selection(3, 0);
        assert!([&one, &two, &three].iter().all(|i| sel.selects(i)));

        let off = selection(0, 0);
        assert!([&one, &two, &three].iter().all(|i| !off.selects(i)));
    }

    #[test]
    fn article_and_review_classes_are_independent() {
        let article = item("article", VisualizationScope::Trial, Some(1), None);
        let deep_article = item(
            "deep_article",
            VisualizationScope::Experiment,
            Some(2),
            None,
        );
        let review = item("review", VisualizationScope::Experiment, None, Some(3));
        let deep_review = item("deep_review", VisualizationScope::Trial, Some(3), Some(2));

        let sel = selection(1, 3);
        assert!(sel.selects(&article));
        assert!(!sel.selects(&deep_article));
        assert!(sel.selects(&review));
        assert!(sel.selects(&deep_review));

        let review_only = selection(0, 2);
        assert!(!review_only.selects(&article));
        assert!(!review_only.selects(&deep_article));
        assert!(!review_only.selects(&review));
        assert!(review_only.selects(&deep_review));
    }

    #[test]
    fn include_and_exclude_beat_the_tier_limits() {
        let deep = item("deep", VisualizationScope::Experiment, Some(3), Some(3));
        let shallow = item("shallow", VisualizationScope::Experiment, Some(1), Some(1));

        let mut sel = selection(1, 1);
        assert!(!sel.selects(&deep));
        sel.include = vec!["deep".into()];
        assert!(sel.selects(&deep));

        sel.exclude = vec!["deep".into()];
        assert!(!sel.selects(&deep), "exclusion wins over include");
        assert!(sel.selects(&shallow));

        sel.include = vec!["shallow".into()];
        sel.exclude = vec!["shallow".into()];
        assert!(!sel.selects(&shallow), "exclusion wins over include");
    }

    #[test]
    fn validate_rejects_bad_tiers_and_unknown_ids() {
        let catalog = [
            item(
                "endpoint.DI",
                VisualizationScope::Experiment,
                Some(1),
                Some(1),
            ),
            item(
                "distribution.DI",
                VisualizationScope::Experiment,
                Some(3),
                Some(3),
            ),
            item(
                "trial.overview",
                VisualizationScope::Trial,
                Some(2),
                Some(1),
            ),
        ];
        assert!(selection(3, 3).validate(&catalog).is_ok());
        assert!(selection(0, 0).validate(&catalog).is_ok());

        for bad in [selection(4, 1), selection(1, 4)] {
            let err = bad.validate(&catalog).unwrap_err();
            assert!(err.to_string().contains("tier"), "{err}");
        }

        let mut sel = selection(1, 1);
        sel.include = vec!["endpoint.nope".into()];
        let err = sel.validate(&catalog).unwrap_err();
        assert!(err.to_string().contains("endpoint.nope"), "{err}");

        let mut sel = selection(1, 1);
        sel.exclude = vec!["trial.nope".into()];
        let err = sel.validate(&catalog).unwrap_err();
        assert!(err.to_string().contains("trial.nope"), "{err}");

        let mut sel = selection(2, 2);
        sel.include = vec!["endpoint.DI".into(), "trial.overview".into()];
        sel.exclude = vec!["distribution.DI".into()];
        assert!(sel.validate(&catalog).is_ok());
    }

    #[test]
    fn selection_serde_defaults_to_every_tier() {
        let parsed: VisualizationSelection = toml::from_str("").unwrap();
        assert_eq!(parsed, VisualizationSelection::default());
        assert_eq!((parsed.article_tier, parsed.review_tier), (3, 3));
        assert!(parsed.include.is_empty() && parsed.exclude.is_empty());
        assert!(toml::from_str::<VisualizationSelection>("article_tier = 4").is_ok());
        assert!(toml::from_str::<VisualizationSelection>("colour = 1").is_err());
    }

    #[test]
    fn built_in_catalogs_cover_every_declared_endpoint() {
        let mut declared = 0;
        for d in descriptors() {
            let items = d.visualizations(&[]);
            assert_eq!(items.len(), 2 * d.endpoints.len(), "{}", d.id);
            for e in &d.endpoints {
                declared += 1;
                let endpoint = items
                    .iter()
                    .find(|i| i.id == format!("endpoint.{}", e.name))
                    .unwrap_or_else(|| panic!("{}: endpoint.{}", d.id, e.name));
                assert_eq!(endpoint.kind, VisualizationKind::Endpoint);
                assert_eq!(endpoint.scope, VisualizationScope::Experiment);
                assert_eq!(endpoint.endpoint.as_deref(), Some(e.name.as_str()));
                assert_eq!(endpoint.article_tier, Some(e.article_rank()));
                assert_eq!(endpoint.review_tier, Some(e.review_rank()));
                assert!(!endpoint.title.is_empty(), "{}", endpoint.id);

                let distribution = items
                    .iter()
                    .find(|i| i.id == format!("distribution.{}", e.name))
                    .unwrap_or_else(|| panic!("{}: distribution.{}", d.id, e.name));
                assert_eq!(distribution.kind, VisualizationKind::Distribution);
                assert_eq!(distribution.scope, VisualizationScope::Experiment);
                assert_eq!(distribution.endpoint.as_deref(), Some(e.name.as_str()));
                assert_eq!(
                    (distribution.article_tier, distribution.review_tier),
                    (Some(3), Some(3))
                );
                assert!(!distribution.title.is_empty(), "{}", distribution.id);
            }
            let ids: BTreeSet<_> = items.iter().map(|i| i.id.as_str()).collect();
            assert_eq!(ids.len(), items.len(), "{}: duplicate ids", d.id);
        }
        assert_eq!(
            declared,
            descriptors()
                .iter()
                .map(|d| d.endpoints.len())
                .sum::<usize>()
        );
    }

    #[test]
    fn essential_group_plots_are_explicit_per_experiment() {
        for (key, want) in [
            ("oft", &["total_distance_m", "center_time_pct"][..]),
            ("nort", &["DI"][..]),
            ("ymaze", &["spontaneous_alternation_pct"][..]),
            (
                "cheeseboard",
                &["seconds_to_find_reward", "search_path_distance_meters"][..],
            ),
        ] {
            let d = descriptor(key).unwrap();
            let items = d.visualizations(
                &d.endpoints
                    .iter()
                    .map(|e| e.name.clone())
                    .collect::<Vec<_>>(),
            );
            let essential: Vec<_> = items
                .iter()
                .filter(|i| i.kind == VisualizationKind::Endpoint)
                .filter(|i| i.article_tier == Some(1) && i.review_tier == Some(1))
                .map(|i| i.endpoint.as_deref().unwrap())
                .collect();
            assert_eq!(essential, want, "{key}");
        }

        let oft = descriptor("oft").unwrap();
        let criteria = oft.criteria();
        assert_eq!(criteria.len(), 6);
        let items = oft.visualizations(&criteria);
        let endpoint_items: Vec<_> = items
            .iter()
            .filter(|i| i.kind == VisualizationKind::Endpoint)
            .collect();
        assert_eq!(
            endpoint_items.len(),
            oft.endpoints.len(),
            "every declared endpoint stays catalogued"
        );
        assert!(criteria.iter().all(|name| {
            endpoint_items
                .iter()
                .any(|i| i.endpoint.as_deref() == Some(name))
        }));
        let speed = endpoint_items
            .iter()
            .find(|i| i.endpoint.as_deref() == Some("mean_speed_m_per_s"))
            .unwrap();
        assert_eq!((speed.article_tier, speed.review_tier), (Some(2), Some(2)));
    }

    #[test]
    fn observed_endpoints_join_the_catalog_at_detailed_tier() {
        let d = descriptor("oft").unwrap();
        let observed = ["novel_metric", "total_distance_m", "novel_metric"];
        let items = d.visualizations(&observed.iter().map(|e| e.to_string()).collect::<Vec<_>>());

        let novel: Vec<_> = items
            .iter()
            .filter(|i| i.endpoint.as_deref() == Some("novel_metric"))
            .collect();
        assert_eq!(novel.len(), 2, "endpoint + distribution");
        assert!(
            novel
                .iter()
                .all(|i| i.article_tier == Some(3) && i.review_tier == Some(3))
        );
        assert_eq!(
            items
                .iter()
                .filter(|i| i.endpoint.as_deref() == Some("total_distance_m"))
                .count(),
            2,
            "declared endpoints are not duplicated"
        );
        let essential = selection(1, 1);
        assert!(novel.iter().all(|i| !essential.selects(i)));
        assert!(
            novel
                .iter()
                .all(|i| VisualizationSelection::default().selects(i))
        );
    }

    #[test]
    fn overview_is_always_available() {
        let items = facts("", &[]).visualizations();
        assert_eq!(items.len(), 1);
        let overview = &items[0];
        assert_eq!(overview.scope, VisualizationScope::Trial);
        assert_eq!(overview.kind, VisualizationKind::Overview);
        assert_eq!(
            (overview.article_tier, overview.review_tier),
            (Some(2), Some(1))
        );
        assert!(!overview.title.is_empty());
        assert_eq!(
            facts("object_recognition", &[]).visualizations()[0].title,
            "NORT overview"
        );
        assert_eq!(
            facts("rotarod", &[]).visualizations()[0].title,
            "rotarod overview"
        );
    }

    #[test]
    fn decisions_need_heuristic_evidence() {
        for kind in ["heuristic_decomposition", "heuristic"] {
            let items = facts("open_field", &["center_periphery", kind]).visualizations();
            let decisions = trial_item(&items, VisualizationKind::Decisions).unwrap();
            assert_eq!(
                (decisions.article_tier, decisions.review_tier),
                (None, Some(2))
            );
        }
        let items = facts("open_field", &["center_periphery", "time_series"]).visualizations();
        assert!(trial_item(&items, VisualizationKind::Decisions).is_none());
    }

    #[test]
    fn timelines_need_a_sequence_feature() {
        for kind in [
            "time_series",
            "heuristic",
            "heuristic_decomposition",
            "heuristic_cloud",
            "zone",
            "arm_sequence",
        ] {
            let items = facts("y_maze", &[kind]).visualizations();
            let timelines = trial_item(&items, VisualizationKind::Timelines).unwrap();
            assert_eq!(
                (timelines.article_tier, timelines.review_tier),
                (Some(2), Some(2)),
                "{kind}"
            );
        }
        let items = facts("y_maze", &["center_periphery", "state_distribution"]).visualizations();
        assert!(trial_item(&items, VisualizationKind::Timelines).is_none());
    }

    #[test]
    fn states_need_a_state_distribution() {
        let items = facts("open_field", &["state_distribution"]).visualizations();
        let states = trial_item(&items, VisualizationKind::States).unwrap();
        assert_eq!((states.article_tier, states.review_tier), (None, Some(3)));
        assert!(
            trial_item(
                &facts("open_field", &["center_periphery"]).visualizations(),
                VisualizationKind::States
            )
            .is_none()
        );
    }

    #[test]
    fn unavailable_trial_kinds_are_absent() {
        let items = facts("open_field", &["perimeter", "trajectory"]).visualizations();
        let kinds: Vec<_> = items.iter().map(|i| i.kind).collect();
        assert_eq!(kinds, [VisualizationKind::Overview]);
        assert_eq!(
            VisualizationScope::Trial,
            serde_json::from_str(&serde_json::to_string(&VisualizationScope::Trial).unwrap())
                .unwrap()
        );
        assert_eq!(
            serde_json::to_string(&VisualizationScope::Experiment).unwrap(),
            "\"experiment\""
        );
        assert_eq!(
            serde_json::to_string(&VisualizationKind::Distribution).unwrap(),
            "\"distribution\""
        );
    }
}
