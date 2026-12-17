//! Corpus inference: which experiments, protocol steps, threshold contexts and
//! blocks a reviewer package shows, from per-trial facts plus overrides. Pure;
//! callers read the facts from disk.
use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use serde::{Deserialize, Serialize};

use super::{
    Archetype, Capability, Contexts, ExperimentDescriptor, Matcher, Section, VideoKind,
    VisualizationSelection, descriptor, descriptor_for, descriptors, experiment_key,
};
use crate::error::{BekiperError, Result};

/// What one trial directory records. Empty strings count as unrecorded.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrialFacts {
    /// Analysis ID (directory name under `data/`).
    pub id: String,
    /// `trial_context.json` `experiment.task_type`.
    pub task_type: String,
    pub recipe: Option<String>,
    /// Metrics-row `phase` (NORT `training`/`test`; OFT batch letter).
    pub phase: Option<String>,
    /// Session-context `stage`.
    pub stage: Option<String>,
    /// Metrics-row `timepoint`.
    pub timepoint: Option<String>,
    /// Session-context `phase_part` (`1` = pre, `2` = post).
    pub phase_part: Option<String>,
    /// Scoring variant: the `__<variant>` analysis-ID suffix.
    pub variant: Option<String>,
    pub analysis_role: Option<String>,
    /// Feature `kind`s of the inspection manifest.
    pub feature_kinds: BTreeSet<String>,
    /// Perimeter labels of the inspection manifest.
    pub perimeters: Vec<String>,
    pub has_video: bool,
    /// Keys of the recorded metrics row (empty without one).
    pub metrics_keys: BTreeSet<String>,
    /// Frozen experiment design descriptor recorded with the trial
    /// (`trial_context.json` `experiment.task_params.design`), when the run used a
    /// Pkl design. Presentation follows it without re-reading any source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment_descriptor: Option<ExperimentDescriptor>,
}

fn recorded(value: &Option<String>) -> Option<&str> {
    value.as_deref().filter(|v| !v.is_empty())
}

impl TrialFacts {
    /// The frozen recorded descriptor, else the built-in descriptor of the
    /// trial's task type.
    pub fn descriptor(&self) -> &ExperimentDescriptor {
        self.experiment_descriptor
            .as_ref()
            .unwrap_or_else(|| descriptor_for(&self.task_type))
    }

    /// The variant, else the `analysis_role` suffix (`ymaze__arm45` → `arm45`).
    pub fn variant(&self) -> Option<&str> {
        recorded(&self.variant).or_else(|| {
            recorded(&self.analysis_role)
                .and_then(|r| r.split_once("__"))
                .map(|(_, v)| v)
        })
    }

    /// `pre`/`post` from the metrics row, else the session `phase_part`.
    pub fn timepoint(&self) -> Option<&str> {
        recorded(&self.timepoint).or(match recorded(&self.phase_part) {
            Some("1") => Some("pre"),
            Some("2") => Some("post"),
            _ => None,
        })
    }

    fn field(&self, name: &str) -> Option<&str> {
        match name {
            "recipe" => recorded(&self.recipe),
            "phase" => recorded(&self.phase),
            "stage" => recorded(&self.stage),
            "timepoint" => self.timepoint(),
            "phase_part" => recorded(&self.phase_part),
            _ => None,
        }
    }
}

impl Matcher {
    pub fn matches(&self, trial: &TrialFacts) -> bool {
        [
            ("recipe", &self.recipe),
            ("phase", &self.phase),
            ("stage", &self.stage),
            ("timepoint", &self.timepoint),
            ("phase_part", &self.phase_part),
        ]
        .into_iter()
        .all(|(name, want)| match want.as_deref() {
            None => true,
            Some("") => trial.field(name).is_none(),
            Some(want) => trial.field(name) == Some(want),
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct CorpusFacts {
    pub trials: Vec<TrialFacts>,
}

/// `[review.presentation.<experiment>]`, keyed by descriptor key or id (or the
/// recorded task type of an experiment without a descriptor).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PresentationOverrides {
    pub experiments: BTreeMap<String, ExperimentOverride>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperimentOverride {
    pub title: Option<String>,
    pub short_name: Option<String>,
    /// Step id → label.
    #[serde(default)]
    pub steps: BTreeMap<String, String>,
    /// The one principal context variant.
    pub principal: Option<String>,
    /// Criteria endpoints in order (replaces the descriptor default).
    pub endpoints: Option<Vec<String>>,
    /// Visualization selection for this experiment (replaces the package default).
    #[serde(default)]
    pub visualizations: Option<VisualizationSelection>,
    /// Block ids not shown.
    #[serde(default)]
    pub hide: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResolvedPresentation {
    /// Experiments in protocol order.
    pub experiments: Vec<ResolvedExperiment>,
    /// Animal-page sections used, in order.
    pub sections: Vec<Section>,
    /// Analysis ID → where the trial sits.
    pub trials: BTreeMap<String, Placement>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResolvedExperiment {
    pub id: String,
    /// Assay key; the recorded task type for an experiment without a descriptor.
    pub key: String,
    /// The descriptor this experiment resolved from: the frozen recorded design,
    /// else the built-in one.
    #[serde(skip)]
    pub descriptor: ExperimentDescriptor,
    pub title: String,
    pub short_name: String,
    pub archetype: Archetype,
    pub render_cost: usize,
    /// Steps present, in protocol order.
    pub steps: Vec<ResolvedStep>,
    /// Contexts present, in display order.
    pub contexts: Vec<ResolvedContext>,
    pub endpoints: Vec<String>,
    /// Contract block ids shown.
    pub blocks: Vec<String>,
    pub capabilities: BTreeSet<Capability>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResolvedStep {
    pub id: String,
    pub label: String,
    pub section: String,
    pub order: u32,
    pub video: VideoKind,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResolvedContext {
    pub variant: Option<String>,
    pub label: String,
    pub principal: bool,
    pub comparison: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Placement {
    /// Experiment key.
    pub experiment: String,
    /// Step id; `None` when no step matched (shown under "Other recordings").
    pub step: Option<String>,
    pub section: String,
    /// Animal-page section heading (`Pre-treatment: NORT protocol`).
    pub heading: String,
    /// `Pre · Habituation (OFT) · batch B`.
    pub session_label: String,
    pub timepoint: Option<String>,
    pub context: String,
    /// The trial is the principal context of its recording.
    pub principal: bool,
    pub video: VideoKind,
    section_order: u32,
    step_order: u32,
}

impl Placement {
    /// Animal-page order: section, timepoint (pre, post, unrecorded), step.
    pub fn protocol_key(&self) -> (u32, u8, u32) {
        let timepoint = match self.timepoint.as_deref() {
            Some("pre") => 0,
            Some("post") => 1,
            _ => 2,
        };
        (self.section_order, timepoint, self.step_order)
    }
}

fn config(message: String) -> BekiperError {
    BekiperError::Config(format!("review.presentation: {message}"))
}

fn capitalised(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map_or(String::new(), |f| f.to_uppercase().chain(chars).collect())
}

/// `{field}` placeholders from the trial; `None` when one is unrecorded.
fn fill(template: &str, trial: &TrialFacts) -> Option<String> {
    let mut out = template.to_string();
    for name in ["recipe", "phase", "stage", "timepoint", "phase_part"] {
        let slot = format!("{{{name}}}");
        if out.contains(&slot) {
            out = out.replace(&slot, trial.field(name)?);
        }
    }
    Some(out)
}

fn capabilities(d: &ExperimentDescriptor, trials: &[&TrialFacts]) -> BTreeSet<Capability> {
    let kinds = |set: &[&str]| {
        trials
            .iter()
            .any(|t| set.iter().any(|k| t.feature_kinds.contains(*k)))
    };
    let variants: BTreeSet<_> = trials.iter().filter_map(|t| t.variant()).collect();
    [
        (
            Capability::Objects,
            d.objects.as_ref().is_some_and(|o| {
                trials
                    .iter()
                    .any(|t| t.perimeters.iter().any(|p| o.is_object(p)))
            }),
        ),
        (
            Capability::Zones,
            kinds(&["center_periphery", "zone", "quadrant"]),
        ),
        (
            Capability::Arms,
            kinds(&["ymaze_arm_sections", "arm_sequence"]),
        ),
        (Capability::Video, trials.iter().any(|t| t.has_video)),
        (Capability::Contexts, variants.len() > 1),
        (
            Capability::Metrics,
            trials.iter().any(|t| !t.metrics_keys.is_empty()),
        ),
        (
            Capability::Timepoints,
            trials.iter().any(|t| t.timepoint().is_some()),
        ),
    ]
    .into_iter()
    .filter_map(|(c, present)| present.then_some(c))
    .collect()
}

/// Trials of one experiment key and the descriptor that presents them.
struct Group<'a> {
    /// The frozen descriptor once any member recorded one, else the built-in.
    descriptor: ExperimentDescriptor,
    /// The frozen descriptor of a member, when one was recorded.
    recorded: Option<ExperimentDescriptor>,
    trials: Vec<&'a TrialFacts>,
}

/// Resolves the presentation of a corpus. Override keys, step ids and hidden
/// blocks must name something the descriptor defines.
pub fn resolve(
    corpus: &CorpusFacts,
    overrides: &PresentationOverrides,
) -> Result<ResolvedPresentation> {
    // A frozen design keeps its own key; trials without one keep their task type's.
    let mut groups: BTreeMap<String, Group<'_>> = BTreeMap::new();
    for trial in &corpus.trials {
        let recorded = trial.experiment_descriptor.as_ref();
        let (descriptor, key) = match recorded {
            Some(recorded) => (recorded.clone(), recorded.key.clone()),
            None => (
                descriptor_for(&trial.task_type).clone(),
                experiment_key(&trial.task_type),
            ),
        };
        if let Some(group) = groups.get_mut(&key) {
            if let Some(recorded) = recorded {
                // Two recorded policies for one key would silently present both.
                let conflict = group
                    .recorded
                    .as_ref()
                    .is_some_and(|active| active != recorded);
                if conflict {
                    let active = group.recorded.as_ref().expect("checked");
                    return Err(config(format!(
                        "{key}: recordings have conflicting experiment descriptors ({} and {})",
                        active.display_name, recorded.display_name
                    )));
                }
                if group.recorded.is_none() {
                    group.descriptor = recorded.clone();
                    group.recorded = Some(recorded.clone());
                }
            }
            group.trials.push(trial);
        } else {
            groups.insert(
                key,
                Group {
                    descriptor,
                    recorded: recorded.cloned(),
                    trials: vec![trial],
                },
            );
        }
    }
    let mut claimed: BTreeMap<String, &str> = BTreeMap::new();
    for (name, o) in &overrides.experiments {
        let group = groups
            .get(name.as_str())
            .or_else(|| groups.values().find(|g| g.descriptor.id == *name));
        let d = match group {
            Some(group) => &group.descriptor,
            None => descriptor(name.as_str())
                .ok_or_else(|| config(format!("unknown experiment {name}")))?,
        };
        if (descriptor(name.as_str()).is_some() || group.is_some_and(|g| g.recorded.is_some()))
            && let Some(other) = claimed.insert(d.id.clone(), name.as_str())
        {
            return Err(config(format!(
                "{other} and {name} override the same experiment"
            )));
        }
        if let Some(step) = o
            .steps
            .keys()
            .find(|s| !d.steps.iter().any(|x| &x.id == *s))
        {
            return Err(config(format!("{name}: unknown step {step}")));
        }
        if let Some(block) = o
            .hide
            .iter()
            .find(|b| !d.blocks.iter().any(|x| &x.id == *b))
        {
            return Err(config(format!("{name}: unknown block {block}")));
        }
    }
    let present: BTreeSet<String> = groups
        .values()
        // A custom presentation id does not remove the native assay family
        // referenced by inherited protocol steps (e.g. NORT habituation).
        .flat_map(|g| {
            [
                g.descriptor.id.clone(),
                descriptor_for(&g.descriptor.task_type).id.clone(),
            ]
        })
        .collect();
    let mut ordered: Vec<_> = groups.into_iter().collect();
    ordered.sort_by(|(a, ga), (b, gb)| (ga.descriptor.order, a).cmp(&(gb.descriptor.order, b)));

    // Sections of active descriptors first, then the built-in definitions for
    // cross-experiment references (`nort_protocol`). One id cannot present two
    // different sections in the same package.
    let mut sections_by_id: BTreeMap<String, Section> = BTreeMap::new();
    for (_, group) in &ordered {
        for section in &group.descriptor.sections {
            match sections_by_id.entry(section.id.clone()) {
                Entry::Occupied(entry) if entry.get() != section => {
                    return Err(config(format!(
                        "section {} is defined differently by {} and {}",
                        section.id,
                        entry.get().title,
                        group.descriptor.id
                    )));
                }
                Entry::Occupied(_) => {}
                Entry::Vacant(entry) => {
                    entry.insert(section.clone());
                }
            }
        }
    }
    for section in descriptors().iter().flat_map(|d| &d.sections) {
        sections_by_id
            .entry(section.id.clone())
            .or_insert_with(|| section.clone());
    }

    let no_contexts = Contexts::default();
    let mut experiments = Vec::new();
    let mut trials = BTreeMap::new();
    let mut sections = BTreeMap::new();
    for (key, group) in ordered {
        let d = group.descriptor;
        let recorded = group.recorded.is_some();
        let members = group.trials;
        let o = overrides
            .experiments
            .get(&key)
            .or_else(|| overrides.experiments.get(&d.id))
            .cloned()
            .unwrap_or_default();
        // A recorded descriptor keeps its own sections; the generic fallback
        // gets one section titled by the recorded task type.
        let generic = d.task_type.is_empty() && !recorded;
        // The generic fallback is titled by its descriptor, a named unknown task type by its name.
        let name = if generic && key != d.key {
            &key
        } else {
            &d.display_name
        };
        let short = if generic && key != d.key {
            &key
        } else {
            &d.short_name
        };
        let rules = d.contexts.as_ref().unwrap_or(&no_contexts);

        // Contexts: distinct variants in display order, principal chosen.
        let mut variants: Vec<Option<&str>> = members.iter().map(|t| t.variant()).collect();
        variants.sort_by_key(|v| (rules.order_key(*v), *v));
        variants.dedup();
        if let Some(p) = &o.principal
            && (d.contexts.is_none() || !variants.contains(&Some(p.as_str())))
        {
            return Err(config(format!(
                "{key}: principal {p} is not a recorded context"
            )));
        }
        let principal: BTreeSet<&str> = match (&o.principal, &d.contexts) {
            (Some(p), _) => BTreeSet::from([p.as_str()]),
            (None, Some(c)) => {
                let named: BTreeSet<&str> = variants
                    .iter()
                    .flatten()
                    .copied()
                    .filter(|v| c.principal.iter().any(|p| p == v))
                    .collect();
                if named.is_empty() {
                    // ponytail: first non-comparison context; name one in overrides when that is wrong.
                    variants
                        .iter()
                        .flatten()
                        .copied()
                        .find(|v| !c.is_comparison(v))
                        .into_iter()
                        .collect()
                } else {
                    named
                }
            }
            (None, None) => BTreeSet::new(),
        };
        let is_principal = |v: Option<&str>| match v {
            _ if d.contexts.is_none() && o.principal.is_none() => true,
            None => variants.iter().all(Option::is_none),
            Some(v) => principal.contains(v),
        };
        let contexts: Vec<ResolvedContext> = variants
            .iter()
            .map(|v| ResolvedContext {
                variant: v.map(str::to_string),
                label: rules.label(*v),
                principal: is_principal(*v),
                comparison: v.is_some_and(|v| rules.is_comparison(v)),
            })
            .collect();

        let mut steps: BTreeMap<String, ResolvedStep> = BTreeMap::new();
        for trial in &members {
            let step = d.steps.iter().find(|s| {
                s.requires_experiment
                    .as_deref()
                    .is_none_or(|e| present.contains(e))
                    && (s.matchers.is_empty() || s.matchers.iter().any(|m| m.matches(trial)))
            });
            let section_id = step.map_or("other", |s| s.section.as_str());
            let mut section = sections_by_id
                .get(section_id)
                .cloned()
                .ok_or_else(|| config(format!("{key}: unknown section {section_id}")))?;
            if generic {
                // An experiment without a descriptor gets its own section, titled by its task type.
                section.id.clone_from(&key);
                section.title = o.title.clone().unwrap_or_else(|| name.clone());
            }
            sections.insert((section.order, section.id.clone()), section.clone());
            let label = step.map(|s| o.steps.get(&s.id).unwrap_or(&s.label).clone());
            let timepoint = trial.timepoint();
            let mut parts: Vec<String> = timepoint.map(capitalised).into_iter().collect();
            parts.push(label.clone().unwrap_or_else(|| "Other".into()));
            match step {
                Some(s) => parts.extend(s.suffix.as_deref().and_then(|t| fill(t, trial))),
                None => parts.push(if generic && key == d.key {
                    name.clone()
                } else {
                    key.clone()
                }),
            }
            if let (Some(s), Some(label)) = (step, &label) {
                steps.entry(s.id.clone()).or_insert(ResolvedStep {
                    id: s.id.clone(),
                    label: label.clone(),
                    section: section.id.clone(),
                    order: s.order,
                    video: s.video,
                });
            }
            let variant = trial.variant();
            trials.insert(
                trial.id.clone(),
                Placement {
                    experiment: key.clone(),
                    step: step.map(|s| s.id.clone()),
                    section: section.id.clone(),
                    heading: section.heading(timepoint),
                    session_label: parts.join(" · "),
                    timepoint: timepoint.map(str::to_string),
                    context: rules.label(variant),
                    principal: is_principal(variant),
                    video: step.map_or_else(VideoKind::default, |s| s.video),
                    section_order: section.order,
                    step_order: step.map_or(u32::MAX, |s| s.order),
                },
            );
        }
        let mut steps: Vec<ResolvedStep> = steps.into_values().collect();
        steps.sort_by_key(|s| {
            let order = sections.keys().find(|(_, id)| *id == s.section);
            (order.map_or(u32::MAX, |(o, _)| *o), s.order)
        });

        let capabilities = capabilities(&d, &members);
        let blocks = d
            .blocks
            .iter()
            .filter(|b| b.requires.iter().all(|c| capabilities.contains(c)))
            .filter(|b| !o.hide.contains(&b.id))
            .map(|b| b.id.clone())
            .collect();
        experiments.push(ResolvedExperiment {
            id: d.id.clone(),
            title: o.title.clone().unwrap_or_else(|| name.clone()),
            short_name: o.short_name.clone().unwrap_or_else(|| short.clone()),
            key,
            archetype: d.archetype,
            render_cost: d.render_cost,
            steps,
            contexts,
            endpoints: o.endpoints.clone().unwrap_or_else(|| d.criteria()),
            blocks,
            capabilities,
            descriptor: d,
        });
    }
    Ok(ResolvedPresentation {
        experiments,
        sections: sections.into_values().collect(),
        trials,
    })
}
