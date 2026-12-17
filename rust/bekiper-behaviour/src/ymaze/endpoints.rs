/// Numeric projection of either the raw or the scored arm sequence.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct TriadEndpoints<T = f64> {
    pub total_triads: Option<i64>,
    pub usable_triads: Option<i64>,
    pub neutral_triads_pct: Option<f64>,
    pub spontaneous_alternation_pct: Option<T>,
    pub spontaneous_alternation_pct_standard: Option<f64>,
    pub low_entries_flag: Option<bool>,
    pub low_usable_triads_flag: Option<bool>,
}

/// Keep the reported usable-triad percentage, and derive the all-triad view.
/// Missing counts are allowed in historical results; known zero usable triads
/// always suppress the reported percentage.
pub fn project_triads<T>(
    entries: Option<i64>,
    correct: Option<i64>,
    incorrect: Option<i64>,
    neutral: Option<i64>,
    reported_sa_pct: Option<T>,
) -> TriadEndpoints<T> {
    let total_triads = entries.map(|n| n.saturating_sub(2).max(0));
    let usable_triads = correct.zip(incorrect).map(|(c, i)| c + i);
    let percent_of_all = |count: Option<i64>| {
        count
            .zip(total_triads.filter(|n| *n > 0))
            .map(|(count, n)| 100.0 * (count as f64) / (n as f64))
    };
    TriadEndpoints {
        total_triads,
        usable_triads,
        neutral_triads_pct: percent_of_all(neutral),
        spontaneous_alternation_pct: reported_sa_pct
            .filter(|_| usable_triads.is_none_or(|n| n > 0)),
        spontaneous_alternation_pct_standard: percent_of_all(correct),
        low_entries_flag: entries.map(|n| n < 8),
        low_usable_triads_flag: usable_triads.map(|n| n < 5),
    }
}

pub fn entry_difference(raw: Option<i64>, scored: Option<i64>) -> Option<i64> {
    raw.zip(scored).map(|(raw, scored)| raw - scored)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_usable_and_all_triad_denominators_and_qc() {
        let scored = project_triads(Some(6), Some(2), Some(1), Some(1), Some(200.0 / 3.0));
        assert_eq!(scored.total_triads, Some(4));
        assert_eq!(scored.usable_triads, Some(3));
        assert_eq!(scored.neutral_triads_pct, Some(25.0));
        assert_eq!(scored.spontaneous_alternation_pct, Some(200.0 / 3.0));
        assert_eq!(scored.spontaneous_alternation_pct_standard, Some(50.0));
        assert_eq!(scored.low_entries_flag, Some(true));
        assert_eq!(scored.low_usable_triads_flag, Some(true));
        let raw = project_triads(Some(8), Some(0), Some(0), Some(6), Some(0.0));
        assert_eq!(raw.spontaneous_alternation_pct, None);
        assert_eq!(raw.spontaneous_alternation_pct_standard, Some(0.0));
        assert_eq!(raw.low_entries_flag, Some(false));
        assert_eq!(entry_difference(Some(8), Some(6)), Some(2));
    }
}
