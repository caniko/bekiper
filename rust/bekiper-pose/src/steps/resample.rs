use bekiper_core::error::{BekiperError, Result};
use polars::prelude::*;

pub const RESAMPLE_HZ_COLUMN: &str = "__bk_resample_hz";
pub const DEFAULT_MAX_GAP_S: f64 = 0.25;

/// Uniform scoring samples with nearest original Int64 video-frame keys for inspection.
/// Only X/Y pairs are interpolated; other columns are nearest-source metadata.
pub struct TrajectoryResampler {
    pub hz: f64,
    pub max_gap_s: f64,
    pub pairs: Vec<(String, String)>,
}

impl TrajectoryResampler {
    pub fn resample(&self, source: DataFrame) -> Result<DataFrame> {
        let dt = self.hz.recip();
        if !self.hz.is_finite() || self.hz <= 0.0 || !dt.is_finite() {
            return Err(BekiperError::Config(
                "pipeline.resample_hz must be finite and positive with a representable period"
                    .into(),
            ));
        }
        let clock = source.column("elapsed_s")?.f64()?;
        let frames = source.column("frame")?.i64()?;
        let times = clock.into_no_null_iter().collect::<Vec<_>>();
        let keys = frames.into_no_null_iter().collect::<Vec<_>>();
        if times.is_empty()
            || times.len() != source.height()
            || keys.len() != times.len()
            || keys.first().is_some_and(|&key| key < 0)
            || times.iter().any(|t| !t.is_finite())
            || times.windows(2).any(|w| w[0] >= w[1])
            || keys.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(BekiperError::Data(
                "resampling requires a finite increasing source clock and nonnegative, unique, increasing source frame keys".into(),
            ));
        }
        let start = times[0];
        let end = times[times.len() - 1];
        let eps = 4.0 * f64::EPSILON * start.abs().max(end.abs()).max(dt);
        let intervals = ((end - start) / dt + eps / dt).floor();
        // Refuse accidental requests for unbounded allocations (e.g. GHz rates).
        if !intervals.is_finite() || intervals >= 10_000_000.0 || (times.len() > 1 && dt <= eps) {
            return Err(BekiperError::Config(
                "pipeline.resample_hz yields an oversized or unrepresentable scoring grid".into(),
            ));
        }
        let grid = (0..=intervals as usize)
            .map(|i| start + i as f64 / self.hz)
            .collect::<Vec<_>>();
        let adjacent = |right: usize| {
            keys[right] - keys[right - 1] == 1
                && times[right] - times[right - 1] <= self.max_gap_s + eps
        };
        let mut right = 0;
        let mut nearest = Vec::with_capacity(grid.len());
        let brackets = grid
            .iter()
            .map(|&t| {
                while right + 1 < times.len() && times[right] + eps < t {
                    right += 1;
                }
                if (times[right] - t).abs() <= eps || right == 0 {
                    nearest.push(right as IdxSize);
                    Some((right, right, 0.0))
                } else {
                    let left = right - 1;
                    let fraction = (t - times[left]) / (times[right] - times[left]);
                    nearest.push(if fraction <= 0.5 { left } else { right } as IdxSize);
                    adjacent(right).then_some((left, right, fraction))
                }
            })
            .collect::<Vec<_>>();
        let mut sampled = source.take(&IdxCa::from_vec("".into(), nearest))?;
        sampled.with_column(Column::new("elapsed_s".into(), grid))?;
        sampled.with_column(Column::new(
            RESAMPLE_HZ_COLUMN.into(),
            vec![self.hz; sampled.height()],
        ))?;
        for (x_name, y_name) in &self.pairs {
            let x = source.column(x_name)?.f64()?;
            let y = source.column(y_name)?.f64()?;
            let mut run = 0;
            let poses = x
                .into_iter()
                .zip(y)
                .enumerate()
                .map(|(i, (x, y))| {
                    let pose = x.zip(y).filter(|(x, y)| x.is_finite() && y.is_finite());
                    if i > 0 && !adjacent(i) {
                        run += 1;
                    }
                    if pose.is_none() {
                        run += 1;
                    }
                    pose.map(|(x, y)| (x, y, run))
                })
                .collect::<Vec<_>>();
            let mut previous_run = None;
            let (xs, ys): (Vec<_>, Vec<_>) = brackets
                .iter()
                .map(|bracket| {
                    let point = bracket.and_then(|(a, b, w)| {
                        let (x0, y0, run) = poses[a]?;
                        let (x1, y1, right_run) = poses[b]?;
                        (run == right_run).then_some((
                            x0 * (1.0 - w) + x1 * w,
                            y0 * (1.0 - w) + y1 * w,
                            run,
                        ))
                    });
                    match point {
                        Some((x, y, run)) if previous_run.is_none_or(|prev| prev == run) => {
                            previous_run = Some(run);
                            (Some(x), Some(y))
                        }
                        _ => {
                            // A coarse grid can skip the gap entirely. Emit a null
                            // rather than letting distance/bout consumers join runs.
                            previous_run = None;
                            (None, None)
                        }
                    }
                })
                .unzip();
            sampled.with_column(Column::new(x_name.as_str().into(), xs))?;
            sampled.with_column(Column::new(y_name.as_str().into(), ys))?;
        }
        Ok(sampled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bekiper_math::geometry::path_distance;

    fn sampler(hz: f64) -> TrajectoryResampler {
        TrajectoryResampler {
            hz,
            max_gap_s: DEFAULT_MAX_GAP_S,
            pairs: vec![("x".into(), "y".into())],
        }
    }

    #[test]
    fn resampling_interpolates_only_adjacent_valid_poses_with_short_clock_steps() {
        let source = df!(
            "elapsed_s" => [2.0, 2.2, 2.3, 2.4, 2.75, 2.8],
            "frame" => [40_i64, 41, 42, 43, 44, 46],
            "x" => [Some(0.0), Some(2.0), None, Some(4.0), Some(7.5), Some(8.0)],
            "y" => [0.0; 6],
        )
        .unwrap();
        let result = sampler(10.0).resample(source.clone()).unwrap();
        assert_eq!(
            result
                .column("x")
                .unwrap()
                .f64()
                .unwrap()
                .into_iter()
                .map(|v| v.map(f64::round))
                .collect::<Vec<_>>(),
            [
                Some(0.0),
                Some(1.0),
                Some(2.0),
                None,
                Some(4.0),
                None,
                None,
                None,
                Some(8.0)
            ]
        );
        assert_eq!(
            result.column("frame").unwrap().i64().unwrap().get(8),
            Some(46)
        );
        let sparse = sampler(20.0).resample(source).unwrap();
        // Source frame 45 is absent; the coarse clock cannot join frames 44 and 46.
        assert_eq!(sparse.column("x").unwrap().f64().unwrap().get(16), None);
    }

    #[test]
    fn common_grid_removes_synthetic_jitter_and_does_not_skip_over_a_pose_gap() {
        for fps in [30.0, 15.0, 7.5] {
            let step = (fps / 7.5) as usize;
            let n = 6 * step + 1;
            let source = df!(
                "elapsed_s" => (0..n).map(|i| i as f64 / fps).collect::<Vec<_>>(),
                "frame" => (0..n as i64).collect::<Vec<_>>(),
                "x" => (0..n).map(|i| i as f64 / fps).collect::<Vec<_>>(),
                "y" => (0..n).map(|i| if i % step == 0 { 0.0 } else { 0.1 }).collect::<Vec<_>>(),
            )
            .unwrap();
            let native = path_distance(&source, "x", "y", None);
            assert_eq!(native > 0.800000001, fps > 7.5);
            let result = sampler(7.5).resample(source.clone()).unwrap();
            assert!((path_distance(&result, "x", "y", None) - 0.8).abs() < 1e-12);
            if fps > 7.5 {
                let mut source = source;
                let x = source.column("x").unwrap().f64().unwrap();
                let gapped = x
                    .into_iter()
                    .enumerate()
                    .map(|(i, value)| if i == step + 1 { None } else { value })
                    .collect::<Vec<_>>();
                source.with_column(Column::new("x".into(), gapped)).unwrap();
                let result = sampler(7.5).resample(source).unwrap();
                assert_eq!(result.column("x").unwrap().f64().unwrap().get(2), None);
                assert!((path_distance(&result, "x", "y", None) - 4.0 / 7.5).abs() < 1e-12);
            }
        }
    }
}
