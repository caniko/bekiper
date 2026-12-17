use polars::prelude::*;

pub(super) fn posture_speed(
    lf: &mut LazyFrame,
    x: &str,
    y: &str,
    window_seconds: Option<f64>,
    fps: Option<f64>,
    timestamps: &[f64],
) -> Expr {
    let Some(seconds) = window_seconds else {
        return bekiper_math::velocity::velocity_expr(x, y);
    };
    let Some(fps) = fps.filter(|fps| fps.is_finite() && *fps > 0.0) else {
        return lit(NULL);
    };
    if !seconds.is_finite() || seconds <= 0.0 {
        return lit(NULL);
    }
    trailing_motion(
        lf,
        x,
        y,
        seconds,
        0, // Only freezing uses a rounded frame window when no clock is present.
        timestamps,
        Some(fps),
    )
}

/// At time t, compare with the position at t - seconds. Interpolate between
/// adjacent timed poses only; any missing pose breaks the observed run.
pub(super) fn trailing_motion(
    lf: &mut LazyFrame,
    x: &str,
    y: &str,
    seconds: f64,
    frames: usize,
    timestamps: &[f64],
    speed_fps: Option<f64>,
) -> Expr {
    let mut inputs = vec![col(x), col(y)];
    if !timestamps.is_empty() {
        inputs.push(lit(Series::new("".into(), timestamps)));
    } else if lf
        .collect_schema()
        .is_ok_and(|schema| schema.contains("elapsed_s"))
    {
        inputs.push(col("elapsed_s"));
    }
    apply_multiple(
        move |cols| {
            let x = cols[0].f64()?;
            let y = cols[1].f64()?;
            let clock = cols.get(2).map(Column::f64).transpose()?;
            let pos = |i| {
                x.get(i)
                    .zip(y.get(i))
                    .filter(|(x, y)| x.is_finite() && y.is_finite())
            };
            let time = |i| match clock {
                Some(clock) => clock.get(i).filter(|t| t.is_finite()),
                None => speed_fps.map(|fps| i as f64 / fps),
            };
            let (mut run_start, mut left) = (0, 0);
            let values = (0..x.len()).map(|i| {
                let Some((x, y)) = pos(i) else {
                    run_start = i + 1;
                    return None;
                };
                let ((x0, y0), elapsed_frames) = if clock.is_some() || speed_fps.is_some() {
                    let Some(now) = time(i) else {
                        run_start = i + 1;
                        return None;
                    };
                    if i > run_start && time(i - 1).is_none_or(|prev| now <= prev) {
                        run_start = i;
                    }
                    let target = now - seconds;
                    // Avoid dropping an exact boundary to floating-point cancellation.
                    let eps = f64::EPSILON * 4.0 * now.abs().max(seconds);
                    left = left.max(run_start);
                    if !seconds.is_finite()
                        || seconds <= 0.0
                        || i == left
                        || target + eps < time(left)?
                    {
                        return None;
                    }
                    while left + 1 < i && time(left + 1)? <= target {
                        left += 1;
                    }
                    let (ax, ay) = pos(left)?;
                    let (bx, by) = pos(left + 1)?;
                    let fraction =
                        ((target - time(left)?) / (time(left + 1)? - time(left)?)).clamp(0.0, 1.0);
                    (
                        (ax + fraction * (bx - ax), ay + fraction * (by - ay)),
                        speed_fps.map(|fps| seconds * fps),
                    )
                } else {
                    let start = i.checked_sub(frames)?;
                    if frames == 0 || start < run_start {
                        return None;
                    }
                    (pos(start)?, None)
                };
                // Keep the legacy speed threshold in metres per nominal frame.
                Some((x - x0).hypot(y - y0) / elapsed_frames.unwrap_or(1.0))
            });
            Ok(Float64Chunked::from_iter_options("".into(), values).into_column())
        },
        inputs,
        |_, fields| Ok(Field::new(fields[0].name().clone(), DataType::Float64)),
        false,
    )
}
