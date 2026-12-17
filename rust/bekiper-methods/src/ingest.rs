use std::path::Path;

use bekiper_core::error::{BekiperError, Result};
use bekiper_core::inspection::PerimeterSpec;
use bekiper_core::video::FrameTiming;
use bekiper_pose::PoseBackend;
use bekiper_pose::io::{InputFormat, scan_file};
use polars::prelude::*;

/// Metadata describing a pose import before offsets or coordinate transforms.
#[derive(Debug, Clone)]
pub struct PoseImportReport {
    pub format: InputFormat,
    pub backend: Option<PoseBackend>,
    pub labels: Vec<String>,
}

/// Read the normalized pose columns without consulting any sidecars.
pub fn load_pose(path: &Path) -> Result<(LazyFrame, PoseImportReport)> {
    let format = InputFormat::from_path(path)?;
    let (lf, backend, labels) = match format {
        InputFormat::Parquet => {
            let mut lf = scan_file(path)?;
            let labels = lf
                .collect_schema()?
                .iter_names()
                .filter_map(|name| name.strip_suffix("_x").filter(|label| *label != "frame"))
                .map(str::to_owned)
                .collect::<Vec<_>>();
            if labels.is_empty() {
                return Err(BekiperError::Data(format!(
                    "could not discover body-part labels from {}",
                    path.display()
                )));
            }
            (lf, None, labels)
        }
        InputFormat::Csv | InputFormat::Hdf5 => {
            let reader = bekiper_pose::detect::open(path)?;
            (
                reader.read(path)?,
                Some(reader.backend()),
                reader.labels().to_vec(),
            )
        }
    };
    Ok((
        lf,
        PoseImportReport {
            format,
            backend,
            labels,
        },
    ))
}

/// Restore coordinates in the uncropped source image.
pub fn apply_dlc_crop_offset(
    lf: LazyFrame,
    labels: &[String],
    x_offset: f64,
    y_offset: f64,
) -> LazyFrame {
    if x_offset == 0.0 && y_offset == 0.0 {
        return lf;
    }

    let mut exprs = Vec::with_capacity(labels.len() * 2);
    for label in labels {
        let x_col = format!("{label}_x");
        let y_col = format!("{label}_y");
        exprs.push((col(x_col.as_str()) + lit(x_offset)).alias(x_col));
        exprs.push((col(y_col.as_str()) + lit(y_offset)).alias(y_col));
    }
    lf.with_columns(exprs)
}

/// Bind a source clock before cropping/trimming, using original frame keys.
/// An explicit clock takes precedence over an existing elapsed column or cached timing.
pub fn attach_source_clock(
    raw: LazyFrame,
    explicit_timestamps: Option<Vec<f64>>,
    frame_timing: Option<&FrameTiming>,
) -> Result<LazyFrame> {
    Ok(attach_source_clock_recorded(raw, explicit_timestamps, frame_timing)?.0)
}

/// Also return the external clock actually attached (not a candidate fallback).
pub fn attach_source_clock_recorded(
    raw: LazyFrame,
    explicit_timestamps: Option<Vec<f64>>,
    frame_timing: Option<&FrameTiming>,
) -> Result<(LazyFrame, Option<Vec<f64>>)> {
    let timestamps = if let Some(timestamps) = explicit_timestamps {
        Some(timestamps)
    } else if raw
        .clone()
        .collect_schema()?
        .iter_names()
        .any(|name| name == "elapsed_s")
    {
        return Ok((raw, None));
    } else {
        frame_timing
            .filter(|t| !t.timestamps.is_empty())
            .map(|t| t.timestamps.clone())
    };
    let Some(timestamps) = timestamps else {
        return Ok((raw, None));
    };
    if timestamps.is_empty()
        || timestamps.iter().any(|t| !t.is_finite())
        || timestamps.windows(2).any(|t| t[0] >= t[1])
    {
        return Err(BekiperError::Data(
            "source clock must be finite and strictly increasing".into(),
        ));
    }
    let mut df = raw.collect()?;
    let times = crate::frame_keys::source_frame_indices(&df)?
        .into_iter()
        .map(|key| {
            usize::try_from(key)
                .ok()
                .and_then(|i| timestamps.get(i))
                .copied()
                .ok_or_else(|| {
                    BekiperError::Data(format!("source clock has no timestamp for frame {key}"))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    df.with_column(Column::new("elapsed_s".into(), times))?;
    Ok((df.lazy(), Some(timestamps)))
}

/// Scale preparation geometry into metric coordinates, optionally reflecting Y.
pub fn metric_perimeters(
    pixel_perimeters: &[PerimeterSpec],
    meters_per_pixel: f64,
    meters_per_pixel_y: f64,
    invert_y_source_height: Option<f64>,
) -> Vec<PerimeterSpec> {
    pixel_perimeters
        .iter()
        .map(|p| {
            let metric = p.scale_xy(meters_per_pixel, meters_per_pixel_y);
            if let Some(source_height) = invert_y_source_height {
                metric.reflect_y(source_height * meters_per_pixel_y)
            } else {
                metric
            }
        })
        .collect()
}
