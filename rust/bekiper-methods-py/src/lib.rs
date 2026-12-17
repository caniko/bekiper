//! Python bindings for the native methods pipeline.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use bekiper_core::error::{BekiperError, Result};
use bekiper_methods::{export::Outputs, recipe::Recipe};
use numpy::{Element, PyArray1};
use polars::prelude::{AnyValue, DataFrame, DataType};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

#[pyclass(name = "Recipe", module = "bekiper_methods", frozen)]
struct PyRecipe(Recipe);

#[pymethods]
impl PyRecipe {
    /// Load and validate a recorded TOML recipe from disk.
    #[staticmethod]
    fn from_path(path: PathBuf) -> PyResult<Self> {
        Self::from_toml(&std::fs::read_to_string(path)?)
    }

    /// Parse and validate a recorded TOML recipe from text.
    #[staticmethod]
    fn from_toml(text: &str) -> PyResult<Self> {
        methods_call(|| Recipe::from_toml(text).map(Self))
    }
}

#[pyclass(name = "Outputs", module = "bekiper_methods", frozen)]
struct PyOutputs(Outputs);

#[pymethods]
impl PyOutputs {
    /// Prepared frame columns, each with its own null mask.
    #[getter]
    fn augmented<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        table(py, &self.0.augmented)
    }

    /// Per-frame scoring columns, before any inspection adapters.
    #[getter]
    fn behaviour<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        table(
            py,
            self.0.native.result.evaluated_df.as_ref().ok_or_else(|| {
                PyRuntimeError::new_err("scorer returned no per-frame behaviour table")
            })?,
        )
    }

    /// Native summary and assay detail in the same form as decoded result.toml.
    #[getter]
    fn native<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        decode_toml(py, toml::to_string(&self.0.native))
    }

    /// The decoded ymaze.toml projection, or None for other assays.
    #[getter]
    fn ymaze<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.0
            .ymaze()
            .map(|projection| decode_toml(py, toml::to_string(&projection)))
            .transpose()
    }
}

fn decode_toml(
    py: Python<'_>,
    encoded: std::result::Result<String, toml::ser::Error>,
) -> PyResult<Bound<'_, PyAny>> {
    py.import("tomllib")?
        .call_method1("loads", (encoded.map_err(value_error)?,))
}

fn methods_call<T>(call: impl FnOnce() -> Result<T>) -> PyResult<T> {
    // None of these calls mutates the Python objects across the unwind boundary.
    catch_unwind(AssertUnwindSafe(call))
        .map_err(|panic| {
            let detail = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic");
            PyRuntimeError::new_err(format!("bekiper-methods panicked: {detail}"))
        })?
        .map_err(|error| match error {
            // PyO3 converts io::Error to the appropriate OSError subclass.
            BekiperError::Io(error) => PyErr::from(error),
            other => value_error(other),
        })
}

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn table<'py>(py: Python<'py>, df: &DataFrame) -> PyResult<Bound<'py, PyDict>> {
    // Use any column validity bitmap, never a test for NaN or other sentinels.
    let numpy = py.import("numpy")?;
    let masked = py.import("numpy.ma")?.getattr("MaskedArray")?;
    let columns = PyDict::new(py);
    for col in df.columns() {
        let mask = array(py, col.is_null().into_no_null_iter());
        macro_rules! numeric {
            ($accessor:ident) => {{
                let values = col.$accessor().map_err(value_error)?;
                array(py, values.into_iter().map(Option::unwrap_or_default)).into_any()
            }};
        }
        let data = match col.dtype() {
            DataType::Float64 => numeric!(f64),
            DataType::Float32 => numeric!(f32),
            DataType::Boolean => numeric!(bool),
            DataType::Int64 => numeric!(i64),
            DataType::Int32 => numeric!(i32),
            DataType::Int16 => numeric!(i16),
            DataType::Int8 => numeric!(i8),
            DataType::UInt64 => numeric!(u64),
            DataType::UInt32 => numeric!(u32),
            DataType::UInt16 => numeric!(u16),
            DataType::UInt8 => numeric!(u8),
            DataType::Null => numpy.call_method1("empty", (col.len(), "object"))?,
            _ => {
                // Assign individual cells so NumPy cannot infer an extra dimension
                // for a column of same-length lists.
                let data = numpy.call_method1("empty", (col.len(), "object"))?;
                for row in 0..col.len() {
                    data.set_item(row, object_value(py, col.get(row).map_err(value_error)?)?)?;
                }
                data
            }
        };
        columns.set_item(col.name().as_str(), masked.call1((data, mask))?)?;
    }
    Ok(columns)
}

fn object_value<'py>(py: Python<'py>, value: AnyValue<'_>) -> PyResult<Bound<'py, PyAny>> {
    // Includes both categorical and enum labels, not their transient integer codes.
    if let Some(label) = value.get_str() {
        return Ok(label.into_pyobject(py)?.into_any());
    }
    use AnyValue::*;
    match value {
        Null => Ok(py.None().into_bound(py)),
        Binary(v) => Ok(PyBytes::new(py, v).into_any()),
        BinaryOwned(v) => Ok(PyBytes::new(py, &v).into_any()),
        List(v) => {
            let list = PyList::empty(py);
            for row in 0..v.len() {
                list.append(object_value(py, v.get(row).map_err(value_error)?)?)?;
            }
            Ok(list.into_any())
        }
        v @ Struct(..) => object_value(py, v.into_static()),
        StructOwned(v) => {
            let dict = PyDict::new(py);
            let (values, fields) = *v;
            for (field, value) in fields.iter().zip(values) {
                dict.set_item(field.name().as_str(), object_value(py, value)?)?;
            }
            Ok(dict.into_any())
        }
        v => {
            // Temporal cells keep their integer value and dtype (unit/time zone),
            // including timestamps that Python datetime cannot represent.
            let dtype = v.dtype();
            let scalar = match v.to_physical() {
                Boolean(v) => v.into_pyobject(py)?.to_owned().into_any(),
                UInt8(v) => v.into_pyobject(py)?.into_any(),
                UInt16(v) => v.into_pyobject(py)?.into_any(),
                UInt32(v) => v.into_pyobject(py)?.into_any(),
                UInt64(v) => v.into_pyobject(py)?.into_any(),
                UInt128(v) => v.into_pyobject(py)?.into_any(),
                Int8(v) => v.into_pyobject(py)?.into_any(),
                Int16(v) => v.into_pyobject(py)?.into_any(),
                Int32(v) => v.into_pyobject(py)?.into_any(),
                Int64(v) => v.into_pyobject(py)?.into_any(),
                Int128(v) => v.into_pyobject(py)?.into_any(),
                Float16(v) => v.0.to_f32().into_pyobject(py)?.into_any(),
                Float32(v) => v.into_pyobject(py)?.into_any(),
                Float64(v) => v.into_pyobject(py)?.into_any(),
                // ponytail: display-only fallback for newly enabled Polars dtypes;
                // add a typed conversion here when enabling them for the wheel.
                other => return Ok(other.str_value().as_ref().into_pyobject(py)?.into_any()),
            };
            if dtype.is_temporal() {
                Ok((scalar, dtype.to_string()).into_pyobject(py)?.into_any())
            } else {
                Ok(scalar)
            }
        }
    }
}

fn array<T: Element>(py: Python<'_>, values: impl Iterator<Item = T>) -> Bound<'_, PyArray1<T>> {
    PyArray1::from_vec(py, values.collect())
}

/// Read the normalized raw pose table without consulting any sidecars.
#[pyfunction]
fn ingest(py: Python<'_>, pose: PathBuf) -> PyResult<Bound<'_, PyDict>> {
    let df = py.detach(|| {
        methods_call(|| {
            // Some readers wrap file I/O in a format-specific error.
            std::fs::File::open(&pose)?;
            let (frame, _) = bekiper_methods::ingest::load_pose(&pose)?;
            Ok(frame.collect()?)
        })
    })?;
    table(py, &df)
}

/// Verify the pose digest, prepare the frames and score the recorded variant without writing files.
#[pyfunction]
fn transform(py: Python<'_>, recipe: &PyRecipe, pose: PathBuf) -> PyResult<PyOutputs> {
    py.detach(|| methods_call(|| bekiper_methods::run(&recipe.0, &pose).map(PyOutputs)))
}

/// Write the native outputs to a fresh directory, using the same writer as the Rust CLI.
#[pyfunction]
fn export(py: Python<'_>, outputs: &PyOutputs, out: PathBuf) -> PyResult<()> {
    py.detach(|| methods_call(|| outputs.0.write_to(&out)))
}

/// Rerun the recorded variant and optionally export the native outputs.
#[pyfunction(signature = (recipe, pose, out=None))]
fn run(
    py: Python<'_>,
    recipe: &PyRecipe,
    pose: PathBuf,
    out: Option<PathBuf>,
) -> PyResult<PyOutputs> {
    let outputs = transform(py, recipe, pose)?;
    if let Some(out) = out {
        export(py, &outputs, out)?;
    }
    Ok(outputs)
}

#[pymodule]
fn _bekiper_methods(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRecipe>()?;
    module.add_class::<PyOutputs>()?;
    module.add_function(wrap_pyfunction!(ingest, module)?)?;
    module.add_function(wrap_pyfunction!(transform, module)?)?;
    module.add_function(wrap_pyfunction!(export, module)?)?;
    module.add_function(wrap_pyfunction!(run, module)?)?;
    Ok(())
}
