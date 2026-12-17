//! Native Pkl evaluation. Definitions can import bundled modules and local Pkl
//! siblings; resource reads, network access and filesystem writes are disabled.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use pklr::{Error, EvalCapabilities, Evaluator, Result};
use serde_json::Value;

const MAX_MODULE_BYTES: usize = 1024 * 1024;
const MAX_READ_BYTES: usize = 8 * MAX_MODULE_BYTES;
const EVALUATION_TIMEOUT: Duration = Duration::from_secs(5);

/// Evaluate an embedded module without access to the host filesystem.
pub fn evaluate_embedded(entry: &str, modules: &[(&str, &str)]) -> Result<Value> {
    let base = Path::new("/__bekiper__");
    evaluate(&base.join(entry), ModuleReader::new(None, base, modules)?).map(|(value, _)| value)
}

/// Evaluate a local definition. Local imports are restricted to its directory;
/// bundled modules are available under the virtual `bekiper/` subdirectory.
pub fn evaluate_file(path: &Path, modules: &[(&str, &str)]) -> Result<Value> {
    evaluate_file_with_source(path, modules).map(|(value, _)| value)
}

/// Return the exact bounded entry source evaluated, for source identity capture.
pub fn evaluate_file_with_source(path: &Path, modules: &[(&str, &str)]) -> Result<(Value, String)> {
    let path = std::fs::canonicalize(path).map_err(|e| Error::Io(path.to_path_buf(), e))?;
    let root = path
        .parent()
        .ok_or_else(|| denied("module has no parent"))?;
    evaluate(
        &path,
        ModuleReader::new(Some(root.to_path_buf()), &root.join("bekiper"), modules)?,
    )
}

/// Read a regular Pkl source within the same per-module budget as imports.
pub fn read_source(path: &Path) -> Result<String> {
    let metadata = std::fs::metadata(path).map_err(|e| Error::Io(path.to_path_buf(), e))?;
    if !metadata.is_file() {
        return Err(denied("module source must be a regular file"));
    }
    let file = std::fs::File::open(path).map_err(|e| Error::Io(path.to_path_buf(), e))?;
    let mut source = String::new();
    file.take((MAX_MODULE_BYTES + 1) as u64)
        .read_to_string(&mut source)
        .map_err(|e| Error::Io(path.to_path_buf(), e))?;
    if source.len() > MAX_MODULE_BYTES {
        return Err(denied("module input size limit exceeded"));
    }
    Ok(source)
}

fn evaluate(path: &Path, mut reader: ModuleReader) -> Result<(Value, String)> {
    let source = reader.read_to_string(path)?;
    // https://docs.rs/pklr/5.2.3/pklr/capabilities/trait.EvalCapabilities.html
    let mut evaluator = Evaluator::with_capabilities(reader);
    evaluator.set_allowed_resources(Vec::new());
    evaluator.set_offline(true);
    let cancel = Arc::new(AtomicBool::new(false));
    evaluator.set_cancel_flag(Arc::clone(&cancel));
    // Cooperative cancellation bounds evaluator work; definitions are trusted
    // local source, not a sandbox for executing arbitrary uploaded programs.
    let value = std::thread::scope(|scope| {
        let (done, receiver) = std::sync::mpsc::channel();
        scope.spawn(move || {
            if receiver.recv_timeout(EVALUATION_TIMEOUT).is_err() {
                cancel.store(true, Ordering::Relaxed);
            }
        });
        let result = evaluator
            .eval_source(&source, path)
            .and_then(|value| value.try_to_json());
        let _ = done.send(());
        result
    })?;
    Ok((value, source))
}

fn denied(message: impl std::fmt::Display) -> Error {
    Error::Eval(format!("Bekiper Pkl: {message}"))
}

fn normalized(path: &Path) -> Result<PathBuf> {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir if !out.pop() => return Err(denied("invalid module path")),
            Component::ParentDir | Component::CurDir => {}
            component => out.push(component),
        }
    }
    Ok(out)
}

struct ModuleReader {
    root: Option<PathBuf>,
    modules: BTreeMap<PathBuf, String>,
    bytes_read: usize,
}

impl ModuleReader {
    fn new(root: Option<PathBuf>, base: &Path, modules: &[(&str, &str)]) -> Result<Self> {
        let mut embedded = BTreeMap::new();
        for (name, source) in modules {
            let path = normalized(&base.join(name))?;
            if !path.starts_with(base) || source.len() > MAX_MODULE_BYTES {
                return Err(denied("invalid or oversized bundled module"));
            }
            if embedded.insert(path, (*source).to_string()).is_some() {
                return Err(denied("duplicate bundled module"));
            }
        }
        Ok(Self {
            root,
            modules: embedded,
            bytes_read: 0,
        })
    }

    fn resolve(&self, path: &Path) -> Result<PathBuf> {
        let path = normalized(path)?;
        if self.modules.contains_key(&path) {
            return Ok(path);
        }
        let Some(root) = &self.root else {
            return Err(denied(format!("module is not bundled: {}", path.display())));
        };
        let canonical = std::fs::canonicalize(&path).map_err(|e| Error::Io(path.clone(), e))?;
        if !canonical.starts_with(root) || canonical.extension().is_none_or(|ext| ext != "pkl") {
            return Err(denied(format!(
                "import outside definition directory: {}",
                path.display()
            )));
        }
        Ok(canonical)
    }
}

impl EvalCapabilities for ModuleReader {
    fn read_to_string(&mut self, path: &Path) -> Result<String> {
        let path = self.resolve(path)?;
        let text = if let Some(source) = self.modules.get(&path) {
            source.clone()
        } else {
            read_source(&path)?
        };
        self.bytes_read = self.bytes_read.saturating_add(text.len());
        if text.len() > MAX_MODULE_BYTES || self.bytes_read > MAX_READ_BYTES {
            return Err(denied("module input size limit exceeded"));
        }
        Ok(text)
    }

    fn canonicalize(&mut self, path: &Path) -> Result<PathBuf> {
        self.resolve(path)
    }

    fn path_exists(&mut self, path: &Path) -> Result<bool> {
        // A denied/missing amendment must fail, not become an empty base module.
        self.resolve(path).map(|_| true)
    }

    fn read_bytes(&mut self, _path: &Path) -> Result<Vec<u8>> {
        Err(denied("resource reads are disabled"))
    }

    fn read_env(&mut self, _name: &str) -> Result<Option<String>> {
        Err(denied("environment reads are disabled"))
    }

    fn fetch_text(&mut self, _url: &str) -> Result<String> {
        Err(denied("network access is disabled"))
    }

    fn fetch_bytes(&mut self, _url: &str) -> Result<Vec<u8>> {
        Err(denied("network access is disabled"))
    }

    fn temp_dir(&mut self, _prefix: &str) -> Result<PathBuf> {
        Err(denied("filesystem writes are disabled"))
    }

    fn create_dir_all(&mut self, _path: &Path) -> Result<()> {
        Err(denied("filesystem writes are disabled"))
    }

    fn write_atomic(&mut self, _path: &Path, _bytes: &[u8]) -> Result<()> {
        Err(denied("filesystem writes are disabled"))
    }

    fn remove_file(&mut self, _path: &Path) -> Result<()> {
        Err(denied("filesystem writes are disabled"))
    }

    fn glob(&mut self, _base: &Path, _pattern: &str) -> Result<Vec<PathBuf>> {
        Err(denied("glob imports are disabled"))
    }
}

#[cfg(test)]
mod tests;
