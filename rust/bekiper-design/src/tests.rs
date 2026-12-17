use super::*;
use serde_json::json;
use std::path::Path;

#[test]
fn evaluates_typed_reusable_modules_without_an_external_runtime() {
    let modules = [
        (
            "Experiment.pkl",
            "class Policy { dwell: Float = 1.0 }\npolicy: Policy = new {}",
        ),
        (
            "oft.pkl",
            "amends \"Experiment.pkl\"\npolicy { dwell = 0.0 }",
        ),
    ];
    assert_eq!(
        evaluate_embedded("oft.pkl", &modules).unwrap(),
        json!({"policy":{"dwell":0.0}})
    );
}

#[test]
fn rejects_host_resources_and_remote_imports() {
    for source in [
        "secret = read(\"env:HOME\")",
        "secret = read(\"file:/etc/passwd\")",
        "import \"https://example.com/remote.pkl\"\nvalue = remote",
        "amends \"https://example.com/remote.pkl\"",
        "amends \"missing.pkl\"",
        "import \"/etc/passwd\"\nvalue = passwd",
    ] {
        assert!(
            evaluate_embedded("bad.pkl", &[("bad.pkl", source)]).is_err(),
            "{source}"
        );
    }
}

#[test]
fn rejects_oversized_modules() {
    let source = format!("value = \"{}\"", "x".repeat(MAX_MODULE_BYTES));
    assert!(evaluate_embedded("large.pkl", &[("large.pkl", &source)]).is_err());
}

#[test]
fn local_imports_are_confined_to_the_definition_directory() {
    let root = std::env::temp_dir().join(format!("bekiper-pkl-{}", std::process::id()));
    std::fs::create_dir_all(root.join("design")).unwrap();
    std::fs::write(root.join("outside.pkl"), "value = 99").unwrap();
    std::fs::write(root.join("design/base.pkl"), "value = 1").unwrap();
    let entry = root.join("design/main.pkl");
    std::fs::write(&entry, "amends \"base.pkl\"\nvalue = 2").unwrap();
    assert_eq!(evaluate_file(&entry, &[]).unwrap(), json!({"value":2}));
    std::fs::write(&entry, "amends \"../outside.pkl\"").unwrap();
    assert!(evaluate_file(&entry, &[]).is_err());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(root.join("outside.pkl"), root.join("design/link.pkl")).unwrap();
        std::fs::write(&entry, "amends \"link.pkl\"").unwrap();
        assert!(evaluate_file(&entry, &[]).is_err());
        std::fs::remove_file(root.join("design/link.pkl")).unwrap();
    }
    for path in ["outside.pkl", "design/base.pkl", "design/main.pkl"] {
        std::fs::remove_file(root.join(path)).unwrap();
    }
    std::fs::remove_dir(root.join("design")).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn missing_embedded_entry_is_an_error() {
    assert!(evaluate_embedded("missing.pkl", &[]).is_err());
    assert!(evaluate_file(Path::new("/does-not-exist.pkl"), &[]).is_err());
}

#[test]
fn local_entry_capture_is_exact_and_bounded() {
    let root = std::env::temp_dir().join(format!("bekiper-pkl-entry-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("config.pkl");
    let source = "// retain these exact source bytes\nvalue = 7\n";
    std::fs::write(&path, source).unwrap();
    let (value, captured) = evaluate_file_with_source(&path, &[]).unwrap();
    assert_eq!(captured, source);
    assert_eq!(value, json!({"value": 7}));
    std::fs::write(&path, "x".repeat(MAX_MODULE_BYTES + 1)).unwrap();
    assert!(read_source(&path).is_err());
    assert!(evaluate_file_with_source(&path, &[]).is_err());
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}
