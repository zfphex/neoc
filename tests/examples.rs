//! Integration tests verifying that every `.neo` file in `examples/` compiles
//! cleanly and that all standalone numbered examples execute and return `0`.

use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::{compile_file, run_compiled_tests};
use neoc::link::jit::JitMemory;
use std::fs;
use std::path::{Path, PathBuf};

fn example_files() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read examples/ directory")
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if path.extension().and_then(|e| e.to_str()) == Some("neo") {
                Some(path)
            } else {
                None
            }
        })
        .collect();
    files.sort();
    assert!(!files.is_empty(), "examples/ directory must not be empty");
    files
}

fn is_numbered_example(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let bytes = name.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_digit()
        && bytes[1].is_ascii_digit()
        && bytes[2] == b'_'
}

fn native_opts() -> CompileOptions {
    CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    }
}

#[test]
fn all_examples_compile() {
    let mut failures = Vec::new();
    for path in example_files() {
        if let Err(err) = compile_file(&path, native_opts()) {
            failures.push(format!("{}:\n{}", path.display(), err.render()));
        }
    }
    assert!(
        failures.is_empty(),
        "{} example(s) failed to compile:\n\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn all_numbered_examples_run() {
    let mut ran = 0;
    for path in example_files().into_iter().filter(|p| is_numbered_example(p)) {
        let prog = compile_file(&path, native_opts()).unwrap_or_else(|err| {
            panic!("{} failed to compile:\n{}", path.display(), err.render())
        });
        let entry = prog
            .linked
            .entry_offset
            .unwrap_or_else(|| panic!("{} has no `fn main`", path.display()));
        let jit = JitMemory::from_code(&prog.linked.code)
            .unwrap_or_else(|e| panic!("{} JIT load failed: {e}", path.display()));
        let code = jit.call_i32(entry);
        assert_eq!(code, 0, "{} returned non-zero exit code {code}", path.display());
        ran += 1;
    }
    assert!(ran > 0, "expected at least one numbered example to run");
}

#[test]
fn testing_example_passes_test_mode() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/37_testing_and_assert.neo");
    let opts = CompileOptions {
        test_mode: true,
        ..native_opts()
    };
    let prog = compile_file(&path, opts).unwrap_or_else(|err| {
        panic!("{} failed to compile in test mode:\n{}", path.display(), err.render())
    });
    let report = run_compiled_tests(&prog).expect("run_compiled_tests");
    assert!(
        report.passed_count() > 0 && report.all_passed(),
        "expected all @test functions in {} to pass ({} passed, {} failed)",
        path.display(),
        report.passed_count(),
        report.failed_count()
    );
}
