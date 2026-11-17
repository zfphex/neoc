use neolang::compiler::Compiler;
use neolang::jit::JitEngine;
use neolang::sema::Sema;
use std::sync::atomic::{AtomicU64, Ordering};

static FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(prefix: &str) -> std::path::PathBuf {
    let id = FILE_COUNTER.fetch_add(1, Ordering::SeqCst);
    let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("{}_{}_{}_{}.neo", prefix, std::process::id(), time, id))
}

fn compile_and_run(src: &str) -> (i64, Sema) {
    let tmp_path = unique_temp_path("test_const");
    std::fs::write(&tmp_path, src).unwrap();

    let (module, sema, _arena, _src) = Compiler::compile_project_file(&tmp_path).expect("compilation succeeds");
    let entry = module.entry_point.expect("main entry point found");
    let jit = JitEngine::new(&module.asm.code).expect("JIT engine allocation succeeded");
    let result = jit.exec_at_offset(entry);

    let _ = std::fs::remove_file(&tmp_path);
    (result, sema)
}

fn collect_sema_errors(src: &str) -> Vec<String> {
    let tmp_path = unique_temp_path("test_const_err");
    std::fs::write(&tmp_path, src).unwrap();

    let res = Compiler::compile_project_file(&tmp_path);
    let _ = std::fs::remove_file(&tmp_path);
    match res {
        Ok((_, sema, _, _)) => sema.errors,
        Err(e) => vec![format!("{:?}", e)],
    }
}

#[test]
fn test_basic_constants_and_arithmetic() {
    let src = r#"
const A: i32 = 10
const B: i32 = 20
const C: i32 = A + B * 2

fn main() -> i32:
    return C
"#;
    let (res, sema) = compile_and_run(src);
    assert!(sema.errors.is_empty(), "Errors: {:?}", sema.errors);
    assert_eq!(res, 50);
}

#[test]
fn test_float_constants_and_folding() {
    let src = r#"
const PI: f64 = 3.141592653589793
const TAU: f64 = PI * 2.0
const HALF_PI: f64 = PI / 2.0

fn main() -> i32:
    if TAU < 6.28 || TAU > 6.29:
        return 1
    if HALF_PI < 1.57 || HALF_PI > 1.58:
        return 2
    return 42
"#;
    let (res, sema) = compile_and_run(src);
    assert!(sema.errors.is_empty(), "Errors: {:?}", sema.errors);
    assert_eq!(res, 42);
}

#[test]
fn test_forward_reference_constant_resolution() {
    let src = r#"
const Y = X * 3
const X = 15

fn main() -> i32:
    return Y
"#;
    let (res, sema) = compile_and_run(src);
    assert!(sema.errors.is_empty(), "Errors: {:?}", sema.errors);
    assert_eq!(res, 45);
}

#[test]
fn test_bitwise_and_unary_constants() {
    let src = r#"
const MASK: i32 = (1 << 4) | (1 << 2)
const NEG: i32 = -10
const INVERTED: i32 = ~0

fn main() -> i32:
    if MASK != 20:
        return 1
    if NEG != -10:
        return 2
    if INVERTED != -1:
        return 3
    return 100
"#;
    let (res, sema) = compile_and_run(src);
    assert!(sema.errors.is_empty(), "Errors: {:?}", sema.errors);
    assert_eq!(res, 100);
}

#[test]
fn test_local_constants_in_function() {
    let src = r#"
fn main() -> i32:
    const LOCAL_VAL: i32 = 77
    const ANOTHER = LOCAL_VAL + 23
    return ANOTHER
"#;
    let (res, sema) = compile_and_run(src);
    assert!(sema.errors.is_empty(), "Errors: {:?}", sema.errors);
    assert_eq!(res, 100);
}

#[test]
fn test_error_assign_to_constant() {
    let src = r#"
const MAX_VAL = 100

fn main() -> i32:
    MAX_VAL = 200
    return MAX_VAL
"#;
    let errs = collect_sema_errors(src);
    assert!(
        errs.iter().any(|e| e.contains("Cannot assign to constant 'MAX_VAL'")),
        "Expected error assigning to constant, got: {:?}",
        errs
    );
}

#[test]
fn test_error_call_constant_as_function() {
    let src = r#"
const MY_CONST = 42

fn main() -> i32:
    return MY_CONST()
"#;
    let errs = collect_sema_errors(src);
    assert!(
        errs.iter().any(|e| e.contains("Cannot call constant 'MY_CONST' as a function")),
        "Expected error calling constant, got: {:?}",
        errs
    );
}

#[test]
fn test_error_circular_constant_dependency() {
    let src = r#"
const A = B + 1
const B = A + 1

fn main() -> i32:
    return A
"#;
    let errs = collect_sema_errors(src);
    assert!(
        errs.iter().any(|e| e.contains("Failed to evaluate constant")),
        "Expected cycle/evaluation error, got: {:?}",
        errs
    );
}

#[test]
fn test_error_constant_type_mismatch() {
    let src = r#"
const BAD_INT: i32 = "hello"

fn main() -> i32:
    return 0
"#;
    let errs = collect_sema_errors(src);
    assert!(
        errs.iter().any(|e| e.contains("Type mismatch in constant")),
        "Expected type mismatch error, got: {:?}",
        errs
    );
}
