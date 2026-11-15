use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;
use std::sync::atomic::{AtomicI32, Ordering};

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static DIGIT_LOG: AtomicI32 = AtomicI32::new(0);

extern "C" fn neolang_append_digit(d: i64) {
    let curr = DIGIT_LOG.load(Ordering::SeqCst);
    DIGIT_LOG.store(curr * 10 + d as i32, Ordering::SeqCst);
}

extern "C" fn neolang_track_drop(id: i64) {
    let curr = DIGIT_LOG.load(Ordering::SeqCst);
    DIGIT_LOG.store(curr * 100 + id as i32, Ordering::SeqCst);
}

fn run_code(src: &str) -> i64 {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);
    assert!(
        parser.diagnostics.is_empty(),
        "Parser diagnostics: {:?}",
        parser.diagnostics
    );

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    // Verify x86_64 backend compilation
    let mut x86_compiler = Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    x86_compiler.host_symbols.insert(
        "neolang_append_digit".to_string(),
        neolang_append_digit as *const () as usize,
    );
    x86_compiler.host_symbols.insert(
        "neolang_track_drop".to_string(),
        neolang_track_drop as *const () as usize,
    );
    let x86_module = x86_compiler.compile_program(decls);
    assert!(
        x86_module.errors.is_empty(),
        "x86_64 module errors: {:?}",
        x86_module.errors
    );

    #[cfg(target_arch = "x86_64")]
    {
        let entry = x86_module.entry_point.expect("main function found");
        let jit = JitEngine::new(&x86_module.asm.code).expect("JIT engine allocation succeeded");
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        return main_fn();
    }

    // Verify AArch64 backend compilation and execution
    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler =
            neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        arm_compiler.host_symbols.insert(
            "neolang_append_digit".to_string(),
            neolang_append_digit as *const () as usize,
        );
        arm_compiler.host_symbols.insert(
            "neolang_track_drop".to_string(),
            neolang_track_drop as *const () as usize,
        );
        let arm_module = arm_compiler.compile_program(decls);
        assert!(
            arm_module.errors.is_empty(),
            "ARM64 module errors: {:?}",
            arm_module.errors
        );

        let entry = arm_module.entry_point.expect("main function found");
        let jit = JitEngine::new(&arm_module.asm.code).expect("JIT engine allocation succeeded");
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        main_fn()
    }
}

fn check_sema_error(src: &str, expected_msg_part: &str) {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);

    let all_errors = sema.errors.join("\n");
    if !all_errors.contains(expected_msg_part) {
        panic!("Expected sema error containing {:?}, got (len {}):\n{}", expected_msg_part, sema.errors.len(), all_errors);
    }
}

#[test]
fn test_or_return_forward() {
    let _lock = TEST_LOCK.lock().unwrap();
    let src = r#"
fn step(val: i64, fail: i64) -> Result[i64, i64]:
    if fail == 1:
        return Result.Err(val)
    return Result.Ok(val * 2)

fn test_keyword(x: i64, fail_step: i64) -> Result[i64, i64]:
    mut f1: i64 = 0
    if fail_step == 1:
        f1 = 1
    a = step(x, f1) or_return
    mut f2: i64 = 0
    if fail_step == 2:
        f2 = 1
    b = step(a, f2) or_return
    return Result.Ok(b + 1)

fn test_question(x: i64, fail_step: i64) -> Result[i64, i64]:
    mut f1: i64 = 0
    if fail_step == 1:
        f1 = 1
    a = step(x, f1)?
    mut f2: i64 = 0
    if fail_step == 2:
        f2 = 1
    b = step(a, f2)?
    return Result.Ok(b + 1)

fn unwrap_ok(r: Result[i64, i64]) -> i64:
    match r:
        Result.Ok(v):
            return v
        Result.Err(_):
            return 0

fn unwrap_err(r: Result[i64, i64]) -> i64:
    match r:
        Result.Ok(_):
            return 0
        Result.Err(e):
            return e

fn main() -> i64:
    # 1. Ok path with or_return: (10 * 2) * 2 + 1 = 41
    r1 = test_keyword(10, 0)
    v1 = unwrap_ok(r1)
    if v1 != 41:
        return 1

    # 2. Err path at step 1: fails at first step returning 10
    r2 = test_keyword(10, 1)
    e1 = unwrap_err(r2)
    if e1 != 10:
        return 2

    # 3. Err path at step 2: fails at second step returning 20
    r3 = test_keyword(10, 2)
    e2 = unwrap_err(r3)
    if e2 != 20:
        return 3

    # 4. Ok path with ?: (10 * 2) * 2 + 1 = 41
    r4 = test_question(10, 0)
    v2 = unwrap_ok(r4)
    if v2 != 41:
        return 4

    # 5. Err path with ?: fails at step 1 returning 10
    r5 = test_question(10, 1)
    e3 = unwrap_err(r5)
    if e3 != 10:
        return 5

    return 0
"#;
    let res = run_code(src);
    assert_eq!(res, 0, "test_or_return_forward failed with code {}", res);
}

#[test]
fn test_or_return_override() {
    let _lock = TEST_LOCK.lock().unwrap();
    let src = r#"
fn fail_func() -> Result[i64, i64]:
    return Result.Err(1)

fn succeed_func() -> Result[i64, i64]:
    return Result.Ok(42)

fn test_override_err() -> Result[i64, i64]:
    x = fail_func() or_return 404
    return Result.Ok(x + 100)

fn test_override_ok() -> Result[i64, i64]:
    x = succeed_func() or_return 404
    return Result.Ok(x + 100)

fn unwrap_ok(r: Result[i64, i64]) -> i64:
    match r:
        Result.Ok(v):
            return v
        Result.Err(_):
            return 0

fn unwrap_err(r: Result[i64, i64]) -> i64:
    match r:
        Result.Ok(_):
            return 0
        Result.Err(e):
            return e

fn main() -> i64:
    # On Ok, unwraps 42 -> 42 + 100 = 142
    r1 = test_override_ok()
    v1 = unwrap_ok(r1)
    if v1 != 142:
        return 1

    # On Err, error override replaces 1 with 404
    r2 = test_override_err()
    e1 = unwrap_err(r2)
    if e1 != 404:
        return 2

    return 0
"#;
    let res = run_code(src);
    assert_eq!(res, 0, "test_or_return_override failed with code {}", res);
}

#[test]
fn test_or_else_fallback() {
    let _lock = TEST_LOCK.lock().unwrap();
    let src = r#"
fn fail_func() -> Result[i64, i64]:
    return Result.Err(99)

fn succeed_func() -> Result[i64, i64]:
    return Result.Ok(100)

fn test_fallback(should_fail: i64) -> i64:
    mut r: i64 = 0
    if should_fail == 1:
        r = fail_func() or_else 50
    else:
        r = succeed_func() or_else 50
    # Enclosing function does NOT return; resumes normal execution
    return r + 5

fn main() -> i64:
    # On Ok, unwraps 100 -> 100 + 5 = 105
    v1 = test_fallback(0)
    if v1 != 105:
        return 1

    # On Err, fallback evaluates to 50 -> 50 + 5 = 55
    v2 = test_fallback(1)
    if v2 != 55:
        return 2

    return 0
"#;
    let res = run_code(src);
    assert_eq!(res, 0, "test_or_else_fallback failed with code {}", res);
}

#[test]
fn test_or_else_short_circuit() {
    let _lock = TEST_LOCK.lock().unwrap();
    DIGIT_LOG.store(0, Ordering::SeqCst);
    let src = r#"
fn succeed() -> Result[i64, i64]:
    return Result.Ok(42)

fn fail() -> Result[i64, i64]:
    return Result.Err(1)

fn side_effect(val: i64) -> i64:
    neolang_append_digit(val)
    return 99

fn main() -> i64:
    # 1. On Ok, side_effect(7) MUST NOT execute
    v1 = succeed() or_else side_effect(7)
    if v1 != 42:
        return 1

    # 2. On Err, side_effect(3) MUST execute
    v2 = fail() or_else side_effect(3)
    if v2 != 99:
        return 2

    return 0
"#;
    let res = run_code(src);
    assert_eq!(res, 0, "test_or_else_short_circuit failed with code {}", res);

    // Only side_effect(3) should have executed; side_effect(7) was short-circuited!
    let log = DIGIT_LOG.load(Ordering::SeqCst);
    assert_eq!(log, 3, "Expected digit log 3, got {}", log);
}

#[test]
fn test_or_return_scope_cleanup() {
    let _lock = TEST_LOCK.lock().unwrap();
    DIGIT_LOG.store(0, Ordering::SeqCst);
    let src = r#"
fn may_fail(fail: i64) -> Result[i64, i64]:
    if fail == 1:
        return Result.Err(7)
    return Result.Ok(10)

fn run_with_defer(fail: i64) -> Result[i64, i64]:
    defer neolang_append_digit(1)
    x = may_fail(fail) or_return
    defer neolang_append_digit(2)
    return Result.Ok(x)

fn run_override_defer(fail: i64) -> Result[i64, i64]:
    defer neolang_append_digit(3)
    x = may_fail(fail) or_return 999
    defer neolang_append_digit(4)
    return Result.Ok(x)

fn unwrap_ok(r: Result[i64, i64]) -> i64:
    match r:
        Result.Ok(v):
            return v
        Result.Err(_):
            return 0

fn unwrap_err(r: Result[i64, i64]) -> i64:
    match r:
        Result.Ok(_):
            return 0
        Result.Err(e):
            return e

fn main() -> i64:
    # 1. Fail without override: defer 1 should run on early or_return
    r1 = run_with_defer(1)
    e1 = unwrap_err(r1)
    if e1 != 7:
        return 1

    # 2. Succeed: both defer 2 and defer 1 run in LIFO order
    r2 = run_with_defer(0)
    v2 = unwrap_ok(r2)
    if v2 != 10:
        return 2

    # 3. Fail with override: defer 3 should run on early or_return with override error 999
    r3 = run_override_defer(1)
    e3 = unwrap_err(r3)
    if e3 != 999:
        return 3

    return 0
"#;
    let res = run_code(src);
    assert_eq!(res, 0, "test_or_return_scope_cleanup failed with code {}", res);

    // Verify defer execution logs:
    // 1. run_with_defer(1): executed defer 1 -> DIGIT_LOG appended '1'
    // 2. run_with_defer(0): executed defer 2, then defer 1 -> DIGIT_LOG appended '2', then '1'
    // 3. run_override_defer(1): executed defer 3 -> DIGIT_LOG appended '3'
    // Expected combined digits: 1213
    let log = DIGIT_LOG.load(Ordering::SeqCst);
    assert_eq!(log, 1213, "Expected defer digit log 1213, got {}", log);
}

#[test]
fn test_or_return_affine_drop() {
    let _lock = TEST_LOCK.lock().unwrap();
    DIGIT_LOG.store(0, Ordering::SeqCst);
    let src = r#"
struct FileRes:
    id: i64

bind FileRes as Drop:
    drop = free_file

fn free_file(mut f: FileRes):
    neolang_track_drop(f.id)

fn may_fail(fail: i64) -> Result[i64, i64]:
    if fail == 1:
        return Result.Err(404)
    return Result.Ok(100)

fn run_affine(fail: i64) -> Result[i64, i64]:
    mut f = FileRes(id: 77)
    x = may_fail(fail) or_return
    return Result.Ok(x)

fn main() -> i64:
    r1 = run_affine(1)
    return 0
"#;
    let res = run_code(src);
    assert_eq!(res, 0, "test_or_return_affine_drop failed with code {}", res);

    // When run_affine(1) returned early via or_return, FileRes(77) must have been dropped!
    let log = DIGIT_LOG.load(Ordering::SeqCst);
    assert_eq!(log, 77, "Expected drop log 77, got {}", log);
}

#[test]
fn test_or_return_override_expression() {
    let _lock = TEST_LOCK.lock().unwrap();
    let src = r#"
fn fail_func() -> Result[i64, i64]:
    return Result.Err(1)

fn calc_err(base: i64, mult: i64) -> i64:
    return base * mult + 5

fn test_expr_override() -> Result[i64, i64]:
    x = fail_func() or_return calc_err(10, 5)
    return Result.Ok(x)

fn unwrap_err(r: Result[i64, i64]) -> i64:
    match r:
        Result.Ok(_):
            return 0
        Result.Err(e):
            return e

fn main() -> i64:
    r = test_expr_override()
    e = unwrap_err(r)
    # calc_err(10, 5) = 10 * 5 + 5 = 55
    if e != 55:
        return 1
    return 0
"#;
    let res = run_code(src);
    assert_eq!(res, 0, "test_or_return_override_expression failed with code {}", res);
}

#[test]
fn test_sema_error_or_return_non_result_expr() {
    let src = r#"
fn test_bad() -> Result[i64, i64]:
    x = 42 or_return
    return Result.Ok(x)
"#;
    check_sema_error(src, "'or_return' expects a Result type");
}

#[test]
fn test_sema_error_or_return_non_result_fn() {
    let src = r#"
fn step() -> Result[i64, i64]:
    return Result.Ok(1)

fn bad_caller() -> i64:
    x = step() or_return
    return x
"#;
    check_sema_error(src, "Cannot use 'or_return' in function returning non-Result type");
}

#[test]
fn test_sema_error_or_else_non_result_expr() {
    let src = r#"
fn main() -> i64:
    x = 42 or_else 10
    return x
"#;
    check_sema_error(src, "'or_else' expects a Result type");
}

#[test]
fn test_sema_error_or_else_mismatched_fallback() {
    let src = r#"
fn step() -> Result[i64, i64]:
    return Result.Ok(1)

fn main() -> i64:
    x = step() or_else "bad_fallback"
    return 0
"#;
    check_sema_error(src, "is incompatible with Result Ok type");
}

#[test]
fn test_sema_error_or_return_mismatched_override() {
    let src = r#"
fn step() -> Result[i64, i64]:
    return Result.Ok(1)

fn test_override_bad() -> Result[i64, i64]:
    x = step() or_return "bad_override"
    return Result.Ok(x)
"#;
    check_sema_error(src, "is incompatible with function error return type");
}
