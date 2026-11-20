use neolang::ast::AstArena;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;

fn run_source(src: &str) -> (i64, Vec<String>) {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    if !sema.errors.is_empty() {
        return (0, sema.errors);
    }

    // Verify x86_64 compilation
    let mut x86_compiler =
        neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let x86_module = x86_compiler.compile_program_for_target(decls, neolang::disasm::TargetArch::X86_64);
    if !x86_module.errors.is_empty() {
        return (0, x86_module.errors);
    }

    // Verify ARM64 compilation
    let mut arm_compiler =
        neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let arm_module = arm_compiler.compile_program(decls);
    if !arm_module.errors.is_empty() {
        return (0, arm_module.errors);
    }

    #[cfg(target_arch = "x86_64")]
    {
        let entry = x86_module.entry_point.expect("main function found");
        let jit = JitEngine::new(&x86_module.asm.code).expect("JIT engine allocation succeeded");
        (jit.exec_at_offset(entry), Vec::new())
    }

    #[cfg(target_arch = "aarch64")]
    {
        let entry = arm_module.entry_point.expect("main function found");
        let jit = JitEngine::new(&arm_module.asm.code).expect("JIT engine allocation succeeded");
        (jit.exec_at_offset(entry), Vec::new())
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        (0, Vec::new())
    }
}

fn check_sema_errors(src: &str) -> Vec<String> {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.errors
}

#[test]
fn test_multi_return_two_values() {
    let src = r#"
fn divmod(a: i32, b: i32) -> (i32, i32):
    return a / b, a % b

fn main() -> i32:
    q, r = divmod(14, 3)
    return q * 10 + r
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 42); // 14 / 3 = 4, 14 % 3 = 2 -> 4 * 10 + 2 = 42
}

#[test]
fn test_multi_return_three_values_rgb() {
    let src = r#"
fn rgb() -> (i32, i32, i32):
    return 255, 128, 64

fn main() -> i32:
    r, g, b = rgb()
    return r + g + b
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 447); // 255 + 128 + 64 = 447
}

#[test]
fn test_multi_return_four_values_rect() {
    let src = r#"
fn rect() -> (i32, i32, i32, i32):
    return 10, 20, 30, 40

fn main() -> i32:
    x, y, w, h = rect()
    return x + y + w + h
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 100);
}

#[test]
fn test_multi_return_five_values_sret_x86() {
    let src = r#"
fn stats5() -> (i32, i32, i32, i32, i32):
    return 1, 2, 3, 4, 5

fn main() -> i32:
    a, b, c, d, e = stats5()
    return a + b + c + d + e
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 15);
}

#[test]
fn test_multi_return_six_values() {
    let src = r#"
fn values6() -> (i32, i32, i32, i32, i32, i32):
    return 10, 20, 30, 40, 50, 60

fn main() -> i32:
    a, b, c, d, e, f = values6()
    return a + b + c + d + e + f
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 210);
}

#[test]
fn test_multi_return_eight_values_max_arm_registers() {
    let src = r#"
fn values8() -> (i32, i32, i32, i32, i32, i32, i32, i32):
    return 1, 2, 3, 4, 5, 6, 7, 8

fn main() -> i32:
    a, b, c, d, e, f, g, h = values8()
    return a + b + c + d + e + f + g + h
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 36);
}

#[test]
fn test_multi_return_nine_values_sret_arm() {
    let src = r#"
fn values9() -> (i32, i32, i32, i32, i32, i32, i32, i32, i32):
    return 1, 2, 3, 4, 5, 6, 7, 8, 9

fn main() -> i32:
    a, b, c, d, e, f, g, h, i = values9()
    return a + b + c + d + e + f + g + h + i
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 45);
}

#[test]
fn test_multi_return_twelve_values_large_sret() {
    let src = r#"
fn values12() -> (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32):
    return 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120

fn main() -> i32:
    a, b, c, d, e, f, g, h, i, j, k, l = values12()
    return a + b + c + d + e + f + g + h + i + j + k + l
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 780);
}

#[test]
fn test_multi_return_wildcards() {
    let src = r#"
fn coords4() -> (i32, i32, i32, i32):
    return 100, 200, 300, 400

fn main() -> i32:
    x, _, z, _ = coords4()
    return x + z
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 400); // 100 + 300
}

#[test]
fn test_multi_return_wildcards_sret() {
    let src = r#"
fn values10() -> (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32):
    return 1, 2, 3, 4, 5, 6, 7, 8, 9, 10

fn main() -> i32:
    first, _, _, _, _, _, _, _, _, last = values10()
    return first * 100 + last
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 110); // 1 * 100 + 10 = 110
}

#[test]
fn test_multi_return_parenthesized_syntax() {
    let src = r#"
fn test_paren() -> (i32, i32, i32):
    return (11, 22, 33)

fn main() -> i32:
    (a, b, c) = test_paren()
    return a + b + c
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 66);
}

#[test]
fn test_multi_return_mutability() {
    let src = r#"
fn get_pair() -> (i32, i32):
    return 10, 20

fn main() -> i32:
    mut a, b = get_pair()
    a = a + 5
    return a + b
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 35); // (10 + 5) + 20 = 35
}

#[test]
fn test_multi_return_explicit_types() {
    let src = r#"
fn get_typed() -> (i32, i32):
    return 7, 8

fn main() -> i32:
    a: i32, b: i32 = get_typed()
    return a * b
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 56);
}

#[test]
fn test_multi_return_with_defer_cleanup() {
    let src = r#"
fn cleanup_target(v: i32) -> i32:
    return v + 1

fn returns_multi_with_defer() -> (i32, i32, i32):
    defer cleanup_target(10)
    return 100, 200, 300

fn main() -> i32:
    a, b, c = returns_multi_with_defer()
    return a + b + c
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 600);
}

#[test]
fn test_multi_return_chained_calls() {
    let src = r#"
fn step1(x: i32) -> (i32, i32):
    return x + 1, x + 2

fn step2(a: i32, b: i32) -> (i32, i32, i32):
    return a * 2, b * 3, a + b

fn main() -> i32:
    x1, x2 = step1(10)
    y1, y2, y3 = step2(x1, x2)
    return y1 + y2 + y3
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    // x1 = 11, x2 = 12
    // y1 = 22, y2 = 36, y3 = 23
    // 22 + 36 + 23 = 81
    assert_eq!(code, 81);
}

#[test]
fn test_sema_error_unpack_scalar_into_multi() {
    let src = r#"
fn single() -> i32:
    return 42

fn main() -> i32:
    a, b = single()
    return a + b
"#;
    let errors = check_sema_errors(src);
    assert!(!errors.is_empty(), "Expected error when unpacking scalar into multi");
    assert!(
        errors.iter().any(|e| e.contains("Cannot unpack")),
        "Expected 'Cannot unpack' error, got: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_arity_mismatch_too_few_variables() {
    let src = r#"
fn triple() -> (i32, i32, i32):
    return 1, 2, 3

fn main() -> i32:
    a, b = triple()
    return a + b
"#;
    let errors = check_sema_errors(src);
    assert!(!errors.is_empty(), "Expected error on arity mismatch");
    assert!(
        errors.iter().any(|e| e.contains("2 variables but function 'triple' returns 3 values")),
        "Expected arity mismatch error, got: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_arity_mismatch_too_many_variables() {
    let src = r#"
fn pair() -> (i32, i32):
    return 1, 2

fn main() -> i32:
    a, b, c = pair()
    return a + b + c
"#;
    let errors = check_sema_errors(src);
    assert!(!errors.is_empty(), "Expected error on arity mismatch");
    assert!(
        errors.iter().any(|e| e.contains("3 variables but function 'pair' returns 2 values")),
        "Expected arity mismatch error, got: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_return_expression_count_mismatch() {
    let src = r#"
fn mismatch() -> (i32, i32, i32):
    return 1, 2

fn main() -> i32:
    a, b, c = mismatch()
    return a
"#;
    let errors = check_sema_errors(src);
    assert!(!errors.is_empty(), "Expected return arity mismatch error");
    assert!(
        errors.iter().any(|e| e.contains("returns 2 values, expected 3")),
        "Expected return arity error, got: {:?}",
        errors
    );
}

#[test]
fn test_multi_return_struct_pair() {
    let src = r#"
struct Rect:
    x: f32
    y: f32
    w: f32
    h: f32

fn split_rect_h(r: Rect, ratio: f32) -> (Rect, Rect):
    split_w = r.w * ratio
    r1 = Rect(r.x, r.y, split_w, r.h)
    r2 = Rect(r.x + split_w, r.y, r.w - split_w, r.h)
    return r1, r2

fn main() -> i32:
    orig = Rect(10.0, 20.0, 100.0, 50.0)
    p1, p2 = split_rect_h(orig, 0.3)
    p1w = p1.w
    p2w = p2.w
    print("p1w: %", p1w)
    print("p2w: %", p2w)
    dw1 = p1w - 30.0
    dw2 = p2w - 70.0
    dx2 = p2.x - 40.0
    if dw1.abs() > 0.01:
        return 10
    if dw2.abs() > 0.01:
        return 20
    if dx2.abs() > 0.01:
        return 30
    return 42
"#;
    let (res, errs) = run_source(src);
    assert!(errs.is_empty(), "Errors: {:?}", errs);
    assert_eq!(res, 42);
}

#[test]
fn test_multi_assign_in_place_swap_unparenthesized() {
    let src = r#"
fn main() -> i32:
    mut a = 10
    mut b = 20
    a, b = b, a
    return a * 100 + b
"#;
    let (res, errs) = run_source(src);
    assert!(errs.is_empty(), "Errors: {:?}", errs);
    assert_eq!(res, 2010);
}

#[test]
fn test_multi_assign_in_place_swap_four_way_f32() {
    let src = r#"
fn main() -> i32:
    mut p_bx: f32 = 1.0
    mut p_by: f32 = 2.0
    mut p_cx: f32 = 3.0
    mut p_cy: f32 = 4.0
    p_bx, p_by, p_cx, p_cy = p_cx, p_cy, p_bx, p_by
    if (p_bx - 3.0).abs() > 0.01:
        return 1
    if (p_by - 4.0).abs() > 0.01:
        return 2
    if (p_cx - 1.0).abs() > 0.01:
        return 3
    if (p_cy - 2.0).abs() > 0.01:
        return 4
    return 42
"#;
    let (res, errs) = run_source(src);
    assert!(errs.is_empty(), "Errors: {:?}", errs);
    assert_eq!(res, 42);
}

#[test]
fn test_multi_assign_parenthesized_rhs_and_wildcards() {
    let src = r#"
fn main() -> i32:
    mut x = 5
    mut y = 9
    (x, y) = (y + 1, x + 2)
    _, z = (100, x * 10 + y)
    return z
"#;
    let (res, errs) = run_source(src);
    assert!(errs.is_empty(), "Errors: {:?}", errs);
    assert_eq!(res, 107); // x = 10, y = 7 -> 107
}

#[test]
fn test_multi_assign_rhs_arity_and_type_errors() {
    let arity_err_src = r#"
fn main() -> i32:
    a, b = 1, 2, 3
    return a
"#;
    let arity_errs = check_sema_errors(arity_err_src);
    assert!(
        arity_errs.iter().any(|e| e.contains("Assignment mismatch: 2 variables but 3 values provided")),
        "Expected arity mismatch error, got: {:?}",
        arity_errs
    );

    let type_err_src = r#"
fn main() -> i32:
    mut a: i32 = 1
    mut b: i32 = 2
    a, b = "hello", 4
    return a
"#;
    let type_errs = check_sema_errors(type_err_src);
    assert!(
        !type_errs.is_empty(),
        "Expected type mismatch error on multi-assign"
    );
}


