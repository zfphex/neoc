use neolang::ast::AstArena;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;

fn compile_and_exec_program(src: &str) -> i64 {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(false);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    let mut x86_compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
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
        return jit.exec_at_offset(entry);
    }

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler =
            neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(
            arm_module.errors.is_empty(),
            "AArch64 module errors: {:?}",
            arm_module.errors
        );
        let entry = arm_module.entry_point.expect("main function found");
        let jit = JitEngine::new(&arm_module.asm.code).expect("JIT engine allocation succeeded");
        return jit.exec_at_offset(entry);
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}

fn collect_sema_errors(src: &str) -> Vec<String> {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(false);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    sema.errors
}

#[test]
fn test_math_intrinsics_free_functions_integer() {
    let src = r#"
fn main() -> i32:
    a = 15
    b = 40
    m1 = min(a, b)
    m2 = max(a, b)
    c1 = clamp(50, 10, 30)
    c2 = clamp(5, 10, 30)
    c3 = clamp(20, 10, 30)
    ab = abs(-12)
    # 15 + 40 + 30 + 10 + 20 + 12 = 127
    return m1 + m2 + c1 + c2 + c3 + ab
"#;
    assert_eq!(compile_and_exec_program(src), 127);
}

#[test]
fn test_math_intrinsics_ufcs_methods_integer() {
    let src = r#"
fn main() -> i32:
    a = 15
    b = 40
    m1 = a.min(b)
    m2 = a.max(b)
    c1 = 50.clamp(10, 30)
    c2 = 5.clamp(10, 30)
    c3 = 20.clamp(10, 30)
    neg_val = -12
    ab = neg_val.abs()
    # 15 + 40 + 30 + 10 + 20 + 12 = 127
    return m1 + m2 + c1 + c2 + c3 + ab
"#;
    assert_eq!(compile_and_exec_program(src), 127);
}

#[test]
fn test_math_intrinsics_float_sqrt_min_max_ufcs() {
    let src = r#"
fn main() -> i32:
    f: f64 = 64.0
    s1 = f.sqrt()
    s2 = sqrt(100.0)
    m1 = (3.5).min(8.5)
    m2 = (3.5).max(8.5)
    neg_f = -4.0
    ab = neg_f.abs()
    # s1=8, s2=10, m1=3.5, m2=8.5, ab=4.0 -> total = 34.0
    total = s1 + s2 + m1 + m2 + ab
    return total as i32
"#;
    assert_eq!(compile_and_exec_program(src), 34);
}

#[test]
fn test_math_intrinsics_chaining() {
    let src = r#"
fn main() -> i32:
    val = 150
    # 150 clamped between 0 and 200 is 150, then min with 80 is 80, then max with 90 is 90
    res = val.clamp(0, 200).min(80).max(90)
    return res
"#;
    assert_eq!(compile_and_exec_program(src), 90);
}

#[test]
fn test_math_intrinsics_distance_hypot() {
    let src = r#"
fn distance(dx: f64, dy: f64) -> f64:
    return (dx * dx + dy * dy).sqrt()

fn main() -> i32:
    d = distance(3.0, 4.0)
    return d as i32
"#;
    assert_eq!(compile_and_exec_program(src), 5);
}

#[test]
fn test_math_intrinsics_type_validation_errors() {
    // 1. sqrt on integer must fail
    let src1 = r#"
fn main() -> i32:
    return sqrt(16)
"#;
    let errs1 = collect_sema_errors(src1);
    assert!(!errs1.is_empty());
    assert!(errs1.iter().any(|e| e.contains("sqrt expects f32 or f64")));

    // 2. min with type mismatch must fail
    let src2 = r#"
fn main() -> i32:
    return min(10, 20.0)
"#;
    let errs2 = collect_sema_errors(src2);
    assert!(!errs2.is_empty());
    assert!(errs2.iter().any(|e| e.contains("Type mismatch in min")));

    // 3. clamp with wrong arity
    let src3 = r#"
fn main() -> i32:
    return clamp(10, 20)
"#;
    let errs3 = collect_sema_errors(src3);
    assert!(!errs3.is_empty());
    assert!(errs3.iter().any(|e| e.contains("clamp expects 3 arguments")));
}

#[test]
fn test_table_reductions_and_scalar_intrinsics_coexist() {
    let src = r#"
table Scores(cap = 16):
    points: i32

struct Buf4:
    a: i32
    b: i32
    c: i32
    d: i32

struct ColPtrs:
    c0: i64

struct TableHeaderMock:
    count: i32
    capacity: i32
    free_head: i32
    pad: i32
    slots: i64
    dense_to_slot: i64
    columns: i64

fn test_both(tbl: Scores) -> i32:
    # Table column reduction: 0 arguments
    col_min = tbl.points.min()
    # Scalar intrinsic: 1 argument via UFCS
    scalar_min = col_min.min(100)
    return scalar_min

fn main() -> i32:
    pts = Buf4(a: 42, b: 88, c: 12, d: 99)
    cols = ColPtrs(c0: pts)
    tbl = TableHeaderMock(count: 4, capacity: 16, free_head: 0, pad: 0, slots: 0, dense_to_slot: 0, columns: cols)
    return test_both(tbl)
"#;
    assert_eq!(compile_and_exec_program(src), 12);
}

#[test]
fn test_math_intrinsics_negative_numbers() {
    let src = r#"
fn main() -> i32:
    a = -50
    b = -20
    m1 = a.min(b) # -50
    m2 = a.max(b) # -20
    ab1 = a.abs() # 50
    ab2 = b.abs() # 20
    # -50 + -20 + 50 + 20 = 0
    return m1 + m2 + ab1 + ab2
"#;
    assert_eq!(compile_and_exec_program(src), 0);
}

#[test]
fn test_math_intrinsics_chained_float_hypot_clamped() {
    let src = r#"
fn main() -> i32:
    dx = 30.0
    dy = 40.0
    # hypot is 50.0, clamped between 0.0 and 25.0 is 25.0
    clamped = (dx * dx + dy * dy).sqrt().clamp(0.0, 25.0)
    return clamped as i32
"#;
    assert_eq!(compile_and_exec_program(src), 25);
}

#[test]
fn test_math_intrinsics_unsigned_comparisons() {
    let src = r#"
fn main() -> i32:
    a: u64 = 1000
    b: u64 = 5000
    m1 = a.min(b) # 1000
    m2 = a.max(b) # 5000
    return (m2 - m1) as i32 # 4000
"#;
    assert_eq!(compile_and_exec_program(src), 4000);
}

#[test]
fn test_trig_intrinsics_basic_values() {
    let src = r#"
fn main() -> i32:
    z = 0.0
    s0 = sin(z)
    c0 = cos(z)
    t0 = tan(z)

    # UFCS methods
    s0_m = z.sin()
    c0_m = z.cos()
    t0_m = z.tan()

    # c0 should be 1.0, s0 and t0 should be 0.0
    # 0 + 1 + 0 + 0 + 1 + 0 = 2.0 -> 2
    total = s0 + c0 + t0 + s0_m + c0_m + t0_m
    return total as i32
"#;
    assert_eq!(compile_and_exec_program(src), 2);
}

#[test]
fn test_trig_intrinsics_inverse() {
    let src = r#"
fn main() -> i32:
    as0 = asin(0.0)
    ac1 = acos(1.0)
    at0 = atan(0.0)
    at2_0 = atan2(0.0, 1.0)

    # All should be 0.0
    sum_zeros = as0 + ac1 + at0 + at2_0
    if sum_zeros > 0.0001 || sum_zeros < -0.0001:
        return 1

    # UFCS checks
    as0_m = (0.0).asin()
    ac1_m = (1.0).acos()
    at0_m = (0.0).atan()
    at2_m = (0.0).atan2(1.0)

    sum_m = as0_m + ac1_m + at0_m + at2_m
    if sum_m > 0.0001 || sum_m < -0.0001:
        return 2

    # atan2(5.0, 5.0) is pi/4 ~= 0.785398, multiplied by 4 is pi ~= 3.14159 -> cast to i32 is 3
    pi_approx = atan2(5.0, 5.0) * 4.0
    return pi_approx as i32
"#;
    assert_eq!(compile_and_exec_program(src), 3);
}

#[test]
fn test_trig_intrinsics_pythagorean_identity() {
    let src = r#"
fn main() -> i32:
    theta = 1.2345
    s = theta.sin()
    c = theta.cos()
    # sin^2(x) + cos^2(x) == 1.0
    ident = s * s + c * c
    diff = ident - 1.0
    if diff.abs() > 0.000001:
        return 0
    return 100
"#;
    assert_eq!(compile_and_exec_program(src), 100);
}

#[test]
fn test_trig_intrinsics_sincos_multi_return() {
    let src = r#"
fn main() -> i32:
    theta = 0.7853981633974483 # pi / 4
    s, c = sincos(theta)
    # At pi/4, sin == cos ~= 0.70710678
    diff = s - c
    if diff.abs() > 0.0001:
        return 1

    # UFCS method call
    s_m, c_m = theta.sincos()
    diff_m = s_m - c_m
    if diff_m.abs() > 0.0001:
        return 2

    # Verify Pythagorean identity on sincos output
    ident = s * s + c * c
    if (ident - 1.0).abs() > 0.000001:
        return 3

    return 42
"#;
    assert_eq!(compile_and_exec_program(src), 42);
}

#[test]
fn test_trig_intrinsics_f32() {
    let src = r#"
fn main() -> i32:
    val: f32 = 0.0
    s: f32 = val.sin()
    c: f32 = val.cos()
    t: f32 = val.tan()
    as_val: f32 = val.asin()
    ac_val: f32 = (1.0 as f32).acos()
    at_val: f32 = val.atan()
    at2_val: f32 = val.atan2(1.0 as f32)

    total = s + c + t + as_val + ac_val + at_val + at2_val
    return total as i32
"#;
    assert_eq!(compile_and_exec_program(src), 1);
}

#[test]
fn test_trig_intrinsics_type_validation_errors() {
    // 1. sin on integer must fail
    let src1 = r#"
fn main() -> i32:
    return sin(0)
"#;
    let errs1 = collect_sema_errors(src1);
    assert!(errs1.iter().any(|e| e.contains("sin expects f32 or f64")));

    // 2. cos on integer must fail
    let src2 = r#"
fn main() -> i32:
    return cos(0)
"#;
    let errs2 = collect_sema_errors(src2);
    assert!(errs2.iter().any(|e| e.contains("cos expects f32 or f64")));

    // 3. atan2 operand must be float
    let src3 = r#"
fn main() -> i32:
    return atan2(1, 2)
"#;
    let errs3 = collect_sema_errors(src3);
    assert!(errs3.iter().any(|e| e.contains("atan2 operand must be f32 or f64")));

    // 4. atan2 type mismatch
    let src4 = r#"
fn main() -> i32:
    y: f32 = 1.0
    x: f64 = 2.0
    return atan2(y, x) as i32
"#;
    let errs4 = collect_sema_errors(src4);
    assert!(errs4.iter().any(|e| e.contains("Type mismatch in atan2")));

    // 5. wrong arity
    let src5 = r#"
fn main() -> i32:
    return sin(1.0, 2.0)
"#;
    let errs5 = collect_sema_errors(src5);
    assert!(errs5.iter().any(|e| e.contains("sin expects 1 argument")));
}

#[test]
fn test_builtin_diagnostic_hints() {
    // min with 3 args hints chaining
    let errs_min3 = collect_sema_errors("fn main() -> i32:\n    return min(1, 2, 3)\n");
    assert!(errs_min3.iter().any(|e| e.contains("a.min(b).min(c)")));

    // max with 4 args hints chaining
    let errs_max4 = collect_sema_errors("fn main() -> i32:\n    return max(1, 2, 3, 4)\n");
    assert!(errs_max4.iter().any(|e| e.contains("a.max(b).max(c)")));

    // abs on unsigned hints unnecessary
    let errs_abs_u = collect_sema_errors("fn main() -> i32:\n    x: u32 = 5\n    return abs(x) as i32\n");
    assert!(errs_abs_u.iter().any(|e| e.contains("unsigned")));

    // sqrt on int hints cast
    let errs_sqrt_i = collect_sema_errors("fn main() -> i32:\n    return sqrt(4) as i32\n");
    assert!(errs_sqrt_i.iter().any(|e| e.contains("cast to float")));

    // scalar .sum() rejected with clear message
    let errs_sum = collect_sema_errors("fn main() -> i32:\n    x = 5\n    return x.sum()\n");
    assert!(errs_sum.iter().any(|e| e.contains("table column reduction")));

    // alloc_bytes / assert_eq / str_len validation
    let errs_rt = collect_sema_errors(
        "fn main() -> i32:\n    b = alloc_bytes()\n    assert_eq(1, \"two\")\n    return str_len(123) as i32\n",
    );
    assert!(errs_rt.iter().any(|e| e.contains("alloc_bytes expects 1 argument")));
    assert!(errs_rt.iter().any(|e| e.contains("Type mismatch in assert_eq")));
    assert!(errs_rt.iter().any(|e| e.contains("str_len expects a string argument")));
}
