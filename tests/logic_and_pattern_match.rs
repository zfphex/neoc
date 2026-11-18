use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;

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
    sema.register_signatures(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    // Verify x86_64 backend compilation
    let mut x86_compiler = Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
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

    // Verify AArch64 backend compilation and execution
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

fn check_sema_error(src: &str, expected_substring: &str) {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);

    assert!(
        !sema.errors.is_empty(),
        "Expected sema error containing '{}', but sema succeeded without errors",
        expected_substring
    );
    assert!(
        sema.errors.iter().any(|e| e.contains(expected_substring)),
        "Expected error containing '{}', but got: {:?}",
        expected_substring,
        sema.errors
    );
}

#[test]
fn test_logical_and_basic() {
    let src = r#"
fn test_and(a: bool, b: bool) -> i32:
    if a && b:
        return 1
    return 0

fn main() -> i32:
    mut res: i32 = 0
    if test_and(true, true) == 1:
        res += 1
    if test_and(true, false) == 0:
        res += 2
    if test_and(false, true) == 0:
        res += 4
    if test_and(false, false) == 0:
        res += 8
    return res
"#;
    assert_eq!(run_code(src), 15);
}

#[test]
fn test_logical_or_basic() {
    let src = r#"
fn test_or(a: bool, b: bool) -> i32:
    if a || b:
        return 1
    return 0

fn main() -> i32:
    mut res: i32 = 0
    if test_or(true, true) == 1:
        res += 1
    if test_or(true, false) == 1:
        res += 2
    if test_or(false, true) == 1:
        res += 4
    if test_or(false, false) == 0:
        res += 8
    return res
"#;
    assert_eq!(run_code(src), 15);
}

#[test]
fn test_logical_and_short_circuit() {
    // If denom != 0 is false, 100 / denom must NOT be executed (which would divide by zero).
    let src = r#"
fn safe_div_and(denom: i32) -> i32:
    if denom != 0 && (100 / denom) > 5:
        return 1
    return 0

fn main() -> i32:
    r0 = safe_div_and(0)
    r1 = safe_div_and(10)
    r2 = safe_div_and(50)
    return r0 * 100 + r1 * 10 + r2
"#;
    assert_eq!(run_code(src), 10);
}

#[test]
fn test_logical_or_short_circuit() {
    // If denom == 0 is true, 100 / denom must NOT be executed.
    let src = r#"
fn safe_div_or(denom: i32) -> i32:
    if denom == 0 || (100 / denom) > 5:
        return 1
    return 0

fn main() -> i32:
    r0 = safe_div_or(0)
    r1 = safe_div_or(10)
    r2 = safe_div_or(50)
    return r0 * 100 + r1 * 10 + r2
"#;
    assert_eq!(run_code(src), 110);
}

#[test]
fn test_logical_operator_precedence() {
    let src = r#"
fn main() -> i32:
    mut res: i32 = 0
    // false || true && false => false || (true && false) => false
    if false || true && false:
        res += 1000

    // true || false && false => true || (false && false) => true
    if true || false && false:
        res += 1

    // (false || true) && true => true && true => true
    if (false || true) && true:
        res += 10

    // !false && true => (!false) && true => true
    if !false && true:
        res += 100

    // !(true || false) => !true => false
    if !(true || false):
        res += 10000

    return res
"#;
    assert_eq!(run_code(src), 111);
}

#[test]
fn test_logical_and_or_in_expressions_assigned_to_vars() {
    let src = r#"
fn main() -> i32:
    a = 10 > 5 && 3 < 4
    b = 10 < 5 || 2 == 2
    c = !(10 > 5)
    mut res: i32 = 0
    if a:
        res += 1
    if b:
        res += 2
    if !c:
        res += 4
    return res
"#;
    assert_eq!(run_code(src), 7);
}

#[test]
fn test_else_if_multi_branch() {
    let src = r#"
fn grade(score: i32) -> i32:
    if score >= 90:
        return 4
    else if score >= 80:
        return 3
    else if score >= 70:
        return 2
    else if score >= 60:
        return 1
    else:
        return 0

fn main() -> i32:
    g1 = grade(95)
    g2 = grade(85)
    g3 = grade(75)
    g4 = grade(65)
    g5 = grade(50)
    return g1 * 10000 + g2 * 1000 + g3 * 100 + g4 * 10 + g5
"#;
    assert_eq!(run_code(src), 43210);
}

#[test]
fn test_else_if_with_logical_conditions() {
    let src = r#"
fn check_bounds(x: i32) -> i32:
    if x < 0 || x > 100:
        return 1
    else if x >= 10 && x <= 20:
        return 2
    else:
        return 3

fn main() -> i32:
    r1 = check_bounds(-5)
    r2 = check_bounds(15)
    r3 = check_bounds(50)
    return r1 * 100 + r2 * 10 + r3
"#;
    assert_eq!(run_code(src), 123);
}

#[test]
fn test_match_integer_literals_and_wildcard() {
    let src = r#"
fn test_i32_match(x: i32) -> i32:
    match x:
        0:
            return 10
        1:
            return 20
        42:
            return 30
        _:
            return 99

fn main() -> i32:
    r0 = test_i32_match(0)
    r1 = test_i32_match(1)
    r42 = test_i32_match(42)
    r99 = test_i32_match(999)
    return r0 + r1 + r42 + r99
"#;
    assert_eq!(run_code(src), 159);
}

#[test]
fn test_match_range_patterns() {
    let src = r#"
fn classify_age(age: i32) -> i32:
    match age:
        0..12:
            return 1
        13..19:
            return 2
        20..64:
            return 3
        _:
            return 4

fn main() -> i32:
    a1 = classify_age(5)
    a2 = classify_age(15)
    a3 = classify_age(30)
    a4 = classify_age(70)
    return a1 * 1000 + a2 * 100 + a3 * 10 + a4
"#;
    assert_eq!(run_code(src), 1234);
}

#[test]
fn test_match_rust_style_or_patterns() {
    let src = r#"
fn classify_day(day: i32) -> i32:
    match day:
        1 | 2 | 3 | 4 | 5:
            return 1
        6 | 7:
            return 2
        _:
            return 0

fn main() -> i32:
    d1 = classify_day(1)
    d2 = classify_day(6)
    d3 = classify_day(9)
    return d1 * 100 + d2 * 10 + d3
"#;
    assert_eq!(run_code(src), 120);
}

#[test]
fn test_match_guards_and_fallthrough() {
    let src = r#"
fn fizzbuzz_classify(n: i32) -> i32:
    match n:
        x if x % 15 == 0:
            return 15
        x if x % 3 == 0:
            return 3
        x if x % 5 == 0:
            return 5
        _:
            return 1

fn main() -> i32:
    f1 = fizzbuzz_classify(30)
    f2 = fizzbuzz_classify(9)
    f3 = fizzbuzz_classify(10)
    f4 = fizzbuzz_classify(7)
    return f1 * 1000 + f2 * 100 + f3 * 10 + f4
"#;
    assert_eq!(run_code(src), 15351);
}

#[test]
fn test_match_enum_with_payload_and_guard() {
    let src = r#"
enum Shape:
    Point
    Circle(i32)

fn shape_code(s: Shape) -> i32:
    match s:
        Shape.Point:
            return 1
        Shape.Circle(r) if r > 10:
            return 2
        Shape.Circle(r):
            return 3

fn main() -> i32:
    p = Shape.Point
    c_large = Shape.Circle(25)
    c_small = Shape.Circle(5)
    r1 = shape_code(p)
    r2 = shape_code(c_large)
    r3 = shape_code(c_small)
    return r1 * 100 + r2 * 10 + r3
"#;
    assert_eq!(run_code(src), 123);
}

#[test]
fn test_match_enum_wildcard_and_or_patterns() {
    let src = r#"
enum Status:
    Pending
    Running
    Success
    Failed
    Cancelled

fn is_done(s: Status) -> i32:
    match s:
        Status.Success | Status.Failed | Status.Cancelled:
            return 1
        _:
            return 0

fn main() -> i32:
    s1 = Status.Pending
    s2 = Status.Success
    s3 = Status.Cancelled
    r1 = is_done(s1)
    r2 = is_done(s2)
    r3 = is_done(s3)
    return r1 * 100 + r2 * 10 + r3
"#;
    assert_eq!(run_code(src), 11);
}

#[test]
fn test_sema_error_logical_and_non_bool() {
    let src = r#"
fn main() -> i32:
    if 1 && 2:
        return 1
    return 0
"#;
    check_sema_error(src, "requires Bool operands");
}

#[test]
fn test_sema_error_logical_or_non_bool() {
    let src = r#"
fn main() -> i32:
    if true || 5:
        return 1
    return 0
"#;
    check_sema_error(src, "requires Bool operands");
}

#[test]
fn test_sema_error_match_guard_non_bool() {
    let src = r#"
fn main() -> i32:
    x = 10
    match x:
        n if n + 1:
            return 1
        _:
            return 0
"#;
    check_sema_error(src, "Match guard expression must have type Bool");
}

#[test]
fn test_sema_error_match_guarded_enum_non_exhaustive() {
    let src = r#"
enum Color:
    Red
    Blue

fn main() -> i32:
    c = Color.Red
    match c:
        Color.Red if false:
            return 1
        Color.Blue:
            return 2
    return 0
"#;
    check_sema_error(src, "Non-exhaustive match: variant 'Color.Red' not covered");
}

#[test]
fn test_match_enum_with_struct_payload() {
    let src = r#"
struct Point:
    x: i64
    y: i64

enum Action:
    Stop
    Move(Point)

fn get_coordinate(a: Action) -> i64:
    match a:
        Action.Stop:
            return 0
        Action.Move(pt):
            return pt.x + pt.y

fn main() -> i64:
    p = Point(x = 100, y = 25)
    act = Action.Move(p)
    return get_coordinate(act)
"#;
    assert_eq!(run_code(src), 125);
}

#[test]
fn test_if_let_enum_with_struct_payload() {
    let src = r#"
struct Point:
    x: i64
    y: i64

enum Action:
    Stop
    Move(Point)

fn main() -> i64:
    p = Point(x = 50, y = 30)
    act = Action.Move(p)
    if let Action.Move(pt) = act:
        return pt.x * pt.y
    else:
        return 0
"#;
    assert_eq!(run_code(src), 1500);
}

#[test]
fn test_match_expression_basic() {
    let src = r#"
fn classify(x: i32) -> i32:
    val = match x:
        1:
            10
        2:
            20
        3:
            30
        _:
            99
    return val

fn main() -> i32:
    v1 = classify(1)
    v2 = classify(2)
    v3 = classify(3)
    v0 = classify(999)
    return v1 + v2 + v3 + v0
"#;
    assert_eq!(run_code(src), 159);
}

#[test]
fn test_match_expression_inline_arms() {
    let src = r#"
fn classify_inline(x: i32) -> i32:
    val = match x:
        1: 100
        2: 200
        3: 300
        _: 999
    return val

fn main() -> i32:
    return classify_inline(2)
"#;
    assert_eq!(run_code(src), 200);
}

#[test]
fn test_match_expression_fat_arrow() {
    let src = r#"
fn classify_arrow(x: i32) -> i32:
    val = match x:
        1 => 111
        2 => 222
        _ => 333
    return val

fn main() -> i32:
    return classify_arrow(1) + classify_arrow(2)
"#;
    assert_eq!(run_code(src), 333);
}

#[test]
fn test_if_expression_single_line() {
    let src = r#"
fn max_val(a: i32, b: i32) -> i32:
    m = if a > b: a else: b
    return m

fn main() -> i32:
    r1 = max_val(10, 20)
    r2 = max_val(50, 30)
    return r1 * 100 + r2
"#;
    assert_eq!(run_code(src), 2050);
}

#[test]
fn test_if_expression_cascade() {
    let src = r#"
fn score_category(score: i32) -> i32:
    cat = if score >= 90:
        1
    else if score >= 80:
        2
    else if score >= 70:
        3
    else:
        4
    return cat

fn main() -> i32:
    c1 = score_category(95)
    c2 = score_category(85)
    c3 = score_category(75)
    c4 = score_category(50)
    return c1 * 1000 + c2 * 100 + c3 * 10 + c4
"#;
    assert_eq!(run_code(src), 1234);
}

#[test]
fn test_match_expression_with_divergent_arm() {
    let src = r#"
fn safe_divide_factor(x: i32, denom: i32) -> i32:
    factor = match denom:
        0: return 0
        1: x
        d: x / d
    return factor * 10

fn main() -> i32:
    r0 = safe_divide_factor(100, 0)
    r1 = safe_divide_factor(100, 1)
    r2 = safe_divide_factor(100, 5)
    return r0 * 10000 + r1 + r2
"#;
    assert_eq!(run_code(src), 1200);
}

#[test]
fn test_match_and_if_in_calls() {
    let src = r#"
fn add3(a: i32, b: i32, c: i32) -> i32:
    return a + b + c

fn main() -> i32:
    m = match 2:
        1: 100
        2: 200
        _: 0
    res = add3(
        if true: 10 else: 0,
        m,
        if false: 0 else: 5
    )
    return res
"#;
    assert_eq!(run_code(src), 215);
}

#[test]
fn test_return_match_and_if_directly() {
    let src = r#"
fn check_sign(x: i32) -> i32:
    return if x > 0: 1 else if x < 0: -1 else: 0

fn rank(x: i32) -> i32:
    return match x:
        1 => 10
        2 => 20
        _ => 30

fn main() -> i32:
    return check_sign(5) * 1000 + check_sign(-5) * 100 + rank(2)
"#;
    assert_eq!(run_code(src), 920);
}
