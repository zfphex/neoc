use neolang::ast::*;
use neolang::compiler::Compiler;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;

fn compile_and_run(src: &str) -> i64 {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(false);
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

    // Verify x86_64 backend compiles without error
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

    // Verify AArch64 backend compiles and executes via JIT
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
fn test_contextual_literal_typing_integers() {
    let src = r#"
struct Widget:
    color: u32 = 0x585B70
    flags: u16 = 0
    id: u8 = 255

fn take_u32(val: u32) -> u32:
    return val

fn ret_u32() -> u32:
    return 1000

fn main() -> i64:
    mut c: u32 = 0x12345678
    mut zero: u32 = 0
    mut small: u16 = 500
    mut b: u8 = 42

    w = Widget(color = 0xAABBCCDD, flags = 12, id = 3)

    arg_ret = take_u32(0xCAFE)
    fn_ret = ret_u32()

    if c == 0x12345678 && zero == 0 && small == 500 && b == 42 && w.color == 0xAABBCCDD && arg_ret == 0xCAFE && fn_ret == 1000:
        return 1
    return 0
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1, "Contextual literal typing for integers must evaluate correctly");
}

#[test]
fn test_contextual_literal_typing_floats() {
    let src = r#"
struct Config:
    scale: f32 = 0
    ratio: f32 = 1.5

fn take_f32(v: f32) -> f32:
    return v

fn take_f64(v: f64) -> f64:
    return v

fn ret_f32() -> f32:
    return 0

fn ret_f64() -> f64:
    return 0

fn main() -> i64:
    mut f: f32 = 0
    mut g: f32 = 1.0
    mut d0: f64 = 0
    mut d1: f64 = 2.0

    cfg = Config(scale = 2.0, ratio = 3.0)

    f_arg = take_f32(0)
    d_arg = take_f64(0)

    f_ret = ret_f32()
    d_ret = ret_f64()

    if f == 0.0 && g == 1.0 && d0 == 0.0 && d1 == 2.0 && cfg.scale == 2.0 && f_arg == 0.0 && d_arg == 0.0 && f_ret == 0.0 && d_ret == 0.0:
        return 1
    return 0
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1, "Contextual literal typing for floats must evaluate correctly");
}

#[test]
fn test_strict_signed_unsigned_separation() {
    // 1. Assigning runtime i32 variable to u32 variable must fail
    let src1 = r#"
fn main() -> i32:
    mut a: i32 = 10
    mut b: u32 = 0
    b = a
    return 0
"#;
    let errors = collect_sema_errors(src1);
    assert!(!errors.is_empty(), "Assigning i32 variable to u32 variable must be rejected");

    // 2. Assigning runtime u32 variable to i32 variable must fail
    let src2 = r#"
fn main() -> i32:
    mut a: u32 = 10
    mut b: i32 = 0
    b = a
    return 0
"#;
    let errors = collect_sema_errors(src2);
    assert!(!errors.is_empty(), "Assigning u32 variable to i32 variable must be rejected");

    // 3. Binary operator between runtime i32 and u32 variables must fail
    let src3 = r#"
fn main() -> i32:
    mut a: i32 = 10
    mut b: u32 = 20
    c = a + b
    return 0
"#;
    let errors = collect_sema_errors(src3);
    assert!(!errors.is_empty(), "Binary addition between i32 and u32 variables must be rejected");

    // 4. Comparison operator between runtime i32 and u32 variables must fail
    let src4 = r#"
fn main() -> i32:
    mut a: i32 = 10
    mut b: u32 = 20
    if a == b:
        return 1
    return 0
"#;
    let errors = collect_sema_errors(src4);
    assert!(!errors.is_empty(), "Comparison between i32 and u32 variables must be rejected");
}

#[test]
fn test_lossless_integer_widening() {
    let src = r#"
fn pass_i64(v: i64) -> i64:
    return v

fn pass_u64(v: u64) -> u64:
    return v

fn pass_i32(v: i32) -> i32:
    return v

fn main() -> i64:
    mut x8: i8 = 10
    mut x16: i16 = x8
    mut x32: i32 = x16
    mut x64: i64 = x32

    mut u8_val: u8 = 20
    mut u16_val: u16 = u8_val
    mut u32_val: u32 = u16_val
    mut u64_val: u64 = u32_val

    # u8 and u16 widening to signed i32 / i64
    mut signed32_from_u8: i32 = u8_val
    mut signed32_from_u16: i32 = u16_val
    mut signed64_from_u8: i64 = u8_val
    mut signed64_from_u16: i64 = u16_val

    # Passing narrower to wider function parameters
    r1 = pass_i64(x32)
    r2 = pass_u64(u32_val)
    r3 = pass_i32(x16)
    r4 = pass_i32(u16_val)

    if x64 == 10 && u64_val == 20 && signed32_from_u8 == 20 && signed32_from_u16 == 20 && signed64_from_u8 == 20 && signed64_from_u16 == 20 && r1 == 10 && r2 == 20 && r3 == 10 && r4 == 20:
        return 1
    return 0
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1, "Lossless integer widening must evaluate correctly");
}

#[test]
fn test_integer_to_float_widening() {
    let src = r#"
fn pass_f32(v: f32) -> f32:
    return v

fn pass_f64(v: f64) -> f64:
    return v

fn main() -> i64:
    mut i: i32 = 42
    mut f: f32 = i
    mut d: f64 = i

    mut f_from_call = pass_f32(i)
    mut d_from_call = pass_f64(i)

    # f32 to f64 widening
    mut f_val: f32 = 1.5
    mut d_from_f: f64 = f_val

    if f == 42.0 && d == 42.0 && f_from_call == 42.0 && d_from_call == 42.0 && d_from_f == 1.5:
        return 1
    return 0
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1, "Integer to float widening must evaluate correctly");
}

#[test]
fn test_lossy_narrowing_rejected() {
    // 1. i64 to i32
    let src1 = r#"
fn main() -> i32:
    mut a: i64 = 100
    mut b: i32 = a
    return b
"#;
    assert!(!collect_sema_errors(src1).is_empty(), "i64 to i32 must require explicit 'as'");

    // 2. f64 to f32
    let src2 = r#"
fn main() -> i32:
    mut a: f64 = 1.5
    mut b: f32 = a
    return 0
"#;
    assert!(!collect_sema_errors(src2).is_empty(), "f64 to f32 must require explicit 'as'");

    // 3. u64 to u32
    let src3 = r#"
fn main() -> i32:
    mut a: u64 = 100
    mut b: u32 = a
    return 0
"#;
    assert!(!collect_sema_errors(src3).is_empty(), "u64 to u32 must require explicit 'as'");

    // 4. i32 to i16
    let src4 = r#"
fn main() -> i32:
    mut a: i32 = 100
    mut b: i16 = a
    return 0
"#;
    assert!(!collect_sema_errors(src4).is_empty(), "i32 to i16 must require explicit 'as'");
}

#[test]
fn test_flags_coercion_to_integer() {
    let src = r#"
flags Style:
    Bold = 1
    Italic = 2
    Underline = 4

fn check_mask(mask: u32) -> u32:
    return mask

fn main() -> i64:
    mut s: Style = Style.Bold | Style.Italic

    # Implicit coercion to u32 without 'as u32'
    mut m: u32 = s
    r = check_mask(s)
    r_direct = check_mask(Style.Bold | Style.Underline)

    if m == 3 && r == 3 && r_direct == 5:
        return 1
    return 0
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1, "Flags coercion to underlying integer must evaluate correctly");
}

#[test]
fn test_unit_enum_coercion_to_integer() {
    let src = r#"
enum FlowDirection:
    Down
    Right
    Up
    Left

fn route(dir: i32) -> i32:
    return dir

fn main() -> i64:
    # Implicit coercion to scalar context without 'as i32'
    mut d: i32 = FlowDirection.Down
    mut r: i32 = FlowDirection.Right
    mut u: i32 = FlowDirection.Up
    mut l: i32 = FlowDirection.Left

    call_down = route(FlowDirection.Down)
    call_right = route(FlowDirection.Right)

    if d == 0 && r == 1 && u == 2 && l == 3 && call_down == 0 && call_right == 1:
        return 1
    return 0
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1, "Unit enum coercion to integer must evaluate correctly");
}

#[test]
fn test_table_column_and_struct_defaults() {
    let src = r#"
table Canvas:
    color: u32 = 0xFF55AA00
    alpha: u8 = 255
    scale: f32 = 0

fn main() -> i64:
    c = Canvas(cap = 8)
    idx = c.push(Canvas.Row(..default))
    if c.color[0] == 0xFF55AA00 && c.alpha[0] == 255 && c.scale[0] == 0.0 && idx == 0:
        return 1
    return 0
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1, "Table column defaults with literal coercion must evaluate correctly");
}

#[test]
fn test_if_and_match_literal_inference_with_u32() {
    let src = r#"
fn take_u32(v: u32) -> u32:
    return v

fn main() -> i64:
    u32_var: u32 = 0x1E2030
    u8_var: u8 = 7

    # Literal in then-branch, u32 in else-branch (no type annotation on binding)
    a = if true: 0x45475A else: u32_var
    b = if false: 0x45475A else: u32_var

    # u32 in then-branch, literal in else-branch
    c = if false: u32_var else: 0x45475A

    # Both literals with contextual u32 target
    d: u32 = if true: 0x45475A else: 0x1E2030
    e = take_u32(if false: 0x45475A else: 0x1E2030)

    # Symmetric widening: u8 + u32 -> u32
    w = if true: u8_var else: u32_var

    # Match expression: literal arm + u32 arm
    m = match 0:
        0 => 0x45475A
        _ => u32_var

    if a == 0x45475A && b == 0x1E2030 && c == 0x45475A && d == 0x45475A && e == 0x1E2030 && w == 7 && m == 0x45475A:
        return 1
    return 0
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1, "If/match literal inference with u32 must compile and evaluate correctly");
}

#[test]
fn test_if_and_match_reject_signed_unsigned_and_negative_literal() {
    let src_vars = r#"
fn main() -> i64:
    a: i32 = 10
    b: u32 = 20
    c = if true: a else: b
    return 0
"#;
    let errs_vars = collect_sema_errors(src_vars);
    assert!(
        !errs_vars.is_empty(),
        "Mixing i32 variable and u32 variable in if-else must be rejected"
    );

    let src_neg_if = r#"
fn main() -> i64:
    b: u32 = 20
    c = if true: -1 else: b
    return 0
"#;
    let errs_neg_if = collect_sema_errors(src_neg_if);
    assert!(
        !errs_neg_if.is_empty(),
        "Negative integer literal with u32 branch in if-else must be rejected"
    );

    let src_neg_match = r#"
fn main() -> i64:
    b: u32 = 20
    c = match 0:
        0 => -1
        _ => b
    return 0
"#;
    let errs_neg_match = collect_sema_errors(src_neg_match);
    assert!(
        !errs_neg_match.is_empty(),
        "Negative integer literal with u32 arm in match must be rejected"
    );
}

#[test]
fn test_unit_enum_explicit_discriminants_aliases_and_comparisons() {
    let src = r#"
enum FlowDirection:
    Down = 0
    Right = 1
    Up = 2
    Left = 3

enum Align:
    Left = 0
    Center = 1
    Right = 2
    Stretch = 3
    Start = 0
    End = 2
    After = 10
    Next
    AliasAfter = After

struct Frame:
    flow: i32

fn main() -> i64:
    f = Frame(flow = FlowDirection.Down)
    # 1. i32 field == Enum.Variant (both in if-condition and in boolean expression)
    if f.flow != FlowDirection.Down:
        return 10
    is_down = f.flow == FlowDirection.Down
    if !is_down:
        return 11
    if FlowDirection.Down != f.flow:
        return 12

    # 2. Unit enum variable compared to Enum.Variant and i32
    d = FlowDirection.Up
    if d != FlowDirection.Up || d == FlowDirection.Down:
        return 13
    if d != 2 || 2 != d:
        return 14

    # 3. Explicit discriminants, aliases, and auto-increment after explicit value
    mut a_start: i32 = Align.Start
    mut a_end: i32 = Align.End
    mut a_after: i32 = Align.After
    mut a_next: i32 = Align.Next
    mut a_alias: i32 = Align.AliasAfter
    if a_start != 0 || a_end != 2 || a_after != 10 || a_next != 11 || a_alias != 10:
        return 15

    # 4. Match exhaustiveness with aliases (Start = 0, End = 2, AliasAfter = 10)
    mut al = Align.End
    matched = match al:
        Align.Left => 100
        Align.Center => 101
        Align.Right => 102
        Align.Stretch => 103
        Align.After => 104
        Align.Next => 105
    if matched != 102:
        return 16

    return 1
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1, "Unit enum explicit discriminants, aliases, and comparisons must evaluate correctly");
}
