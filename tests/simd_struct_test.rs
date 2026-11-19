use neolang::ast::AstArena;
use neolang::compiler::Compiler;
#[cfg(target_arch = "aarch64")]
use neolang::compiler_arm64::Arm64Compiler;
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
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);
    assert!(parser.diagnostics.is_empty(), "Parser errors: {:?}", parser.diagnostics);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    let mut compiler = Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens).with_asm_recording(true);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM64 errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        let jit = JitEngine::new(&arm_module.asm.code).expect("JitEngine created");
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        return main_fn();
    }

    #[cfg(target_arch = "x86_64")]
    {
        let entry = module.entry_point.expect("main found");
        let jit = JitEngine::new(&module.asm.code).expect("JitEngine created");
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        return main_fn();
    }

    #[allow(unreachable_code)]
    0
}

#[test]
fn test_simd_struct_construction_and_field_access() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

fn main() -> i64:
    r = Rect(10.0, 20.0, 30.0, 40.0)
    if r.x == 10.0 && r.y == 20.0 && r.w == 30.0 && r.h == 40.0:
        return 42
    return 0
"#;
    assert_eq!(compile_and_run(src), 42);
}

#[test]
fn test_simd_struct_vector_arithmetic() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

fn main() -> i64:
    a = Rect(10.0, 20.0, 30.0, 40.0)
    b = Rect(1.0, 2.0, 3.0, 4.0)
    c = a + b
    if c.x != 11.0 || c.y != 22.0 || c.w != 33.0 || c.h != 44.0:
        return 1
    d = a - b
    if d.x != 9.0 || d.y != 18.0 || d.w != 27.0 || d.h != 36.0:
        return 2
    m = a * b
    if m.x != 10.0 || m.y != 40.0 || m.w != 90.0 || m.h != 160.0:
        return 3
    div = a / b
    if div.x != 10.0 || div.y != 10.0 || div.w != 10.0 || div.h != 10.0:
        return 4
    return 42
"#;
    assert_eq!(compile_and_run(src), 42);
}

#[test]
fn test_simd_struct_scalar_broadcast() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

fn main() -> i64:
    r = Rect(10.0, 20.0, 30.0, 40.0)
    r2 = r * 2.0
    if r2.x == 20.0 && r2.y == 40.0 && r2.w == 60.0 && r2.h == 80.0:
        r3 = 0.5 * r2
        if r3.x == 10.0 && r3.y == 20.0 && r3.w == 30.0 && r3.h == 40.0:
            r4 = r3 / 2.0
            if r4.x == 5.0 && r4.y == 10.0 && r4.w == 15.0 && r4.h == 20.0:
                return 42
    return 0
"#;
    assert_eq!(compile_and_run(src), 42);
}

#[test]
fn test_simd_struct_equality() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

fn main() -> i64:
    a = Rect(1.0, 2.0, 3.0, 4.0)
    b = Rect(1.0, 2.0, 3.0, 4.0)
    c = Rect(1.0, 2.0, 3.0, 5.0)
    if a == b && a != c:
        return 42
    return 0
"#;
    assert_eq!(compile_and_run(src), 42);
}

#[test]
fn test_simd_struct_mutation() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

fn main() -> i64:
    r = Rect(10.0, 20.0, 30.0, 40.0)
    r.w = 99.0
    r.y = 88.0
    if r.x == 10.0 && r.y == 88.0 && r.w == 99.0 && r.h == 40.0:
        return 42
    return 0
"#;
    assert_eq!(compile_and_run(src), 42);
}

#[test]
fn test_simd_struct_fn_parameter_and_return() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

fn scale_rect(r: Rect, factor: f32) -> Rect:
    return r * factor

fn main() -> i64:
    r = Rect(10.0, 20.0, 30.0, 40.0)
    scaled = scale_rect(r, 3.0)
    if scaled.x == 30.0 && scaled.y == 60.0 && scaled.w == 90.0 && scaled.h == 120.0:
        return 42
    return 0
"#;
    assert_eq!(compile_and_run(src), 42);
}

#[test]
fn test_simd_struct_multi_return() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

fn split_rect(r: Rect) -> (Rect, Rect):
    half_w = r.w / 2.0
    left = Rect(r.x, r.y, half_w, r.h)
    right = Rect(r.x + half_w, r.y, half_w, r.h)
    return left, right

fn main() -> i64:
    r = Rect(0.0, 0.0, 100.0, 50.0)
    (left, right) = split_rect(r)
    if left.x == 0.0 && left.w == 50.0 && right.x == 50.0 && right.w == 50.0:
        return 42
    return 0
"#;
    assert_eq!(compile_and_run(src), 42);
}

#[test]
fn test_simd_struct_ivec4() {
    let src = r#"
@simd
struct IVec4:
    x: i32 = 0
    y: i32 = 0
    z: i32 = 0
    w: i32 = 0

fn main() -> i64:
    a = IVec4(10, 20, 30, 40)
    b = IVec4(1, 2, 3, 4)
    c = a + b
    if c.x == 11 && c.y == 22 && c.z == 33 && c.w == 44:
        d = a - b
        if d.x == 9 && d.y == 18 && d.z == 27 && d.w == 36:
            return 42
    return 0
"#;
    assert_eq!(compile_and_run(src), 42);
}
