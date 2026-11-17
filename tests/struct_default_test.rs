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
        let mut arm_compiler = Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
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
fn test_struct_default_zero_init() {
    let src = r#"
struct Vec3:
    x: f32
    y: f32
    z: f32

fn main() -> i32:
    v = Vec3(..default)
    if v.x != 0.0 || v.y != 0.0 || v.z != 0.0:
        return 1

    v2 = Vec3(x: 10.0, ..default)
    if v2.x != 10.0 || v2.y != 0.0 || v2.z != 0.0:
        return 2

    v3 = Vec3(y: 20.0, ..default)
    if v3.x != 0.0 || v3.y != 20.0 || v3.z != 0.0:
        return 3

    v4 = Vec3(z: 30.0, x: 5.0, ..default)
    if v4.x != 5.0 || v4.y != 0.0 || v4.z != 30.0:
        return 4

    return 100
"#;
    assert_eq!(compile_and_run(src), 100);
}

#[test]
fn test_struct_field_default_values() {
    let src = r#"
struct Config:
    width: i32 = 800
    height: i32 = 600
    fps: i32 = 60
    fullscreen: bool = true

fn main() -> i32:
    c1 = Config(..default)
    if c1.width != 800 || c1.height != 600 || c1.fps != 60 || !c1.fullscreen:
        return 1

    c2 = Config(width: 1920, height: 1080, ..default)
    if c2.width != 1920 || c2.height != 1080 || c2.fps != 60 || !c2.fullscreen:
        return 2

    c3 = Config(fullscreen: false, ..default)
    if c3.width != 800 || c3.height != 600 || c3.fullscreen:
        return 3

    return 200
"#;
    assert_eq!(compile_and_run(src), 200);
}

#[test]
fn test_struct_default_positional_args() {
    let src = r#"
struct Point3D:
    x: i32 = 1
    y: i32 = 2
    z: i32 = 3

fn main() -> i32:
    p1 = Point3D(10, ..default)
    if p1.x != 10 || p1.y != 2 || p1.z != 3:
        return 1

    p2 = Point3D(10, 20, ..default)
    if p2.x != 10 || p2.y != 20 || p2.z != 3:
        return 2

    return 300
"#;
    assert_eq!(compile_and_run(src), 300);
}

#[test]
fn test_struct_default_mixed_types() {
    let src = r#"
struct Mixed:
    b1: bool = true
    u8_val: u8 = 255
    i16_val: i16 = 30000
    i32_val: i32 = 12345
    f32_val: f32 = 3.14
    s: str = "hello"

fn main() -> i32:
    m = Mixed(..default)
    if !m.b1 || m.u8_val != 255 || m.i16_val != 30000:
        return 1
    if m.i32_val != 12345:
        return 2
    if len(m.s) != 5:
        return 3

    m2 = Mixed(u8_val: 42, s: "world", ..default)
    if !m2.b1 || m2.u8_val != 42 || len(m2.s) != 5 || m2.i16_val != 30000:
        return 4

    return 400
"#;
    assert_eq!(compile_and_run(src), 400);
}

#[test]
fn test_struct_default_spread_at_start() {
    let src = r#"
struct Vec2:
    x: i32 = 10
    y: i32 = 20

fn main() -> i32:
    v = Vec2(..default, y: 50)
    if v.x != 10 || v.y != 50:
        return 1
    return 500
"#;
    assert_eq!(compile_and_run(src), 500);
}

#[test]
fn test_struct_missing_field_without_default_rejected() {
    let src = r#"
struct Vec2:
    x: i32
    y: i32

fn main() -> i32:
    v = Vec2(x: 10)
    return 0
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert!(!sema.errors.is_empty(), "Expected error for missing struct field without ..default");
    let err_str = format!("{:?}", sema.errors);
    assert!(err_str.contains("Field 'y' of struct 'Vec2' not specified in constructor (specify all fields or use '..default')"));
}

#[test]
fn test_struct_invalid_spread_modifier_rejected() {
    let src = r#"
struct Vec2:
    x: i32
    y: i32

fn main() -> i32:
    v = Vec2(x: 10, ..unknown)
    return 0
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert!(!sema.errors.is_empty(), "Expected error for unknown spread modifier");
    let err_str = format!("{:?}", sema.errors);
    assert!(err_str.contains("Unknown spread modifier '..unknown' in struct constructor"));
}

#[test]
fn test_struct_field_default_type_mismatch_rejected() {
    let src = r#"
struct Bad:
    x: i32 = "string"

fn main() -> i32:
    return 0
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert!(!sema.errors.is_empty(), "Expected error for field default value type mismatch");
    let err_str = format!("{:?}", sema.errors);
    assert!(err_str.contains("Default value for field 'x' has type"));
}
