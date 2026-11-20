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

fn collect_errors(src: &str) -> Vec<String> {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);

    let mut errs = sema.errors.clone();
    let mut compiler = Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    errs.extend(module.errors);
    errs
}

#[test]
fn test_type_qualified_constructors_and_ufcs() {
    let src = r#"
struct Vec2:
    x: i32
    y: i32

fn Vec2.new(x: i32, y: i32) -> Vec2:
    return Vec2(x: x, y: y)

fn Vec2.zero() -> Vec2:
    return Vec2(x: 0, y: 0)

fn Vec2.dot(a: Vec2, b: Vec2) -> i32:
    return a.x * b.x + a.y * b.y

fn main() -> i32:
    v1 = Vec2.new(3, 4)
    v2 = Vec2.zero()
    v3 = Vec2.new(5, 6)
    d1 = Vec2.dot(v1, v3)
    d2 = v1.dot(v3)
    return d1 + d2 + v2.x
"#;
    assert_eq!(compile_and_run(src), 78);
}

#[test]
fn test_type_qualified_set_builder_i32() {
    let src = r#"
struct Window:
    id: i32

fn Window.calc(id: i32) -> i32:
    set width: i32 = 800
    set height: i32 = 600
    return id + width + height

fn main() -> i32:
    a = Window.calc(1)
    b = Window.calc(2).width(1920).height(1080)
    return a + b
"#;
    assert_eq!(compile_and_run(src), 1 + 800 + 600 + 2 + 1920 + 1080);
}

#[test]
fn test_type_qualified_constructor_with_set_builder() {
    let src = r#"
struct Window:
    id: i32
    width: i32
    height: i32

fn Window.create(id: i32) -> Window:
    set width: i32 = 800
    set height: i32 = 600
    return Window(id: id, width: width, height: height)

fn main() -> i32:
    w1 = Window.create(1)
    return w1.width + w1.height + w1.id
"#;
    assert_eq!(compile_and_run(src), 800 + 600 + 1);
}

#[test]
fn test_type_qualified_constructor_with_set_builder_chained() {
    let src = r#"
struct Window:
    id: i32
    width: i32
    height: i32

fn Window.create(id: i32) -> Window:
    set width: i32 = 800
    set height: i32 = 600
    return Window(id: id, width: width, height: height)

fn main() -> i32:
    w2 = Window.create(2).width(1920).height(1080)
    return w2.width + w2.height + w2.id
"#;
    assert_eq!(compile_and_run(src), 1920 + 1080 + 2);
}

#[test]
fn test_type_qualified_fn_on_enum() {
    let src = r#"
enum Color:
    Rgb(i32)
    Alpha

fn Color.gray(v: i32) -> Color:
    return Color.Rgb(v * 3)

fn main() -> i32:
    c = Color.gray(10)
    match c:
        Color.Rgb(val):
            return val
        Color.Alpha:
            return 0
    return 0
"#;
    assert_eq!(compile_and_run(src), 30);
}

#[test]
fn test_type_qualified_fn_errors() {
    let unknown_owner = r#"
fn MissingType.make() -> i32:
    return 1
fn main() -> i32:
    return 0
"#;
    let errs = collect_errors(unknown_owner);
    assert!(
        errs.iter().any(|e| e.contains("unknown type 'MissingType'")),
        "Expected unknown type error, got: {:?}",
        errs
    );

    let enum_collision = r#"
enum Color:
    Red
    Blue
fn Color.Red() -> i32:
    return 1
fn main() -> i32:
    return 0
"#;
    let errs2 = collect_errors(enum_collision);
    assert!(
        errs2.iter().any(|e| e.contains("collides with enum variant")),
        "Expected enum variant collision error, got: {:?}",
        errs2
    );

    let missing_fn = r#"
struct Point:
    x: i32
fn main() -> i32:
    p = Point.missing()
    return 0
"#;
    let errs3 = collect_errors(missing_fn);
    assert!(
        errs3.iter().any(|e| e.contains("Type 'Point' has no function 'missing'")),
        "Expected missing function error, got: {:?}",
        errs3
    );
}
