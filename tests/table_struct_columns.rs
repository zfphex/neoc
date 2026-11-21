use neolang::ast::AstArena;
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

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "x86_64 module errors: {:?}", module.errors);

    #[cfg(target_arch = "x86_64")]
    {
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            return main_fn();
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM64 module errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            return main_fn();
        }
    }
    0
}

#[test]
fn test_table_simd_struct_unpacking_and_defaults() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 1.0
    y: f32 = 2.0
    w: f32 = 10.0
    h: f32 = 20.0

table Quad(cap = 16):
    rect: Rect = Rect(..default)
    clip: Rect = Rect(0.0, 0.0, 800.0, 600.0)
    id: i32 = 7

fn main() -> i32:
    quads = Quad(cap = 16)
    idx0 = quads.push(Quad.Row(..default))
    if idx0 != 0:
        return 1

    r0 = quads.rect[0]
    c0 = quads.clip[0]
    if r0.x != 1.0 || r0.y != 2.0 || r0.w != 10.0 || r0.h != 20.0:
        return 2
    if c0.x != 0.0 || c0.y != 0.0 || c0.w != 800.0 || c0.h != 600.0:
        return 3
    if quads.id[0] != 7:
        return 4

    idx1 = quads.push(Quad.Row(rect: Rect(5.0, 6.0, 30.0, 40.0), ..default))
    if idx1 != 1:
        return 5
    if quads.rect.x[1] != 5.0 || quads.rect.h[1] != 40.0:
        return 6

    quads.rect[0] = Rect(100.0, 200.0, 50.0, 60.0)
    quads.rect.w[0] += 10.0
    r0_after = quads.rect[0]
    if r0_after.x != 100.0 || r0_after.y != 200.0 || r0_after.w != 60.0 || r0_after.h != 60.0:
        return 7

    return 42
"#;
    assert_eq!(compile_and_run(src), 42);
}

#[test]
fn test_table_deep_path_struct_column_read_write() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

table Quad(cap = 16):
    rect: Rect = Rect(..default)
    tag: i32 = 1

struct Ui:
    quads: Quad

fn main() -> i32:
    ui = Ui(quads: Quad(cap = 16))
    idx = ui.quads.push(Quad.Row(rect: Rect(11.0, 22.0, 33.0, 44.0), tag: 9))
    if idx != 0:
        return 1

    r = ui.quads.rect[0]
    if r.x != 11.0 || r.y != 22.0 || r.w != 33.0 || r.h != 44.0:
        return 2

    ui.quads.rect[0] = Rect(1.0, 2.0, 3.0, 4.0)
    if ui.quads.rect.x[0] != 1.0 || ui.quads.rect.h[0] != 4.0:
        return 3

    return 77
"#;
    assert_eq!(compile_and_run(src), 77);
}

#[test]
fn test_view_with_struct_and_dotted_subcolumns() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

table Quad(cap = 16):
    rect: Rect = Rect(..default)
    flag: i32 = 0

view RectView:
    rect: Rect
    flag: i32

view XOnlyView:
    rect.x: f32
    flag: i32

sys sys_move_rect(mut q: RectView, dx: f32):
    loop i in q.rows:
        q.rect.x[i] += dx

sys sys_mark_x(mut q: XOnlyView, limit: f32):
    loop i in q.rows:
        q.rect.x[i] = q.rect.x[i] * 2.0

fn main() -> i32:
    quads = Quad(cap = 16)
    quads.push(Quad.Row(rect: Rect(10.0, 20.0, 30.0, 40.0), flag: 1))
    quads.push(Quad.Row(rect: Rect(50.0, 60.0, 70.0, 80.0), flag: 2))

    sys_move_rect(quads, 5.0)
    if quads.rect.x[0] != 15.0 || quads.rect.x[1] != 55.0:
        return 1

    sys_mark_x(quads, 100.0)
    if quads.rect.x[0] != 30.0 || quads.rect.x[1] != 110.0:
        return 2

    return 99
"#;
    assert_eq!(compile_and_run(src), 99);
}

#[test]
fn test_view_rejects_out_of_view_subcolumn() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

table Quad(cap = 16):
    rect: Rect = Rect(..default)

view XOnlyView:
    rect.x: f32

sys sys_bad(mut q: XOnlyView):
    loop i in q.rows:
        q.rect.y[i] += 1.0
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert!(
        !sema.errors.is_empty(),
        "Expected sema error when sys accesses rect.y outside XOnlyView"
    );
}
