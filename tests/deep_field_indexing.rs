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
    0
}

#[test]
fn test_deep_field_indexing_read_write() {
    let src = r#"
table Quad(cap = 16):
    rect_x: f32 = 0.0
    rect_y: f32 = 0.0

struct Ui:
    quads: Quad
    depth: i32 = 0

fn main() -> i32:
    quads = Quad(cap = 16)
    quads.spawn()
    quads.spawn()
    mut ui = Ui(quads: quads, depth: 1)

    # Direct 3-component path indexing (write)
    ui.quads.rect_x[0] = 42.0
    ui.quads.rect_y[0] = 100.0
    ui.quads.rect_x[1] = 58.0

    # Direct 3-component path indexing (read)
    sum = (ui.quads.rect_x[0] + ui.quads.rect_x[1]) as i32
    return sum
"#;
    assert_eq!(compile_and_run(src), 100);
}

#[test]
fn test_deep_field_table_count_and_len() {
    let src = r#"
table Quad(cap = 32):
    rect_x: f32 = 0.0

struct Ui:
    quads: Quad

fn main() -> i32:
    quads = Quad(cap = 32)
    quads.spawn()
    quads.spawn()
    quads.spawn()
    ui = Ui(quads: quads)

    # Direct 3-component path table metadata read
    cnt = ui.quads.count
    cap = ui.quads.capacity
    return cnt + cap
"#;
    assert_eq!(compile_and_run(src), 3 + 32);
}

#[test]
fn test_deep_field_slice_len() {
    let src = r#"
table Quad(cap = 16):
    rect_x: f32 = 0.0

struct Ui:
    quads: Quad

fn main() -> i32:
    quads = Quad(cap = 16)
    quads.spawn()
    quads.spawn()
    ui = Ui(quads: quads)

    # Direct 4-component path: struct.field.column.len
    col_len = ui.quads.rect_x.len
    return col_len
"#;
    assert_eq!(compile_and_run(src), 16);
}

#[test]
fn test_deep_nested_struct_field_mutation() {
    let src = r#"
struct Bounds:
    x: f32
    y: f32
    w: f32
    h: f32

struct Node:
    bounds: Bounds
    tag: i32

fn main() -> i32:
    mut n = Node(
        bounds: Bounds(x: 10.0, y: 20.0, w: 30.0, h: 40.0),
        tag: 1
    )

    # 3-component struct field assignment
    n.bounds.x = 100.0
    n.bounds.y = 200.0

    res = (n.bounds.x + n.bounds.y) as i32
    return res
"#;
    assert_eq!(compile_and_run(src), 300);
}

#[test]
fn test_deep_chained_struct_to_table_indexing() {
    let src = r#"
table Quad(cap = 16):
    rect_x: f32 = 0.0

struct Ui:
    quads: Quad

struct App:
    ui: Ui

fn main() -> i32:
    quads = Quad(cap = 16)
    quads.spawn()
    quads.spawn()
    app = App(ui: Ui(quads: quads))

    app.ui.quads.rect_x[0] = 77.0
    app.ui.quads.rect_x[1] = 23.0
    sum = (app.ui.quads.rect_x[0] + app.ui.quads.rect_x[1]) as i32
    return sum
"#;
    assert_eq!(compile_and_run(src), 100);
}

#[test]
fn test_deep_chained_struct_3_levels() {
    let src = r#"
struct A:
    val: i32

struct B:
    a: A

struct C:
    b: B

fn main() -> i32:
    mut c = C(b: B(a: A(val: 42)))
    c.b.a.val = 99
    return c.b.a.val
"#;
    assert_eq!(compile_and_run(src), 99);
}

#[test]
fn test_deep_chained_method_call() {
    let src = r#"
table Quad(cap = 16):
    rect_x: f32 = 0.0

struct Ui:
    quads: Quad

struct App:
    ui: Ui

fn main() -> i32:
    quads = Quad(cap = 16)
    app = App(ui: Ui(quads: quads))
    idx = app.ui.quads.push(Quad.Row(rect_x: 55.0))
    return app.ui.quads.rect_x[idx] as i32
"#;
    assert_eq!(compile_and_run(src), 55);
}

#[test]
fn test_indexed_compound_assignment_float() {
    let src = r#"
table Quad(cap = 16):
    rect_y: f32 = 0.0

struct Ui:
    quads: Quad

fn main() -> i32:
    quads = Quad(cap = 16)
    quads.spawn()
    mut ui = Ui(quads: quads)
    ui.quads.rect_y[0] = 100.0
    ui.quads.rect_y[0] += 50.0
    ui.quads.rect_y[0] -= 25.0
    ui.quads.rect_y[0] *= 2.0
    return ui.quads.rect_y[0] as i32
"#;
    assert_eq!(compile_and_run(src), 250);
}

#[test]
fn test_indexed_compound_assignment_int() {
    let src = r#"
table Items(cap = 16):
    score: i32 = 0

fn main() -> i32:
    items = Items(cap = 16)
    items.spawn()
    items.score[0] = 10
    items.score[0] += 20
    items.score[0] -= 5
    items.score[0] *= 3
    return items.score[0]
"#;
    assert_eq!(compile_and_run(src), 75);
}

#[test]
fn test_slice_indexed_compound_assignment() {
    let src = r#"
fn main() -> i32:
    mut buf = alloc_bytes(10)
    buf[0] = 10
    buf[1] = 20
    buf[2] = 30
    buf[1] += 15
    buf[2] -= 5
    buf[0] *= 4
    return (buf[0] + buf[1] + buf[2]) as i32
"#;
    assert_eq!(compile_and_run(src), 100);
}
