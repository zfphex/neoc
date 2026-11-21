use neolang::ast::AstArena;
#[cfg(target_arch = "aarch64")]
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;

#[test]
fn test_row_defaults_and_push() {
    let src = r#"
table Node(cap = 64):
    id: i64 = 42
    parent: u16 = 5
    flags: u16 = 3
    pad: f32 = 10.0
    gap: f32 = 4.0
    color: u32 = 255

fn main() -> i32:
    nodes = Node(cap = 64)
    mut n = Node.Row(..default)
    if n.id != 42 || n.parent != 5 || n.flags != 3:
        return 1
    if n.pad != 10.0 || n.gap != 4.0 || n.color != 255:
        return 2

    n.pad = 20.0
    n.flags = 7

    idx0 = nodes.push(n)
    if idx0 != 0:
        return 3

    if nodes.pad[0] != 20.0 || nodes.flags[0] != 7 || nodes.id[0] != 42:
        return 4

    # Test push with explicit Row constructor and ..default
    idx1 = nodes.push(Node.Row(id: 99, pad: 30.0, ..default))
    if idx1 != 1:
        return 5

    if nodes.count != 2:
        return 6
    if nodes.id[1] != 99 || nodes.pad[1] != 30.0:
        return 7

    return 100
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler =
        neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(
        module.errors.is_empty(),
        "Module errors: {:?}",
        module.errors
    );

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema)
            .with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(
            arm_module.errors.is_empty(),
            "ARM64 errors: {:?}",
            arm_module.errors
        );
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            assert_eq!(main_fn(), 100, "ARM64 JIT execution failed");
        }
    }
}

#[test]
fn test_parameterized_row_constructor_and_indexing() {
    let src = r#"
table Widget(cap = 32):
    w: f32 = 100.0
    h: f32 = 50.0
    tag: i32 = 1

fn main() -> i32:
    widgets = Widget(cap = 32)
    # Rust parity: construct row struct using Widget.Row with all fields or ..default
    w0 = Widget.Row(w: 200.0, h: 80.0, tag: 9)
    if w0.w != 200.0 || w0.h != 80.0 || w0.tag != 9:
        return 1

    idx0 = widgets.push(w0)
    if idx0 != 0:
        return 2

    # Push with explicit Row constructor
    idx1 = widgets.push(Widget.Row(w: 350.0, tag: 15, ..default))
    if idx1 != 1:
        return 3

    if widgets.w[0] != 200.0 || widgets.tag[0] != 9:
        return 4

    if widgets.w[1] != 350.0 || widgets.h[1] != 50.0 || widgets.tag[1] != 15:
        return 5

    return 200
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler =
        neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(
        module.errors.is_empty(),
        "Module errors: {:?}",
        module.errors
    );

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema)
            .with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(
            arm_module.errors.is_empty(),
            "ARM64 errors: {:?}",
            arm_module.errors
        );
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            assert_eq!(main_fn(), 200, "ARM64 JIT execution failed");
        }
    }
}

#[test]
fn test_parameterized_constructor_missing_column_rejected() {
    let src = r#"
table Item(cap = 16):
    a: i32 = 1
    b: f32 = 2.0
    c: i64 = 3

fn main() -> i32:
    // Missing column 'c' without ..default should be rejected at compile time
    it = Item.Row(a: 10, b: 20.0)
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
    assert!(
        !sema.errors.is_empty(),
        "Expected sema error for missing column"
    );
    let err_str = format!("{:?}", sema.errors);
    assert!(err_str.contains("Field 'c' of struct 'Item.Row' not specified in constructor"));
}

#[test]
fn test_push_missing_column_rejected() {
    let src = r#"
table Item(cap = 16):
    a: i32 = 1
    b: f32 = 2.0
    c: i64 = 3

fn main() -> i32:
    items = Item(cap = 16)
    // Missing column 'c' without ..default should be rejected at compile time
    items.push(Item.Row(a: 10, b: 20.0))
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
    assert!(
        !sema.errors.is_empty(),
        "Expected sema error for missing column in push"
    );
    let err_str = format!("{:?}", sema.errors);
    assert!(err_str.contains("Field 'c' of struct 'Item.Row' not specified in constructor"));
}

#[test]
fn test_multiline_inplace_push_and_row_struct() {
    let src = r#"
table Element(cap = 16):
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 100.0
    h: f32 = 50.0
    tag: i32 = 0

fn main() -> i32:
    elements = Element(cap = 16)
    idx0 = elements.push(Element.Row(
        x: 10.0,
        y: 20.0,
        w: 30.0,
        h: 40.0,
        tag: 1,
    ))

    idx1 = elements.push(Element.Row(
        x: 50.0,
        tag: 2,
        ..default
    ))

    row = Element.Row(
        x: 1.0,
        y: 2.0,
        ..default
    )
    idx2 = elements.push(row)

    if elements.count != 3:
        return 1
    if elements.x[0] != 10.0 || elements.tag[0] != 1:
        return 2
    if elements.x[1] != 50.0 || elements.w[1] != 100.0 || elements.tag[1] != 2:
        return 3
    if elements.x[2] != 1.0 || elements.y[2] != 2.0 || elements.w[2] != 100.0:
        return 4

    return 300
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler =
        neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(
        module.errors.is_empty(),
        "Module errors: {:?}",
        module.errors
    );

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema)
            .with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(
            arm_module.errors.is_empty(),
            "ARM64 errors: {:?}",
            arm_module.errors
        );
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            assert_eq!(
                main_fn(),
                300,
                "ARM64 JIT execution failed for multiline push"
            );
        }
    }
}

#[test]
fn test_named_args_in_method_call_rejected() {
    let src = r#"
table Item(cap = 16):
    a: i32 = 1

fn main() -> i32:
    items = Item(cap = 16)
    // Named arguments in method calls are invalid grammar (only allowed in struct literals)
    items.push(a: 10)
    return 0
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let _decls = parser.parse_program(&mut arena);
    assert!(
        !parser.diagnostics.is_empty(),
        "Expected parser diagnostic for invalid ':' inside method call"
    );
}
