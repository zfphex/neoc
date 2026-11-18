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

fn get_sema_errors(src: &str) -> Vec<String> {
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
fn test_single_line_set_struct_direct_inclusion() {
    let src = r#"
struct LayoutProps:
    x: i32 = 10
    y: i32 = 20
    width: i32 = 100
    height: i32 = 50

fn make_box(id: i32) -> i32:
    set LayoutProps
    return id + x + y + width + height

fn main() -> i32:
    # 1. Default arguments from LayoutProps
    b1 = make_box(1)
    # 1 + 10 + 20 + 100 + 50 = 181

    # 2. Chained setter overrides
    b2 = make_box(2).width(200).height(80)
    # 2 + 10 + 20 + 200 + 80 = 312

    return b1 + b2
"#;
    assert_eq!(compile_and_run(src), 181 + 312);
}

#[test]
fn test_set_struct_with_assignment_overrides() {
    let src = r#"
struct LayoutProps:
    x: i32 = 0
    y: i32 = 0
    width: i32 = 100
    height: i32 = 50
    pad: i32 = 5

fn panel(id: i32) -> i32:
    set LayoutProps:
        width = 300
        height = 400
        pad = 15

    return id + x + y + width + height + pad

fn main() -> i32:
    # 1. Calls panel with specialized struct overrides
    p1 = panel(10)
    # 10 + 0 + 0 + 300 + 400 + 15 = 725

    # 2. Call-site fluent setter overrides
    p2 = panel(20).pad(25).x(5)
    # 20 + 5 + 0 + 300 + 400 + 25 = 750

    return p1 + p2
"#;
    assert_eq!(compile_and_run(src), 725 + 750);
}

#[test]
fn test_set_struct_with_extra_individual_setters() {
    let src = r#"
struct LayoutProps:
    width: i32 = 80
    height: i32 = 28

fn button(id: i32) -> i32:
    set LayoutProps:
        width = 120
    set color: i32 = 0xFF00
    set icon: i32 = 7

    return id + width + height + color + icon

fn main() -> i32:
    b1 = button(1)
    # 1 + 120 + 28 + 65280 + 7 = 65436

    b2 = button(2).height(35).color(100).icon(0)
    # 2 + 120 + 35 + 100 + 0 = 257

    return b1 + b2
"#;
    assert_eq!(compile_and_run(src), 65436 + 257);
}

#[test]
fn test_composition_multiple_struct_spreads() {
    let src = r#"
struct LayoutProps:
    x: i32 = 0
    y: i32 = 0
    width: i32 = 100
    height: i32 = 50

struct StyleProps:
    color: i32 = 1000
    border: i32 = 2

fn card(id: i32) -> i32:
    set LayoutProps:
        width = 250
    set StyleProps:
        color = 5000
        border = 4

    return id + x + y + width + height + color + border

fn main() -> i32:
    c1 = card(10)
    # 10 + 0 + 0 + 250 + 50 + 5000 + 4 = 5314

    c2 = card(20).height(75).border(8)
    # 20 + 0 + 0 + 250 + 75 + 5000 + 8 = 5353

    return c1 + c2
"#;
    assert_eq!(compile_and_run(src), 5314 + 5353);
}

#[test]
fn test_error_strict_field_without_default_value() {
    let src = r#"
struct StrictProps:
    x: i32
    y: i32 = 10

fn bad_box(id: i32) -> i32:
    set StrictProps
    return id + x + y
"#;
    let errors = get_sema_errors(src);
    assert!(!errors.is_empty(), "Expected error for field without default value");
    assert!(
        errors.iter().any(|e| e.contains("Field 'x' of struct 'StrictProps' has no default value and was not overridden")),
        "Expected error message missing. Found: {:?}",
        errors
    );
}

#[test]
fn test_strict_field_without_default_succeeds_when_overridden() {
    let src = r#"
struct StrictProps:
    x: i32
    y: i32 = 10

fn good_box(id: i32) -> i32:
    set StrictProps:
        x = 42
    return id + x + y

fn main() -> i32:
    return good_box(8) # 8 + 42 + 10 = 60
"#;
    assert_eq!(compile_and_run(src), 60);
}

#[test]
fn test_error_unknown_field_override() {
    let src = r#"
struct LayoutProps:
    width: i32 = 100
    height: i32 = 50

fn bad_box(id: i32) -> i32:
    set LayoutProps:
        non_existent_field = 10
    return id + width + height
"#;
    let errors = get_sema_errors(src);
    assert!(!errors.is_empty(), "Expected error for unknown field override");
    assert!(
        errors.iter().any(|e| e.contains("Struct 'LayoutProps' has no field 'non_existent_field' to override in set block")),
        "Expected error message missing. Found: {:?}",
        errors
    );
}

#[test]
fn test_error_type_mismatch_on_override() {
    let src = r#"
struct LayoutProps:
    width: i32 = 100
    height: i32 = 50

fn bad_box(id: i32) -> i32:
    set LayoutProps:
        width = "not an integer"
    return id + width + height
"#;
    let errors = get_sema_errors(src);
    assert!(!errors.is_empty(), "Expected error for type mismatch on override");
    assert!(
        errors.iter().any(|e| e.contains("Default value for setter 'width' has type")),
        "Expected type mismatch diagnostic. Found: {:?}",
        errors
    );
}

#[test]
fn test_error_undefined_struct_spread() {
    let src = r#"
fn bad_box(id: i32) -> i32:
    set NonExistentStruct
    return id
"#;
    let errors = get_sema_errors(src);
    assert!(!errors.is_empty(), "Expected error for undefined struct");
    assert!(
        errors.iter().any(|e| e.contains("Undefined struct 'NonExistentStruct' in set declaration")),
        "Expected undefined struct error. Found: {:?}",
        errors
    );
}

#[test]
fn test_error_duplicate_set_parameter() {
    let src = r#"
struct LayoutProps:
    width: i32 = 100

fn bad_box(id: i32) -> i32:
    set LayoutProps
    set width: i32 = 200
    return id + width
"#;
    let errors = get_sema_errors(src);
    assert!(!errors.is_empty(), "Expected error for duplicate set parameter");
    assert!(
        errors.iter().any(|e| e.contains("Duplicate set parameter 'width'")),
        "Expected duplicate set parameter error. Found: {:?}",
        errors
    );
}

#[test]
fn test_scoped_container_with_inherited_builders() {
    let src = r#"
struct UiState:
    depth: i32
    w: i32
    h: i32

fn pop(mut ui: UiState):
    ui.depth -= 1

bind UiState as Scope:
    exit = pop

struct FrameProps:
    width: i32 = 100
    height: i32 = 80
    gap: i32 = 4

fn frame(mut ui: UiState, id: i32) -> i32:
    set FrameProps:
        gap = 12
    ui.depth += 1
    ui.w = width
    ui.h = height
    return id

fn main() -> i32:
    mut ui = UiState(depth: 0, w: 0, h: 0)

    with ui.frame(1).width(640).height(480):
        # In scope
        if ui.depth != 1:
            return 1
        if ui.w != 640 || ui.h != 480:
            return 2

    # Scope popped
    if ui.depth != 0:
        return 3

    return 42
"#;
    assert_eq!(compile_and_run(src), 42);
}

#[test]
fn test_compact_inline_paren_overrides() {
    let src = r#"
struct LayoutProps:
    x: i32 = 0
    y: i32 = 0
    width: i32 = 100
    height: i32 = 50
    pad: i32 = 4

fn panel(id: i32) -> i32:
    set LayoutProps(width = 320, height = 240, pad = 10)
    return id + x + y + width + height + pad

fn main() -> i32:
    p1 = panel(1) # 1 + 0 + 0 + 320 + 240 + 10 = 571
    p2 = panel(2).pad(20) # 2 + 0 + 0 + 320 + 240 + 20 = 582
    return p1 + p2 # 1153
"#;
    assert_eq!(compile_and_run(src), 1153);
}

#[test]
fn test_set_block_with_mixed_spreads() {
    let src = r#"
struct LayoutProps:
    x: i32 = 0
    y: i32 = 0
    width: i32 = 100
    height: i32 = 50

fn mixed_box(id: i32) -> i32:
    set:
        LayoutProps(width = 400)
        color: i32 = 0xFF

    return id + x + y + width + height + color

fn main() -> i32:
    return mixed_box(5) # 5 + 0 + 0 + 400 + 50 + 255 = 710
"#;
    assert_eq!(compile_and_run(src), 710);
}
