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
}

#[test]
fn test_auto_assigned_powers_of_two() {
    let src = r#"
flags NodeFlags:
    Container
    Clickable
    Scrollable
    ClipChildren

fn main() -> int:
    c = NodeFlags.Container
    k = NodeFlags.Clickable
    s = NodeFlags.Scrollable
    cc = NodeFlags.ClipChildren
    return c + k * 10 + s * 100 + cc * 1000
"#;
    // 1 + 20 + 400 + 8000 = 8421
    assert_eq!(run_code(src), 8421);
}

#[test]
fn test_flags_bitwise_or_comptime_folding() {
    let src = r#"
flags NodeFlags:
    Container
    Clickable
    Scrollable
    ClipChildren

fn main() -> int:
    mask = NodeFlags.Container | NodeFlags.Clickable
    return mask
"#;
    // 1 | 2 = 3
    assert_eq!(run_code(src), 3);
}

#[test]
fn test_flags_bitwise_and_masking() {
    let src = r#"
flags NodeFlags:
    Container
    Clickable
    Scrollable
    ClipChildren

fn has_flag(mask: int, flag: int) -> int:
    if (mask & flag) != 0:
        return 1
    return 0

fn main() -> int:
    mask = NodeFlags.Container | NodeFlags.Scrollable
    has_c = has_flag(mask, NodeFlags.Container)
    has_k = has_flag(mask, NodeFlags.Clickable)
    has_s = has_flag(mask, NodeFlags.Scrollable)
    return has_c + has_k * 10 + has_s * 100
"#;
    // 1 + 0 + 100 = 101
    assert_eq!(run_code(src), 101);
}

#[test]
fn test_flags_explicit_values_and_combinations() {
    let src = r#"
flags WindowFlags: u16:
    Resizable = 1
    Closable = 2
    Fullscreen = 4
    Default = Resizable | Closable

fn main() -> int:
    f = WindowFlags.Default
    return f
"#;
    // 1 | 2 = 3
    assert_eq!(run_code(src), 3);
}

#[test]
fn test_flags_bitwise_xor() {
    let src = r#"
flags Perms:
    Read
    Write
    Exec

fn main() -> int:
    all = Perms.Read | Perms.Write | Perms.Exec
    no_write = all ^ Perms.Write
    return no_write
"#;
    // (1 | 2 | 4) ^ 2 = 7 ^ 2 = 5
    assert_eq!(run_code(src), 5);
}

#[test]
fn test_bitwise_shift_operators() {
    let src = r#"
fn main() -> int:
    a = 1 << 4
    b = 32 >> 2
    return a + b
"#;
    // 16 + 8 = 24
    assert_eq!(run_code(src), 24);
}

#[test]
fn test_flags_in_struct() {
    let src = r#"
flags NodeFlags: u16:
    Container
    Clickable

struct Node:
    flags: u16
    width: int

fn main() -> int:
    n = Node(flags: NodeFlags.Container | NodeFlags.Clickable, width: 100)
    return n.flags + n.width
"#;
    // 3 + 100 = 103
    assert_eq!(run_code(src), 103);
}

#[test]
fn test_flags_sema_unknown_variant_error() {
    let src = r#"
flags NodeFlags:
    Container
    Clickable

fn main() -> int:
    return NodeFlags.Invalid
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert!(!sema.errors.is_empty(), "Expected error for invalid variant");
    assert!(
        sema.errors[0].contains("Flags 'NodeFlags' has no variant 'Invalid'"),
        "Error message mismatch: {:?}",
        sema.errors[0]
    );
}
