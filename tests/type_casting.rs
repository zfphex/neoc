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
fn test_cast_precedence_in_ast() {
    let src = "fn main() -> int:\n    x = 10 as f64 * 2.0\n    return 0\n";
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(false);
    let _decls = parser.parse_program(&mut arena);
    assert!(parser.diagnostics.is_empty());

    // Verify the AST structure of `10 as f64 * 2.0`
    // Outer expression must be Binary(Mul, Cast(10, f64), 2.0)
    let has_mul_with_cast_lhs = arena.exprs.iter().any(|e| {
        if let ExprKind::Binary(BinaryOp::Mul, lhs, _rhs) = e {
            matches!(arena.exprs[lhs.0 as usize], ExprKind::Cast(_, _))
        } else {
            false
        }
    });
    assert!(has_mul_with_cast_lhs, "Expected `(10 as f64) * 2.0` in AST");
}

#[test]
fn test_cast_chained_in_ast() {
    let src = "fn main() -> f64:\n    return 10 as u64 as f64\n";
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(false);
    let _decls = parser.parse_program(&mut arena);
    assert!(parser.diagnostics.is_empty());

    // Verify outer is Cast to f64, inner is Cast to u64
    let has_chained_cast = arena.exprs.iter().any(|e| {
        if let ExprKind::Cast(inner, _outer_ty) = e {
            matches!(arena.exprs[inner.0 as usize], ExprKind::Cast(_, _))
        } else {
            false
        }
    });
    assert!(has_chained_cast, "Expected `(10 as u64) as f64` in AST");
}

#[test]
fn test_cast_integer_narrowing_and_truncation() {
    let src = r#"
fn main() -> int:
    a: int = 257
    b = a as u8
    c: int = 65538
    d = c as u16
    return (b as int) * 100 + (d as int)
"#;
    let res = compile_and_run(src);
    // 257 as u8 = 1
    // 65538 as u16 = 2
    // 1 * 100 + 2 = 102
    assert_eq!(res, 102);
}

#[test]
fn test_cast_signed_sign_extension() {
    let src = r#"
fn main() -> int:
    val: i8 = -5
    val64 = val as i64
    if val64 == -5:
        return 1
    return 0
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1);
}

#[test]
fn test_cast_signed_to_unsigned_reinterpret() {
    let src = r#"
fn main() -> int:
    neg: i8 = -1
    u = neg as u32
    if u == 4294967295:
        return 1
    return 0
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1);
}

#[test]
fn test_cast_bool_to_integer() {
    let src = r#"
fn main() -> int:
    t: bool = true
    f: bool = false
    ti = t as int
    fi = f as int
    return ti * 10 + fi
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 10);
}

#[test]
fn test_cast_int_to_float_and_arithmetic() {
    let src = r#"
fn main() -> int:
    val: int = 15
    f = val as f32
    product = f * 2.0
    return product as int
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 30);
}

#[test]
fn test_cast_float_to_int_truncation() {
    let src = r#"
fn main() -> int:
    a: f64 = 42.85
    b: f64 = -10.9
    ai = a as int
    bi = b as int
    return ai + bi
"#;
    let res = compile_and_run(src);
    // 42 + (-10) = 32
    assert_eq!(res, 32);
}

#[test]
fn test_cast_float_widening_and_narrowing() {
    let src = r#"
fn main() -> int:
    small: f32 = 1.5
    wide = small as f64
    back = wide as f32
    return (back * 10.0) as int
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 15);
}

#[test]
fn test_cast_identity_no_op() {
    let src = r#"
fn main() -> int:
    x: int = 123
    y = x as int
    return y
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 123);
}

#[test]
fn test_sema_error_cast_int_to_bool_rejected() {
    let src = r#"
fn main() -> int:
    x: int = 1
    b = x as bool
    return 0
"#;
    let errors = collect_sema_errors(src);
    assert!(
        errors.iter().any(|e| e.contains("Cannot cast type I32 to Bool")),
        "Expected int to bool cast error, got: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_cast_bool_to_float_rejected() {
    let src = r#"
fn main() -> int:
    b: bool = true
    f = b as f32
    return 0
"#;
    let errors = collect_sema_errors(src);
    assert!(
        errors.iter().any(|e| e.contains("Cannot cast type Bool to F32")),
        "Expected bool to float cast error, got: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_cast_struct_rejected() {
    let src = r#"
struct Point:
    x: int
    y: int

fn main() -> int:
    p = Point(x: 1, y: 2)
    n = p as int
    return 0
"#;
    let errors = collect_sema_errors(src);
    assert!(
        errors.iter().any(|e| e.contains("Cannot cast type Struct")),
        "Expected struct cast error, got: {:?}",
        errors
    );
}
