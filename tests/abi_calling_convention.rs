use neolang::ast::AstArena;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;

fn run_source(src: &str) -> (i64, Vec<String>) {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    if !sema.errors.is_empty() {
        return (0, sema.errors);
    }

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);

    let module = compiler.compile_program(decls);
    if !compiler.errors.is_empty() {
        return (0, compiler.errors);
    }
    let entry = module.entry_point.expect("Expected entry point");
    let jit = JitEngine::new(&module.asm.code).expect("JIT engine failed");
    (jit.exec_at_offset(entry), Vec::new())
}

#[test]
fn test_nine_arguments_direct_call() {
    let src = r#"
fn sum9(a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int) -> int:
    return a + b + c + d + e + f + g + h + i

fn main() -> int:
    return sum9(1, 2, 3, 4, 5, 6, 7, 8, 9)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 45); // 1+2+3+4+5+6+7+8+9 = 45
}

#[test]
fn test_sixteen_arguments_direct_call() {
    let src = r#"
fn sum16(a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int,
         i: int, j: int, k: int, l: int, m: int, n: int, o: int, p: int) -> int:
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p

fn main() -> int:
    return sum16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 136); // (16 * 17) / 2 = 136
}

#[test]
fn test_method_call_with_ten_arguments() {
    let src = r#"
struct Calc:
    factor: int

fn compute(self: Calc, a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int) -> int:
    sum = a + b + c + d + e + f + g + h + i
    return sum * self.factor

fn main() -> int:
    c = Calc(factor: 2)
    return c.compute(1, 2, 3, 4, 5, 6, 7, 8, 9)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 90); // 45 * 2 = 90
}

#[test]
fn test_nested_calls_with_stack_arguments() {
    let src = r#"
fn add9(a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int) -> int:
    return a + b + c + d + e + f + g + h + i

fn main() -> int:
    # Nested call: 9th argument is itself a call to add9
    res = add9(1, 2, 3, 4, 5, 6, 7, 8, add9(1, 1, 1, 1, 1, 1, 1, 1, 1))
    return res
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 45); // (1..8 sum is 36) + (inner sum is 9) = 45
}

#[test]
fn test_twenty_arguments_direct_call() {
    let src = r#"
fn eval20(a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int,
          i: int, j: int, k: int, l: int, m: int, n: int, o: int, p: int,
          q: int, r: int, s: int, t: int) -> int:
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p + q + r + s + t

fn main() -> int:
    return eval20(1, 1, 1, 1, 1, 1, 1, 1,
                  2, 2, 2, 2, 2, 2, 2, 2,
                  3, 3, 3, 3)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 8 * 1 + 8 * 2 + 4 * 3); // 8 + 16 + 12 = 36
}

#[test]
fn test_sema_error_when_exceeding_max_params() {
    let mut params = Vec::new();
    for i in 0..65 {
        params.push(format!("p{}: int", i));
    }
    let param_str = params.join(", ");
    let src = format!(
        "fn too_many({}) -> int:\n    return 0\nfn main() -> int:\n    return 0",
        param_str
    );

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(&src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, &src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, &src, decls);
    assert!(
        !sema.errors.is_empty(),
        "Expected semantic errors for >64 parameters"
    );
    assert!(
        sema.errors
            .iter()
            .any(|e| e.contains("maximum supported is 64"))
    );
}

#[test]
fn test_recursive_function_with_ten_arguments() {
    let src = r#"
fn rec10(n: int, a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int) -> int:
    if n <= 0:
        return a + b + c + d + e + f + g + h + i
    return rec10(n - 1, a + 1, b, c, d, e, f, g, h, i)

fn main() -> int:
    return rec10(100, 0, 1, 1, 1, 1, 1, 1, 1, 1)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 108);
}

#[test]
fn test_set_call_with_ten_arguments() {
    let src = r#"
fn configure_box(a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int) -> int:
    set factor: int = 1
    sum = a + b + c + d + e + f + g + h + i
    return sum * factor

fn main() -> int:
    return configure_box(1, 2, 3, 4, 5, 6, 7, 8, 9).factor(3)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 135);
}

#[test]
fn test_thirty_two_arguments_direct_call() {
    let mut params = Vec::new();
    let mut sum_exprs = Vec::new();
    let mut call_args = Vec::new();
    for i in 0..32 {
        params.push(format!("p{}: int", i));
        sum_exprs.push(format!("p{}", i));
        call_args.push(format!("{}", i + 1));
    }
    let src = format!(
        "fn sum32({}) -> int:\n    return {}\n\nfn main() -> int:\n    return sum32({})",
        params.join(", "),
        sum_exprs.join(" + "),
        call_args.join(", ")
    );

    let (code, errors) = run_source(&src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, (32 * 33) / 2); // 528
}
