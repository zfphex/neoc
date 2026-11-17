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
fn sum9(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32, i: i32) -> i32:
    return a + b + c + d + e + f + g + h + i

fn main() -> i32:
    return sum9(1, 2, 3, 4, 5, 6, 7, 8, 9)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 45); // 1+2+3+4+5+6+7+8+9 = 45
}

#[test]
fn test_sixteen_arguments_direct_call() {
    let src = r#"
fn sum16(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32,
         i: i32, j: i32, k: i32, l: i32, m: i32, n: i32, o: i32, p: i32) -> i32:
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p

fn main() -> i32:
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
    factor: i32

fn compute(self: Calc, a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32, i: i32) -> i32:
    sum = a + b + c + d + e + f + g + h + i
    return sum * self.factor

fn main() -> i32:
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
fn add9(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32, i: i32) -> i32:
    return a + b + c + d + e + f + g + h + i

fn main() -> i32:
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
fn eval20(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32,
          i: i32, j: i32, k: i32, l: i32, m: i32, n: i32, o: i32, p: i32,
          q: i32, r: i32, s: i32, t: i32) -> i32:
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p + q + r + s + t

fn main() -> i32:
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
        params.push(format!("p{}: i32", i));
    }
    let param_str = params.join(", ");
    let src = format!(
        "fn too_many({}) -> i32:\n    return 0\nfn main() -> i32:\n    return 0",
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
fn rec10(n: i32, a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32, i: i32) -> i32:
    if n <= 0:
        return a + b + c + d + e + f + g + h + i
    return rec10(n - 1, a + 1, b, c, d, e, f, g, h, i)

fn main() -> i32:
    return rec10(100, 0, 1, 1, 1, 1, 1, 1, 1, 1)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 108);
}

#[test]
fn test_set_call_with_ten_arguments() {
    let src = r#"
fn configure_box(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32, i: i32) -> i32:
    set factor: i32 = 1
    sum = a + b + c + d + e + f + g + h + i
    return sum * factor

fn main() -> i32:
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
        params.push(format!("p{}: i32", i));
        sum_exprs.push(format!("p{}", i));
        call_args.push(format!("{}", i + 1));
    }
    let src = format!(
        "fn sum32({}) -> i32:\n    return {}\n\nfn main() -> i32:\n    return sum32({})",
        params.join(", "),
        sum_exprs.join(" + "),
        call_args.join(", ")
    );

    let (code, errors) = run_source(&src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, (32 * 33) / 2); // 528
}

#[test]
fn test_enum_return_abi_and_stack_preservation() {
    let src = r#"
enum Action:
    Stop
    Move(i32)

fn get_action(cmd: i32) -> Action:
    if cmd == 1:
        return Action.Move(100)
    else:
        return Action.Stop

fn eval_action(act: Action) -> i32:
    match act:
        Action.Move(dist):
            return dist + 5
        Action.Stop:
            return 0

fn clobber_stack(a: i32, b: i32, c: i32, d: i32) -> i32:
    return a + b + c + d

fn main() -> i32:
    act = get_action(1)
    _ = clobber_stack(99, 88, 77, 66)
    return eval_action(act)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 105);
}

#[test]
fn test_enum_return_with_struct_payload_abi_and_stack_preservation() {
    let src = r#"
struct Test:
    a: f32

enum Error:
    A
    B

fn open_connection() -> Result[Test, Error]:
    if true:
        return Result.Ok(Test(a: 32.2))
    else:
        return Result.Err(Error.A)

fn clobber_stack(a: i32, b: i32, c: i32, d: i32) -> i32:
    return a + b + c + d

fn main() -> i32:
    result = open_connection()
    _ = clobber_stack(99, 88, 77, 66)
    match result:
        Result.Ok(v):
            if v.a > 32.0:
                return 42
            return 1
        Result.Err(e):
            return 0
    return 2
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 42);
}

#[test]
fn test_slice_return_abi_and_stack_preservation() {
    let src = r#"
struct Buffer:
    a: i32
    b: i32
    c: i32
    d: i32

struct SliceHolder:
    ptr: i64
    len: i64

fn extract_slice(data: [i32]) -> [i32] from data:
    return data[1..3]

fn clobber_stack(a: i32, b: i32, c: i32, d: i32) -> i32:
    return a + b + c + d

fn eval_slice(s: [i32]) -> i32:
    return s[0] + s[1]

fn main() -> i32:
    buf = Buffer(a: 10, b: 20, c: 30, d: 40)
    s = SliceHolder(ptr: buf, len: 4)
    sub = extract_slice(s)
    _ = clobber_stack(99, 88, 77, 66)
    return eval_slice(sub)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 50); // 20 + 30 = 50
}

#[test]
fn test_deep_recursion_no_stack_overflow() {
    let src = r#"
fn count_down(n: i32) -> i32:
    if n <= 0:
        return 0
    return 1 + count_down(n - 1)

fn main() -> i32:
    return count_down(3000)
"#;
    let (code, errors) = run_source(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(code, 3000);
}
