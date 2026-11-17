use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;

fn collect_all_errors(src: &str) -> Vec<String> {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut errors = Vec::new();
    for diag in parser.diagnostics.iter() {
        errors.push(diag.format(src, &tokens.source_map, None));
    }

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    errors.extend(sema.errors.clone());

    let mut compiler = Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    for e in module.errors {
        if !errors.contains(&e) {
            errors.push(e);
        }
    }
    errors
}

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn run_jit(src: &str) -> i64 {
    let _guard = TEST_LOCK.lock().unwrap();
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    let mut compiler = Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let x86_module = compiler.compile_program(decls);

    assert!(x86_module.errors.is_empty(), "Compile errors: {:?}", x86_module.errors);

    #[cfg(target_arch = "x86_64")]
    {
        if !x86_module.reflection_data.is_empty() {
            neolang::runtime::neolang_set_reflection_data(
                x86_module.reflection_data.as_ptr(),
                x86_module.reflection_data.len(),
            );
        }
        let entry = x86_module.entry_point.expect("main function found");
        let jit = neolang::jit::JitEngine::new(&x86_module.asm.code).expect("JIT engine allocation succeeded");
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
        if !arm_module.reflection_data.is_empty() {
            neolang::runtime::neolang_set_reflection_data(
                arm_module.reflection_data.as_ptr(),
                arm_module.reflection_data.len(),
            );
        }
        let entry = arm_module.entry_point.expect("main function found");
        let jit = neolang::jit::JitEngine::new(&arm_module.asm.code).expect("JIT engine allocation succeeded");
        return jit.exec_at_offset(entry);
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}

#[test]
fn test_println_rejected_directs_to_print_or_write() {
    let src = r#"
fn main() -> i32:
    println("hello")
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for println");
    let err_str = errors.join("\n");
    assert!(
        err_str.contains("'println' has been removed"),
        "Error message should mention println is removed: {}",
        err_str
    );
    assert!(
        err_str.contains("use 'print'"),
        "Error message should suggest print: {}",
        err_str
    );
    assert!(
        err_str.contains("'write'"),
        "Error message should suggest write: {}",
        err_str
    );
}

#[test]
fn test_print_struct_rejected() {
    let src = r#"
struct Point:
    x: i32
    y: i32

fn main() -> i32:
    p = Point(10, 20)
    print(p)
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error when printing struct directly");
    let err_str = errors.join("\n");
    assert!(
        err_str.contains("Cannot print struct 'Point' with 'print'"),
        "Error should explain struct cannot be directly printed: {}",
        err_str
    );
    assert!(
        err_str.contains("debug()") || err_str.contains("%?"),
        "Error should suggest debug() or %?: {}",
        err_str
    );
}

#[test]
fn test_print_enum_rejected() {
    let src = r#"
enum Color:
    Red
    Green
    Blue

fn main() -> i32:
    c = Color.Red
    print(c)
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error when printing enum directly");
    let err_str = errors.join("\n");
    assert!(
        err_str.contains("Cannot print enum 'Color' with 'print'"),
        "Error should explain enum cannot be directly printed: {}",
        err_str
    );
}

#[test]
fn test_print_slice_rejected() {
    let src = r#"
fn main() -> i32:
    s: [i32] = alloc_slice(i32, 5)
    print(s)
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error when printing slice directly");
    let err_str = errors.join("\n");
    assert!(
        err_str.contains("Cannot print slice '[i32]' with 'print'"),
        "Error should explain slice cannot be directly printed: {}",
        err_str
    );
}

#[test]
fn test_write_struct_rejected() {
    let src = r#"
struct Point:
    x: i32
    y: i32

fn main() -> i32:
    p = Point(1, 2)
    write(p)
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error when writing struct directly");
    let err_str = errors.join("\n");
    assert!(err_str.contains("Cannot print struct 'Point' with 'write'"), "{}", err_str);
}

#[test]
fn test_debug_arg_count_rejected() {
    let src_zero = r#"
fn main() -> i32:
    debug()
    return 0
"#;
    let errors_zero = collect_all_errors(src_zero);
    assert!(!errors_zero.is_empty(), "Expected error for debug() with 0 args");
    assert!(errors_zero.join("\n").contains("debug() expects exactly 1 argument"));

    let src_multi = r#"
fn main() -> i32:
    debug(1, 2)
    return 0
"#;
    let errors_multi = collect_all_errors(src_multi);
    assert!(!errors_multi.is_empty(), "Expected error for debug() with 2 args");
    assert!(errors_multi.join("\n").contains("debug() expects exactly 1 argument"));
}

#[test]
fn test_format_placeholder_count_mismatch() {
    let src = r#"
fn main() -> i32:
    print("% + % = %", 1, 2)
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for placeholder count mismatch");
    let err_str = errors.join("\n");
    assert!(
        err_str.contains("expects 3 arguments, but 2 were provided"),
        "{}",
        err_str
    );
}

#[test]
fn test_format_specifier_type_mismatch() {
    let src_hex = r#"
fn main() -> i32:
    print("%x", "not a number")
    return 0
"#;
    let errors_hex = collect_all_errors(src_hex);
    assert!(!errors_hex.is_empty(), "Expected error for %x with string");
    assert!(errors_hex.join("\n").contains("requires an integer or flags type"));

    let src_float = r#"
fn main() -> i32:
    print("%.2", 42)
    return 0
"#;
    let errors_float = collect_all_errors(src_float);
    assert!(!errors_float.is_empty(), "Expected error for %.2 with integer");
    assert!(errors_float.join("\n").contains("requires a float type"));
}

#[test]
fn test_debug_returns_value_in_jit() {
    let src = r#"
fn main() -> i32:
    x = debug(10 + 20) * 2
    return x
"#;
    let result = run_jit(src);
    assert_eq!(result, 60);
}

#[test]
fn test_debug_ufcs_returns_value_in_jit() {
    let src = r#"
fn main() -> i32:
    val = (15 + 5).debug() * 3
    return val
"#;
    let result = run_jit(src);
    assert_eq!(result, 60);
}

#[test]
fn test_print_and_write_jit_execution() {
    let src = r#"
fn main() -> i32:
    write("Testing write: ", 42, " ")
    print("and print!")
    print()
    print("Multi-arg:", 1, true)
    return 100
"#;
    let result = run_jit(src);
    assert_eq!(result, 100);
}

#[test]
fn test_format_template_scalars_jit_execution() {
    let src = r#"
fn main() -> i32:
    a = 10
    b = 20
    print("% + % = %", a, b, a + b)
    print("Float: %.2", 3.14159)
    print("Hex: 0x%04x", 255)
    print("Bin: %b", 5)
    print("Pad: %04", 42)
    print("Left: [%<6], Right: [%>6]", 42, 42)
    print("Escaped: 100\% pure %% value")
    return 200
"#;
    let result = run_jit(src);
    assert_eq!(result, 200);
}

#[test]
fn test_debug_complex_types_jit_execution() {
    let src = r#"
struct Point:
    x: i32
    y: i32

enum Status:
    Pending
    Active(i32)

fn main() -> i32:
    p = Point(10, 20)
    debug(p)

    s1 = Status.Pending()
    s2 = Status.Active(42)
    debug(s1)
    debug(s2)

    slice: [i32] = alloc_slice(i32, 3)
    slice[0] = 100
    slice[1] = 200
    slice[2] = 300
    debug(slice)

    return 300
"#;
    let result = run_jit(src);
    assert_eq!(result, 300);
}

#[test]
fn test_format_debug_specifier_jit_execution() {
    let src = r#"
struct Point:
    x: i32
    y: i32

fn main() -> i32:
    p = Point(5, 15)
    print("Point coordinates: %?", p)
    return 400
"#;
    let result = run_jit(src);
    assert_eq!(result, 400);
}

#[test]
fn test_result_enum_payload_debug_jit() {
    let src = r#"
enum Error:
    A
    B

fn open_connection() -> Result[f32, Error]:
    if 1 > 2:
        Result.Ok(32.2)
    else:
        Result.Err(Error.A)

fn main() -> i64:
    result = open_connection()
    debug(result)
    match result:
        Result.Ok(v):
            return 1
        Result.Err(e):
            debug(e)
            return 0
    return 2
"#;
    let result = run_jit(src);
    assert_eq!(result, 0);
}

#[test]
fn test_debug_result_same_type_jit() {
    let src = r#"
fn main() -> i64:
    ok: Result[i64, i64] = Result.Ok(123)
    err: Result[i64, i64] = Result.Err(456)
    debug(ok)
    debug(err)
    return 0
"#;
    let result = run_jit(src);
    assert_eq!(result, 0);
}

#[test]
fn test_void_main_exit_code_zero() {
    let src = r#"
enum Error:
    A
    B

fn open_connection() -> Result[f32, Error]:
    return Result.Err(Error.A)

fn main():
    result = open_connection()
    match result:
        Result.Ok(v):
            print(v)
        Result.Err(e):
            debug(e)
"#;
    let result = run_jit(src);
    assert_eq!(result, 0);
}

#[test]
fn test_result_with_struct_payload_debug_jit() {
    let src = r#"
struct Test:
    a: f32

enum Error:
    A
    B

fn open_connection() -> Result[Test, Error]:
    if true:
        Result.Ok(Test(a: 32.2))
    else:
        Result.Err(Error.A)

fn main() -> i64:
    result = open_connection()
    debug(result)
    match result:
        Result.Ok(v):
            debug(v)
            if v.a > 32.0:
                return 42
            return 1
        Result.Err(e):
            debug(e)
            return 0
    return 2
"#;
    let result = run_jit(src);
    assert_eq!(result, 42);
}
