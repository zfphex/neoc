use neolang::ast::AstArena;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;

fn compile_and_exec_program(src: &str) -> i64 {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(false);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    let mut x86_compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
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
fn test_len_string_literals_and_variables() {
    let src = r#"
fn main() -> i64:
    l1 = len("hello")
    l2 = "world!".len()
    l3 = len("abc")
    l4 = "xyz123".len()

    s = "antigravity"
    l5 = len(s)
    l6 = s.len()
    l7 = len(s)
    l8 = s.len()

    # 5 + 6 + 3 + 6 + 11 + 11 + 11 + 11 = 64
    return (l1 + l2 + l3 + l4 + l5 + l6 + l7 + l8) as i64
"#;
    let res = compile_and_exec_program(src);
    assert_eq!(res, 64);
}

#[test]
fn test_len_slice_free_method_field() {
    let src = r#"
fn main() -> i64:
    buf = alloc_bytes(100)

    # Free call UFCS
    l1 = len(buf)

    # Method call UFCS
    l2 = buf.len()

    # Field access
    l3 = buf.len

    # Subslice
    sub = buf[10..40]
    l4 = sub.len()
    l5 = len(sub)
    l6 = sub.len

    # 100 + 100 + 100 + 30 + 30 + 30 = 390
    return (l1 + l2 + l3 + l4 + l5 + l6) as i64
"#;
    let res = compile_and_exec_program(src);
    assert_eq!(res, 390);
}

#[test]
fn test_len_table_and_columns() {
    let src = r#"
table Items(cap = 16):
    id: i32
    val: f32

fn main() -> i64:
    items = Items(cap = 16)
    items.push(Items.Row(id: 1, val: 10.0))
    items.push(Items.Row(id: 2, val: 20.0))
    items.push(Items.Row(id: 3, val: 30.0))

    # Table length (3 rows: 5 * 3 = 15)
    t1 = len(items)
    t2 = items.len()
    t3 = items.len
    t4 = items.count
    t5 = items.rows

    # Table column slice length (buffer capacity is 16: 4 * 16 = 64)
    c1 = len(items.id)
    c2 = items.id.len()
    c3 = len(items.val)
    c4 = items.val.len()

    # 15 + 64 = 79
    return (t1 + t2 + t3 + t4 + t5 + c1 + c2 + c3 + c4) as i64
"#;
    let res = compile_and_exec_program(src);
    assert_eq!(res, 79);
}

#[test]
fn test_len_struct_with_len_field() {
    let src = r#"
struct CustomBuffer:
    ptr: i64
    len: i64

fn main() -> i64:
    b = CustomBuffer(ptr: 0, len: 42)
    l1 = len(b)
    l2 = b.len()
    l3 = b.len

    # 42 + 42 + 42 = 126
    return l1 + l2 + l3
"#;
    let res = compile_and_exec_program(src);
    assert_eq!(res, 126);
}

#[test]
fn test_len_chaining_and_composition() {
    let src = r#"
fn main() -> i64:
    s = "antigravity coding assistant"
    # s length is 28
    # clamp 28 between 10 and 20 is 20
    c = clamp(s.len(), 10, 20)

    # min/max chaining: 28.min(50).max(15) is 28
    m = s.len().min(50).max(15)

    # 20 + 28 = 48
    return (c + m) as i64
"#;
    let res = compile_and_exec_program(src);
    assert_eq!(res, 48);
}

#[test]
fn test_len_type_validation_errors() {
    // 1. len on integer must fail
    let errs1 = collect_sema_errors(r#"
fn main() -> i32:
    x: i32 = 42
    return len(x)
"#);
    assert!(errs1.iter().any(|e| e.contains("expects an argument of type str, slice, table, or struct with len field")));

    // 2. len on bool must fail
    let errs2 = collect_sema_errors(r#"
fn main() -> i32:
    return len(true)
"#);
    assert!(errs2.iter().any(|e| e.contains("expects an argument of type str, slice, table, or struct with len field")));

    // 3. len with wrong arity (0 args)
    let errs3 = collect_sema_errors(r#"
fn main() -> i32:
    return len()
"#);
    assert!(errs3.iter().any(|e| e.contains("expects 1 argument, found 0")));

    // 4. len with wrong arity (2 args)
    let errs4 = collect_sema_errors(r#"
fn main() -> i32:
    return len("a", "b")
"#);
    assert!(errs4.iter().any(|e| e.contains("expects 1 argument, found 2")));

    // 5. method len with wrong arity (1 arg to receiver)
    let errs5 = collect_sema_errors(r#"
fn main() -> i32:
    s = "hello"
    return s.len(42)
"#);
    assert!(errs5.iter().any(|e| e.contains("expects 1 argument, found 2")));
}

#[test]
fn test_length_is_not_an_intrinsic() {
    // Calling `length(...)` as a function should fail (unresolved function)
    let errs1 = collect_sema_errors(r#"
fn main() -> i32:
    return length("hello")
"#);
    assert!(!errs1.is_empty(), "Expected error calling undefined `length` function, got none");

    // Calling `.length()` as a method should fail
    let errs2 = collect_sema_errors(r#"
fn main() -> i32:
    s = "hello"
    return s.length()
"#);
    assert!(!errs2.is_empty(), "Expected error calling undefined `.length()` method, got none");

    // Accessing `.length` as a field on a slice should fail
    let errs3 = collect_sema_errors(r#"
fn main() -> i32:
    buf = alloc_bytes(10)
    return buf.length
"#);
    assert!(!errs3.is_empty(), "Expected error accessing `.length` field on slice, got none");

    // Accessing `.length` as a field on a table should fail
    let errs4 = collect_sema_errors(r#"
table Items(cap = 16):
    id: i32

fn main() -> i32:
    items = Items(cap = 16)
    return items.length
"#);
    assert!(!errs4.is_empty(), "Expected error accessing `.length` field on table, got none");
}
