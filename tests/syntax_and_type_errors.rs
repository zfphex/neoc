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
    sema.register_signatures(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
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

#[test]
fn test_syntax_error_fn_arrow_missing_type() {
    let src = "fn main() ->:\n    return 0\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected syntax error for missing return type after '->'");
    assert!(
        errors.iter().any(|e| e.contains("Expected return type after '->'")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_syntax_error_fn_invalid_colon_token() {
    let src = "fn main() -:\n    return 0\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected syntax error for '-:'");
    assert!(
        errors.iter().any(|e| e.contains("Expected Colon") || e.contains("found Minus")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_missing_return_value() {
    let src = "fn main() -> int:\n    x = 42\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected return error for non-void function without return");
    assert!(
        errors.iter().any(|e| e.contains("does not return a value on all code paths")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_empty_body_in_typed_function() {
    let src = "fn main() -> int:\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected return error for empty function body");
    assert!(
        errors.iter().any(|e| e.contains("does not return a value on all code paths")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_implicit_return_trailing_expression() {
    let src = "fn add(a: int, b: int) -> int:\n    a + b\n";
    let errors = collect_all_errors(src);
    assert!(errors.is_empty(), "Expected implicit return to be valid, found errors: {:?}", errors);
}

#[test]
fn test_implicit_return_type_mismatch() {
    let src = "fn main() -> int:\n    \"string\"\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected implicit return type mismatch error");
    assert!(
        errors.iter().any(|e| e.contains("returns mismatched type: expected I32, found Str")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_implicit_return_if_else() {
    let src = "fn choose(c: bool, a: int, b: int) -> int:\n    if c:\n        a\n    else:\n        b\n";
    let errors = collect_all_errors(src);
    assert!(errors.is_empty(), "Expected implicit return in if-else to be valid, found errors: {:?}", errors);
}

#[test]
fn test_sema_error_return_type_mismatch() {
    let src = "fn main() -> int:\n    return \"string\"\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected return type mismatch error");
    assert!(
        errors.iter().any(|e| e.contains("returns mismatched type: expected I32, found Str")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_missing_else_branch_in_typed_fn() {
    let src = "fn check(x: int) -> int:\n    if x > 0:\n        return 1\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected return error when 'else' branch is missing in typed fn");
    assert!(
        errors.iter().any(|e| e.contains("does not return a value on all code paths")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_invariant_type_mismatch_assignment() {
    let src = "fn main() -> int:\n    mut a: int = 10\n    b: bool = true\n    a = b\n    return a\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected type mismatch on invariant assignment");
    assert!(
        errors.iter().any(|e| e.contains("Cannot assign Bool to variable 'a' of type I32")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_binary_op_strict_invariant_types() {
    let src = "fn main() -> int:\n    x = 10\n    y = true\n    z = x + y\n    return 0\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected operand type mismatch error");
    assert!(
        errors.iter().any(|e| e.contains("Mismatched operand types for 'Add': expected I32, found Bool")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_syntax_error_file_scope_unexpected_token_recovery() {
    let src = "42 + 99\nfn foo() -> int:\n    return 1\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected unexpected token at file scope");
    assert!(
        errors.iter().any(|e| e.contains("Unexpected token") && e.contains("at file scope")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_void_function_with_return_value() {
    let src = "fn foo():\n    return 42\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for void function returning value");
    assert!(
        errors.iter().any(|e| e.contains("Function 'foo' has void return type but returns a value")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_unknown_return_type() {
    let src = "fn foo() -> NonExistentType:\n    return 0\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for unknown return type");
    assert!(
        errors.iter().any(|e| e.contains("Function foo has unknown return type")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_var_decl_type_mismatch() {
    let src = "fn foo() -> int:\n    x: int = \"hello\"\n    return x\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected variable declaration type mismatch");
    assert!(
        errors.iter().any(|e| e.contains("Type mismatch in variable declaration: declared I32, initializer has Str")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_call_argument_type_mismatch() {
    let src = "fn callee(a: int) -> int:\n    return a\nfn caller() -> int:\n    return callee(\"bad\")\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected argument type mismatch");
    assert!(
        errors.iter().any(|e| e.contains("Argument 1 to function 'callee' has type Str, expected I32")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_call_argument_count_mismatch() {
    let src = "fn callee(a: int, b: int) -> int:\n    return a + b\nfn caller() -> int:\n    return callee(10)\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected argument count mismatch");
    assert!(
        errors.iter().any(|e| e.contains("Function 'callee' expects 2 arguments, found 1")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_strict_equality_type_mismatch() {
    let src = "fn foo() -> bool:\n    x = 10\n    y = true\n    return x == y\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected binary equality type mismatch");
    assert!(
        errors.iter().any(|e| e.contains("Mismatched operand types for 'Eq': expected I32, found Bool")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_undefined_function_call() {
    let src = "fn main() -> int:\n    bad_function_call(1, 2)\n    return 0\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for undefined function call");
    assert!(
        errors.iter().any(|e| e.contains("Unknown function or type 'bad_function_call'")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_field_access_on_non_struct() {
    let src = "fn main() -> int:\n    x = 42\n    return x.foo\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for accessing field on integer");
    assert!(
        errors.iter().any(|e| e.contains("Cannot access field 'foo' on")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_indexing_non_indexable() {
    let src = "fn main() -> int:\n    b = true\n    return b[0]\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for indexing boolean");
    assert!(
        errors.iter().any(|e| e.contains("Cannot index expression of type Bool")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_undefined_method_call() {
    let src = "fn main() -> int:\n    x = 42\n    return x.nonexistent_method()\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for calling undefined method");
    assert!(
        errors.iter().any(|e| e.contains("Unknown method 'nonexistent_method'")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_undefined_variable_in_expression() {
    let src = "fn main() -> int:\n    return undefined_var + 1\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for undefined variable");
    assert!(
        errors.iter().any(|e| e.contains("Cannot find value 'undefined_var'")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_non_exhaustive_match_enum() {
    let src = "enum Color:\n    Red\n    Green\n    Blue\nfn main() -> int:\n    c = Color.Red\n    match c:\n        Color.Red:\n            return 1\n    return 0\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for non-exhaustive match");
    assert!(
        errors.iter().any(|e| e.contains("Non-exhaustive match: variant 'Color.Green' not covered") || e.contains("Non-exhaustive match: variant 'Color.Blue' not covered")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_field_assignment_type_mismatch() {
    let src = "struct Point:\n    x: int\n    y: int\nfn main() -> int:\n    p = Point(x: 1, y: 2)\n    p.x = \"string\"\n    return 0\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for assigning string to int field");
    assert!(
        errors.iter().any(|e| e.contains("Cannot assign Str to field 'x' of type I32")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_struct_call_unknown_field() {
    let src = "struct Point:\n    x: int\n    y: int\nfn main() -> int:\n    p = Point(x: 1, z: 2)\n    return 0\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for initializing struct with unknown field");
    assert!(
        errors.iter().any(|e| e.contains("Struct 'Point' has no field 'z'")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_double_mutable_borrow_in_call() {
    let src = r#"
struct Point:
    x: int
    y: int

fn mutate_both(mut a: Point, mut b: Point):
    a.x += 1

fn main() -> int:
    p = Point(x: 1, y: 2)
    mutate_both(p, p)
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for double mutable borrow of same variable");
    assert!(
        errors.iter().any(|e| e.contains("Cannot borrow p as mutable while already borrowed")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_use_after_move_inside_if() {
    let src = r#"
struct Point:
    x: int
    y: int

fn consume(own p: Point):
    pass

fn main() -> int:
    p = Point(x: 1, y: 2)
    if true:
        consume(p)
        consume(p)
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for double move inside if body");
    assert!(
        errors.iter().any(|e| e.contains("Use of moved value: p")),
        "Actual errors: {:?}",
        errors
    );
}

