use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::jit::JitEngine;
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
    let src = "fn main() -> i32:\n    x = 42\n";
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
    let src = "fn main() -> i32:\n";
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
    let src = "fn add(a: i32, b: i32) -> i32:\n    a + b\n";
    let errors = collect_all_errors(src);
    assert!(errors.is_empty(), "Expected implicit return to be valid, found errors: {:?}", errors);
}

#[test]
fn test_implicit_return_type_mismatch() {
    let src = "fn main() -> i32:\n    \"string\"\n";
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
    let src = "fn choose(c: bool, a: i32, b: i32) -> i32:\n    if c:\n        a\n    else:\n        b\n";
    let errors = collect_all_errors(src);
    assert!(errors.is_empty(), "Expected implicit return in if-else to be valid, found errors: {:?}", errors);
}

#[test]
fn test_sema_error_return_type_mismatch() {
    let src = "fn main() -> i32:\n    return \"string\"\n";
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
    let src = "fn check(x: i32) -> i32:\n    if x > 0:\n        return 1\n";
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
    let src = "fn main() -> i32:\n    mut a: i32 = 10\n    b: bool = true\n    a = b\n    return a\n";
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
    let src = "fn main() -> i32:\n    x = 10\n    y = true\n    z = x + y\n    return 0\n";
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
    let src = "42 + 99\nfn foo() -> i32:\n    return 1\n";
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
    let src = "fn foo() -> i32:\n    x: i32 = \"hello\"\n    return x\n";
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
    let src = "fn callee(a: i32) -> i32:\n    return a\nfn caller() -> i32:\n    return callee(\"bad\")\n";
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
    let src = "fn callee(a: i32, b: i32) -> i32:\n    return a + b\nfn caller() -> i32:\n    return callee(10)\n";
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
    let src = "fn main() -> i32:\n    bad_function_call(1, 2)\n    return 0\n";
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
    let src = "fn main() -> i32:\n    x = 42\n    return x.foo\n";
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
    let src = "fn main() -> i32:\n    b = true\n    return b[0]\n";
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
    let src = "fn main() -> i32:\n    x = 42\n    return x.nonexistent_method()\n";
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
    let src = "fn main() -> i32:\n    return undefined_var + 1\n";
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
    let src = "enum Color:\n    Red\n    Green\n    Blue\nfn main() -> i32:\n    c = Color.Red\n    match c:\n        Color.Red:\n            return 1\n    return 0\n";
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
    let src = "struct Point:\n    x: i32\n    y: i32\nfn main() -> i32:\n    p = Point(x: 1, y: 2)\n    p.x = \"string\"\n    return 0\n";
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for assigning string to i32 field");
    assert!(
        errors.iter().any(|e| e.contains("Cannot assign Str to field 'x' of type I32")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_error_struct_call_unknown_field() {
    let src = "struct Point:\n    x: i32\n    y: i32\nfn main() -> i32:\n    p = Point(x: 1, z: 2)\n    return 0\n";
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
    x: i32
    y: i32

fn mutate_both(mut a: Point, mut b: Point):
    a.x += 1

fn main() -> i32:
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
    x: i32
    y: i32

fn consume(own p: Point):
    pass

fn main() -> i32:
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

#[test]
fn test_syntax_error_lazy_function_body_diagnostic_rendering() {
    let src = "struct Rect:\n    x: f32\n\nfn rect_contains(r: Rect, px: f32) -> bool:\n    return px >= r.x @ px < 10.0\n";
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);
    assert!(parser.diagnostics.is_empty(), "Header parsing should succeed for lazy bodies");

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(!module.errors.is_empty(), "Expected syntax error in lazy body parsing");

    let err = &module.errors[0];
    assert!(err.contains("error"), "Expected 'error' in diagnostic");
    assert!(err.contains("Unexpected token '@' in function body"));
    assert!(err.contains("5:22"), "Expected line 5 column 22 location pointer");
    assert!(err.contains("\x1b[1;31m"), "Expected ANSI bold red escape code");
    assert!(err.contains("\x1b[1;34m"), "Expected ANSI bold blue/cyan escape code");
    // Ensure the snippet is ONLY line 5, not the entire source file
    assert!(!err.contains("struct Rect"), "Diagnostic snippet must not dump the whole file");
    assert!(err.contains("return px >= r.x @ px < 10.0"), "Diagnostic snippet must show line 5");
}

#[test]
fn test_no_duplicate_error_on_missing_struct_field_in_return() {
    let src = "struct Rect:\n    x: f32\nfn rect_contains(r: Rect) -> bool:\n    return r.xa > 0.0\n";
    let errors = collect_all_errors(src);
    let count = errors.iter().filter(|e| e.contains("Struct 'Rect' has no field 'xa'")).count();
    assert_eq!(count, 1, "Expected 'Struct Rect has no field xa' to appear exactly once, got: {:?}", errors);
}

#[test]
fn test_semantic_missing_field_shows_source_location_and_snippet() {
    let src = "struct Rect:\n    x: f32\n\nfn rect_contains(r: Rect) -> bool:\n    return r.xa > 0.0\n";
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new().with_file_name("demo.neo").with_source_map(tokens.source_map.clone());
    sema.register_signatures(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema)
        .with_tokens(&tokens)
        .with_source_map(&tokens.source_map)
        .with_file_name("demo.neo");
    let module = compiler.compile_program(decls);

    let err = module.errors.iter().find(|e| e.contains("Struct 'Rect' has no field 'xa'")).expect("Missing field error");
    assert!(err.contains("demo.neo:5:14"), "Expected demo.neo:5:14 location, got:\n{}", err);
    assert!(err.contains("return r.xa > 0.0"), "Expected line 5 snippet, got:\n{}", err);
    assert!(err.contains("^~"), "Expected caret pointer under xa, got:\n{}", err);
    assert!(err.contains("\x1b[1;31m"), "Expected ANSI color escapes, got:\n{}", err);
}

#[test]
fn test_semantic_undefined_variable_shows_source_location_and_snippet() {
    let src = "fn test_func() -> i32:\n    let a = 10\n    return foo_bar + a\n";
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new().with_file_name("test.neo").with_source_map(tokens.source_map.clone());
    sema.register_signatures(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema)
        .with_tokens(&tokens)
        .with_source_map(&tokens.source_map)
        .with_file_name("test.neo");
    let module = compiler.compile_program(decls);

    let err = module.errors.iter().find(|e| e.contains("Cannot find value 'foo_bar' in this scope")).expect("Undefined var error");
    assert!(err.contains("test.neo:3:12"), "Expected test.neo:3:12 location, got:\n{}", err);
    assert!(err.contains("return foo_bar + a"), "Expected line 3 snippet, got:\n{}", err);
    assert!(err.contains("^~~~~~~"), "Expected caret pointer under foo_bar, got:\n{}", err);
}

#[test]
fn test_semantic_binary_type_mismatch_shows_source_location_and_snippet() {
    let src = "fn test_func() -> i32:\n    let a = 10\n    let b = \"hello\"\n    return a + b\n";
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new().with_file_name("binary.neo").with_source_map(tokens.source_map.clone());
    sema.register_signatures(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema)
        .with_tokens(&tokens)
        .with_source_map(&tokens.source_map)
        .with_file_name("binary.neo");
    let module = compiler.compile_program(decls);

    let err = module.errors.iter().find(|e| e.contains("Mismatched operand types for 'Add'")).expect("Mismatched operands error");
    assert!(err.contains("binary.neo:4:12"), "Expected binary.neo:4:12 location, got:\n{}", err);
    assert!(err.contains("return a + b"), "Expected line 4 snippet, got:\n{}", err);
    assert!(err.contains("^~~~~"), "Expected caret pointer under a + b, got:\n{}", err);
}

#[test]
fn test_removed_type_aliases_rejected() {
    for removed_ty in &["int", "b8", "float", "String"] {
        let src = format!("fn test_alias(x: {}) -> {}:\n    return x\n", removed_ty, removed_ty);
        let errors = collect_all_errors(&src);
        assert!(
            !errors.is_empty(),
            "Expected error for removed type alias '{}', got none",
            removed_ty
        );
        assert!(
            errors.iter().any(|e| e.contains("has unknown return type") || e.contains("has unknown type")),
            "Expected unknown type error for '{}', got: {:?}",
            removed_ty,
            errors
        );
    }
}

#[test]
fn test_duplicate_function_definition_rejected() {
    let src = r#"
fn gap():
    print()

fn gap(x: i32):
    print(x)
"#;
    let errors = collect_all_errors(src);
    assert!(
        errors.iter().any(|e| e.contains("Function 'gap' is already defined")),
        "Expected 'Function gap is already defined' error, got: {:?}",
        errors
    );
}

#[test]
fn test_duplicate_struct_definition_rejected() {
    let src = r#"
struct Point:
    x: f32
    y: f32

struct Point:
    x: f32
    y: f32
"#;
    let errors = collect_all_errors(src);
    assert!(
        errors.iter().any(|e| e.contains("Struct 'Point' is already defined")),
        "Expected 'Struct Point is already defined' error, got: {:?}",
        errors
    );
}

#[test]
fn test_for_keyword_removed_rejected_for_loops() {
    let src = r#"
fn main() -> i32:
    for i in 0..10:
        print(i)
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error when using 'for' as loop keyword, but got none");
}

#[test]
fn test_for_usable_as_identifier() {
    let src = r#"
fn main() -> i32:
    for = 42
    return for
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);
    assert!(parser.diagnostics.is_empty(), "Expected no parser diagnostics: {:?}", parser.diagnostics);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Expected no sema errors: {:?}", sema.errors);

    let mut compiler = Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Expected no compiler errors: {:?}", module.errors);
    let entry = module.entry_point.expect("entry point");
    let jit = JitEngine::new(&module.asm.code).expect("jit");
    let code = jit.exec_at_offset(entry);
    assert_eq!(code, 42, "Expected 'for' identifier to evaluate to 42, got {}", code);
}

#[test]
fn test_sema_error_enum_unknown_variant_method() {
    let src = "enum Error:\n    A\n    B\nfn open_connection() -> Result[f32, Error]:\n    return Result.Error(Error.A)\nfn main():\n    open_connection()\n";
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);
    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);
    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert!(!sema.errors.is_empty(), "Expected sema error for unknown enum variant 'Error' on 'Result'");
    assert!(sema.errors.iter().any(|e| e.contains("has no variant 'Error'")));
}

#[test]
fn test_sema_error_enum_unknown_variant_field() {
    let src = "enum Color:\n    Red\n    Green\nfn main() -> i32:\n    c = Color.Blue\n    return 0\n";
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);
    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);
    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert!(!sema.errors.is_empty(), "Expected sema error for unknown enum variant 'Blue' on 'Color'");
    assert!(sema.errors.iter().any(|e| e.contains("Enum 'Color' has no variant 'Blue'")));
}

#[test]
fn test_sema_valid_result_with_custom_enum() {
    let src = "enum Error:\n    A\n    B\nfn open_connection() -> Result[f32, Error]:\n    return Result.Err(Error.A)\nfn main() -> i32:\n    open_connection()\n    return 0\n";
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);
    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);
    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Unexpected sema errors: {:?}", sema.errors);
}

// =========================================================================
// Semantic Analyzer Validation Tests (The 17 Validation Fixes)
// =========================================================================

#[test]
fn test_sema_error_invalid_index_scalar() {
    let src = r#"
fn main() -> i32:
    x: i32 = 10
    return x[0]
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error when indexing scalar");
    assert!(errors.iter().any(|e| e.contains("Cannot index expression of type I32")));
}

#[test]
fn test_sema_error_invalid_index_not_integer() {
    let src = r#"
struct S:
    ptr: i64
    len: i64

fn main() -> i32:
    s = S(ptr: 0, len: 10)
    return s["zero"]
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error when index is non-integer");
    assert!(errors.iter().any(|e| e.contains("Index must be an integer")));
}

#[test]
fn test_sema_error_non_exhaustive_expr_match() {
    let src = r#"
enum Color:
    Red
    Green
    Blue

fn get_code(c: Color) -> i32:
    return match c:
        Color.Red => 1
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for non-exhaustive match expression");
    assert!(errors.iter().any(|e| e.contains("Non-exhaustive match")));
}

#[test]
fn test_sema_error_if_let_variant_payload_count() {
    let src = r#"
fn check(opt: Option) -> i32:
    if let Option.Some(a, b) = opt:
        return a + b
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for wrong pattern argument count");
    assert!(errors.iter().any(|e| e.contains("expects 1 pattern argument(s), found 2")));
}

#[test]
fn test_sema_error_ufcs_receiver_type_mismatch() {
    let src = r#"
fn double_val(x: i32) -> i32:
    return x * 2

fn main() -> i32:
    s: str = "hello"
    return s.double_val()
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for UFCS receiver type mismatch");
    assert!(errors.iter().any(|e| e.contains("Receiver for method 'double_val' has type Str, expected I32")));
}

#[test]
fn test_sema_error_enum_variant_arg_count() {
    let src = r#"
fn main() -> Result[i32, i32]:
    return Result.Ok(1, 2)
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for variant argument count mismatch");
    assert!(errors.iter().any(|e| e.contains("expects 1 argument(s), found 2") || e.contains("expects 1 arguments, found 2")));
}

#[test]
fn test_sema_error_enum_variant_arg_type() {
    let src = r#"
fn main() -> Option:
    return Option.Some("string_not_int")
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for variant argument type mismatch");
    assert!(errors.iter().any(|e| e.contains("expects type I64, found Str") || e.contains("has type Str, expected I64") || e.contains("expected I64")));
}

#[test]
fn test_sema_error_direct_enum_call() {
    let src = r#"
enum Color:
    Red
    Green

fn main() -> i32:
    c = Color()
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for direct enum call");
    assert!(errors.iter().any(|e| e.contains("is not callable; construct a variant via")));
}

#[test]
fn test_sema_error_unvalidated_statement_in_block() {
    let src = r#"
fn main() -> i32:
    x = 1 + "str"
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for invalid binary operation in non-terminal statement");
    assert!(errors.iter().any(|e| e.contains("Mismatched operand types for 'Add'")));
}

#[test]
fn test_sema_error_scope_isolation_in_if() {
    let src = r#"
fn main() -> i32:
    if true:
        scoped_var = 42
    return scoped_var
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for variable leaking from if branch");
    assert!(errors.iter().any(|e| e.contains("Cannot find value 'scoped_var' in this scope")));
}

#[test]
fn test_sema_error_invalid_assign_target() {
    let src = r#"
fn main() -> i32:
    10 = 20
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for invalid assignment target");
    assert!(errors.iter().any(|e| e.contains("Invalid assignment target")));
}

#[test]
fn test_sema_error_invalid_field_access_on_non_struct() {
    let src = r#"
fn main() -> i32:
    x: i32 = 10
    return x.non_existent_field
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error accessing field on primitive type");
    assert!(errors.iter().any(|e| e.contains("Cannot access field 'non_existent_field'")));
}

#[test]
fn test_sema_error_bare_function_as_value() {
    let src = r#"
fn helper() -> i32:
    return 42

fn main() -> i32:
    f = helper
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error using bare function name as value");
    assert!(errors.iter().any(|e| e.contains("Function 'helper' cannot be used as a value")));
}

#[test]
fn test_sema_error_bare_struct_as_value() {
    let src = r#"
struct Point:
    x: i32
    y: i32

fn main() -> i32:
    p = Point
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error using bare struct name as value");
    assert!(errors.iter().any(|e| e.contains("Struct 'Point' cannot be used as a value")));
}

#[test]
fn test_sema_error_loop_non_bool_condition() {
    let src = r#"
fn main() -> i32:
    loop 42:
        break
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for non-bool loop condition");
    assert!(errors.iter().any(|e| e.contains("Loop condition must be a bool")));
}

#[test]
fn test_sema_error_loop_non_iterable_range() {
    let src = r#"
fn main() -> i32:
    loop x in true:
        break
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error iterating over non-iterable type");
    assert!(errors.iter().any(|e| e.contains("Cannot iterate over expression of type Bool")));
}

#[test]
fn test_sema_error_struct_unknown_field_type() {
    let src = r#"
struct BadStruct:
    field: NonExistentType
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for struct field with unknown type");
    assert!(errors.iter().any(|e| e.contains("Struct 'BadStruct' field 'field' has unknown type")));
}

#[test]
fn test_sema_error_enum_unknown_payload_type() {
    let src = r#"
enum BadEnum:
    Item(NonExistentType)
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for enum variant with unknown payload type");
    assert!(errors.iter().any(|e| e.contains("Enum 'BadEnum' variant 'Item' payload has unknown type")));
}

#[test]
fn test_sema_error_duplicate_struct_field() {
    let src = r#"
struct DupeStruct:
    x: i32
    x: f32
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for duplicate struct field");
    assert!(errors.iter().any(|e| e.contains("Duplicate field 'x' in struct 'DupeStruct'")));
}

#[test]
fn test_sema_error_duplicate_enum_variant() {
    let src = r#"
enum DupeEnum:
    Alpha
    Alpha
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for duplicate enum variant");
    assert!(errors.iter().any(|e| e.contains("Duplicate variant 'Alpha' in enum 'DupeEnum'")));
}

#[test]
fn test_sema_error_table_column_default_value_mismatch() {
    let src = r#"
table BadTable(cap = 10):
    val: i32 = "wrong_type"
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for column default value type mismatch");
    assert!(errors.iter().any(|e| e.contains("Default value for column 'val' has type Str, expected I32")));
}

#[test]
fn test_sema_error_duplicate_table_column() {
    let src = r#"
table DupeTable(cap = 10):
    col: i32
    col: f32
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for duplicate column in table");
    assert!(errors.iter().any(|e| e.contains("Duplicate column 'col' in table 'DupeTable'")));
}

#[test]
fn test_sema_error_void_assigned_to_non_void() {
    let src = r#"
fn do_nothing():
    return

fn main() -> i32:
    x: i32 = do_nothing()
    return x
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error assigning void return to i32 variable");
    assert!(errors.iter().any(|e| e.contains("Cannot assign Void to variable 'x' of type I32") || e.contains("Type mismatch")));
}

#[test]
fn test_sema_error_simd_non_homogeneous() {
    let src = r#"
@simd
struct BadVec:
    x: f32
    y: i32
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for non-homogeneous @simd struct");
    assert!(errors.iter().any(|e| e.contains("must consist of homogeneous primitive types")));
}

#[test]
fn test_sema_error_simd_invalid_size() {
    let src = r#"
@simd
struct BadVec3:
    x: f32
    y: f32
    z: f32
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for 12-byte @simd struct");
    assert!(errors.iter().any(|e| e.contains("requires 8 or 16 bytes total size")));
}

#[test]
fn test_sema_error_non_simd_struct_binary_op() {
    let src = r#"
struct Point:
    x: f32
    y: f32

fn main():
    p1 = Point(1.0, 2.0)
    p2 = Point(3.0, 4.0)
    p3 = p1 + p2
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error for binary operator '+' on non-simd struct");
    assert!(errors.iter().any(|e| e.contains("Binary operator 'Add' is not supported for struct 'Point'")));
}

#[test]
fn test_with_mut_slice_element_alias_jit() {
    let src = r#"
struct Item:
    x: i32
    y: i32

fn main() -> i32:
    mut items: [Item] = alloc_slice(Item, 2)
    items[1] = Item(10, 20)
    with mut items[1] as it:
        it.x += 5
        it.y *= 2
    return items[1].x + items[1].y
"#;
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
    assert!(module.errors.is_empty(), "Compiler errors: {:?}", module.errors);
    let entry = module.entry_point.expect("Expected entry point");
    let jit = JitEngine::new(&module.asm.code).expect("Failed to allocate JIT memory");
    let res = jit.exec_at_offset(entry);
    assert_eq!(res, 55);
}

#[test]
fn test_with_mut_place_alias_blocks_conflicting_borrow() {
    let src = r#"
struct Item:
    x: i32

fn touch(mut arr: [Item]):
    arr[0].x = 99

fn main():
    mut items: [Item] = alloc_slice(Item, 1)
    with mut items[0] as it:
        touch(items)
        it.x += 1
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected borrow conflict error inside with mut");
    assert!(
        errors.iter().any(|e| e.contains("borrowed") || e.contains("borrow")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_with_mut_place_alias_is_lexically_scoped() {
    let src = r#"
struct Item:
    x: i32

fn main() -> i32:
    mut items: [Item] = alloc_slice(Item, 1)
    with mut items[0] as it:
        it.x += 1
    return it.x
"#;
    let errors = collect_all_errors(src);
    assert!(!errors.is_empty(), "Expected error using alias 'it' outside with block");
    assert!(
        errors.iter().any(|e| e.contains("Undefined") || e.contains("it")),
        "Actual errors: {:?}",
        errors
    );
}

#[test]
fn test_sema_error_payloaded_enum_compared_to_int() {
    let src = r#"
enum Val:
    None
    Some(i64)

fn main() -> i32:
    v = Val.Some(42)
    if v == 1:
        return 1
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(
        !errors.is_empty(),
        "Expected sema error when comparing payloaded enum to i32"
    );
}

#[test]
fn test_sema_error_payloaded_enum_explicit_discriminant() {
    let src = r#"
enum Bad:
    A(i64) = 1

fn main() -> i32:
    return 0
"#;
    let errors = collect_all_errors(src);
    assert!(
        !errors.is_empty(),
        "Expected sema error when payloaded enum variant has explicit discriminant"
    );
}





