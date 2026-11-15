use neolang::ast::AstArena;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;
use std::sync::atomic::{AtomicI32, Ordering};

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static DROP_LOG: AtomicI32 = AtomicI32::new(0);
static CONSUMED_LOG: AtomicI32 = AtomicI32::new(0);

extern "C" fn neolang_track_drop(id: i64) {
    DROP_LOG.fetch_add(id as i32, Ordering::SeqCst);
}

extern "C" fn neolang_track_consumed(id: i64) {
    CONSUMED_LOG.fetch_add(id as i32, Ordering::SeqCst);
}

extern "C" fn neolang_append_digit(d: i64) {
    let curr = DROP_LOG.load(Ordering::SeqCst);
    DROP_LOG.store(curr * 10 + d as i32, Ordering::SeqCst);
}

fn compile_and_exec(src: &str) -> i64 {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        compiler.host_symbols.insert("neolang_track_drop".to_string(), neolang_track_drop as *const () as usize);
        compiler.host_symbols.insert("neolang_track_consumed".to_string(), neolang_track_consumed as *const () as usize);
        compiler.host_symbols.insert("neolang_append_digit".to_string(), neolang_append_digit as *const () as usize);

        let module = compiler.compile_program(decls);
        assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

        let entry = module.entry_point.expect("main found");
        let jit = JitEngine::new(&module.asm.code).expect("JIT engine allocation failed");
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        main_fn()
    }

    #[cfg(target_arch = "x86_64")]
    {
        let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        compiler.host_symbols.insert("neolang_track_drop".to_string(), neolang_track_drop as *const () as usize);
        compiler.host_symbols.insert("neolang_track_consumed".to_string(), neolang_track_consumed as *const () as usize);
        compiler.host_symbols.insert("neolang_append_digit".to_string(), neolang_append_digit as *const () as usize);

        let module = compiler.compile_program(decls);
        assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

        let entry = module.entry_point.expect("main found");
        let jit = JitEngine::new(&module.asm.code).expect("JIT engine allocation failed");
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        main_fn()
    }
}

#[test]
fn test_defer_lifo_execution() {
    let _lock = TEST_LOCK.lock().unwrap();
    DROP_LOG.store(0, Ordering::SeqCst);
    let src = r#"
fn run():
    defer neolang_append_digit(1)
    defer neolang_append_digit(2)
    defer neolang_append_digit(3)

fn main() -> i32:
    run()
    return 0
"#;
    compile_and_exec(src);
    assert_eq!(DROP_LOG.load(Ordering::SeqCst), 321);
}

#[test]
fn test_defer_early_return() {
    let _lock = TEST_LOCK.lock().unwrap();
    DROP_LOG.store(0, Ordering::SeqCst);
    let src = r#"
fn run(stop: bool) -> i32:
    defer neolang_append_digit(9)
    if stop:
        return 42
    defer neolang_append_digit(8)
    return 100

fn main() -> i32:
    ret = run(true)
    return ret
"#;
    let res = compile_and_exec(src);
    assert_eq!(res, 42);
    assert_eq!(DROP_LOG.load(Ordering::SeqCst), 9);
}

#[test]
fn test_defer_in_loop() {
    let _lock = TEST_LOCK.lock().unwrap();
    DROP_LOG.store(0, Ordering::SeqCst);
    let src = r#"
fn run():
    loop i in 1..4:
        defer neolang_append_digit(i)

fn main() -> i32:
    run()
    return 0
"#;
    compile_and_exec(src);
    assert_eq!(DROP_LOG.load(Ordering::SeqCst), 123);
}

#[test]
fn test_proto_drop_basic() {
    let _lock = TEST_LOCK.lock().unwrap();
    DROP_LOG.store(0, Ordering::SeqCst);
    let src = r#"
struct FileRes:
    id: i32

bind FileRes as Drop:
    drop = free_file

fn free_file(mut f: FileRes):
    neolang_track_drop(f.id)

fn scope_test():
    mut f = FileRes(id: 42)

fn main() -> i32:
    scope_test()
    return 0
"#;
    compile_and_exec(src);
    assert_eq!(DROP_LOG.load(Ordering::SeqCst), 42);
}

#[test]
fn test_proto_drop_unconditional_move() {
    let _lock = TEST_LOCK.lock().unwrap();
    DROP_LOG.store(0, Ordering::SeqCst);
    CONSUMED_LOG.store(0, Ordering::SeqCst);
    let src = r#"
struct FileRes:
    id: i32

bind FileRes as Drop:
    drop = free_file

fn free_file(mut f: FileRes):
    neolang_track_drop(f.id)

fn consume(own f: FileRes):
    neolang_track_consumed(f.id)

fn test_move():
    mut f = FileRes(id: 55)
    consume(f)

fn main() -> i32:
    test_move()
    return 0
"#;
    compile_and_exec(src);
    assert_eq!(CONSUMED_LOG.load(Ordering::SeqCst), 55);
    assert_eq!(DROP_LOG.load(Ordering::SeqCst), 0);
}

#[test]
fn test_proto_drop_conditional_move_taken() {
    let _lock = TEST_LOCK.lock().unwrap();
    DROP_LOG.store(0, Ordering::SeqCst);
    CONSUMED_LOG.store(0, Ordering::SeqCst);
    let src = r#"
struct FileRes:
    id: i32

bind FileRes as Drop:
    drop = free_file

fn free_file(mut f: FileRes):
    neolang_track_drop(f.id)

fn consume(own f: FileRes):
    neolang_track_consumed(f.id)

fn run_cond(take: bool):
    mut f = FileRes(id: 77)
    if take:
        consume(f)

fn main() -> i32:
    run_cond(true)
    return 0
"#;
    compile_and_exec(src);
    assert_eq!(CONSUMED_LOG.load(Ordering::SeqCst), 77);
    assert_eq!(DROP_LOG.load(Ordering::SeqCst), 0);
}

#[test]
fn test_proto_drop_conditional_move_not_taken() {
    let _lock = TEST_LOCK.lock().unwrap();
    DROP_LOG.store(0, Ordering::SeqCst);
    CONSUMED_LOG.store(0, Ordering::SeqCst);
    let src = r#"
struct FileRes:
    id: i32

bind FileRes as Drop:
    drop = free_file

fn free_file(mut f: FileRes):
    neolang_track_drop(f.id)

fn consume(own f: FileRes):
    neolang_track_consumed(f.id)

fn run_cond(take: bool):
    mut f = FileRes(id: 88)
    if take:
        consume(f)

fn main() -> i32:
    run_cond(false)
    return 0
"#;
    compile_and_exec(src);
    assert_eq!(CONSUMED_LOG.load(Ordering::SeqCst), 0);
    assert_eq!(DROP_LOG.load(Ordering::SeqCst), 88);
}

#[test]
fn test_proto_drop_reassignment_after_move() {
    let _lock = TEST_LOCK.lock().unwrap();
    DROP_LOG.store(0, Ordering::SeqCst);
    CONSUMED_LOG.store(0, Ordering::SeqCst);
    let src = r#"
struct FileRes:
    id: i32

bind FileRes as Drop:
    drop = free_file

fn free_file(mut f: FileRes):
    neolang_track_drop(f.id)

fn consume(own f: FileRes):
    neolang_track_consumed(f.id)

fn run_reassign():
    mut f = FileRes(id: 10)
    consume(f)
    f = FileRes(id: 20)

fn main() -> i32:
    run_reassign()
    return 0
"#;
    compile_and_exec(src);
    assert_eq!(CONSUMED_LOG.load(Ordering::SeqCst), 10);
    assert_eq!(DROP_LOG.load(Ordering::SeqCst), 20);
}

#[test]
fn test_use_of_conditionally_moved_value_rejected() {
    let src = r#"
struct FileRes:
    id: i32

bind FileRes as Drop:
    drop = free_file

fn free_file(mut f: FileRes):
    neolang_track_drop(f.id)

fn consume(own f: FileRes):
    neolang_track_consumed(f.id)

fn inspect(f: FileRes) -> i32:
    return f.id

fn run_invalid(take: bool) -> i32:
    mut f = FileRes(id: 99)
    if take:
        consume(f)
    return inspect(f)
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert!(!sema.errors.is_empty(), "Expected sema errors for conditionally moved value");
    assert!(
        sema.errors
            .iter()
            .any(|e| e.contains("Use of conditionally moved value: f")),
        "Expected conditionally moved error, got: {:?}",
        sema.errors
    );
}

#[test]
fn test_defer_and_drop_combined_lifo() {
    let _lock = TEST_LOCK.lock().unwrap();
    DROP_LOG.store(0, Ordering::SeqCst);
    let src = r#"
struct FileRes:
    id: i32

bind FileRes as Drop:
    drop = free_file

fn free_file(mut f: FileRes):
    neolang_append_digit(f.id)

fn run():
    mut f = FileRes(id: 1)
    defer neolang_append_digit(2)

fn main() -> i32:
    run()
    return 0
"#;
    compile_and_exec(src);
    assert_eq!(DROP_LOG.load(Ordering::SeqCst), 21);
}

#[test]
fn test_example_24_drop_and_defer() {
    let example_path = std::path::Path::new("examples/24_drop_and_defer.neo");
    let (module, sema, _arena, _src) = neolang::compiler::Compiler::compile_project_file(example_path)
        .expect("Failed to compile examples/24_drop_and_defer.neo");
    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    let jit = JitEngine::new(&module.asm.code).expect("JIT engine allocation failed");
    let main_fn: extern "C" fn() -> i64 = unsafe {
        std::mem::transmute((jit.exec_mem as *const u8).add(entry))
    };
    assert_eq!(main_fn(), 0);
}
