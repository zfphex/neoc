use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::disasm::TargetArch;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;

fn run_workload(src: &str) -> (i64, Vec<String>) {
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

    let mut compiler = Compiler::new(&mut arena, src, &sema).with_asm_recording(false);
    let module = compiler.compile_program_for_target(decls, TargetArch::host());
    if !compiler.errors.is_empty() {
        return (0, compiler.errors);
    }
    let entry = module.entry_point.expect("Expected entry point");
    let jit = JitEngine::new(&module.asm.code).expect("JIT engine failed");
    (jit.exec_at_offset(entry), Vec::new())
}

#[test]
fn test_recursive_fibonacci() {
    let src = r#"
fn fib(n: i32) -> i32:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

fn main() -> i32:
    return fib(10)
"#;
    let (res, errors) = run_workload(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(res, 55);
}

#[test]
fn test_recursive_tak() {
    let src = r#"
fn tak(x: i32, y: i32, z: i32) -> i32:
    if y < x:
        return tak(tak(x - 1, y, z), tak(y - 1, z, x), tak(z - 1, x, y))
    return z

fn main() -> i32:
    return tak(12, 8, 4)
"#;
    let (res, errors) = run_workload(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_eq!(res, 5); // tak(12, 8, 4) == 5
}

#[test]
fn test_high_reg_pressure_kernel() {
    let src = r#"
fn high_reg_pressure(iterations: i32) -> i32:
    mut a: i32 = 1
    mut b: i32 = 2
    mut c: i32 = 3
    mut d: i32 = 4
    mut e: i32 = 5
    mut f: i32 = 6
    mut g: i32 = 7
    mut h: i32 = 8
    mut i: i32 = 9
    mut j: i32 = 10
    mut k: i32 = 11
    mut l: i32 = 12
    mut m: i32 = 13
    mut n: i32 = 14
    mut o: i32 = 15
    mut p: i32 = 16
    mut iter: i32 = 0
    loop iter < iterations:
        a = (a + b) ^ c
        b = (b + c) ^ d
        c = (c + d) ^ e
        d = (d + e) ^ f
        e = (e + f) ^ g
        f = (f + g) ^ h
        g = (g + h) ^ i
        h = (h + i) ^ j
        i = (i + j) ^ k
        j = (j + k) ^ l
        k = (k + l) ^ m
        l = (l + m) ^ n
        m = (m + n) ^ o
        n = (n + o) ^ p
        o = (o + p) ^ a
        p = (p + a) ^ b
        iter += 1
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p

fn main() -> i32:
    return high_reg_pressure(100000)
"#;
    let (res, errors) = run_workload(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    assert_ne!(res, 0);
}

#[test]
fn test_deep_expression_polynomial() {
    let src = r#"
fn poly(x: i32, y: i32) -> i32:
    return (x + 1) * (x + 2) + (y + 3) * (y + 4) - (x - y) * (x + y) + (x * y + 5) * (x + y + 6)

fn main() -> i32:
    return poly(3, 4)
"#;
    let (res, errors) = run_workload(src);
    assert!(errors.is_empty(), "Errors: {:?}", errors);
    // (4)*5 + (7)*8 - (-1)*7 + (12+5)*(13)
    // = 20 + 56 - (-7) + 17*13
    // = 76 + 7 + 221 = 304
    assert_eq!(res, 304);
}

#[test]
fn test_inspect_high_reg_pressure_disasm() {
    let src = r#"
fn high_reg_pressure(iterations: i32) -> i32:
    mut a: i32 = 1
    mut b: i32 = 2
    mut c: i32 = 3
    mut d: i32 = 4
    mut e: i32 = 5
    mut f: i32 = 6
    mut g: i32 = 7
    mut h: i32 = 8
    mut i: i32 = 9
    mut j: i32 = 10
    mut k: i32 = 11
    mut l: i32 = 12
    mut m: i32 = 13
    mut n: i32 = 14
    mut o: i32 = 15
    mut p: i32 = 16
    mut iter: i32 = 0
    loop iter < iterations:
        a = (a + b) ^ c
        b = (b + c) ^ d
        c = (c + d) ^ e
        d = (d + e) ^ f
        e = (e + f) ^ g
        f = (f + g) ^ h
        g = (g + h) ^ i
        h = (h + i) ^ j
        i = (i + j) ^ k
        j = (j + k) ^ l
        k = (k + l) ^ m
        l = (l + m) ^ n
        m = (m + n) ^ o
        n = (n + o) ^ p
        o = (o + p) ^ a
        p = (p + a) ^ b
        iter += 1
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema).with_asm_recording(false);
    let module = compiler.compile_program_for_target(decls, TargetArch::AArch64);

    let opts = neolang::disasm::DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("high_reg_pressure".to_string()),
        target: TargetArch::AArch64,
    };
    let asm = neolang::disasm::disassemble_module(&module, Some(&sema), None, Some(src), &opts);
    println!("ASM:\n{}", asm);
    let ldr_count = asm.lines().filter(|l| l.contains("ldr")).count();
    let str_count = asm.lines().filter(|l| l.contains("str")).count();
    println!("Baseline AArch64 high_reg_pressure: ldr={}, str={}, code_size={}", ldr_count, str_count, module.asm.code.len());
}

#[test]
fn test_micro_single_statement() {
    let src = r#"
fn test_single() -> i32:
    mut a: i32 = 1
    mut b: i32 = 2
    mut c: i32 = 3
    mut d: i32 = 4
    mut e: i32 = 5
    mut f: i32 = 6
    mut g: i32 = 7
    mut h: i32 = 8
    mut i: i32 = 9
    mut j: i32 = 10
    mut k: i32 = 11
    mut l: i32 = 12
    mut m: i32 = 13
    mut n: i32 = 14
    mut o: i32 = 15
    mut p: i32 = 16
    mut iter: i32 = 0
    a = (a + b) ^ c
    b = (b + c) ^ d
    c = (c + d) ^ e
    d = (d + e) ^ f
    e = (e + f) ^ g
    f = (f + g) ^ h
    g = (g + h) ^ i
    h = (h + i) ^ j
    i = (i + j) ^ k
    j = (j + k) ^ l
    k = (k + l) ^ m
    l = (l + m) ^ n
    m = (m + n) ^ o
    n = (n + o) ^ p
    o = (o + p) ^ a
    p = (p + a) ^ b
    iter += 1
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p

fn main() -> i32:
    return test_single()
"#;
    let mut tokens = Tokens::new();
    Lexer::new(src).lex(&mut tokens);
    let mut arena = AstArena::new();
    let decls = Parser::new(&tokens, src).parse_program(&mut arena);
    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);

    let m_b = Compiler::new(&mut arena, src, &sema).with_regalloc_mode(neolang::compiler_arm64::RegAllocMode::Baseline).compile_program_for_target(decls, TargetArch::AArch64);
    let j_b = JitEngine::new(&m_b.asm.code).unwrap();
    let r_b = j_b.exec_at_offset(m_b.entry_point.unwrap());

    let m_2 = Compiler::new(&mut arena, src, &sema).with_regalloc_mode(neolang::compiler_arm64::RegAllocMode::Arch2MicroIR).compile_program_for_target(decls, TargetArch::AArch64);
    let j_2 = JitEngine::new(&m_2.asm.code).unwrap();
    let r_2 = j_2.exec_at_offset(m_2.entry_point.unwrap());
    assert_eq!(r_b, r_2);

    println!("Single stmt: base={}, arch2={}", r_b, r_2);
    if r_b != r_2 {
        let opts = neolang::disasm::DisasmOptions {
            show_bytes: false,
            show_source: false,
            no_comments: false,
            filter_fn: Some("test_single".to_string()),
            target: TargetArch::AArch64,
        };
        let asm_b = neolang::disasm::disassemble_module(&m_b, Some(&sema), None, Some(src), &opts);
        let asm_2 = neolang::disasm::disassemble_module(&m_2, Some(&sema), None, Some(src), &opts);
        println!("BASELINE ASM:\n{}", asm_b);
        println!("ARCH2 ASM:\n{}", asm_2);
    }
    assert_eq!(r_b, r_2);
}

#[test]
fn test_debug_early_return() {
    let src = r#"
proto Scope:
    exit: fn(mut self)

struct EarlyContext:
    depth: i32

bind EarlyContext as Scope:
    exit = pop

fn row(mut ctx: EarlyContext) -> i32:
    ctx.depth += 1
    return 1

fn pop(mut ctx: EarlyContext):
    ctx.depth -= 1

fn helper(mut ctx: EarlyContext) -> i32:
    with ctx.row():
        if ctx.depth == 1:
            return 77
    return 0

fn main() -> i32:
    mut ctx = EarlyContext(depth: 0)
    res = helper(ctx)
    if res != 77:
        return 1
    if ctx.depth != 0:
        return 2
    return 500
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);

    let m_b = Compiler::new(&mut arena, src, &sema).with_regalloc_mode(neolang::compiler_arm64::RegAllocMode::Baseline).compile_program_for_target(decls, TargetArch::AArch64);
    let opts = neolang::disasm::DisasmOptions {
        show_bytes: true,
        show_source: false,
        no_comments: false,
        filter_fn: None,
        target: TargetArch::AArch64,
    };
    println!("DISASM:\n{}", neolang::disasm::disassemble_module(&m_b, Some(&sema), None, Some(src), &opts));
    let j_b = JitEngine::new(&m_b.asm.code).unwrap();
    let r_b = j_b.exec_at_offset(m_b.entry_point.unwrap());
    println!("Baseline early_return: {}", r_b);

    let m_3 = Compiler::new(&mut arena, src, &sema).with_regalloc_mode(neolang::compiler_arm64::RegAllocMode::Arch3DeathCounters).compile_program_for_target(decls, TargetArch::AArch64);
    println!("m_b len: {}, m_3 len: {}", m_b.asm.code.len(), m_3.asm.code.len());
    if m_b.asm.code != m_3.asm.code {
        println!("Code differs!");
        for i in 0..m_b.asm.code.len().min(m_3.asm.code.len()) {
            if m_b.asm.code[i] != m_3.asm.code[i] {
                println!("First diff at byte {}: base=0x{:02x}, arch3=0x{:02x}", i, m_b.asm.code[i], m_3.asm.code[i]);
                break;
            }
        }
    } else {
        println!("Code is identical!");
    }

    let j_3 = JitEngine::new(&m_3.asm.code).unwrap();
    let r_3 = j_3.exec_at_offset(m_3.entry_point.unwrap());
    println!("Arch 3 early_return: {}", r_3);
}

#[test]
fn test_loop_exec_1000_times() {
    let src = r#"
fn high_reg_pressure(iterations: i32) -> i32:
    mut a: i32 = 1
    mut b: i32 = 2
    mut c: i32 = 3
    mut d: i32 = 4
    mut e: i32 = 5
    mut f: i32 = 6
    mut g: i32 = 7
    mut h: i32 = 8
    mut i: i32 = 9
    mut j: i32 = 10
    mut k: i32 = 11
    mut l: i32 = 12
    mut m: i32 = 13
    mut n: i32 = 14
    mut o: i32 = 15
    mut p: i32 = 16
    mut iter: i32 = 0
    loop iter < iterations:
        a = (a + b) ^ c
        b = (b + c) ^ d
        c = (c + d) ^ e
        d = (d + e) ^ f
        e = (e + f) ^ g
        f = (f + g) ^ h
        g = (g + h) ^ i
        h = (h + i) ^ j
        i = (i + j) ^ k
        j = (j + k) ^ l
        k = (k + l) ^ m
        l = (l + m) ^ n
        m = (m + n) ^ o
        n = (n + o) ^ p
        o = (o + p) ^ a
        p = (p + a) ^ b
        iter += 1
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p

fn main() -> i32:
    return high_reg_pressure(100000)
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program_for_target(decls, TargetArch::host());
    let entry = module.entry_point.expect("Expected entry point");
    let jit = JitEngine::new(&module.asm.code).expect("JIT engine failed");

    println!("Starting 1000 executions of high_reg_pressure(100000)...");
    for i in 0..1000 {
        let res = jit.exec_at_offset(entry);
        if i == 0 {
            println!("First run result: {}", res);
        }
    }
    println!("Completed 1000 executions!");
}

#[test]
fn test_debug_bench_call() {
    let src = r#"
fn high_reg_pressure(iterations: i32) -> i32:
    mut a: i32 = 1
    mut b: i32 = 2
    mut c: i32 = 3
    mut d: i32 = 4
    mut e: i32 = 5
    mut f: i32 = 6
    mut g: i32 = 7
    mut h: i32 = 8
    mut i: i32 = 9
    mut j: i32 = 10
    mut k: i32 = 11
    mut l: i32 = 12
    mut m: i32 = 13
    mut n: i32 = 14
    mut o: i32 = 15
    mut p: i32 = 16
    mut iter: i32 = 0
    loop iter < iterations:
        a = (a + b) ^ c
        b = (b + c) ^ d
        c = (c + d) ^ e
        d = (d + e) ^ f
        e = (e + f) ^ g
        f = (f + g) ^ h
        g = (g + h) ^ i
        h = (h + i) ^ j
        i = (i + j) ^ k
        j = (j + k) ^ l
        k = (k + l) ^ m
        l = (l + m) ^ n
        m = (m + n) ^ o
        n = (n + o) ^ p
        o = (o + p) ^ a
        p = (p + a) ^ b
        iter += 1
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p

fn main() -> i32:
    return high_reg_pressure(100000)
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema).with_asm_recording(true);
    let module = compiler.compile_program_for_target(decls, TargetArch::host());
    let opts = neolang::disasm::DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("main".to_string()),
        target: TargetArch::AArch64,
    };
    let asm = neolang::disasm::disassemble_module(&module, Some(&sema), None, Some(src), &opts);
    println!("DISASM MAIN:\n{}", asm);
    let entry = module.entry_point.expect("Expected entry point");
    let jit = JitEngine::new(&module.asm.code).expect("JIT engine failed");
    let res = jit.exec_at_offset(entry);
    println!("DEBUG res = {}", res);
}
