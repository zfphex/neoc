use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::disasm::{disassemble_module, DisasmOptions, TargetArch};
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;
use std::hint::black_box;
use std::time::Instant;

const FIB_SRC: &str = r#"
fn fib(n: i32) -> i32:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

fn main() -> i32:
    return fib(22)
"#;

const TAK_SRC: &str = r#"
fn tak(x: i32, y: i32, z: i32) -> i32:
    if y < x:
        return tak(tak(x - 1, y, z), tak(y - 1, z, x), tak(z - 1, x, y))
    return z

fn main() -> i32:
    return tak(15, 10, 5)
"#;

const REG_PRESSURE_SRC: &str = r#"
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
    return high_reg_pressure(10000)
"#;

const POLY_SRC: &str = r#"
fn poly(iterations: i32) -> i32:
    mut sum: i32 = 0
    mut i: i32 = 0
    loop i < iterations:
        x = i & 15
        y = (i >> 2) & 15
        val = (x + 1) * (x + 2) + (y + 3) * (y + 4) - (x - y) * (x + y) + (x * y + 5) * (x + y + 6)
        sum += val & 255
        i += 1
    return sum

fn main() -> i32:
    return poly(10000)
"#;

fn compile_benchmark(src: &str, name: &str, mode: neolang::compiler_arm64::RegAllocMode) -> (JitEngine, usize, usize, usize, usize) {
    let t0 = Instant::now();
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Sema errors in {}: {:?}", name, sema.errors);

    let mut compiler = Compiler::new(&mut arena, src, &sema)
        .with_asm_recording(true)
        .with_regalloc_mode(mode);
    let module = compiler.compile_program_for_target(decls, TargetArch::AArch64);
    let compile_time_ns = t0.elapsed().as_nanos() as usize;
    assert!(compiler.errors.is_empty(), "Compiler errors in {}: {:?}", name, compiler.errors);

    let opts = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: None,
        target: TargetArch::AArch64,
    };
    let asm = disassemble_module(&module, Some(&sema), None, Some(src), &opts);
    let ldur_count = asm.lines().filter(|l| l.contains("ldur") || l.contains("ldr ")).count();
    let stur_count = asm.lines().filter(|l| l.contains("stur") || l.contains("str ")).count();

    let entry = module.entry_point.expect("Expected entry point");
    let code_len = module.asm.code.len();
    let jit = JitEngine::new(&module.asm.code).expect("JIT engine failed");
    (jit, entry, code_len, ldur_count + stur_count, compile_time_ns)
}

fn bench_workload_mode(name: &str, src: &str, iters: usize, mode_name: &str, mode: neolang::compiler_arm64::RegAllocMode) {
    let (jit, entry, code_len, spills, compile_ns) = compile_benchmark(src, name, mode);
    // Warmup 5 runs
    for _ in 0..5 {
        black_box(jit.exec_at_offset(entry));
    }

    let start = Instant::now();
    let mut last_res = 0;
    for _ in 0..iters {
        last_res = black_box(jit.exec_at_offset(entry));
    }
    let elapsed = start.elapsed();
    let avg_us = (elapsed.as_nanos() as f64) / (iters as f64) / 1000.0;

    println!(
        "| {:<24} | {:<18} | {:>10.2} µs | {:>9} B | {:>10} | {:>10.2} µs | res: {:>10} |",
        name, mode_name, avg_us, code_len, spills, (compile_ns as f64) / 1000.0, last_res
    );
}

fn main() {
    println!("=== Neolang ARM64 Architecture Comparison Suite ===");
    println!("| Workload                 | Strategy           | Execution Time | Code Size | Spills/Mem | Compile Time | Result     |");
    println!("|--------------------------|--------------------|----------------|-----------|------------|--------------|------------|");

    for &(name, src, iters) in &[
        ("fib(22) [call frames]", FIB_SRC, 50),
        ("tak(15, 10, 5) [recursion]", TAK_SRC, 200),
        ("high_reg_pressure(10k)", REG_PRESSURE_SRC, 200),
        ("polynomial(10k) [math]", POLY_SRC, 200),
    ] {
        bench_workload_mode(name, src, iters, "Baseline (6 regs)", neolang::compiler_arm64::RegAllocMode::Baseline);
        bench_workload_mode(name, src, iters, "Arch 3 (DeathCnt)", neolang::compiler_arm64::RegAllocMode::Arch3DeathCounters);
        bench_workload_mode(name, src, iters, "Arch 2 (Micro-IR)", neolang::compiler_arm64::RegAllocMode::Arch2MicroIR);
        bench_workload_mode(name, src, iters, "Adaptive (Hybrid)", neolang::compiler_arm64::RegAllocMode::Adaptive);
        println!("|--------------------------|--------------------|----------------|-----------|------------|--------------|------------|");
    }
    println!("==================================================");
}
