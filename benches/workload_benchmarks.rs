use criterion::{black_box, criterion_group, criterion_main, Criterion};
use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::disasm::TargetArch;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;
use std::time::Duration;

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
    return high_reg_pressure(2000)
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
    return poly(2000)
"#;

fn compile_to_jit(src: &str) -> (JitEngine, usize) {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    let mut compiler = Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program_for_target(decls, TargetArch::host());
    assert!(
        compiler.errors.is_empty(),
        "Compiler errors: {:?}",
        compiler.errors
    );

    let entry = module.entry_point.expect("Expected entry point");
    let jit = JitEngine::new(&module.asm.code).expect("JIT engine failed");
    (jit, entry)
}

fn bench_workloads(c: &mut Criterion) {
    let mut group = c.benchmark_group("workloads");
    group.warm_up_time(Duration::from_millis(200));
    group.measurement_time(Duration::from_millis(600));
    group.sample_size(15);

    // 1. Recursive Fibonacci (call frame overhead & spills)
    let (fib_jit, fib_entry) = compile_to_jit(FIB_SRC);
    group.bench_function("jit_exec_fib_22", |b| {
        b.iter(|| {
            let res = fib_jit.exec_at_offset(fib_entry);
            black_box(res);
        });
    });

    // 2. Tak (deep 3-argument recursion)
    let (tak_jit, tak_entry) = compile_to_jit(TAK_SRC);
    group.bench_function("jit_exec_tak_15_10_5", |b| {
        b.iter(|| {
            let res = tak_jit.exec_at_offset(tak_entry);
            black_box(res);
        });
    });

    // 3. High Register Pressure (16 variables in loop)
    let (reg_jit, reg_entry) = compile_to_jit(REG_PRESSURE_SRC);
    group.bench_function("jit_exec_high_reg_pressure_2k", |b| {
        b.iter(|| {
            let res = reg_jit.exec_at_offset(reg_entry);
            black_box(res);
        });
    });

    // 4. Polynomial Math (subexpression staging & zero spills)
    let (poly_jit, poly_entry) = compile_to_jit(POLY_SRC);
    group.bench_function("jit_exec_polynomial_10k", |b| {
        b.iter(|| {
            let res = poly_jit.exec_at_offset(poly_entry);
            black_box(res);
        });
    });

    group.finish();
}

criterion_group!(benches, bench_workloads);
criterion_main!(benches);
