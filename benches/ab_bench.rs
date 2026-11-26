//! A/B Optimization & Workload Benchmark Runner (`ab_bench`).
//!
//! Compares `OptConfig` variants side-by-side on the 4 core runtime workloads
//! (`fib(22)`, `tak(15,10,5)`, `high_reg_pressure(10k)`, `polynomial(10k)`).

use neoc::config::{CompileOptions, OptConfig, RegAllocKind};
use neoc::driver::compile_source;
use neoc::link::jit::JitMemory;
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

fn main() {
    let workloads = [
        ("fib(22)", FIB_SRC),
        ("tak(15, 10, 5)", TAK_SRC),
        ("high_reg_pressure(10k)", REG_PRESSURE_SRC),
        ("polynomial(10k)", POLY_SRC),
    ];

    let presets = [
        ("none (baseline)", OptConfig::none()),
        ("default (LinearScan)", OptConfig::default()),
        (
            "default (ReverseSweep)",
            OptConfig {
                regalloc: RegAllocKind::ReverseSweep,
                ..OptConfig::default()
            },
        ),
        (
            "default -shrink_wrap",
            OptConfig {
                shrink_wrap: false,
                ..OptConfig::default()
            },
        ),
        (
            "default -tail_call",
            OptConfig {
                tail_call: false,
                ..OptConfig::default()
            },
        ),
    ];

    println!("=== neoc A/B Optimization Benchmark Suite ===");
    println!(
        "| {:<24} | {:<23} | {:>10} | {:>8} | {:>6} | {:>10} | {:>12} |",
        "Workload", "Preset", "Exec (µs)", "Code (B)", "Spills", "Comp (µs)", "Result"
    );
    println!(
        "|{:-<26}|{:-<25}|{:-<12}|{:-<10}|{:-<8}|{:-<12}|{:-<14}|",
        "", "", "", "", "", "", ""
    );

    for (wname, src) in workloads {
        for (pname, opt) in presets {
            let opts = CompileOptions {
                opt,
                ..CompileOptions::default()
            };

            // Measure compile time (median of 50 runs)
            let mut comp_times = Vec::with_capacity(50);
            let mut compiled = None;
            for _ in 0..50 {
                let t0 = Instant::now();
                let c = compile_source("bench.neo", src, opts).unwrap();
                comp_times.push(t0.elapsed().as_nanos());
                compiled = Some(c);
            }
            comp_times.sort_unstable();
            let comp_us = comp_times[comp_times.len() / 2] as f64 / 1000.0;

            let prog = compiled.unwrap();
            let jit = JitMemory::from_code(&prog.linked.code).unwrap();
            let entry = prog.linked.entry_offset.unwrap();

            // Warmup + measure exec time (median of 40 runs)
            let mut res = 0;
            for _ in 0..10 {
                res = black_box(jit.call_i32(entry));
            }
            let mut exec_times = Vec::with_capacity(40);
            for _ in 0..40 {
                let t0 = Instant::now();
                res = black_box(jit.call_i32(entry));
                exec_times.push(t0.elapsed().as_nanos());
            }
            exec_times.sort_unstable();
            let exec_us = exec_times[exec_times.len() / 2] as f64 / 1000.0;

            println!(
                "| {:<24} | {:<23} | {:>10.2} | {:>8} | {:>6} | {:>10.2} | {:>12} |",
                wname,
                pname,
                exec_us,
                prog.linked.code.len(),
                prog.total_spills,
                comp_us,
                res
            );
        }
        println!(
            "|{:-<26}|{:-<25}|{:-<12}|{:-<10}|{:-<8}|{:-<12}|{:-<14}|",
            "", "", "", "", "", "", ""
        );
    }
}
