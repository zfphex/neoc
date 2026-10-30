use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::{Parser, ParserScratch};
use neolang::sema::Sema;
use neolang::token::Tokens;
use std::path::Path;
use std::time::Instant;

#[cfg(unix)]
#[repr(C)]
#[allow(dead_code)]
struct Timeval {
    tv_sec: i64,
    #[cfg(target_os = "macos")]
    tv_usec: i32,
    #[cfg(target_os = "macos")]
    _pad: i32,
    #[cfg(not(target_os = "macos"))]
    tv_usec: i64,
}

#[cfg(unix)]
#[repr(C)]
#[allow(dead_code)]
struct Rusage {
    ru_utime: Timeval,
    ru_stime: Timeval,
    ru_maxrss: i64,
    ru_ixrss: i64,
    ru_idrss: i64,
    ru_isrss: i64,
    ru_minflt: i64,
    ru_majflt: i64,
    ru_nswap: i64,
    ru_inblock: i64,
    ru_oublock: i64,
    ru_msgsnd: i64,
    ru_msgrcv: i64,
    ru_nsignals: i64,
    ru_nvcsw: i64,
    ru_nivcsw: i64,
}

#[cfg(unix)]
const RUSAGE_SELF: i32 = 0;

#[cfg(unix)]
unsafe extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}

#[cfg(unix)]
fn get_peak_rss_mb() -> f64 {
    unsafe {
        let mut rusage: Rusage = std::mem::zeroed();
        getrusage(RUSAGE_SELF, &mut rusage);
        #[cfg(target_os = "macos")]
        {
            rusage.ru_maxrss as f64 / (1024.0 * 1024.0)
        }
        #[cfg(not(target_os = "macos"))]
        {
            (rusage.ru_maxrss as f64 * 1024.0) / (1024.0 * 1024.0)
        }
    }
}

#[cfg(not(unix))]
fn get_peak_rss_mb() -> f64 {
    0.0
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let default_path = "benchmark_codebase/benchmark_2m.neo";
    let target_path_str = args.get(0).map(|s| s.as_str()).unwrap_or(default_path);
    let bench_path = Path::new(target_path_str);

    if !bench_path.exists() {
        println!(
            "Benchmark file {} not found. Generating...",
            bench_path.display()
        );
        let lines = neolang::bench_generator::generate_2m_benchmark(bench_path)
            .expect("Benchmark generation failed");
        println!("Generated {} lines.", lines);
    }

    let meta = std::fs::metadata(bench_path).expect("Failed to read metadata");
    let file_size_mb = meta.len() as f64 / (1024.0 * 1024.0);

    println!(
        "\n╔══════════════════════════════════════════════════════════════════════════════════╗"
    );
    println!(
        "║                    NEOLANG 2M-LINE BENCHMARK RUNNER TELEMETRY                    ║"
    );
    println!(
        "╠══════════════════════════════════════════════════════════════════════════════════╣"
    );
    println!("║ Source File: {:<67} ║", bench_path.display());
    println!(
        "║ File Size:   {:<6.2} MB ({:<12} bytes)                                   ║",
        file_size_mb,
        meta.len()
    );
    println!(
        "╚══════════════════════════════════════════════════════════════════════════════════╝\n"
    );

    let t_start = Instant::now();

    // Ingestion (Zero-Copy Mmap)
    let t_read_start = Instant::now();
    let mmap = neolang::mmap::MmapFile::open(bench_path).expect("Mmap file");
    let src = unsafe { mmap.as_str_unchecked() };
    let t_read = t_read_start.elapsed();

    // Lexing
    let mut tokens = Tokens::with_capacity(src.len() / 4);
    let t_lex_start = Instant::now();
    let mut lexer = Lexer::new(&src);
    lexer.lex(&mut tokens);
    let t_lex = t_lex_start.elapsed();
    let token_count = tokens.len();

    // Parsing
    let mut arena = AstArena::new();
    let parser_scratch = ParserScratch::new();
    let t_parse_start = Instant::now();
    let mut parser = Parser::new_with_scratch(&tokens, &src, parser_scratch).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);
    let t_parse = t_parse_start.elapsed();
    let _decl_count = decls.len as usize;

    // Sema 1
    let mut sema = Sema::new();
    let t_sema1_start = Instant::now();
    sema.register_signatures(&arena, &src, decls);
    let t_sema1 = t_sema1_start.elapsed();

    // Codegen
    let t_codegen_start = Instant::now();
    let mut compiler = Compiler::new(&mut arena, &src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    let t_codegen = t_codegen_start.elapsed();

    let total_time = t_start.elapsed();
    let peak_rss = get_peak_rss_mb();

    println!(
        "┌─────────────────────────────┬──────────────┬─────────────────────────────────────┐"
    );
    println!(
        "│ Compiler Phase              │ Duration     │ Throughput / Statistics             │"
    );
    println!(
        "├─────────────────────────────┼──────────────┼─────────────────────────────────────┤"
    );
    println!(
        "│ 0. File Read (I/O)          │ {:12.2?} │ {:8.2} MB/s                        │",
        t_read,
        file_size_mb / t_read.as_secs_f64()
    );
    println!(
        "│ 1. SWAR Lexer               │ {:12.2?} │ {:8.2} MB/s | {:6.2} M tokens/sec  │",
        t_lex,
        file_size_mb / t_lex.as_secs_f64(),
        token_count as f64 / (t_lex.as_secs_f64() * 1_000_000.0)
    );
    println!(
        "│ 2. Lazy AST Parser          │ {:12.2?} │ {:8.2} MB/s | {:6.2} M tokens/sec  │",
        t_parse,
        file_size_mb / t_parse.as_secs_f64(),
        token_count as f64 / (t_parse.as_secs_f64() * 1_000_000.0)
    );
    println!(
        "│ 3. Sema Pass 1 (Signatures) │ {:12.2?} │ {:6} structs | {:6} functions    │",
        t_sema1,
        sema.structs.len(),
        sema.functions.len()
    );
    println!(
        "│ 4/5. Codegen & JIT Assembly │ {:12.2?} │ {:8.2} MB machine code              │",
        t_codegen,
        module.asm.code.len() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "├─────────────────────────────┼──────────────┼─────────────────────────────────────┤"
    );
    println!(
        "│ Total Compilation Time      │ {:12.2?} │ Peak RSS: {:6.2} MB                 │",
        total_time, peak_rss
    );
    println!(
        "└─────────────────────────────┴──────────────┴─────────────────────────────────────┘"
    );

    if !module.errors.is_empty() {
        eprintln!("\nEncountered {} compilation errors:", module.errors.len());
        for (i, err) in module.errors.iter().take(10).enumerate() {
            eprintln!("  [{}] {}", i + 1, err);
        }
        std::process::exit(1);
    }

    let entry = module.entry_point.expect("main entry point found");
    let jit = JitEngine::new(&module.asm.code).expect("JIT Engine memory commit");
    let t_exec = Instant::now();
    let checksum = jit.exec_at_offset(entry);
    let exec_duration = t_exec.elapsed();

    println!("\n  ► JIT Execution Result: Checksum = {}", checksum);
    println!("  ► JIT Execution Time:   {:.2?}", exec_duration);
    println!("  ► Telemetry Status:     ALL CHECKS PASSED\n");
}
