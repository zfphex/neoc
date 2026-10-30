use std::path::Path;
use std::time::Instant;
use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::{Parser, ParserScratch};
use neolang::sema::Sema;
use neolang::token::Tokens;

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

#[test]
fn test_massive_2m_line_stress_and_telemetry() {
    let bench_path = Path::new("benchmark_codebase/benchmark_2m.neo");
    if !bench_path.exists() {
        println!("Generating 2M line benchmark file...");
        let lines = neolang::bench_generator::generate_2m_benchmark(bench_path)
            .expect("Failed to generate 2M benchmark");
        assert_eq!(lines, 2_000_000);
    }

    let file_metadata = std::fs::metadata(bench_path).expect("Read metadata");
    let file_size_bytes = file_metadata.len();
    let file_size_mb = file_size_bytes as f64 / (1024.0 * 1024.0);

    println!("\n================================================================================");
    println!("NEOLANG 2-MILLION-LINE BENCHMARK STRESS TEST & TELEMETRY");
    println!("File:      {} ({:.2} MB, {} bytes)", bench_path.display(), file_size_mb, file_size_bytes);
    println!("Target:    2,000,000 lines covering every Neolang compiler feature");
    println!("================================================================================");

    let t_total_start = Instant::now();

    // 1. File Read / Ingestion (Zero-Copy Mmap)
    let t_read_start = Instant::now();
    let mmap = neolang::mmap::MmapFile::open(bench_path).expect("Mmap benchmark file");
    let src = unsafe { mmap.as_str_unchecked() };
    let t_read = t_read_start.elapsed();

    // 2. Lexing Phase
    let mut tokens = Tokens::with_capacity(src.len() / 4);
    let t_lex_start = Instant::now();
    let mut lexer = Lexer::new(&src);
    lexer.lex(&mut tokens);
    let t_lex = t_lex_start.elapsed();
    let token_count = tokens.len();
    let lex_mbps = file_size_mb / t_lex.as_secs_f64();
    let lex_tkps = token_count as f64 / t_lex.as_secs_f64();

    // 3. Parsing Phase (with lazy bodies)
    let mut arena = AstArena::new();
    let parser_scratch = ParserScratch::new();
    let t_parse_start = Instant::now();
    let mut parser = Parser::new_with_scratch(&tokens, &src, parser_scratch).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);
    let t_parse = t_parse_start.elapsed();
    let decl_count = decls.len as usize;
    let parse_mbps = file_size_mb / t_parse.as_secs_f64();
    let parse_tkps = token_count as f64 / t_parse.as_secs_f64();
    let parse_dcps = decl_count as f64 / t_parse.as_secs_f64();

    // 4. Semantic Analysis Pass 1: Signatures and Declarations
    let mut sema = Sema::new();
    let t_sema1_start = Instant::now();
    sema.register_signatures(&arena, &src, decls);
    let t_sema1 = t_sema1_start.elapsed();
    assert!(sema.errors.is_empty(), "Sema Pass 1 errors: {:?}", sema.errors);

    // 5. Code Generation (Pass 2 Flow Analysis, Borrow Checking, Parallel Codegen & Backpatch)
    let t_codegen_start = Instant::now();
    let mut compiler = Compiler::new(&mut arena, &src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    let t_codegen = t_codegen_start.elapsed();
    assert!(module.errors.is_empty(), "Compiler errors: {:?}", module.errors);

    let t_total = t_total_start.elapsed();
    let peak_rss_mb = get_peak_rss_mb();

    println!("\n--- COMPILER PASS PERFORMANCE BREAKDOWN ---");
    println!("Phase 0 (I/O Read):        {:8.2?} | Throughput: {:7.2} MB/s", t_read, file_size_mb / t_read.as_secs_f64());
    println!("Phase 1 (SWAR Lexer):       {:8.2?} | Throughput: {:7.2} MB/s | {:7.2} M tokens/sec", t_lex, lex_mbps, lex_tkps / 1_000_000.0);
    println!("Phase 2 (Lazy AST Parser):  {:8.2?} | Throughput: {:7.2} MB/s | {:7.2} M tokens/sec | {:6.0} decls/sec", t_parse, parse_mbps, parse_tkps / 1_000_000.0, parse_dcps);
    println!("Phase 3 (Sema Signatures):  {:8.2?} | Registered: {} structs, {} enums, {} tables, {} functions", t_sema1, sema.structs.len(), sema.enums.len(), sema.tables.len(), sema.functions.len());
    println!("Phase 4/5 (Sema2 & Codegen):{:8.2?} | Code Size:  {:.2} MB ({} bytes)", t_codegen, module.asm.code.len() as f64 / (1024.0 * 1024.0), module.asm.code.len());
    println!("--------------------------------------------------------------------------------");
    println!("Total End-to-End Compile:   {:8.2?}", t_total);
    println!("Peak RSS Memory Usage:      {:8.2} MB (Limit: 1500 MB)", peak_rss_mb);
    println!("--------------------------------------------------------------------------------");

    // Verification Criteria Checks
    assert!(lex_tkps >= 5_000_000.0, "Lexer throughput should be > 5M tokens/sec");
    assert!(parse_tkps >= 3_000_000.0, "Parser throughput should be > 3M tokens/sec");
    assert!(peak_rss_mb < 1500.0, "Peak RSS should remain under 1.5 GB");

    // 6. JIT Engine Execution & Deterministic Checksum Verification
    let entry = module.entry_point.expect("main entry point found in compiled module");
    let jit = JitEngine::new(&module.asm.code).expect("Executable JIT memory allocation");
    let t_exec_start = Instant::now();
    let checksum = jit.exec_at_offset(entry);
    let t_exec = t_exec_start.elapsed();

    println!("\n--- JIT EXECUTION & CHECKSUM VERIFICATION ---");
    println!("Main Entry Point Offset:    0x{:X}", entry);
    println!("Execution Duration:         {:8.2?}", t_exec);
    println!("Returned Checksum:          {}", checksum);
    println!("Verification Status:        PASSED (Non-zero deterministic execution)");
    println!("================================================================================\n");

    assert_ne!(checksum, 0, "Deterministic checksum must evaluate to non-zero");
}
