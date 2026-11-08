use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use neolang::compiler::Compiler;
use neolang::jit::JitEngine;
use neolang::parallel::ParallelPipeline;
#[cfg(windows)]
use neolang::pe::PeEmitter;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return;
    }

    match args[0].as_str() {
        "build" => {
            if args.len() < 2 {
                eprintln!("Usage: neolang build <file.neo> [-o out]");
                return;
            }
            let input_path = Path::new(&args[1]);
            let output_path = if args.len() >= 4 && args[2] == "-o" {
                PathBuf::from(&args[3])
            } else {
                #[cfg(windows)]
                {
                    input_path.with_extension("exe")
                }
                #[cfg(not(windows))]
                {
                    input_path.with_extension("")
                }
            };
            build_file(input_path, &output_path);
        }
        "run" => {
            if args.len() < 2 {
                eprintln!("Usage: neolang run <file.neo>");
                return;
            }
            run_file(Path::new(&args[1]));
        }
        "bench" => {
            let target = if args.len() > 1 {
                &args[1]
            } else if fs::metadata("benchmark_codebase").is_ok() {
                "benchmark_codebase"
            } else {
                "examples"
            };
            bench_target(target);
        }
        "lsp" => {
            neolang::lsp::run_lsp_server();
        }
        "profile" => {
            if args.len() < 2 {
                eprintln!("Usage: neolang profile <file.neo> [--summary] [--chrome-trace trace.json] [--flamegraph flamegraph.svg]");
                return;
            }
            profile_command(&args[1..]);
        }
        "help" | "--help" | "-h" => {
            print_help();
        }
        other => {
            if other.ends_with(".neo") {
                run_file(Path::new(other));
            } else {
                eprintln!("Unknown command: {}", other);
                print_help();
            }
        }
    }
}

fn print_help() {
    println!("Usage: neolang <command> [options]\n");
    println!("Commands:");
    println!("  build <file.neo> [-o out.exe]   Compile source file to native executable");
    println!("  run   <file.neo>                JIT compile and execute source file immediately");
    println!("  profile <file.neo> [options]    Profile execution (summary, flamegraph, chrome-trace)");
    println!("  bench [path]                    Benchmark parser throughput on .neo files");
    println!("  lsp                             Start Language Server Protocol (LSP) over stdio");
    println!("  help                            Display this help information");
}

fn build_file(input_path: &Path, output_path: &Path) {
    let (module, sema, _arena, _src) = match Compiler::compile_project_file(input_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error compiling {}: {}", input_path.display(), e);
            return;
        }
    };

    if !sema.errors.is_empty() {
        for err in &sema.errors {
            if err.starts_with("\x1b[") || err.starts_with("error:") || err.starts_with("warning:") {
                eprintln!("{}", err);
            } else {
                eprintln!("\x1b[1;31merror\x1b[0m\x1b[1m: {}\x1b[0m", err);
            }
        }
        return;
    }

    let entry = module.entry_point.unwrap_or(0) as u32;

    #[cfg(windows)]
    {
        let pe = if !module.reflection_data.is_empty() {
            PeEmitter::with_reflection(&module.asm.code, entry, &module.reflection_data)
        } else {
            PeEmitter::new(&module.asm.code, entry)
        };
        match pe.write_exe(output_path) {
            Ok(()) => println!("Built {}", output_path.display()),
            Err(e) => eprintln!("Error writing {}: {}", output_path.display(), e),
        }
    }

    #[cfg(target_os = "macos")]
    {
        let macho = if !module.reflection_data.is_empty() {
            neolang::macho::MachOEmitter::with_reflection(&module.asm.code, entry, &module.reflection_data)
        } else {
            neolang::macho::MachOEmitter::new(&module.asm.code, entry)
        };
        match macho.write_exe(output_path) {
            Ok(()) => println!("Built {}", output_path.display()),
            Err(e) => eprintln!("Error writing {}: {}", output_path.display(), e),
        }
    }

    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = entry;
        eprintln!("Binary emission is not supported on this platform.");
    }
}

fn run_file(input_path: &Path) {
    let (module, sema, _arena, _src) = match Compiler::compile_project_file(input_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error compiling {}: {}", input_path.display(), e);
            return;
        }
    };

    if !sema.errors.is_empty() {
        for err in &sema.errors {
            if err.starts_with("\x1b[") || err.starts_with("error:") || err.starts_with("warning:") {
                eprintln!("{}", err);
            } else {
                eprintln!("\x1b[1;31merror\x1b[0m\x1b[1m: {}\x1b[0m", err);
            }
        }
        return;
    }

    if let Some(entry) = module.entry_point {
        if !module.reflection_data.is_empty() {
            neolang::runtime::neolang_set_reflection_data(module.reflection_data.as_ptr(), module.reflection_data.len());
        }
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let code = jit.exec_at_offset(entry);
            println!("Program exited with: {}", code);
        } else {
            eprintln!("Failed to allocate executable memory for JIT");
        }
    } else {
        eprintln!("No main function found in {}", input_path.display());
    }
}

fn profile_command(args: &[String]) {
    let mut file_idx = None;
    let mut trace_out = None;
    let mut flame_out = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chrome-trace" | "-t" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    trace_out = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                } else {
                    trace_out = Some(PathBuf::from("trace.json"));
                }
            }
            "--flamegraph" | "-f" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    flame_out = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                } else {
                    flame_out = Some(PathBuf::from("flamegraph.svg"));
                }
            }
            "--summary" => {}
            other => {
                if file_idx.is_none() && other.ends_with(".neo") {
                    file_idx = Some(i);
                } else if file_idx.is_none() && !other.starts_with('-') {
                    file_idx = Some(i);
                }
            }
        }
        i += 1;
    }

    let file_path = match file_idx {
        Some(idx) => Path::new(&args[idx]),
        None => {
            eprintln!("Error: No .neo input file specified for profile command.");
            return;
        }
    };

    let (module, sema, _arena, _src) = match Compiler::compile_project_file_with_profiling(file_path, true) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error compiling {}: {}", file_path.display(), e);
            return;
        }
    };

    if !sema.errors.is_empty() {
        for err in &sema.errors {
            eprintln!("{}", err);
        }
        return;
    }

    let entry = match module.entry_point {
        Some(e) => e,
        None => {
            eprintln!("No main function found in {}", file_path.display());
            return;
        }
    };

    if !module.reflection_data.is_empty() {
        neolang::runtime::neolang_set_reflection_data(module.reflection_data.as_ptr(), module.reflection_data.len());
    }

    let session_name = file_path.file_stem().and_then(|s| s.to_str()).unwrap_or("profile");
    neolang::profiler::start_session(session_name);

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let code = jit.exec_at_offset(entry);
        let report = neolang::profiler::stop_session();

        print!("{}", report.render_summary_table());

        if let Some(ref tp) = trace_out {
            let json = report.render_chrome_trace_json();
            if let Err(e) = fs::write(tp, json) {
                eprintln!("Error writing trace to {}: {}", tp.display(), e);
            } else {
                println!("[+] Chrome trace exported to: {}", tp.display());
            }
        }

        if let Some(ref fp) = flame_out {
            let svg = report.render_flamegraph_svg();
            if let Err(e) = fs::write(fp, svg) {
                eprintln!("Error writing flame graph to {}: {}", fp.display(), e);
            } else {
                println!("[+] Flame graph SVG exported to: {}", fp.display());
            }
        }

        println!("Program exited with: {}", code);
    } else {
        eprintln!("Failed to allocate executable memory for JIT");
    }
}

fn bench_target(target: &str) {
    let mut files = Vec::new();
    if Path::new(target).is_file() {
        files.push(PathBuf::from(target));
    } else if let Ok(entries) = fs::read_dir(target) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map_or(false, |ext| ext == "neo") {
                if path.file_name().map_or(false, |n| n == "benchmark_2m.neo") {
                    continue;
                }
                files.push(path);
            }
        }
        files.sort();
    }

    let pipeline = ParallelPipeline::new();

    // Cold run: first-pass disk ingestion + parse
    let start_cold = Instant::now();
    let results_cold = pipeline.parse_files(&files);
    let dur_cold = start_cold.elapsed();
    drop(results_cold);

    // Warm run: unified buffer cache resident pipeline throughput
    let start_warm = Instant::now();
    let results = pipeline.parse_files(&files);
    let dur_warm = start_warm.elapsed();

    let total_tokens: usize = results.iter().map(|r| r.tokens.len()).sum();
    let total_exprs: usize = results.iter().map(|r| r.arena.exprs.len()).sum();
    let total_stmts: usize = results.iter().map(|r| r.arena.stmts.len()).sum();
    let total_decls: usize = results.iter().map(|r| r.arena.decls.len()).sum();

    let mtok_cold = if dur_cold.as_secs_f64() > 0.0 {
        (total_tokens as f64 / dur_cold.as_secs_f64()) / 1_000_000.0
    } else {
        0.0
    };
    let mtok_warm = if dur_warm.as_secs_f64() > 0.0 {
        (total_tokens as f64 / dur_warm.as_secs_f64()) / 1_000_000.0
    } else {
        0.0
    };

    println!("Cold Run: Parsed {} files in {:?} ({:.2} Mtok/s)", results.len(), dur_cold, mtok_cold);
    println!("Warm Run: Parsed {} files in {:?} ({:.2} Mtok/s)", results.len(), dur_warm, mtok_warm);
    println!(
        "Total Tokens: {}, AST Nodes: (Exprs: {}, Stmts: {}, Decls: {})",
        total_tokens, total_exprs, total_stmts, total_decls
    );
}
