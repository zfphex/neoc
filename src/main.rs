use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use neolang::compiler::Compiler;
use neolang::disasm::{DisasmOptions, TargetArch};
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
                eprintln!("Usage: neolang build <file.neo> [-o out.exe] [-S] [--emit-asm[=out.s]]");
                return;
            }
            build_command(&args[1..]);
        }
        "asm" => {
            if args.len() < 2 {
                eprintln!("Usage: neolang asm <file.neo> [-o out.s] [--target x86_64|aarch64] [--fn name] [--bytes] [--no-comments] [--stats]");
                return;
            }
            asm_command(&args[1..]);
        }
        "run" => {
            if args.len() < 2 {
                eprintln!("Usage: neolang run <file.neo> [--asm]");
                return;
            }
            run_command(&args[1..]);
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
        "doc" => {
            let target = if args.len() > 1 {
                &args[1]
            } else {
                "docs"
            };
            doc_test_command(Path::new(target));
        }
        "help" | "--help" | "-h" => {
            print_help();
        }
        other => {
            if other.ends_with(".neo") {
                run_file(Path::new(other), false);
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
    println!("  build <file.neo> [-o out] [-S] [--emit-asm]   Compile source file to native executable or assembly");
    println!("  asm   <file.neo> [options]                    Output disassembled assembly for debugging / optimizing");
    println!("  run   <file.neo> [--asm]                      JIT compile and execute source file immediately");
    println!("  profile <file.neo> [options]                  Profile execution (summary, flamegraph, chrome-trace)");
    println!("  bench [path]                                  Benchmark parser throughput on .neo files");
    println!("  doc   [path]                                  Test compilation of code examples in documentation");
    println!("  lsp                                           Start Language Server Protocol (LSP) over stdio");
    println!("  help                                          Display this help information\n");
    println!("Assembly & Debug Options for 'build' and 'asm':");
    println!("  -S                              Compile to assembly file (.s) instead of binary");
    println!("  --emit-asm[=file.s]             Emit assembly file in addition to executable");
    println!("  --target <aarch64|x86_64>       Target architecture (inspect cross-platform assembly)");
    println!("  --fn <name>                     Filter assembly output to matching function symbol");
    println!("  --bytes, --hex                  Display address and raw hex instruction bytes");
    println!("  --no-comments                   Emit clean assembly without headers/comments");
    println!("  --stats                         Display compiler code size and instruction statistics");
}

fn build_command(args: &[String]) {
    let mut input_path = None;
    let mut output_path = None;
    let mut emit_asm_only = false;
    let mut emit_asm_file = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" => {
                if i + 1 < args.len() {
                    output_path = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "-S" => {
                emit_asm_only = true;
            }
            arg if arg.starts_with("--emit-asm") => {
                if let Some(eq_idx) = arg.find('=') {
                    emit_asm_file = Some(PathBuf::from(&arg[eq_idx + 1..]));
                } else if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    emit_asm_file = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                } else {
                    emit_asm_file = Some(PathBuf::new());
                }
            }
            other => {
                if input_path.is_none() && !other.starts_with('-') {
                    input_path = Some(Path::new(other));
                }
            }
        }
        i += 1;
    }

    let input_path = match input_path {
        Some(p) => p,
        None => {
            eprintln!("Error: No input .neo file specified for build command.");
            return;
        }
    };

    if emit_asm_only {
        let asm_out = output_path.unwrap_or_else(|| input_path.with_extension("s"));
        emit_asm_to_file(input_path, &asm_out, DisasmOptions::default());
        return;
    }

    let out = output_path.unwrap_or_else(|| {
        #[cfg(windows)]
        {
            input_path.with_extension("exe")
        }
        #[cfg(not(windows))]
        {
            input_path.with_extension("")
        }
    });

    build_file(input_path, &out);

    if let Some(asm_target) = emit_asm_file {
        let asm_out = if asm_target.as_os_str().is_empty() {
            input_path.with_extension("s")
        } else {
            asm_target
        };
        emit_asm_to_file(input_path, &asm_out, DisasmOptions::default());
    }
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
            PeEmitter::with_reflection(&module.asm.code, entry, &module.reflection_data).with_symbols(&module.symbols)
        } else {
            PeEmitter::new(&module.asm.code, entry).with_symbols(&module.symbols)
        };
        match pe.write_exe(output_path) {
            Ok(()) => println!("Built {}", output_path.display()),
            Err(e) => eprintln!("Error writing {}: {}", output_path.display(), e),
        }
    }

    #[cfg(target_os = "macos")]
    {
        let macho = if !module.reflection_data.is_empty() {
            neolang::macho::MachOEmitter::with_reflection(&module.asm.code, entry, &module.reflection_data).with_symbols(&module.symbols)
        } else {
            neolang::macho::MachOEmitter::new(&module.asm.code, entry).with_symbols(&module.symbols)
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

fn emit_asm_to_file(input_path: &Path, output_path: &Path, opts: DisasmOptions) {
    let (module, sema, _arena, src) = match Compiler::compile_project_file_for_target(input_path, false, opts.target) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error compiling {}: {}", input_path.display(), e);
            return;
        }
    };

    if !sema.errors.is_empty() {
        for err in &sema.errors {
            eprintln!("{}", err);
        }
        return;
    }

    let asm_text = neolang::disasm::disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&src), &opts);
    if let Err(e) = fs::write(output_path, asm_text) {
        eprintln!("Error writing assembly to {}: {}", output_path.display(), e);
    } else {
        println!("Emitted assembly: {}", output_path.display());
    }
}

fn asm_command(args: &[String]) {
    let mut input_path = None;
    let mut output_path = None;
    let mut target = TargetArch::host();
    let mut show_bytes = false;
    let mut no_comments = false;
    let mut filter_fn = None;
    let mut stats = false;
    let mut system_objdump = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" => {
                if i + 1 < args.len() {
                    output_path = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--bytes" | "--hex" => {
                show_bytes = true;
            }
            "--no-comments" => {
                no_comments = true;
            }
            "--stats" => {
                stats = true;
            }
            "--system-objdump" => {
                system_objdump = true;
            }
            "--target" => {
                if i + 1 < args.len() {
                    match args[i + 1].to_lowercase().as_str() {
                        "x86_64" | "x86-64" | "x64" => target = TargetArch::X86_64,
                        "aarch64" | "arm64" => target = TargetArch::AArch64,
                        other => eprintln!("Warning: Unknown target '{}', defaulting to {:?}", other, target),
                    }
                    i += 1;
                }
            }
            arg if arg.starts_with("--target=") => {
                let val = &arg[9..].to_lowercase();
                match val.as_str() {
                    "x86_64" | "x86-64" | "x64" => target = TargetArch::X86_64,
                    "aarch64" | "arm64" => target = TargetArch::AArch64,
                    other => eprintln!("Warning: Unknown target '{}', defaulting to {:?}", other, target),
                }
            }
            "--fn" => {
                if i + 1 < args.len() {
                    filter_fn = Some(args[i + 1].clone());
                    i += 1;
                }
            }
            arg if arg.starts_with("--fn=") => {
                filter_fn = Some(arg[5..].to_string());
            }
            other => {
                if input_path.is_none() && !other.starts_with('-') {
                    input_path = Some(Path::new(other));
                }
            }
        }
        i += 1;
    }

    let input_path = match input_path {
        Some(p) => p,
        None => {
            eprintln!("Error: No input .neo file specified for asm command.");
            return;
        }
    };

    if system_objdump {
        #[cfg(target_os = "macos")]
        {
            let temp_bin = std::env::temp_dir().join(format!("neolang_dump_{}", std::process::id()));
            build_file(input_path, &temp_bin);
            let mut cmd = std::process::Command::new("objdump");
            cmd.arg("-d");
            if let Some(ref f) = filter_fn {
                cmd.arg(format!("--dis-symname=_{}", f));
            }
            cmd.arg(&temp_bin);
            match cmd.output() {
                Ok(out) => {
                    print!("{}", String::from_utf8_lossy(&out.stdout));
                }
                Err(e) => eprintln!("Error invoking system objdump: {}", e),
            }
            let _ = fs::remove_file(&temp_bin);
            return;
        }
    }

    let (module, sema, _arena, src) = match Compiler::compile_project_file_for_target(input_path, false, target) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error compiling {}: {}", input_path.display(), e);
            return;
        }
    };

    if !sema.errors.is_empty() {
        for err in &sema.errors {
            eprintln!("{}", err);
        }
        return;
    }

    let opts = DisasmOptions {
        show_bytes,
        show_source: true,
        no_comments,
        filter_fn: filter_fn.clone(),
        target,
    };

    let asm_text = neolang::disasm::disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&src), &opts);

    if stats {
        println!("=== Compiler Optimization & Assembly Stats ===");
        println!("Target Architecture : {:?}", target);
        println!("Total Code Size     : {} bytes", module.asm.code.len());
        println!("Total Functions     : {}", module.symbols.len());
        println!("\nSymbol Breakdown:");
        for sym in &module.symbols {
            println!("  {:<32} {:>6} bytes  (offset: 0x{:06x})", sym.name, sym.size, sym.offset);
        }
        println!("==============================================\n");
    }

    if let Some(out_p) = output_path {
        if let Err(e) = fs::write(&out_p, asm_text) {
            eprintln!("Error writing assembly to {}: {}", out_p.display(), e);
        } else {
            println!("Emitted assembly: {}", out_p.display());
        }
    } else {
        print!("{}", asm_text);
    }
}

fn run_command(args: &[String]) {
    let mut file_idx = None;
    let mut print_asm = false;
    for (i, arg) in args.iter().enumerate() {
        if arg == "--asm" {
            print_asm = true;
        } else if file_idx.is_none() && !arg.starts_with('-') {
            file_idx = Some(i);
        }
    }

    let file_path = match file_idx {
        Some(idx) => Path::new(&args[idx]),
        None => {
            eprintln!("Usage: neolang run <file.neo> [--asm]");
            return;
        }
    };

    run_file(file_path, print_asm);
}

fn run_file(input_path: &Path, print_asm: bool) {
    let (module, sema, _arena, src) = match Compiler::compile_project_file(input_path) {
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

    if print_asm {
        let opts = DisasmOptions::default();
        let asm_text = neolang::disasm::disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&src), &opts);
        println!("=== JIT Assembly Listing ===");
        print!("{}", asm_text);
        println!("============================\n");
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

fn doc_test_command(target: &Path) {
    if !target.exists() {
        eprintln!("Documentation path does not exist: {}", target.display());
        return;
    }

    let mut html_files = Vec::new();
    collect_html_files(target, &mut html_files);
    html_files.sort();

    if html_files.is_empty() {
        println!("No .html files found in {}", target.display());
        return;
    }

    println!("Running doctests in {}...\n", target.display());
    let mut passed = 0;
    let mut failed = 0;
    let mut ignored = 0;

    let temp_file = std::env::temp_dir().join(format!("neolang_doctest_{}.neo", std::process::id()));

    for html_path in &html_files {
        let content = match fs::read_to_string(html_path) {
            Ok(c) => c,
            Err(_) => continue,
        };

        let snippets = extract_code_snippets(&content);
        for (idx, snippet) in snippets.into_iter().enumerate() {
            let display_name = format!("{} (snippet #{})", html_path.display(), idx + 1);

            if snippet.contains("# doc-ignore") || snippet.contains("# no-run") {
                ignored += 1;
                println!("test {} ... \x1b[33mignored\x1b[0m", display_name);
                continue;
            }

            let test_code = prepare_doctest_code(&snippet);
            if let Err(e) = fs::write(&temp_file, &test_code) {
                eprintln!("Error writing doctest file: {}", e);
                failed += 1;
                continue;
            }

            match Compiler::compile_project_file(&temp_file) {
                Ok((module, sema, _arena, _src)) => {
                    let mut all_errors = sema.errors.clone();
                    all_errors.extend(module.errors);
                    if all_errors.is_empty() {
                        passed += 1;
                        println!("test {} ... \x1b[32mok\x1b[0m", display_name);
                    } else {
                        failed += 1;
                        println!("test {} ... \x1b[31mFAILED\x1b[0m", display_name);
                        for err in &all_errors {
                            eprintln!("    {}", err);
                        }
                    }
                }
                Err(err) => {
                    failed += 1;
                    println!("test {} ... \x1b[31mFAILED\x1b[0m", display_name);
                    eprintln!("    {}", err);
                }
            }
        }
    }

    let _ = fs::remove_file(&temp_file);

    println!(
        "\nDoc-tests result: {}. {} passed; {} failed; {} ignored.\n",
        if failed == 0 { "\x1b[32mok\x1b[0m" } else { "\x1b[31mFAILED\x1b[0m" },
        passed, failed, ignored
    );

    if failed > 0 {
        std::process::exit(1);
    }
}

fn collect_html_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if dir.is_file() {
        if dir.extension().and_then(|s| s.to_str()) == Some("html") {
            out.push(dir.to_path_buf());
        }
        return;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_html_files(&path, out);
            } else if path.extension().and_then(|s| s.to_str()) == Some("html") {
                out.push(path);
            }
        }
    }
}

fn extract_code_snippets(html: &str) -> Vec<String> {
    let mut snippets = Vec::new();
    let marker = "<code class=\"language-neo\">";
    let end_marker = "</code>";

    let mut cursor = 0;
    while let Some(start_idx) = html[cursor..].find(marker) {
        let code_start = cursor + start_idx + marker.len();
        if let Some(end_idx) = html[code_start..].find(end_marker) {
            let raw_code = &html[code_start..code_start + end_idx];
            let cleaned = strip_html_tags(raw_code);
            if !cleaned.trim().is_empty() {
                snippets.push(cleaned);
            }
            cursor = code_start + end_idx + end_marker.len();
        } else {
            break;
        }
    }
    snippets
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '<' {
            let mut j = i + 1;
            let mut is_tag = false;
            if j < chars.len() && (chars[j] == '/' || chars[j] == '!' || chars[j].is_ascii_alphabetic()) {
                while j < chars.len() && chars[j] != '>' {
                    j += 1;
                }
                if j < chars.len() && chars[j] == '>' {
                    is_tag = true;
                    i = j + 1;
                }
            }
            if !is_tag {
                out.push(chars[i]);
                i += 1;
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }

    out.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

fn prepare_doctest_code(snippet: &str) -> String {
    let trimmed = snippet.trim();
    // Check if the snippet contains top-level declarations
    let starts_with_decl = trimmed.lines().any(|line| {
        let l = line.trim();
        l.starts_with("fn ") || l.starts_with("struct ") || l.starts_with("enum ") ||
        l.starts_with("flags ") || l.starts_with("table ") || l.starts_with("sys ") ||
        l.starts_with("view ") || l.starts_with("bind ") || l.starts_with("pipeline ") ||
        l.starts_with("use ")
    });

    if starts_with_decl {
        snippet.to_string()
    } else {
        let mut wrapped = String::from("fn main() -> i32:\n");
        for line in snippet.lines() {
            wrapped.push_str("    ");
            wrapped.push_str(line);
            wrapped.push('\n');
        }
        wrapped.push_str("    return 0\n");
        wrapped
    }
}
