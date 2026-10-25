use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parallel::ParallelPipeline;
use neolang::parser::Parser;
use neolang::pe::PeEmitter;
use neolang::sema::Sema;
use neolang::token::Tokens;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return;
    }

    match args[0].as_str() {
        "build" => {
            if args.len() < 2 {
                eprintln!("Usage: neolang build <file.neo> [-o out.exe]");
                return;
            }
            let input_path = Path::new(&args[1]);
            let output_path = if args.len() >= 4 && args[2] == "-o" {
                PathBuf::from(&args[3])
            } else {
                input_path.with_extension("exe")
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
    println!("  bench [path]                    Benchmark parser throughput on .neo files");
    println!("  help                            Display this help information");
}

fn build_file(input_path: &Path, output_path: &Path) {
    let src = match fs::read_to_string(input_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error reading {}: {}", input_path.display(), e);
            return;
        }
    };

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(&src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, &src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, &src, decls);
    if !sema.errors.is_empty() {
        for err in &sema.errors {
            eprintln!("Error: {}", err);
        }
        return;
    }

    let mut compiler = Compiler::new(&arena, &src, &sema);
    let module = compiler.compile_program(decls);
    let entry = module.entry_point.unwrap_or(0) as u32;

    let pe = PeEmitter::new(&module.asm.code, entry);
    match pe.write_exe(output_path) {
        Ok(()) => {
            println!("Built {}", output_path.display());
        }
        Err(e) => {
            eprintln!("Error writing {}: {}", output_path.display(), e);
        }
    }
}

fn run_file(input_path: &Path) {
    let src = match fs::read_to_string(input_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error reading {}: {}", input_path.display(), e);
            return;
        }
    };

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(&src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, &src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, &src, decls);
    if !sema.errors.is_empty() {
        for err in &sema.errors {
            eprintln!("Error: {}", err);
        }
        return;
    }

    let mut compiler = Compiler::new(&arena, &src, &sema);
    let module = compiler.compile_program(decls);

    if let Some(entry) = module.entry_point {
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

fn bench_target(target: &str) {
    let mut files = Vec::new();
    if Path::new(target).is_file() {
        files.push(PathBuf::from(target));
    } else if let Ok(entries) = fs::read_dir(target) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map_or(false, |ext| ext == "neo") {
                files.push(path);
            }
        }
    }

    let pipeline = ParallelPipeline::new();
    let start = Instant::now();
    let results = pipeline.parse_files(&files);
    let duration = start.elapsed();

    let total_tokens: usize = results.iter().map(|r| r.tokens.len()).sum();
    let total_exprs: usize = results.iter().map(|r| r.arena.exprs.len()).sum();
    let total_stmts: usize = results.iter().map(|r| r.arena.stmts.len()).sum();
    let total_decls: usize = results.iter().map(|r| r.arena.decls.len()).sum();

    let throughput_tokens = if duration.as_secs_f64() > 0.0 {
        (total_tokens as f64 / duration.as_secs_f64()) / 1_000_000.0
    } else {
        0.0
    };

    println!("Parsed {} files in {:?}", results.len(), duration);
    println!(
        "Total Tokens: {} ({:.2} Mtok/s), AST Nodes: (Exprs: {}, Stmts: {}, Decls: {})",
        total_tokens, throughput_tokens, total_exprs, total_stmts, total_decls
    );
}
