//! CLI entry point for `neoc` (`run`, `build`, `check`, `lsp`, `--opt=...`, `--profile=...`, `--target=...`).

use neoc::config::{CompileOptions, CompileProfile, TargetArch};
use neoc::driver::compile_file;
use neoc::link::{emit_macho_64, emit_pe_64, jit::JitMemory};
use neoc::lsp::LspServer;
use std::env;
use std::fs;
use std::path::Path;
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "Usage: neoc <run|build|check|lsp> [file.neo] [--opt=FLAGS] [--profile=sandbox|native] [--target=aarch64|x86_64] [-o OUT]"
        );
        process::exit(1);
    }

    let cmd = args[0].as_str();
    if cmd == "lsp" {
        if let Err(e) = LspServer::new().run() {
            eprintln!("[neoc-lsp] fatal error: {e}");
            process::exit(1);
        }
        return;
    }
    let mut file_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut opts = CompileOptions::default();

    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some(flags) = a.strip_prefix("--opt=") {
            if let Err(e) = opts.opt.apply_flags(flags) {
                eprintln!("error: {e}");
                process::exit(1);
            }
        } else if let Some(prof) = a.strip_prefix("--profile=") {
            opts.profile = match prof {
                "sandbox" => CompileProfile::Sandbox,
                "native" => CompileProfile::Native,
                other => {
                    eprintln!("error: unknown profile `{other}`");
                    process::exit(1);
                }
            };
        } else if let Some(tgt) = a.strip_prefix("--target=") {
            opts.target = match tgt {
                "aarch64" | "arm64" => TargetArch::AArch64,
                "x86_64" | "x64" => TargetArch::X86_64,
                other => {
                    eprintln!("error: unknown target `{other}`");
                    process::exit(1);
                }
            };
        } else if a == "-o" && i + 1 < args.len() {
            i += 1;
            out_path = Some(args[i].clone());
        } else if file_path.is_none() {
            file_path = Some(a.to_string());
        }
        i += 1;
    }

    let path = file_path.unwrap_or_else(|| {
        eprintln!("error: missing input `.neo` file");
        process::exit(1);
    });

    let prog = match compile_file(Path::new(&path), opts) {
        Ok(p) => p,
        Err(diags) => {
            for d in diags.items() {
                eprintln!("{:?}", d);
            }
            process::exit(1);
        }
    };

    match cmd {
        "check" => {
            println!(
                "ok: {} structs/types, {} fns, {} bytes",
                prog.index.types.len(),
                prog.index.fns.len(),
                prog.linked.code.len()
            );
        }
        "run" => {
            let entry = prog.linked.entry_offset.unwrap_or_else(|| {
                eprintln!("error: no `fn main` found");
                process::exit(1);
            });
            let jit = JitMemory::from_code(&prog.linked.code).unwrap_or_else(|e| {
                eprintln!("jit error: {e}");
                process::exit(1);
            });
            let code = jit.call_i32(entry);
            process::exit(code);
        }
        "build" => {
            let out_file = out_path.unwrap_or_else(|| {
                let stem = Path::new(&path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("out");
                match opts.target {
                    TargetArch::AArch64 => format!("{stem}.macho"),
                    TargetArch::X86_64 => format!("{stem}.exe"),
                }
            });
            let bin = match opts.target {
                TargetArch::AArch64 => emit_macho_64(&prog.linked),
                TargetArch::X86_64 => emit_pe_64(&prog.linked),
            };
            fs::write(&out_file, bin).unwrap_or_else(|e| {
                eprintln!("error writing `{out_file}`: {e}");
                process::exit(1);
            });
            println!("wrote `{out_file}` ({} code bytes)", prog.linked.code.len());
        }
        other => {
            eprintln!("error: unknown command `{other}` (expected `run`, `build`, or `check`)");
            process::exit(1);
        }
    }
}
