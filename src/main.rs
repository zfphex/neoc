//! CLI entry point for `neoc` (`run`, `build`, `check`, `lsp`, `--opt=...`, `--profile=...`, `--target=...`).

use neoc::config::{CompileOptions, CompileProfile, TargetArch};
use neoc::driver::compile_file;
use neoc::link::{emit_macho_64_with_runtime, emit_pe_64, jit::JitMemory};
use neoc::lsp::LspServer;
use std::env;
use std::fs;
use std::path::Path;
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "Usage: neoc <run|build|check|lsp> [file.neo] [--opt=FLAGS] [--profile=sandbox|native] [--overflow-checks=on|off] [--target=aarch64|x86_64] [--format=macho|pe] [--runtime-lib=PATH] [-o OUT]"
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
    let mut format_override: Option<String> = None;
    let mut runtime_lib_override: Option<String> = None;
    let mut opts = CompileOptions::default();
    if cmd == "build" {
        opts.aot = true;
    }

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
        } else if let Some(ovf) = a.strip_prefix("--overflow-checks=") {
            opts.check_overflow = match ovf {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                other => {
                    eprintln!("error: unknown --overflow-checks value `{other}` (expected `on` or `off`)");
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
        } else if let Some(fmt) = a.strip_prefix("--format=") {
            format_override = Some(fmt.to_string());
        } else if let Some(rt) = a.strip_prefix("--runtime-lib=") {
            runtime_lib_override = Some(rt.to_string());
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
            let use_macho = match format_override.as_deref() {
                Some("macho") => true,
                Some("pe") => false,
                Some(other) => {
                    eprintln!("error: unknown format `{other}` (expected `macho` or `pe`)");
                    process::exit(1);
                }
                None => matches!(opts.target, TargetArch::AArch64),
            };
            let out_file = out_path.unwrap_or_else(|| {
                let stem = Path::new(&path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("out");
                if use_macho {
                    stem.to_string()
                } else {
                    format!("{stem}.exe")
                }
            });
            let rt_dylib = runtime_lib_override.or_else(|| {
                env::current_exe().ok().and_then(|exe| {
                    let cand = exe.parent()?.join("libneoc.dylib");
                    if cand.is_file() {
                        Some(cand.to_string_lossy().into_owned())
                    } else {
                        None
                    }
                })
            });
            let bin = if use_macho {
                emit_macho_64_with_runtime(&prog.linked, rt_dylib.as_deref())
            } else {
                emit_pe_64(&prog.linked)
            };
            fs::write(&out_file, &bin).unwrap_or_else(|e| {
                eprintln!("error writing `{out_file}`: {e}");
                process::exit(1);
            });
            #[cfg(unix)]
            if use_macho {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&out_file, fs::Permissions::from_mode(0o755));
            }
            println!(
                "wrote `{out_file}` ({} code bytes, {} imports, {} total bytes)",
                prog.linked.code.len(),
                prog.linked.imports.len(),
                bin.len()
            );
        }
        other => {
            eprintln!("error: unknown command `{other}` (expected `run`, `build`, or `check`)");
            process::exit(1);
        }
    }
}
