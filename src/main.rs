//! CLI entry point for `neoc` (`run`, `build`, `check`, `test`, `asm`, `lsp`, `--opt=...`, `--profile=...`, `--target=...`).

use neoc::config::{CompileOptions, CompileProfile, TargetArch};
use neoc::diag::{format_cli_error, render_diagnostics};
use neoc::driver::{compile_file, run_compiled_benches, run_compiled_tests};
use neoc::inspect::{
    BenchBaselineRow, format_audit, format_bench_compare, format_fn_inspect,
    format_layout_inspect, parse_bench_baseline, serialize_bench_baseline,
};
use neoc::link::{
    PE_SUBSYSTEM_CONSOLE, PE_SUBSYSTEM_WINDOWS, emit_macho_64, emit_macho_object, emit_pe_64,
    emit_stub_bundle, jit::JitMemory, link_macho_static, patch_pe_subsystem,
};
use neoc::lsp::LspServer;
use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "Usage: neoc [run|build|check|test|bench|asm|inspect|audit|lsp] [file.neo] [--opt=FLAGS] [--profile=sandbox|native] [--overflow-checks=on|off] [--target=aarch64|aarch64-neon|x86_64|x86_64-sse|x86_64-avx2|x86_64-avx512] [--format=macho|obj|pe] [--subsystem=console|windows] [--runtime-lib=PATH] [--load=PATH] [--fn=NAME] [--layout=TYPE] [--regs] [--sort=spills|size|stack|checks|insns|set|simd] [--top=N] [-o OUT]"
        );
        process::exit(1);
    }

    let (cmd, mut i) = match args[0].as_str() {
        c @ ("run" | "build" | "check" | "test" | "bench" | "asm" | "inspect" | "audit" | "lsp"
        | "fmt") => (c, 1),
        _ => ("run", 0),
    };
    if cmd == "lsp" {
        if let Err(e) = LspServer::new().run() {
            eprintln!("[neoc-lsp] fatal error: {e}");
            process::exit(1);
        }
        return;
    }
    if cmd == "fmt" {
        run_fmt_cli(&args[1..]);
        return;
    }
    let mut file_path: Option<String> = None;
    let mut prog_args: Vec<String> = Vec::new();
    let mut out_path: Option<String> = None;
    let mut format_override: Option<String> = None;
    let mut subsystem_override: Option<u16> = None;
    let mut runtime_lib_override: Option<String> = None;
    let mut load_libs: Vec<String> = Vec::new();
    let mut fn_filter: Option<String> = None;
    let mut layout_filter: Option<String> = None;
    let mut show_regs = false;
    let mut sort_by = String::from("spills");
    let mut top_n: Option<usize> = None;
    let mut bench_save: Option<String> = None;
    let mut bench_compare: Option<String> = None;
    let mut bench_threshold = 5.0f64;
    let mut bench_fail_on_reg = false;
    let mut opts = CompileOptions::default();
    if cmd == "build" {
        opts.aot = true;
    } else if cmd == "test" {
        opts.test_mode = true;
    } else if cmd == "bench" {
        opts.bench_mode = true;
    } else if cmd == "asm" {
        opts.aot = true;
        opts.emit_asm = true;
    } else if cmd == "inspect" || cmd == "audit" {
        opts.aot = true;
        opts.inspect = true;
    }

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
        } else if a == "--enable-profiling" {
            opts.enable_profiling = true;
        } else if let Some(ovf) = a.strip_prefix("--overflow-checks=") {
            opts.check_overflow = match ovf {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                other => {
                    eprintln!("error: unknown --overflow-checks value `{other}` (expected `on` or `off`)");
                    process::exit(1);
                }
            };
        } else if let Some(tgt) = a
            .strip_prefix("--target=")
            .or_else(|| (a == "--target" && i + 1 < args.len()).then(|| { i += 1; args[i].as_str() }))
        {
            match TargetArch::parse_spec(tgt) {
                Some((arch, simd_bytes)) => {
                    opts.target = arch;
                    opts.target_simd_bytes = simd_bytes;
                }
                None => {
                    eprintln!("error: unknown target `{tgt}`");
                    process::exit(1);
                }
            }
        } else if let Some(fmt) = a.strip_prefix("--format=") {
            format_override = Some(fmt.to_string());
        } else if let Some(sub) = a.strip_prefix("--subsystem=") {
            subsystem_override = Some(match sub {
                "console" => PE_SUBSYSTEM_CONSOLE,
                "windows" | "gui" => PE_SUBSYSTEM_WINDOWS,
                other => {
                    eprintln!("error: unknown subsystem `{other}` (expected `console` or `windows`)");
                    process::exit(1);
                }
            });
        } else if let Some(rt) = a.strip_prefix("--runtime-lib=") {
            runtime_lib_override = Some(rt.to_string());
        } else if let Some(dll) = a
            .strip_prefix("--load=")
            .or_else(|| (a == "--load" && i + 1 < args.len()).then(|| { i += 1; args[i].as_str() }))
        {
            load_libs.push(dll.to_string());
        } else if let Some(f) = a
            .strip_prefix("--fn=")
            .or_else(|| (a == "--fn" && i + 1 < args.len()).then(|| { i += 1; args[i].as_str() }))
        {
            fn_filter = Some(f.to_string());
        } else if let Some(l) = a
            .strip_prefix("--layout=")
            .or_else(|| (a == "--layout" && i + 1 < args.len()).then(|| { i += 1; args[i].as_str() }))
        {
            layout_filter = Some(l.to_string());
        } else if a == "--regs" {
            show_regs = true;
        } else if let Some(s) = a
            .strip_prefix("--sort=")
            .or_else(|| (a == "--sort" && i + 1 < args.len()).then(|| { i += 1; args[i].as_str() }))
        {
            sort_by = s.to_string();
        } else if let Some(t) = a
            .strip_prefix("--top=")
            .or_else(|| (a == "--top" && i + 1 < args.len()).then(|| { i += 1; args[i].as_str() }))
        {
            top_n = t.parse::<usize>().ok();
        } else if let Some(p) = a
            .strip_prefix("--save=")
            .or_else(|| (a == "--save" && i + 1 < args.len()).then(|| { i += 1; args[i].as_str() }))
        {
            bench_save = Some(p.to_string());
        } else if let Some(p) = a
            .strip_prefix("--compare=")
            .or_else(|| (a == "--compare" && i + 1 < args.len()).then(|| { i += 1; args[i].as_str() }))
        {
            bench_compare = Some(p.to_string());
        } else if let Some(t) = a
            .strip_prefix("--threshold=")
            .or_else(|| (a == "--threshold" && i + 1 < args.len()).then(|| { i += 1; args[i].as_str() }))
        {
            if let Ok(v) = t.parse::<f64>() {
                bench_threshold = v;
            }
        } else if a == "--fail-on-regression" {
            bench_fail_on_reg = true;
        } else if a == "--" {
            prog_args.extend(args[i + 1..].iter().cloned());
            break;
        } else if a == "-o" && i + 1 < args.len() {
            i += 1;
            out_path = Some(args[i].clone());
        } else if file_path.is_none() {
            file_path = Some(a.to_string());
        } else {
            prog_args.push(a.to_string());
        }
        i += 1;
    }

    let path = file_path.unwrap_or_else(|| {
        eprintln!("{}", format_cli_error("missing input `.neo` file"));
        process::exit(1);
    });

    if matches!(cmd, "run" | "test" | "bench") {
        opts.require_externs = true;
        for dll in &load_libs {
            if let Err(e) = neort::load_dynamic_library(dll) {
                eprintln!("error: {e}");
                process::exit(1);
            }
        }
    }

    let prog = match compile_file(Path::new(&path), opts) {
        Ok(p) => {
            if !p.diags.items().is_empty() {
                eprint!("{}", render_diagnostics(&p.diags, &p.sources));
            }
            p
        }
        Err(err) => {
            eprint!("{}", err.render());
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
            let mut full_args = Vec::with_capacity(1 + prog_args.len());
            full_args.push(path.clone());
            full_args.extend(prog_args);
            neort::file::set_program_args(full_args);
            let jit = JitMemory::from_code(&prog.linked.code).unwrap_or_else(|e| {
                eprintln!("jit error: {e}");
                process::exit(1);
            });
            let _crash_guard = prog.install_crash_guard(&jit);
            let code = jit.call_i32(entry);
            process::exit(code);
        }
        "test" => {
            let report = run_compiled_tests(&prog).unwrap_or_else(|e| {
                eprintln!("test runner error: {e}");
                process::exit(1);
            });
            let total_ms = report.compile_time.as_secs_f64() * 1000.0;
            println!(
                "running {} test{} (JIT compiled in {:.2}ms)",
                report.results.len(),
                if report.results.len() == 1 { "" } else { "s" },
                total_ms
            );
            let mut run_ms = 0.0;
            for r in &report.results {
                let ms = r.elapsed.as_secs_f64() * 1000.0;
                run_ms += ms;
                if r.passed {
                    println!("  ok   {:<36} ({:.2}ms)", r.name, ms);
                } else {
                    println!("  FAIL {:<36} ({:.2}ms)", r.name, ms);
                    if let Some(err) = &r.error {
                        for line in err.lines() {
                            println!("       {line}");
                        }
                    }
                }
            }
            let status = if report.all_passed() { "ok" } else { "FAILED" };
            println!(
                "\ntest result: {status}. {} passed; {} failed (total {:.2}ms)",
                report.passed_count(),
                report.failed_count(),
                total_ms + run_ms
            );
            if !report.all_passed() {
                process::exit(1);
            }
        }
        "bench" => {
            let report = run_compiled_benches(&prog, fn_filter.as_deref()).unwrap_or_else(|e| {
                eprintln!("bench runner error: {e}");
                process::exit(1);
            });
            let total_ms = report.compile_time.as_secs_f64() * 1000.0;
            println!(
                "running {} bench{} (JIT compiled in {:.2}ms)",
                report.results.len(),
                if report.results.len() == 1 { "" } else { "es" },
                total_ms
            );
            let mut failed = false;
            let mut rows = Vec::with_capacity(report.results.len());
            for r in &report.results {
                if let Some(err) = &r.error {
                    failed = true;
                    println!("  FAIL {:<32} {err}", r.name);
                } else {
                    println!(
                        "  bench {:<30} {:>9.1} ns/iter  |  {:>8.1} cyc  |  {:>2} spills  |  {:>5} B  ({} iters)",
                        r.name, r.ns_per_iter, r.cyc_per_iter, r.num_spills, r.code_bytes, r.iters
                    );
                    rows.push(BenchBaselineRow {
                        name: r.name.clone(),
                        ns_per_iter: r.ns_per_iter,
                        cyc_per_iter: r.cyc_per_iter,
                        num_spills: r.num_spills,
                        code_bytes: r.code_bytes,
                    });
                }
            }
            if let Some(save_file) = bench_save.as_deref() {
                let text = serialize_bench_baseline(&rows);
                fs::write(save_file, text).unwrap_or_else(|e| {
                    eprintln!("error writing bench baseline `{save_file}`: {e}");
                    process::exit(1);
                });
                println!("  saved baseline to `{save_file}` ({} bench(es))", rows.len());
            }
            if let Some(cmp_file) = bench_compare.as_deref() {
                let text = fs::read_to_string(cmp_file).unwrap_or_else(|e| {
                    eprintln!("error reading bench baseline `{cmp_file}`: {e}");
                    process::exit(1);
                });
                let base = parse_bench_baseline(&text).unwrap_or_else(|e| {
                    eprintln!("error parsing bench baseline `{cmp_file}`: {e}");
                    process::exit(1);
                });
                let (table, has_reg) = format_bench_compare(&rows, &base, bench_threshold);
                print!("{table}");
                if bench_fail_on_reg && has_reg {
                    failed = true;
                }
            }
            if failed {
                process::exit(1);
            }
        }
        "build" => {
            enum BuildFmt {
                MachO,
                Obj,
                Pe,
            }
            let fmt = match format_override.as_deref() {
                Some("macho") => BuildFmt::MachO,
                Some("obj") => BuildFmt::Obj,
                Some("pe") => BuildFmt::Pe,
                Some(other) => {
                    eprintln!("error: unknown format `{other}` (expected `macho`, `obj`, or `pe`)");
                    process::exit(1);
                }
                None => match opts.target {
                    TargetArch::AArch64 => BuildFmt::MachO,
                    TargetArch::X86_64 => BuildFmt::Pe,
                },
            };
            let out_file = out_path.unwrap_or_else(|| {
                let stem = Path::new(&path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("out");
                match fmt {
                    BuildFmt::MachO => stem.to_string(),
                    BuildFmt::Obj => format!("{stem}.o"),
                    BuildFmt::Pe => format!("{stem}.exe"),
                }
            });
            match fmt {
                BuildFmt::Obj => {
                    let obj = emit_macho_object(&prog.linked);
                    fs::write(&out_file, &obj).unwrap_or_else(|e| {
                        eprintln!("error writing `{out_file}`: {e}");
                        process::exit(1);
                    });
                    println!(
                        "wrote `{out_file}` ({} code bytes, {} imports, {} total bytes)",
                        prog.linked.code.len(),
                        prog.linked.imports.len(),
                        obj.len()
                    );
                }
                BuildFmt::MachO => {
                    if prog.linked.imports.is_empty()
                        && runtime_lib_override.is_none()
                        && load_libs.is_empty()
                    {
                        // Zero-linker fast path for pure-Neo binaries with no runtime imports.
                        let bin = emit_macho_64(&prog.linked);
                        fs::write(&out_file, &bin).unwrap_or_else(|e| {
                            eprintln!("error writing `{out_file}`: {e}");
                            process::exit(1);
                        });
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::PermissionsExt;
                            let _ = fs::set_permissions(&out_file, fs::Permissions::from_mode(0o755));
                        }
                        println!(
                            "wrote `{out_file}` ({} code bytes, 0 imports, {} total bytes, direct)",
                            prog.linked.code.len(),
                            bin.len()
                        );
                    } else {
                        let rt_staticlib = runtime_lib_override
                            .map(std::path::PathBuf::from)
                            .or_else(|| {
                                env::current_exe().ok().and_then(|exe| {
                                    let dir = exe.parent()?;
                                    let cand = dir.join("libneort.a");
                                    if cand.is_file() {
                                        return Some(cand);
                                    }
                                    let parent_cand = dir.parent()?.join("libneort.a");
                                    if parent_cand.is_file() {
                                        return Some(parent_cand);
                                    }
                                    None
                                })
                            })
                            .unwrap_or_else(|| {
                                eprintln!(
                                    "error: could not locate `libneort.a` next to `neoc` (build with `cargo build` or pass `--runtime-lib=PATH`)"
                                );
                                process::exit(1);
                            });
                        if let Err(e) = link_macho_static(
                            &prog.linked,
                            &rt_staticlib,
                            Path::new(&out_file),
                            &load_libs,
                        ) {
                            eprintln!("error: {e}");
                            process::exit(1);
                        }
                        let total_bytes = fs::metadata(&out_file).map(|m| m.len()).unwrap_or(0);
                        println!(
                            "wrote `{out_file}` ({} code bytes, {} imports, {} total bytes, static)",
                            prog.linked.code.len(),
                            prog.linked.imports.len(),
                            total_bytes
                        );
                    }
                }
                BuildFmt::Pe => {
                    let subsystem = subsystem_override.unwrap_or_else(|| {
                        if prog.linked.imports.iter().any(|i| {
                            i.name.starts_with("neolang_window_") || i.name.starts_with("neowin_")
                        }) {
                            PE_SUBSYSTEM_WINDOWS
                        } else {
                            PE_SUBSYSTEM_CONSOLE
                        }
                    });
                    if prog.linked.imports.is_empty()
                        && runtime_lib_override.is_none()
                        && load_libs.is_empty()
                    {
                        let mut bin = emit_pe_64(&prog.linked);
                        patch_pe_subsystem(&mut bin, subsystem);
                        fs::write(&out_file, &bin).unwrap_or_else(|e| {
                            eprintln!("error writing `{out_file}`: {e}");
                            process::exit(1);
                        });
                        println!(
                            "wrote `{out_file}` ({} code bytes, 0 imports, {} total bytes, direct)",
                            prog.linked.code.len(),
                            bin.len()
                        );
                    } else {
                        let stub_path = runtime_lib_override
                            .map(std::path::PathBuf::from)
                            .or_else(|| {
                                env::current_exe().ok().and_then(|exe| {
                                    let dir = exe.parent()?;
                                    let cand = dir.join("neort_stub.exe");
                                    if cand.is_file() {
                                        return Some(cand);
                                    }
                                    let parent_cand = dir.parent()?.join("neort_stub.exe");
                                    if parent_cand.is_file() {
                                        return Some(parent_cand);
                                    }
                                    None
                                })
                            })
                            .unwrap_or_else(|| {
                                eprintln!(
                                    "error: could not locate `neort_stub.exe` next to `neoc` (build with `cargo build --release` or pass `--runtime-lib=PATH`)"
                                );
                                process::exit(1);
                            });
                        let total_bytes = emit_stub_bundle(
                            &prog.linked,
                            &stub_path,
                            Path::new(&out_file),
                            subsystem,
                            &load_libs,
                        )
                        .unwrap_or_else(|e| {
                            eprintln!("error: {e}");
                            process::exit(1);
                        });
                        println!(
                            "wrote `{out_file}` ({} code bytes, {} imports, {} total bytes, standalone)",
                            prog.linked.code.len(),
                            prog.linked.imports.len(),
                            total_bytes
                        );
                    }
                }
            }
        }
        "asm" => {
            let write_all = |w: &mut dyn Write| -> io::Result<()> {
                let mut matched = false;
                for (name, body) in &prog.asm_funcs {
                    if let Some(filter) = fn_filter.as_deref() {
                        if name != filter {
                            continue;
                        }
                    }
                    if matched {
                        writeln!(w)?;
                    }
                    writeln!(w, "{name}:")?;
                    w.write_all(body.as_bytes())?;
                    matched = true;
                }
                if !matched {
                    if let Some(filter) = fn_filter.as_deref() {
                        eprintln!("error: no function named `{filter}`");
                        process::exit(1);
                    }
                }
                Ok(())
            };
            if let Some(out_file) = out_path {
                let mut buf = Vec::new();
                let _ = write_all(&mut buf);
                fs::write(&out_file, &buf).unwrap_or_else(|e| {
                    eprintln!("error writing `{out_file}`: {e}");
                    process::exit(1);
                });
            } else {
                let stdout = io::stdout();
                let mut w = BufWriter::new(stdout.lock());
                if let Err(e) = write_all(&mut w).and_then(|()| w.flush()) {
                    if e.kind() != io::ErrorKind::BrokenPipe {
                        eprintln!("error writing stdout: {e}");
                        process::exit(1);
                    }
                }
            }
        }
        "inspect" => {
            if let Some(layout_q) = layout_filter.as_deref() {
                match format_layout_inspect(&prog.index, layout_q) {
                    Ok(text) => print!("{text}"),
                    Err(e) => {
                        eprintln!("error: {e}");
                        process::exit(1);
                    }
                }
            } else {
                let mut matched = false;
                for r in &prog.inspect_reports {
                    if let Some(filter) = fn_filter.as_deref() {
                        if r.name != filter {
                            continue;
                        }
                    }
                    if matched {
                        println!();
                    }
                    print!(
                        "{}",
                        format_fn_inspect(
                            r,
                            opts.target,
                            opts.target_simd_bytes,
                            show_regs,
                            &prog.sources,
                        )
                    );
                    matched = true;
                }
                if !matched {
                    if let Some(filter) = fn_filter.as_deref() {
                        eprintln!("error: no function named `{filter}`");
                        process::exit(1);
                    }
                }
            }
        }
        "audit" => {
            print!(
                "{}",
                format_audit(
                    &prog.inspect_reports,
                    opts.target,
                    opts.target_simd_bytes,
                    &sort_by,
                    top_n,
                )
            );
        }
        other => {
            eprintln!("error: unknown command `{other}` (expected `run`, `build`, `check`, `test`, `asm`, `inspect`, `audit`, `lsp`, or `fmt`)");
            process::exit(1);
        }
    }
}

fn run_fmt_cli(args: &[String]) {
    use neoc::fmt::{FmtConfig, format_source};

    let mut cfg = FmtConfig::default();
    let mut check_only = false;
    let mut write_in_place = false;
    let mut files: Vec<String> = Vec::new();

    for a in args {
        if a == "--check" {
            check_only = true;
        } else if a == "--write" || a == "-w" {
            write_in_place = true;
        } else if let Some(w) = a.strip_prefix("--width=") {
            match w.parse::<u32>() {
                Ok(n) if n >= 20 => cfg.max_width = n,
                _ => {
                    eprintln!("error: invalid --width value `{w}`");
                    process::exit(1);
                }
            }
        } else if a == "--help" || a == "-h" {
            eprintln!("Usage: neoc fmt [--check] [--write|-w] [--width=100] <file.neo ...>");
            return;
        } else {
            files.push(a.clone());
        }
    }

    if files.is_empty() {
        eprintln!("Usage: neoc fmt [--check] [--write|-w] [--width=100] <file.neo ...>");
        process::exit(1);
    }

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(files.len());

    let results: Vec<(String, Result<(String, bool), String>)> = if num_threads <= 1 {
        files
            .iter()
            .map(|p| {
                let res = fs::read_to_string(p)
                    .map_err(|e| format!("failed to read `{p}`: {e}"))
                    .and_then(|src| {
                        format_source(&src, cfg)
                            .map(|out| {
                                let changed = out != src;
                                (out, changed)
                            })
                            .map_err(|e| format!("{p}: {e}"))
                    });
                (p.clone(), res)
            })
            .collect()
    } else {
        let chunk_size = files.len().div_ceil(num_threads);
        std::thread::scope(|s| {
            let handles: Vec<_> = files
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        chunk
                            .iter()
                            .map(|p| {
                                let res = fs::read_to_string(p)
                                    .map_err(|e| format!("failed to read `{p}`: {e}"))
                                    .and_then(|src| {
                                        format_source(&src, cfg)
                                            .map(|out| {
                                                let changed = out != src;
                                                (out, changed)
                                            })
                                            .map_err(|e| format!("{p}: {e}"))
                                    });
                                (p.clone(), res)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            let mut all = Vec::with_capacity(files.len());
            for h in handles {
                all.extend(h.join().unwrap());
            }
            all
        })
    };

    let mut had_err = false;
    let mut needs_fmt = false;
    for (path, res) in results {
        match res {
            Ok((formatted, changed)) => {
                if check_only {
                    if changed {
                        eprintln!("unformatted: {path}");
                        needs_fmt = true;
                    }
                } else if write_in_place {
                    if changed {
                        if let Err(e) = fs::write(&path, formatted) {
                            eprintln!("error writing `{path}`: {e}");
                            had_err = true;
                        }
                    }
                } else {
                    print!("{formatted}");
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                had_err = true;
            }
        }
    }

    if had_err || (check_only && needs_fmt) {
        process::exit(1);
    }
}
