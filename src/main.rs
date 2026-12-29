//! CLI entry point for `neoc` (`run`, `build`, `check`, `test`, `asm`, `lsp`, `--opt=...`, `--profile=...`, `--target=...`).

use neoc::config::{CompileOptions, CompileProfile, TargetArch};
use neoc::diag::{format_cli_error, render_diagnostics};
use neoc::driver::{CompiledProgram, compile_file, run_compiled_benches, run_compiled_tests};
use neoc::inspect::{
    BenchBaselineRow, format_audit, format_bench_compare, format_fn_inspect,
    format_layout_inspect, parse_bench_baseline, serialize_bench_baseline,
};
use neoc::link::{
    PE_SUBSYSTEM_CONSOLE, PE_SUBSYSTEM_WINDOWS, emit_macho_64, emit_macho_object, emit_pe_64,
    emit_stub_bundle, jit::JitMemory, link_macho_static, patch_pe_subsystem, StubSym,
};
use neoc::lsp::LspServer;
use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

const USAGE: &str = "Usage: neoc [run|watch|build|check|test|bench|asm|inspect|audit|lsp|fmt|help] [file.neo] [--opt=FLAGS] [--profile=sandbox|native] [--overflow-checks=on|off] [--target=aarch64|aarch64-neon|x86_64|x86_64-sse|x86_64-avx2|x86_64-avx512] [--format=macho|obj|pe] [--subsystem=console|windows] [--runtime-lib=PATH] [--load=PATH] [--timings] [--fn=NAME] [--layout=TYPE] [--regs] [--sort=spills|size|stack|checks|insns|set|simd] [--top=N] [-o OUT]";

fn resolve_load_lib(path: PathBuf) -> String {
    if path.extension().is_some() {
        return path.to_string_lossy().into_owned();
    }
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return path.to_string_lossy().into_owned();
    };
    let file_name = if cfg!(target_os = "windows") {
        format!("{name}.dll")
    } else if cfg!(target_os = "macos") {
        if name.starts_with("lib") { format!("{name}.dylib") } else { format!("lib{name}.dylib") }
    } else if name.starts_with("lib") {
        format!("{name}.so")
    } else {
        format!("lib{name}.so")
    };
    path.with_file_name(file_name).to_string_lossy().into_owned()
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("{USAGE}");
        process::exit(1);
    }
    if matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!("{USAGE}");
        return;
    }

    let (cmd, mut i) = match args[0].as_str() {
        c @ ("run" | "watch" | "build" | "check" | "test" | "bench" | "asm" | "inspect" | "audit"
        | "lsp" | "fmt") => (c, 1),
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
    let mut verify_abi = false;
    let mut abi_includes: Vec<String> = Vec::new();
    let mut format_override: Option<String> = None;
    let mut subsystem_override: Option<u16> = None;
    let mut runtime_lib_override: Option<String> = None;
    let mut load_libs: Vec<String> = Vec::new();
    let mut fn_filter: Option<String> = None;
    let mut layout_filter: Option<String> = None;
    let mut show_regs = false;
    let mut show_timings = false;
    let mut sort_by = String::from("spills");
    let mut top_n: Option<usize> = None;
    let mut bench_save: Option<String> = None;
    let mut bench_compare: Option<String> = None;
    let mut bench_threshold = 5.0f64;
    let mut bench_fail_on_reg = false;
    let mut opts = CompileOptions::default();
    let mut cli_opt = false;
    let mut cli_profile = false;
    let mut cli_overflow = false;
    let mut cli_target = false;
    if cmd == "build" {
        opts.aot = true;
    } else if cmd == "check" {
        opts.preload_jit_libs = false;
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
        if a == "-h" || a == "--help" {
            println!("{USAGE}");
            return;
        }
        if let Some(flags) = a.strip_prefix("--opt=") {
            if let Err(e) = opts.opt.apply_flags(flags) {
                eprintln!("error: {e}");
                process::exit(1);
            }
            cli_opt = true;
        } else if let Some(prof) = a.strip_prefix("--profile=") {
            opts.profile = match prof {
                "sandbox" => CompileProfile::Sandbox,
                "native" => CompileProfile::Native,
                other => {
                    eprintln!("error: unknown profile `{other}`");
                    process::exit(1);
                }
            };
            cli_profile = true;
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
            cli_overflow = true;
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
            cli_target = true;
        } else if let Some(os_str) = a.strip_prefix("--os=") {
            opts.target_os = match os_str {
                "macos" | "darwin" => neoc::config::TargetOs::MacOs,
                "windows" | "win" => neoc::config::TargetOs::Windows,
                "linux" => neoc::config::TargetOs::Linux,
                other => {
                    eprintln!("error: unknown --os value `{other}` (expected `macos`, `windows`, or `linux`)");
                    process::exit(1);
                }
            };
        } else if a == "--verify-abi" {
            verify_abi = true;
        } else if let Some(inc) = a.strip_prefix("--abi-include=") {
            abi_includes.push(inc.to_string());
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
            load_libs.push(resolve_load_lib(PathBuf::from(dll)));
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
        } else if a == "--timings" {
            show_timings = true;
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

    if file_path.is_none() {
        let mut cfg_dir: Option<PathBuf> = None;
        if let Ok(cwd) = env::current_dir() {
            let mut cur = Some(cwd.as_path());
            while let Some(dir) = cur {
                if dir.join("neo.cfg").is_file() {
                    cfg_dir = Some(dir.to_path_buf());
                    break;
                }
                if dir.join(".git").exists() || dir.join(".hg").exists() || dir.join(".svn").exists() {
                    break;
                }
                cur = dir.parent();
            }
        }
        if let Some(dir) = &cfg_dir {
            let cfg_path = dir.join("neo.cfg");
            let text = fs::read_to_string(&cfg_path).unwrap_or_else(|e| {
                eprintln!("error reading `{}`: {e}", cfg_path.display());
                process::exit(1);
            });
            let mut cfg_loads: Vec<String> = Vec::new();
            for (line_idx, raw) in text.lines().enumerate() {
                let line = raw.split('#').next().unwrap_or("").trim();
                if line.is_empty() {
                    continue;
                }
                let Some((k, v)) = line.split_once('=') else {
                    eprintln!("error: neo.cfg:{}: expected `key = value`", line_idx + 1);
                    process::exit(1);
                };
                let k = k.trim();
                let v = v.trim();
                let v = if v.len() >= 2
                    && ((v.starts_with('"') && v.ends_with('"'))
                        || (v.starts_with('\'') && v.ends_with('\'')))
                {
                    &v[1..v.len() - 1]
                } else {
                    v
                };
                let check_cfg_rel = |val: &str, key: &str| {
                    let p = Path::new(val);
                    if p.is_absolute()
                        || p.components().any(|c| {
                            matches!(
                                c,
                                std::path::Component::ParentDir
                                    | std::path::Component::Prefix(_)
                                    | std::path::Component::RootDir
                            )
                        })
                    {
                        eprintln!(
                            "error: neo.cfg:{}: `{key}` path `{val}` must be relative without `..`",
                            line_idx + 1
                        );
                        process::exit(1);
                    }
                };
                match k {
                    "entry" => {
                        check_cfg_rel(v, "entry");
                        file_path = Some(dir.join(v).to_string_lossy().into_owned());
                    }
                    "load" => {
                        check_cfg_rel(v, "load");
                        cfg_loads.push(resolve_load_lib(dir.join(v)));
                    }
                    "out" => {
                        check_cfg_rel(v, "out");
                        if out_path.is_none() {
                            out_path = Some(dir.join(v).to_string_lossy().into_owned());
                        }
                    }
                    "profile" => {
                        if !cli_profile {
                            opts.profile = match v {
                                "sandbox" => CompileProfile::Sandbox,
                                "native" => CompileProfile::Native,
                                other => {
                                    eprintln!("error: neo.cfg:{}: unknown profile `{other}`", line_idx + 1);
                                    process::exit(1);
                                }
                            };
                        }
                    }
                    "opt" => {
                        if !cli_opt {
                            if let Err(e) = opts.opt.apply_flags(v) {
                                eprintln!("error: neo.cfg:{}: {e}", line_idx + 1);
                                process::exit(1);
                            }
                        }
                    }
                    "overflow-checks" => {
                        if !cli_overflow {
                            opts.check_overflow = match v {
                                "on" | "true" | "1" => true,
                                "off" | "false" | "0" => false,
                                other => {
                                    eprintln!(
                                        "error: neo.cfg:{}: unknown overflow-checks `{other}` (expected `on` or `off`)",
                                        line_idx + 1
                                    );
                                    process::exit(1);
                                }
                            };
                        }
                    }
                    "target" => {
                        if !cli_target {
                            match TargetArch::parse_spec(v) {
                                Some((arch, simd_bytes)) => {
                                    opts.target = arch;
                                    opts.target_simd_bytes = simd_bytes;
                                }
                                None => {
                                    eprintln!("error: neo.cfg:{}: unknown target `{v}`", line_idx + 1);
                                    process::exit(1);
                                }
                            }
                        }
                    }
                    "format" => {
                        if format_override.is_none() {
                            format_override = Some(v.to_string());
                        }
                    }
                    "subsystem" => {
                        if subsystem_override.is_none() {
                            subsystem_override = Some(match v {
                                "console" => PE_SUBSYSTEM_CONSOLE,
                                "windows" | "gui" => PE_SUBSYSTEM_WINDOWS,
                                other => {
                                    eprintln!(
                                        "error: neo.cfg:{}: unknown subsystem `{other}` (expected `console` or `windows`)",
                                        line_idx + 1
                                    );
                                    process::exit(1);
                                }
                            });
                        }
                    }
                    "runtime-lib" => {
                        check_cfg_rel(v, "runtime-lib");
                        if runtime_lib_override.is_none() {
                            runtime_lib_override = Some(dir.join(v).to_string_lossy().into_owned());
                        }
                    }
                    other => {
                        eprintln!("error: neo.cfg:{}: unknown key `{other}`", line_idx + 1);
                        process::exit(1);
                    }
                }
            }
            if !cfg_loads.is_empty() {
                cfg_loads.extend(load_libs);
                load_libs = cfg_loads;
            }
        }
        if file_path.is_none() {
            let base = cfg_dir.as_deref().unwrap_or(Path::new("."));
            for cand in ["src/main.neo", "main.neo"] {
                let p = base.join(cand);
                if p.is_file() {
                    file_path = Some(p.to_string_lossy().into_owned());
                    break;
                }
            }
        }
    }

    let path = file_path.unwrap_or_else(|| {
        eprintln!(
            "{}",
            format_cli_error("missing input `.neo` file (no `neo.cfg`, `src/main.neo`, or `main.neo` found)")
        );
        process::exit(1);
    });

    if matches!(cmd, "run" | "watch" | "test" | "bench") {
        opts.require_externs = true;
        if !load_libs.is_empty() && opts.profile == CompileProfile::Sandbox {
            eprintln!("error: `--load` / `neo.cfg` `load` is forbidden under `--profile=sandbox`");
            process::exit(1);
        }
        for dll in &load_libs {
            if let Err(e) = neort::load_dynamic_library(dll) {
                eprintln!("error: {e}");
                process::exit(1);
            }
        }
    }

    if cmd == "watch" {
        run_watch(path, prog_args, opts);
        return;
    }

    let t_compile = Instant::now();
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
    let compile_wall = t_compile.elapsed();

    let cwd = env::current_dir().ok();
    let disp_path = match &cwd {
        Some(c) => Path::new(&path)
            .strip_prefix(c)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| path.clone()),
        None => path.clone(),
    };

    if matches!(cmd, "check" | "run" | "build") || show_timings {
        const BOLD: &str = "\x1b[1m";
        const DIM: &str = "\x1b[2m";
        const GREEN: &str = "\x1b[1;32m";
        const CYAN: &str = "\x1b[1;36m";
        const RESET: &str = "\x1b[0m";

        let mut total_lines = 0usize;
        for sf in prog.sources.files() {
            if !sf.text.is_empty() {
                total_lines += sf.line_starts().len();
            }
        }
        let n_files = prog.sources.files().len();
        let wall_s = compile_wall.as_secs_f64();
        let wall_ms = wall_s * 1000.0;
        let loc_s = total_lines as f64 / wall_s.max(1e-9);
        let loc_str = if loc_s >= 1_000_000.0 {
            format!("{:.2}M LOC/s", loc_s / 1_000_000.0)
        } else if loc_s >= 1_000.0 {
            format!("{:.0}k LOC/s", loc_s / 1_000.0)
        } else {
            format!("{:.0} LOC/s", loc_s)
        };
        let wall_str = if wall_ms < 1.0 {
            format!("{:.0}us", wall_ms * 1000.0)
        } else if wall_ms < 1000.0 {
            format!("{:.1}ms", wall_ms)
        } else {
            format!("{:.2}s", wall_s)
        };
        let scan_ms = prog.timings.pass1_scan.as_secs_f64() * 1000.0;
        let sema_ms = prog.timings.pass1_sema.as_secs_f64() * 1000.0;
        let cg_ms = prog.timings.pass15_codegen.as_secs_f64() * 1000.0;
        let link_ms = prog.timings.link.as_secs_f64() * 1000.0;
        let code_len = prog.linked.code.len();
        let code_str = if code_len < 1024 {
            format!("{code_len} B")
        } else if code_len < 1024 * 1024 {
            format!("{:.1} KB", code_len as f64 / 1024.0)
        } else {
            format!("{:.2} MB", code_len as f64 / (1024.0 * 1024.0))
        };

        eprintln!(
            "{GREEN}{:>10}{RESET} {BOLD}{disp_path}{RESET} in {CYAN}{wall_str}{RESET} {DIM}({n_files} {}, {total_lines} lines, {loc_str}){RESET}",
            "Compiled",
            if n_files == 1 { "file" } else { "files" },
        );
        if !show_timings {
            eprintln!(
                "           {DIM}scan {scan_ms:.1}ms  sema {sema_ms:.1}ms  codegen {cg_ms:.1}ms  link {link_ms:.1}ms{RESET}"
            );
        }
        if matches!(cmd, "check" | "build") || show_timings {
            eprintln!(
                "           {DIM}{} fns  {} types  {code_str} code  {} spills{RESET}",
                prog.index.fns.len(),
                prog.index.types.len(),
                prog.total_spills,
            );
        }
        if show_timings {
            let t = prog.timings;
            let io_ms = t.io_load.as_secs_f64() * 1000.0;
            let sm_ms = t.source_map.as_secs_f64() * 1000.0;
            let p1_merge_ms = t.pass1_merge.as_secs_f64() * 1000.0;
            let preload_ms = t.preload_libs.as_secs_f64() * 1000.0;
            let inline_ms = t.inline_ir.as_secs_f64() * 1000.0;
            let cg_merge_ms = t.cg_merge.as_secs_f64() * 1000.0;
            let accounted = io_ms
                + sm_ms
                + scan_ms
                + p1_merge_ms
                + sema_ms
                + preload_ms
                + inline_ms
                + cg_ms
                + cg_merge_ms
                + link_ms;
            let other_ms = (wall_ms - accounted).max(0.0);
            let phases = [
                ("io/load", io_ms),
                ("srcmap", sm_ms),
                ("scan", scan_ms),
                ("p1merge", p1_merge_ms),
                ("sema", sema_ms),
                ("preload", preload_ms),
                ("inline", inline_ms),
                ("codegen", cg_ms),
                ("cgmerge", cg_merge_ms),
                ("link", link_ms),
                ("other", other_ms),
            ];
            let denom = wall_ms.max(1e-6);
            for (idx, (label, ms)) in phases.into_iter().enumerate() {
                let pct = (ms / denom * 100.0).min(100.0);
                let filled = ((pct / 100.0) * 20.0).round() as usize;
                let mut bar = String::with_capacity(20);
                for k in 0..20 {
                    bar.push(if k < filled { '#' } else { '.' });
                }
                if idx == 0 {
                    eprintln!(
                        "{CYAN}{:>10}{RESET} {label:<8} {CYAN}{}{RESET}{DIM}{}{RESET} {:>6.2}ms {DIM}({:>4.1}%){RESET}",
                        "Timings",
                        &bar[..filled],
                        &bar[filled..],
                        ms,
                        pct
                    );
                } else {
                    eprintln!(
                        "           {label:<8} {CYAN}{}{RESET}{DIM}{}{RESET} {:>6.2}ms {DIM}({:>4.1}%){RESET}",
                        &bar[..filled],
                        &bar[filled..],
                        ms,
                        pct
                    );
                }
            }
            let sub = prog.timings.p15_sub;
            let sub_sum_ms: f64 = sub.iter().map(|d| d.as_secs_f64() * 1000.0).sum();
            if sub_sum_ms > 0.0 {
                let names = ["parse", "sema", "lower", "opt", "regalloc", "emit"];
                for (idx, (label, dur)) in names.iter().zip(sub.iter()).enumerate() {
                    let ms = dur.as_secs_f64() * 1000.0;
                    let pct = (ms / sub_sum_ms * 100.0).min(100.0);
                    let filled = ((pct / 100.0) * 20.0).round() as usize;
                    let mut bar = String::with_capacity(20);
                    for k in 0..20 {
                        bar.push(if k < filled { '#' } else { '.' });
                    }
                    if idx == 0 {
                        eprintln!(
                            "{CYAN}{:>10}{RESET} {label:<8} {CYAN}{}{RESET}{DIM}{}{RESET} {:>6.2}ms {DIM}({:>4.1}%){RESET}",
                            "Codegen",
                            &bar[..filled],
                            &bar[filled..],
                            ms,
                            pct
                        );
                    } else {
                        eprintln!(
                            "           {label:<8} {CYAN}{}{RESET}{DIM}{}{RESET} {:>6.2}ms {DIM}({:>4.1}%){RESET}",
                            &bar[..filled],
                            &bar[filled..],
                            ms,
                            pct
                        );
                    }
                }
            }
        }
    }

    match cmd {
        "check" => {}
        "run" => {
            let entry = prog.linked.entry_offset.unwrap_or_else(|| {
                eprintln!("error: no `fn main` found");
                process::exit(1);
            });
            eprintln!("\x1b[1;32m{:>10}\x1b[0m \x1b[1m{disp_path}\x1b[0m", "Running");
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
            if verify_abi {
                match neoc::driver::run_abi_verify(&prog.index, &abi_includes) {
                    Ok(n) => println!("abi_verify: verified {n} annotated item(s) cleanly"),
                    Err(e) => {
                        eprintln!("{e}");
                        process::exit(1);
                    }
                }
            }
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
                Elf,
                Obj,
                Pe,
            }
            let fmt = match format_override.as_deref() {
                Some("macho") => BuildFmt::MachO,
                Some("elf") => BuildFmt::Elf,
                Some("obj") => BuildFmt::Obj,
                Some("pe") => BuildFmt::Pe,
                Some(other) => {
                    eprintln!("error: unknown format `{other}` (expected `macho`, `elf`, `obj`, or `pe`)");
                    process::exit(1);
                }
                None => match opts.target_os {
                    neoc::config::TargetOs::MacOs => BuildFmt::MachO,
                    neoc::config::TargetOs::Linux => BuildFmt::Elf,
                    neoc::config::TargetOs::Windows => BuildFmt::Pe,
                },
            };
            let mut out_file = out_path.unwrap_or_else(|| {
                let stem = Path::new(&path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("out");
                match fmt {
                    BuildFmt::MachO | BuildFmt::Elf => stem.to_string(),
                    BuildFmt::Obj => format!("{stem}.o"),
                    BuildFmt::Pe => format!("{stem}.exe"),
                }
            });
            if matches!(fmt, BuildFmt::Pe) && Path::new(&out_file).extension().is_none() {
                out_file.push_str(".exe");
            }
            if let Some(parent) = Path::new(&out_file).parent() {
                if !parent.as_os_str().is_empty() {
                    if let Err(e) = fs::create_dir_all(parent) {
                        eprintln!("error creating `{}`: {e}", parent.display());
                        process::exit(1);
                    }
                }
            }
            let t_emit = Instant::now();
            let (total_bytes, mode_tag): (u64, &str) = match fmt {
                BuildFmt::Elf => {
                    let bin = neoc::link::emit_elf_64(&prog.linked);
                    fs::write(&out_file, &bin).unwrap_or_else(|e| {
                        eprintln!("error writing `{out_file}`: {e}");
                        process::exit(1);
                    });
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _ = fs::set_permissions(&out_file, fs::Permissions::from_mode(0o755));
                    }
                    (bin.len() as u64, "elf")
                }
                BuildFmt::Obj => {
                    let obj = emit_macho_object(&prog.linked);
                    fs::write(&out_file, &obj).unwrap_or_else(|e| {
                        eprintln!("error writing `{out_file}`: {e}");
                        process::exit(1);
                    });
                    (obj.len() as u64, "object")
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
                        (bin.len() as u64, "direct")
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
                        (total_bytes, "static")
                    }
                }
                BuildFmt::Pe => {
                    let subsystem = subsystem_override.unwrap_or_else(|| {
                        if prog
                            .linked
                            .imports
                            .iter()
                            .any(|i| i.name == "rt_host_register_dispatch")
                            || prog.linked.link_libs.iter().any(|(l, _)| {
                                l.eq_ignore_ascii_case("user32.dll") || l == "AppKit.framework"
                            })
                        {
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
                        (bin.len() as u64, "direct")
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
                        let mut stub_syms: Vec<StubSym<'_>> =
                            Vec::with_capacity(prog.linked.fn_offsets.len());
                        for (fi, &off) in prog.linked.fn_offsets.iter().enumerate() {
                            if off >= prog.linked.code.len() {
                                continue;
                            }
                            if let Some(sig) = prog.index.fns.get(fi) {
                                if sig.is_extern {
                                    continue;
                                }
                                let name = prog.index.interner.resolve(sig.name);
                                let (file, line) = if let Some(sf) = prog.sources.files().get(sig.header_span.file.0 as usize) {
                                    let clamped = sig.header_span.start.min(sf.text.len() as u32);
                                    let ls = sf.line_starts();
                                    let idx = match ls.binary_search(&clamped) {
                                        Ok(i) => i,
                                        Err(i) => i.saturating_sub(1),
                                    };
                                    (sf.name.as_str(), (idx + 1) as u32)
                                } else {
                                    ("", 0)
                                };
                                stub_syms.push(StubSym {
                                    fn_off: off as u32,
                                    line,
                                    name,
                                    file,
                                });
                            } else if off > 0 {
                                stub_syms.push(StubSym {
                                    fn_off: off as u32,
                                    line: 0,
                                    name: "__thunk",
                                    file: "",
                                });
                            }
                        }
                        stub_syms.sort_by_key(|s| s.fn_off);
                        let mut write = 0usize;
                        for read in 0..stub_syms.len() {
                            if write > 0 && stub_syms[write - 1].fn_off == stub_syms[read].fn_off {
                                stub_syms.swap(write - 1, read);
                            } else {
                                if write != read {
                                    stub_syms.swap(write, read);
                                }
                                write += 1;
                            }
                        }
                        stub_syms.truncate(write);
                        let mut stub_libs = load_libs.clone();
                        for (target, _weak) in &prog.linked.link_libs {
                            let resolved = if target.ends_with(".dll") || target.ends_with(".DLL") {
                                target.clone()
                            } else {
                                format!("{target}.dll")
                            };
                            if !stub_libs.iter().any(|l| l.eq_ignore_ascii_case(&resolved)) {
                                stub_libs.push(resolved);
                            }
                        }
                        let total_bytes = emit_stub_bundle(
                            &prog.linked,
                            &stub_path,
                            Path::new(&out_file),
                            subsystem,
                            &stub_libs,
                            &stub_syms,
                        )
                        .unwrap_or_else(|e| {
                            eprintln!("error: {e}");
                            process::exit(1);
                        });
                        (total_bytes as u64, "standalone")
                    }
                }
            };
            let emit_ms = t_emit.elapsed().as_secs_f64() * 1000.0;
            let disp_out = match &cwd {
                Some(c) => Path::new(&out_file)
                    .strip_prefix(c)
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| out_file.clone()),
                None => out_file.clone(),
            };
            let sz_str = if total_bytes < 1024 {
                format!("{total_bytes} B")
            } else if total_bytes < 1024 * 1024 {
                format!("{:.1} KB", total_bytes as f64 / 1024.0)
            } else {
                format!("{:.2} MB", total_bytes as f64 / (1024.0 * 1024.0))
            };
            eprintln!(
                "\x1b[1;32m{:>10}\x1b[0m \x1b[1m{disp_out}\x1b[0m \x1b[2m({sz_str}, {mode_tag}, {} imports)\x1b[0m in \x1b[1;36m{emit_ms:.1}ms\x1b[0m",
                "Wrote",
                prog.linked.imports.len(),
            );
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
    std::mem::forget(prog);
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

struct WatchBuild {
    prog: CompiledProgram,
    jit: JitMemory,
    entry: usize,
}

struct WatchHost {
    disp_path: String,
    initial: Option<WatchBuild>,
    rx: std::sync::mpsc::Receiver<WatchBuild>,
}

static WATCH_HOST_PTR: std::sync::atomic::AtomicPtr<WatchHost> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

extern "C" fn watch_app_entry() -> i32 {
    let host_ptr = WATCH_HOST_PTR.swap(std::ptr::null_mut(), std::sync::atomic::Ordering::AcqRel);
    if host_ptr.is_null() {
        return 1;
    }
    let mut host = unsafe { Box::from_raw(host_ptr) };
    let mut pending = host.initial.take();

    loop {
        while let Ok(newer) = host.rx.try_recv() {
            pending = Some(newer);
        }
        let Some(build) = pending.take() else {
            match host.rx.recv() {
                Ok(b) => {
                    pending = Some(b);
                    continue;
                }
                Err(_) => break,
            }
        };

        neort::host_watch_clear_reload();
        eprintln!(
            "\x1b[1;32m{:>10}\x1b[0m \x1b[1m{}\x1b[0m",
            "Running", host.disp_path
        );
        let code = {
            let _crash_guard = build.prog.install_crash_guard(&build.jit);
            build.jit.call_i32(build.entry)
        };
        drop(build);

        if !neort::host_watch_reload_requested() {
            if code != 0 {
                eprintln!(
                    "\x1b[1;33m{:>10}\x1b[0m exited with code {code} (waiting for changes...)",
                    "Watch"
                );
            } else {
                eprintln!("\x1b[1;36m{:>10}\x1b[0m exited (waiting for changes...)", "Watch");
            }
        }
    }

    neort::host_watch_clear_parked();
    0
}

fn watch_snapshot(paths: &[PathBuf]) -> Vec<(PathBuf, Option<(std::time::SystemTime, u64)>)> {
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let meta = fs::metadata(p).ok().map(|m| (m.modified().ok(), m.len()));
        let stamp = match meta {
            Some((Some(t), len)) => Some((t, len)),
            _ => None,
        };
        out.push((p.clone(), stamp));
    }
    out
}

fn collect_watch_paths(entry: &Path, prog: &CompiledProgram) -> Vec<PathBuf> {
    let mut paths = Vec::with_capacity(prog.sources.files().len() + 1);
    paths.push(entry.to_path_buf());
    for sf in prog.sources.files() {
        let p = PathBuf::from(&sf.name);
        if p.is_file() && !paths.iter().any(|x| x == &p) {
            paths.push(p);
        }
    }
    paths
}

fn compile_watch_build(path: &Path, disp_path: &str, opts: CompileOptions) -> Option<WatchBuild> {
    let t0 = Instant::now();
    let prog = match compile_file(path, opts) {
        Ok(p) => {
            if !p.diags.items().is_empty() {
                eprint!("{}", render_diagnostics(&p.diags, &p.sources));
            }
            p
        }
        Err(err) => {
            eprint!("{}", err.render());
            return None;
        }
    };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let Some(entry) = prog.linked.entry_offset else {
        eprintln!("error: no `fn main` found");
        return None;
    };
    let jit = match JitMemory::from_code(&prog.linked.code) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("jit error: {e}");
            return None;
        }
    };
    eprintln!(
        "\x1b[1;32m{:>10}\x1b[0m \x1b[1m{disp_path}\x1b[0m in \x1b[1;36m{ms:.1}ms\x1b[0m",
        "Compiled"
    );
    Some(WatchBuild { prog, jit, entry })
}

fn run_watch(path: String, prog_args: Vec<String>, opts: CompileOptions) {
    let entry_path = PathBuf::from(&path);
    let disp_path = match env::current_dir().ok() {
        Some(c) => entry_path
            .strip_prefix(&c)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| path.clone()),
        None => path.clone(),
    };

    let mut full_args = Vec::with_capacity(1 + prog_args.len());
    full_args.push(path.clone());
    full_args.extend(prog_args);
    neort::file::set_program_args(full_args);

    let initial = compile_watch_build(&entry_path, &disp_path, opts);
    let use_window_host = if let Some(b) = &initial {
        b.prog.index.fns.iter().any(|f| f.is_offthread)
    } else {
        fs::read_to_string(&entry_path).is_ok_and(|s| s.contains("@offthread"))
    };

    let mut watched_paths = match &initial {
        Some(b) => collect_watch_paths(&entry_path, &b.prog),
        None => vec![entry_path.clone()],
    };
    if initial.is_none() {
        eprintln!(
            "\x1b[1;36m{:>10}\x1b[0m waiting for changes in {disp_path}...",
            "Watch"
        );
    }

    let (tx, rx) = std::sync::mpsc::channel::<WatchBuild>();
    let watch_entry = entry_path.clone();
    let watch_disp = disp_path.clone();
    std::thread::spawn(move || {
        let mut snap = watch_snapshot(&watched_paths);
        loop {
            std::thread::sleep(std::time::Duration::from_millis(50));
            let mut changed = false;
            for (p, old_stamp) in &snap {
                let cur = fs::metadata(p)
                    .ok()
                    .and_then(|m| m.modified().ok().map(|t| (t, m.len())));
                if cur != *old_stamp {
                    changed = true;
                    break;
                }
            }
            if !changed {
                continue;
            }
            // Brief debounce so editors finish atomic write/rename.
            std::thread::sleep(std::time::Duration::from_millis(20));
            snap = watch_snapshot(&watched_paths);

            if let Some(build) = compile_watch_build(&watch_entry, &watch_disp, opts) {
                watched_paths = collect_watch_paths(&watch_entry, &build.prog);
                snap = watch_snapshot(&watched_paths);
                if tx.send(build).is_err() {
                    break;
                }
                neort::host_watch_request_reload();
            }
        }
    });

    let host = Box::new(WatchHost {
        disp_path,
        initial,
        rx,
    });
    WATCH_HOST_PTR.store(Box::into_raw(host), std::sync::atomic::Ordering::Release);

    let _ = use_window_host;
    let rc = watch_app_entry();
    process::exit(rc);
}
