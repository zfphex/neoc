use neolang::ast::AstArena;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::profiler;
use neolang::sema::Sema;
use neolang::token::Tokens;
use std::sync::Mutex;

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn compile_and_exec_program(src: &str, enable_profiling: bool) -> i64 {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(false);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    #[cfg(target_arch = "x86_64")]
    {
        let mut x86_compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema)
            .with_tokens(&tokens)
            .with_profiling(enable_profiling);
        let x86_module = x86_compiler.compile_program(decls);
        assert!(
            x86_module.errors.is_empty(),
            "x86_64 module errors: {:?}",
            x86_module.errors
        );
        let entry = x86_module.entry_point.expect("main function found");
        let jit = JitEngine::new(&x86_module.asm.code).expect("JIT engine allocation");
        jit.exec_at_offset(entry)
    }

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler =
            neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema)
                .with_tokens(&tokens)
                .with_profiling(enable_profiling);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(
            arm_module.errors.is_empty(),
            "AArch64 module errors: {:?}",
            arm_module.errors
        );
        let entry = arm_module.entry_point.expect("main function found");
        let jit = JitEngine::new(&arm_module.asm.code).expect("JIT engine allocation");
        jit.exec_at_offset(entry)
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}

#[test]
fn test_clock_intrinsics_in_neolang() {
    let _guard = TEST_LOCK.lock().unwrap();
    let src = r#"
fn main() -> i64:
    c1 = clock_cycles()
    n1 = clock_nanos()
    freq = clock_frequency()
    over = timer_overhead()

    sum = 0
    loop i in 0..1000:
        sum = sum + 1

    c2 = clock_cycles()
    diff = c2 - c1

    if freq > 0 && over >= 0 && diff > 0 && sum == 1000:
        return 1
    else:
        return 0
"#;
    let res = compile_and_exec_program(src, true);
    assert_eq!(res, 1, "Clock intrinsics should return valid positive values");
}

#[test]
fn test_scoped_profile_block_execution() {
    let _guard = TEST_LOCK.lock().unwrap();
    let src = r#"
fn heavy_computation(n: i32) -> i32:
    acc = 0
    loop i in 0..n:
        acc = acc + (i * 2)
    return acc

fn main() -> i64:
    total = 0
    profile "phase_1_warmup":
        total = total + heavy_computation(50)

    profile "phase_2_heavy":
        total = total + heavy_computation(100)

    return total
"#;

    // 1. Zero-overhead mode (profiling disabled)
    let res_disabled = compile_and_exec_program(src, false);
    assert!(res_disabled > 0);

    // 2. Profiled mode with session capture
    profiler::start_session("scoped_test");
    let res_enabled = compile_and_exec_program(src, true);
    assert_eq!(res_disabled, res_enabled);

    let report = profiler::stop_session();
    assert_eq!(report.session_name, "scoped_test");
    assert!(report.timeline_spans.len() >= 2);

    let has_phase1 = report.timeline_spans.iter().any(|s| s.name.contains("phase_1_warmup"));
    let has_phase2 = report.timeline_spans.iter().any(|s| s.name.contains("phase_2_heavy"));
    assert!(has_phase1, "Report must capture phase_1_warmup");
    assert!(has_phase2, "Report must capture phase_2_heavy");

    // Verify report generators
    let summary = report.render_summary_table();
    assert!(summary.contains("phase_1_warmup"));
    assert!(summary.contains("phase_2_heavy"));

    let trace_json = report.render_chrome_trace_json();
    assert!(trace_json.contains("phase_1_warmup"));
    assert!(trace_json.contains("traceEvents"));

    let flame_svg = report.render_flamegraph_svg();
    assert!(flame_svg.contains("phase_1_warmup"));
    assert!(flame_svg.contains("<svg"));
}

#[test]
fn test_nested_profile_blocks() {
    let _guard = TEST_LOCK.lock().unwrap();
    let src = r#"
fn main() -> i64:
    x = 0
    profile "outer_frame":
        profile "inner_physics":
            loop i in 0..200:
                x = x + 1

        profile "inner_render":
            loop j in 0..100:
                x = x + 2

    return x
"#;
    profiler::start_session("nested_test");
    let res = compile_and_exec_program(src, true);
    assert_eq!(res, 400);

    let report = profiler::stop_session();
    assert!(report.timeline_spans.len() >= 3);

    // Verify nesting depth
    let outer = report.timeline_spans.iter().find(|s| s.name.contains("outer_frame")).unwrap();
    let inner_physics = report.timeline_spans.iter().find(|s| s.name.contains("inner_physics")).unwrap();
    assert_eq!(outer.depth, 0);
    assert_eq!(inner_physics.depth, 1);
}

#[test]
fn test_programmatic_profiling_api_in_neo() {
    let _guard = TEST_LOCK.lock().unwrap();
    let src = r#"
fn main() -> i64:
    profile_start()

    profile "runtime_work":
        val = 0
        loop i in 0..500:
            val = val + (i % 3)

    active = profile_is_active()
    return active
"#;
    let res = compile_and_exec_program(src, true);
    assert_eq!(res, 1, "profile_is_active() should return 1 while recording");

    let report = profiler::stop_session();
    assert!(report.timeline_spans.iter().any(|s| s.name.contains("runtime_work")));
}

#[test]
fn test_perfetto_chrome_trace_nesting_invariants() {
    let _guard = TEST_LOCK.lock().unwrap();
    let src = r#"
fn sub_leaf(x: i64) -> i64:
    return x * 2

fn sub_intermediate(a: i64) -> i64:
    profile "inner_step_1":
        y = sub_leaf(a)
    profile "inner_step_2":
        z = sub_leaf(y)
    return z

fn main() -> i64:
    profile "frame_root":
        res: i64 = 0
        loop i in 0..10:
            res = res + sub_intermediate(i)
    return res
"#;

    profiler::start_session("perfetto_invariants_test");
    let res = compile_and_exec_program(src, true);
    assert!(res > 0);

    let report = profiler::stop_session();
    let trace_json = report.render_chrome_trace_json();

    // Parse and simulate Perfetto SliceTracker
    let json_val = neolang::lsp::json::JsonParser::parse(&trace_json)
        .expect("Generated Chrome trace must be valid JSON");

    let trace_events = json_val
        .get("traceEvents")
        .and_then(|v| v.as_array())
        .expect("Must have traceEvents array");

    let mut by_tid = std::collections::HashMap::<u64, Vec<(&str, f64, f64)>>::new();
    for ev in trace_events {
        if ev.get("ph").and_then(|v| v.as_str()) == Some("X") {
            let name = ev.get("name").and_then(|v| v.as_str()).unwrap_or("unnamed");
            let tid = ev.get("tid").and_then(|v| v.as_u64()).unwrap_or(0);
            let ts = ev.get("ts").and_then(|v| v.as_f64()).expect("ts must be f64");
            let dur = ev.get("dur").and_then(|v| v.as_f64()).expect("dur must be f64");
            by_tid.entry(tid).or_default().push((name, ts, dur));
        }
    }

    assert!(!by_tid.is_empty(), "Must have at least one thread with slices");

    for (tid, slices) in by_tid {
        let mut stack: Vec<(&str, f64, f64)> = Vec::new(); // (name, start, end)

        for (name, ts, dur) in slices {
            let end = ((ts + dur) * 1000.0).round() / 1000.0;
            let ts = (ts * 1000.0).round() / 1000.0;

            // Pop slices that ended
            while let Some(&(_, _, parent_end)) = stack.last() {
                if ts >= parent_end {
                    stack.pop();
                } else {
                    break;
                }
            }

            if let Some(&(parent_name, parent_start, parent_end)) = stack.last() {
                assert!(
                    ts >= parent_start,
                    "Slice '{}' (start {}) started before parent '{}' (start {}) on tid {}",
                    name, ts, parent_name, parent_start, tid
                );
                assert!(
                    end <= parent_end + 1e-6,
                    "Slice '{}' (start {}, end {}) outlasted parent '{}' (start {}, end {}) on tid {} (slice_spill_overlapping_complete_event)",
                    name, ts, end, parent_name, parent_start, parent_end, tid
                );
            }

            stack.push((name, ts, end));
        }
    }
}
