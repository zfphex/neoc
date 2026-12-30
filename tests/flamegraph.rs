use neoc::config::{CompileOptions, TargetOs};
use neoc::driver::compile_source;
#[cfg(any(windows, target_os = "macos"))]
use neoc::flamegraph::{
    format_compare_table, format_fn_drilldown, format_threads_report, parse_folded,
};
use neoc::flamegraph::{
    FrameBucket, ProfileSort, analyze_raw_profile, format_terminal_report, parse_xctrace_xml,
    serialize_folded, write_flamegraph_svg,
};
use neoc::link::jit::{JitMemory, RawProfile, SamplerGuard, SamplerMode};

fn profile_opts() -> CompileOptions {
    let mut opts = CompileOptions::default();
    opts.record_lines = true;
    opts.opt.tail_call = false;
    if opts.target_os != TargetOs::Windows {
        opts.opt.shrink_wrap = false;
        opts.frame_pointers = true;
    }
    opts
}

#[cfg(any(windows, target_os = "macos"))]
#[test]
fn flamegraph_unwinds_deep_stacks_and_ranks_hot_fns() {
    let src = r#"
fn hot_80(iters: i64) -> i64:
    mut acc: i64 = 1
    loop i in 0..iters:
        acc = (acc + (i & 1023) + 1) ^ (acc >> 3)
    return acc

fn hot_20(iters: i64) -> i64:
    mut acc: i64 = 7
    loop i in 0..iters:
        acc = (acc + (i & 511) + 3) ^ (acc >> 2)
    return acc

fn mid_layer(n: i64) -> i64:
    a = hot_80(n * 4)
    b = hot_20(n)
    return a ^ b

fn main() -> i32:
    mut total: i64 = 0
    loop r in 0..12:
        total ^= mid_layer(4_000_000)
    if total == 123456789012345:
        return 1
    return 0
"#;

    let prog = compile_source("prof_test.neo", src, profile_opts()).expect("compile failed");
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_linked(&prog.linked).expect("jit failed");

    let mode = if cfg!(windows) {
        SamplerMode::WinUnwind
    } else {
        SamplerMode::Auto
    };
    let sampler = SamplerGuard::start(997, mode).expect("sampler start failed");
    let code = jit.call_i32(entry);
    let raw = sampler.finish();
    assert_eq!(code, 0);
    assert!(
        raw.sample_count >= 10,
        "expected >=10 samples, got {}",
        raw.sample_count
    );

    let analysis = analyze_raw_profile(&raw, &prog, &jit);
    assert!(analysis.total_weight > 0);

    let folded_txt = serialize_folded(&analysis);
    assert!(
        folded_txt.contains("main;mid_layer;hot_80"),
        "expected full unwound call chain `main;mid_layer;hot_80` in:\n{folded_txt}"
    );

    let w80 = analysis
        .syms
        .iter()
        .position(|s| s.name == "hot_80")
        .map(|i| analysis.fn_stats[i].self_weight)
        .unwrap_or(0);
    let w20 = analysis
        .syms
        .iter()
        .position(|s| s.name == "hot_20")
        .map(|i| analysis.fn_stats[i].self_weight)
        .unwrap_or(0);
    assert!(
        w80 > w20 * 2,
        "expected hot_80 ({w80}) > 2 * hot_20 ({w20})\n{folded_txt}"
    );

    let term = format_terminal_report(&analysis, ProfileSort::SelfTime, 10, None, "prof_test.neo");
    assert!(term.contains("hot_80"));
    assert!(term.contains("Breakdown"));

    let drill = format_fn_drilldown(&analysis, "mid_layer", Some(&prog));
    assert!(drill.contains("Callers:"), "drill:\n{drill}");
    assert!(drill.contains("main"), "drill:\n{drill}");
    assert!(drill.contains("Callees:"), "drill:\n{drill}");
    assert!(drill.contains("hot_80"), "drill:\n{drill}");

    let drill_leaf = format_fn_drilldown(&analysis, "hot_80", Some(&prog));
    assert!(
        drill_leaf.contains("Hot lines:"),
        "expected hot-line attribution in leaf drilldown:\n{drill_leaf}"
    );

    let threads = format_threads_report(&analysis);
    assert!(threads.contains("main"));

    let parsed = parse_folded(&folded_txt).expect("parse_folded failed");
    assert_eq!(parsed.total_weight, analysis.total_weight);
    let cmp = format_compare_table(&analysis, &parsed, 10);
    assert!(cmp.contains("Compare vs baseline"));

    let tmp_svg = std::env::temp_dir().join("neoc_test_flamegraph.svg");
    write_flamegraph_svg(&analysis, "test", Some(&parsed), &tmp_svg).expect("write svg failed");
    let svg = std::fs::read_to_string(&tmp_svg).expect("read svg");
    let _ = std::fs::remove_file(&tmp_svg);
    assert!(svg.contains("<svg "));
    assert!(svg.contains("view-flame"));
    assert!(svg.contains("view-icicle"));
    assert!(svg.contains("toggle_invert"));
    assert!(svg.contains("hot_80"));
    // Comparing against identical baseline should show ~0.00% delta on frames.
    assert!(svg.contains("delta +0.00%") || svg.contains("delta -0.00%"));
}

#[test]
fn flamegraph_xctrace_xml_parser_handles_id_and_weight_refs() {
    let src = r#"
fn inner_work() -> i32:
    return 1

fn main() -> i32:
    return inner_work()
"#;
    let prog = compile_source("xc_test.neo", src, profile_opts()).expect("compile failed");
    let xml = r#"<trace-query-result><node xpath="..."><schema name="time-profile"/>
<row>
  <thread id="1" fmt="Main Thread 0x100"/>
  <weight id="4">1000000</weight>
  <backtrace id="10">
    <frame id="20" name="_inner_work" addr="0x100004000"/>
    <frame id="21" name="_main" addr="0x100003f00"/>
    <frame id="22" name="start" addr="0x180000000"/>
  </backtrace>
</row>
<row>
  <thread ref="1"/>
  <weight ref="4"/>
  <backtrace ref="10"/>
</row>
<row>
  <thread ref="1"/>
  <weight id="5">2500000</weight>
  <backtrace ref="10"/>
</row>
</node></trace-query-result>"#;

    let a = parse_xctrace_xml(xml, &prog, 4_500_000);
    assert_eq!(a.backend, "macos-xctrace");
    assert_eq!(a.sample_count, 3);
    assert_eq!(a.total_weight, 4_500_000);
    let folded = serialize_folded(&a);
    assert!(
        folded.contains("main;inner_work 4500000"),
        "unexpected folded xctrace output:\n{folded}"
    );
    assert_eq!(a.bucket_weights[FrameBucket::User as usize], 4_500_000);
}

#[cfg(any(windows, target_os = "macos"))]
#[test]
fn flamegraph_unwinds_huge_128kb_stack_frame_and_recursion() {
    let src = r#"
fn huge_frame_leaf(iters: i64) -> i64:
    mut buf: [i64, 16384] = splat(1)
    mut acc: i64 = 0
    loop i in 0..iters:
        idx = (i & 16383) as i32
        buf[idx] = (buf[idx] + 1) ^ (i & 255)
        acc ^= buf[idx]
    return acc

fn rec_caller(depth: i32, iters: i64) -> i64:
    if depth <= 0:
        return huge_frame_leaf(iters)
    return rec_caller(depth - 1, iters) ^ (depth as i64)

fn main() -> i32:
    mut acc: i64 = 0
    loop r in 0..6:
        acc ^= rec_caller(4, 3_000_000)
    if acc == 9999999999999:
        return 1
    return 0
"#;

    let prog = compile_source("huge_rec.neo", src, profile_opts()).expect("compile failed");
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_linked(&prog.linked).expect("jit failed");
    let mode = if cfg!(windows) {
        SamplerMode::WinUnwind
    } else {
        SamplerMode::Auto
    };
    let sampler = SamplerGuard::start(997, mode).expect("sampler start");
    let code = jit.call_i32(entry);
    let raw = sampler.finish();
    assert_eq!(code, 0);

    let a = analyze_raw_profile(&raw, &prog, &jit);
    let folded = serialize_folded(&a);
    assert!(
        folded.contains(
            "main;rec_caller;rec_caller;rec_caller;rec_caller;rec_caller;huge_frame_leaf"
        ),
        "expected full unwound 128KB frame + recursive stack:\n{folded}"
    );
    // Recursive drill-down must deduplicate per stack and never exceed 100.0% of fn.
    let drill = format_fn_drilldown(&a, "rec_caller", Some(&prog));
    assert!(
        !drill.contains("200.0% of fn") && !drill.contains("300.0% of fn"),
        "recursive caller/callee double-counted:\n{drill}"
    );
}

#[cfg(any(windows, target_os = "macos"))]
#[test]
fn flamegraph_tracks_par_loop_workers_and_neort_allocs() {
    let src = r#"
fn alloc_work(seed: i64) -> i64:
    mut acc: i64 = seed
    loop outer in 0..400:
        mut v = Vec[i64]()
        loop i in 0..4000:
            v.push((i + seed) ^ acc)
        acc ^= v[3999]
    return acc

fn main() -> i32:
    mut total: i64 = 0
    par loop i in 0..16 with sum(total):
        total += alloc_work(i)
    if total == 9999999999999:
        return 1
    return 0
"#;
    let prog = compile_source("par_alloc.neo", src, profile_opts()).expect("compile failed");
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_linked(&prog.linked).expect("jit failed");
    let mode = if cfg!(windows) {
        SamplerMode::WinUnwind
    } else {
        SamplerMode::Auto
    };
    let sampler = SamplerGuard::start(997, mode).expect("sampler start");
    let code = jit.call_i32(entry);
    let raw = sampler.finish();
    assert_eq!(code, 0);

    let a = analyze_raw_profile(&raw, &prog, &jit);
    assert!(
        a.sample_count >= 5,
        "expected samples from par loop, got {}",
        a.sample_count
    );
    let folded = serialize_folded(&a);
    assert!(
        folded.contains("alloc_work"),
        "expected alloc_work in par loop profile:\n{folded}"
    );
    let has_worker = a.thread_names.iter().any(|n| n.starts_with("worker-"));
    assert!(
        has_worker || a.thread_names.len() == 1,
        "expected worker threads in {:?}",
        a.thread_names
    );
    let alloc_w = a.bucket_weights[FrameBucket::Alloc as usize];
    assert!(
        alloc_w > 0,
        "expected non-zero FrameBucket::Alloc samples from Vec.push workload\n{folded}"
    );
}

#[test]
fn flamegraph_handles_empty_profile_cleanly() {
    let src = r#"
fn main() -> i32:
    return 0
"#;
    let prog = compile_source("empty_prof.neo", src, profile_opts()).expect("compile failed");
    let jit = JitMemory::from_linked(&prog.linked).expect("jit failed");
    let raw = RawProfile {
        backend: "test-empty",
        wall_ns: 100_000,
        sample_count: 0,
        records: Vec::new(),
        thread_names: Vec::new(),
    };
    let a = analyze_raw_profile(&raw, &prog, &jit);
    assert_eq!(a.total_weight, 0);
    let report = format_terminal_report(&a, ProfileSort::SelfTime, 10, None, "empty_prof.neo");
    assert!(report.contains("no CPU samples captured"));
    let tmp_svg = std::env::temp_dir().join("neoc_test_empty.svg");
    write_flamegraph_svg(&a, "empty", None, &tmp_svg).expect("write empty svg");
    let _ = std::fs::remove_file(&tmp_svg);
}

#[cfg(not(any(windows, target_os = "macos")))]
#[test]
fn flamegraph_sampler_reports_unsupported_platform() {
    let err = match SamplerGuard::start(997, SamplerMode::Auto) {
        Ok(_) => panic!("expected unsupported-platform error on this OS"),
        Err(err) => err,
    };
    assert!(
        err.contains("Windows and macOS only"),
        "unexpected error: {err}"
    );
}
