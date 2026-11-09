use neolang::compiler::Compiler;
use neolang::disasm::{disassemble_module, DisasmOptions, TargetArch};
use std::fs;

#[test]
fn test_aarch64_disassembly_basic() {
    let src = r#"
fn calculate(a: i32, b: i32) -> i32:
    if a > b:
        return a + 10
    return b + 20

fn main() -> i32:
    return calculate(5, 3)
"#;
    let temp_dir = std::env::temp_dir().join("neolang_test_asm_arm");
    let _ = fs::create_dir_all(&temp_dir);
    let temp_file = temp_dir.join("test.neo");
    fs::write(&temp_file, src).expect("write temp source");

    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(&temp_file, false, TargetArch::AArch64)
            .expect("compile success");

    assert!(module.errors.is_empty(), "module errors: {:?}", module.errors);
    assert_eq!(module.symbols.len(), 2);
    assert_eq!(module.symbols[0].name, "calculate");
    assert_eq!(module.symbols[1].name, "main");

    let opts = DisasmOptions {
        show_bytes: true,
        show_source: true,
        no_comments: false,
        filter_fn: None,
        target: TargetArch::AArch64,
    };

    let asm = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts);
    assert!(asm.contains("calculate:"), "assembly should contain calculate function label");
    assert!(asm.contains("main:"), "assembly should contain main function label");
    assert!(asm.contains("stp"), "assembly should contain stack push stp");
    assert!(asm.contains("ret"), "assembly should contain ret");

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_x86_64_cross_compilation_and_disassembly() {
    let src = r#"
fn compute_sum(n: i32) -> i32:
    mut total: i32 = 0
    mut i: i32 = 0
    loop i < n:
        total += i
        i += 1
    return total

fn main() -> i32:
    return compute_sum(10)
"#;
    let temp_dir = std::env::temp_dir().join("neolang_test_asm_x86");
    let _ = fs::create_dir_all(&temp_dir);
    let temp_file = temp_dir.join("test_sum.neo");
    fs::write(&temp_file, src).expect("write temp source");

    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(&temp_file, false, TargetArch::X86_64)
            .expect("compile success");

    assert!(module.errors.is_empty(), "module errors: {:?}", module.errors);

    let opts = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("compute_sum".to_string()),
        target: TargetArch::X86_64,
    };

    let asm = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts);
    assert!(asm.contains("compute_sum:"), "assembly should contain compute_sum label");
    assert!(!asm.contains("main:"), "main should be filtered out by filter_fn");
    assert!(asm.contains("push"), "x86 assembly should contain push");
    assert!(asm.contains("ret"), "x86 assembly should contain ret");

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_disasm_filter_function() {
    let src = r#"
fn alpha() -> i32:
    return 1

fn beta() -> i32:
    return 2

fn gamma() -> i32:
    return 3

fn main() -> i32:
    return alpha() + beta() + gamma()
"#;
    let temp_dir = std::env::temp_dir().join("neolang_test_asm_filter");
    let _ = fs::create_dir_all(&temp_dir);
    let temp_file = temp_dir.join("test_filter.neo");
    fs::write(&temp_file, src).expect("write temp source");

    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(&temp_file, false, TargetArch::host())
            .expect("compile success");

    let mut opts = DisasmOptions::default();
    opts.filter_fn = Some("beta".to_string());

    let asm = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts);
    assert!(asm.contains("beta:"), "assembly must contain beta");
    assert!(!asm.contains("alpha:"), "assembly must not contain alpha");
    assert!(!asm.contains("gamma:"), "assembly must not contain gamma");
    assert!(!asm.contains("main:"), "assembly must not contain main");

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_macho_symbols_emission() {
    let src = r#"
fn foo() -> i32:
    return 42

fn main() -> i32:
    return foo()
"#;
    let temp_dir = std::env::temp_dir().join("neolang_test_macho_symbols");
    let _ = fs::create_dir_all(&temp_dir);
    let temp_file = temp_dir.join("symbols_test.neo");
    let out_bin = temp_dir.join("symbols_bin");
    fs::write(&temp_file, src).expect("write temp source");

    let (module, _sema, _arena, _src) =
        Compiler::compile_project_file_for_target(&temp_file, false, TargetArch::AArch64)
            .expect("compile success");

    let entry = module.entry_point.unwrap_or(0) as u32;
    let emitter = neolang::macho::MachOEmitter::new(&module.asm.code, entry)
        .with_symbols(&module.symbols);

    assert!(emitter.write_exe(&out_bin).is_ok());
    assert!(out_bin.exists());

    #[cfg(target_os = "macos")]
    {
        let output = std::process::Command::new("objdump")
            .arg("-t")
            .arg(&out_bin)
            .output()
            .expect("run objdump");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("_foo"), "objdump -t must contain _foo");
        assert!(stdout.contains("_main"), "objdump -t must contain _main");
    }

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_branch_folding_and_no_stack_spills() {
    let src = r#"
fn check(x: i32) -> i32:
    if x > 10:
        return 100
    return 10

fn add3(a: i32, b: i32, c: i32) -> i32:
    return a + b + c
"#;
    let temp_dir = std::env::temp_dir().join("neolang_test_folding");
    let _ = fs::create_dir_all(&temp_dir);
    let temp_file = temp_dir.join("test_folding.neo");
    fs::write(&temp_file, src).expect("write temp source");

    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(&temp_file, false, TargetArch::AArch64)
            .expect("compile success");

    let opts = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("check".to_string()),
        target: TargetArch::AArch64,
    };
    let asm_check = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts);
    assert!(asm_check.contains("cmp"), "should contain cmp");
    assert!(asm_check.contains("b.le"), "should branch with b.le directly without cset/tst");
    assert!(!asm_check.contains("cset"), "should NOT contain cset boolean materialization");
    assert!(!asm_check.contains("tst"), "should NOT contain tst");

    let opts_add = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("add3".to_string()),
        target: TargetArch::AArch64,
    };
    let asm_add = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts_add);
    assert!(asm_add.contains("add"), "should contain add");
    assert!(!asm_add.contains("str      x"), "a + b + c should NOT push operands to stack via str");

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_x86_branch_folding_and_no_stack_spills() {
    let src = r#"
fn check(x: i32) -> i32:
    if x > 10:
        return 100
    return 10

fn add3(a: i32, b: i32, c: i32) -> i32:
    return a + b + c
"#;
    let temp_dir = std::env::temp_dir().join("neolang_test_folding_x86");
    let _ = fs::create_dir_all(&temp_dir);
    let temp_file = temp_dir.join("test_folding_x86.neo");
    fs::write(&temp_file, src).expect("write temp source");

    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(&temp_file, false, TargetArch::X86_64)
            .expect("compile success");

    let opts = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("check".to_string()),
        target: TargetArch::X86_64,
    };
    let asm_check = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts);
    assert!(asm_check.contains("cmp"), "should contain cmp");
    assert!(asm_check.contains("jle"), "should branch with jle directly without set/test");
    assert!(!asm_check.contains("set"), "should NOT contain setcc boolean materialization");
    assert!(!asm_check.contains("test"), "should NOT contain redundant test");

    let opts_add = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("add3".to_string()),
        target: TargetArch::X86_64,
    };
    let asm_add = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts_add);
    assert!(asm_add.contains("add"), "should contain add");
    assert!(!asm_add.contains("[rbp -"), "a + b + c should NOT push operands to stack slots");

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_x86_short_circuit_and_chains() {
    let src = r#"
fn check_range(a: i32, b: i32) -> i32:
    if a > 10 && b < 20:
        return 1
    return 0
"#;
    let temp_dir = std::env::temp_dir().join("neolang_test_short_circuit");
    let _ = fs::create_dir_all(&temp_dir);
    let temp_file = temp_dir.join("test_sc.neo");
    fs::write(&temp_file, src).expect("write temp source");

    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(&temp_file, false, TargetArch::X86_64)
            .expect("compile success");

    let opts = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("check_range".to_string()),
        target: TargetArch::X86_64,
    };
    let asm = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts);
    assert!(asm.contains("cmp"), "should contain cmp");
    assert!(asm.contains("jle"), "should contain jle for first condition");
    assert!(asm.contains("jge"), "should contain jge for second condition");
    assert!(!asm.contains("set"), "should NOT contain setcc boolean materialization");
    assert!(!asm.contains("test"), "should NOT contain redundant test");

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_aarch64_disasm_pipeline_neon_and_adr() {
    let example_path = std::path::Path::new("examples/19_pipeline.neo");
    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(example_path, false, TargetArch::AArch64)
            .expect("compile pipeline success");

    let opts = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: false,
        filter_fn: None,
        target: TargetArch::AArch64,
    };
    let asm = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts);

    assert!(asm.contains("adr"), "Disassembly should contain adr for task entry pointers");
    assert!(asm.contains("dup"), "Disassembly should contain dup for broadcast scalar to vector");
    assert!(asm.contains("fadd"), "Disassembly should contain fadd for NEON addition");
    assert!(asm.contains("fmul"), "Disassembly should contain fmul for NEON multiplication");
    assert!(asm.contains("ldr      q") || asm.contains("ldr      q3"), "Disassembly should contain 128-bit NEON load");
    assert!(asm.contains("str      q") || asm.contains("str      q7"), "Disassembly should contain 128-bit NEON store");
    assert!(!asm.contains(".inst"), "Disassembly should have zero raw .inst fallback instructions");
}

#[test]
fn test_x86_64_disasm_pipeline_avx_and_rip_rel() {
    let example_path = std::path::Path::new("examples/19_pipeline.neo");
    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(example_path, false, TargetArch::X86_64)
            .expect("compile pipeline success");

    let opts = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: false,
        filter_fn: None,
        target: TargetArch::X86_64,
    };
    let asm = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts);

    assert!(asm.contains("vbroadcastss"), "Disassembly should contain vbroadcastss");
    assert!(asm.contains("vmovups"), "Disassembly should contain vmovups");
    assert!(asm.contains("vaddps"), "Disassembly should contain vaddps");
    assert!(asm.contains("vmulps"), "Disassembly should contain vmulps");
    assert!(asm.contains("lea") && asm.contains("rip"), "Disassembly should contain RIP-relative lea");
    assert!(asm.contains("target: update_physics"), "Disassembly should resolve RIP-relative target symbol update_physics");
    assert!(asm.contains("target: decay_health"), "Disassembly should resolve RIP-relative target symbol decay_health");
}

#[test]
fn test_x86_64_shrink_wrapping_and_leaf_fpo() {
    let src = r#"
fn pure_leaf() -> i32:
    return 42

fn single_var() -> i32:
    x = 10
    return x
"#;
    let temp_dir = std::env::temp_dir().join("neolang_test_shrink_x86");
    let _ = fs::create_dir_all(&temp_dir);
    let temp_file = temp_dir.join("test.neo");
    fs::write(&temp_file, src).expect("write temp source");

    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(&temp_file, false, TargetArch::X86_64)
            .expect("compile success");

    assert!(module.errors.is_empty(), "module errors: {:?}", module.errors);

    // 1. Pure leaf has FPO (no push rbp, no sub rsp, only ret)
    let opts_leaf = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("pure_leaf".to_string()),
        target: TargetArch::X86_64,
    };
    let asm_leaf = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts_leaf);
    assert!(!asm_leaf.contains("push     rbp"), "pure leaf should omit frame pointer push");
    assert!(!asm_leaf.contains("sub      rsp"), "pure leaf should not allocate stack space");
    assert!(!asm_leaf.contains("push     rbx"), "pure leaf should not push callee-saved registers");
    assert!(asm_leaf.contains("ret"), "pure leaf should return directly");

    // 2. Single var function pushes only 1 callee-saved register (rbx), not all 6
    let opts_single = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("single_var".to_string()),
        target: TargetArch::X86_64,
    };
    let asm_single = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts_single);
    assert!(asm_single.contains("push     rbx"), "single var function should push rbx");
    assert!(!asm_single.contains("push     r12"), "single var function should NOT push r12");
    assert!(!asm_single.contains("push     r13"), "single var function should NOT push r13");
    assert!(!asm_single.contains("push     r14"), "single var function should NOT push r14");
    assert!(!asm_single.contains("push     r15"), "single var function should NOT push r15");
    assert!(!asm_single.contains("push     rsi"), "single var function should NOT push rsi");
    assert!(!asm_single.contains("16384"), "single var function should NOT allocate 16KB stack");

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_aarch64_shrink_wrapping_and_leaf_fpo() {
    let src = r#"
fn pure_leaf() -> i32:
    return 42

fn single_var() -> i32:
    x = 10
    return x
"#;
    let temp_dir = std::env::temp_dir().join("neolang_test_shrink_arm64");
    let _ = fs::create_dir_all(&temp_dir);
    let temp_file = temp_dir.join("test.neo");
    fs::write(&temp_file, src).expect("write temp source");

    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(&temp_file, false, TargetArch::AArch64)
            .expect("compile success");

    assert!(module.errors.is_empty(), "module errors: {:?}", module.errors);

    // 1. Pure leaf has FPO (no stp fp, lr, no sub sp, only ret)
    let opts_leaf = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("pure_leaf".to_string()),
        target: TargetArch::AArch64,
    };
    let asm_leaf = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts_leaf);
    assert!(!asm_leaf.contains("stp      fp, lr"), "pure leaf should omit frame pointer stp");
    assert!(!asm_leaf.contains("stp      x19, x20"), "pure leaf should not push callee-saved registers");
    assert!(asm_leaf.contains("ret"), "pure leaf should return directly");

    // 2. Single var function pushes only 1 pair (x19, x20), not pairs 2 and 3
    let opts_single = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("single_var".to_string()),
        target: TargetArch::AArch64,
    };
    let asm_single = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts_single);
    assert!(asm_single.contains("stp      x19, x20"), "single var function should push x19, x20");
    assert!(!asm_single.contains("stp      x21, x22"), "single var function should NOT push x21, x22");
    assert!(!asm_single.contains("stp      x23, x24"), "single var function should NOT push x23, x24");
    assert!(!asm_single.contains("16384"), "single var function should NOT allocate 16KB stack");

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_x86_64_micro_ir_and_adaptive_regalloc() {
    let src = r#"
fn fib(n: i32) -> i32:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

fn poly(x: i32) -> i32:
    mut a = x * 3
    mut b = a + 5
    mut c = b * 2
    return c + a

fn high_pressure(x: i32) -> i32:
    v1 = x + 1
    v2 = v1 + 2
    v3 = v2 + 3
    v4 = v3 + 4
    v5 = v4 + 5
    v6 = v5 + 6
    v7 = v6 + 7
    v8 = v7 + 8
    v9 = v8 + 9
    return v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9
"#;
    let temp_dir = std::env::temp_dir().join("neolang_test_micro_adaptive_x86");
    let _ = fs::create_dir_all(&temp_dir);
    let temp_file = temp_dir.join("test.neo");
    fs::write(&temp_file, src).expect("write temp source");

    let (module, sema, _arena, combined_src) =
        Compiler::compile_project_file_for_target(&temp_file, false, TargetArch::X86_64)
            .expect("compile success");

    assert!(module.errors.is_empty(), "module errors: {:?}", module.errors);

    // 1. fib(n) has 1 param, dispatches to Micro-IR with 0 stack spills
    let opts_fib = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("fib".to_string()),
        target: TargetArch::X86_64,
    };
    let asm_fib = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts_fib);
    assert!(asm_fib.contains("call"), "fib should contain recursive calls");
    assert!(!asm_fib.contains("[rbp -"), "fib compiled via Micro-IR should have 0 stack spills");

    // 2. poly(x) has 4 vars (fits within 6 GP regs), dispatches to Micro-IR
    let opts_poly = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("poly".to_string()),
        target: TargetArch::X86_64,
    };
    let asm_poly = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts_poly);
    assert!(asm_poly.contains("add") || asm_poly.contains("imul"), "poly should contain math ops");
    assert!(!asm_poly.contains("[rbp -"), "poly compiled via Micro-IR should have 0 stack spills");

    // 3. high_pressure has 10 vars (> 6 GP registers), dispatches to Arch 3 (AST Death-Counters)
    let opts_hp = DisasmOptions {
        show_bytes: false,
        show_source: false,
        no_comments: true,
        filter_fn: Some("high_pressure".to_string()),
        target: TargetArch::X86_64,
    };
    let asm_hp = disassemble_module(&module, Some(&sema), sema.source_map.as_ref(), Some(&combined_src), &opts_hp);
    assert!(asm_hp.contains("push     rbx"), "high_pressure should push callee registers");
    assert!(asm_hp.contains("add"), "high_pressure should contain addition ops");

    let _ = fs::remove_dir_all(&temp_dir);
}
