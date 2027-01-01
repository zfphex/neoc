//! Comprehensive OS-development compiler, codegen, object-format, and live QEMU boot tests.

use neoc::config::{CompileOptions, OptConfig, TargetArch, TargetOs};
use neoc::driver::{compile_file, compile_source, run_jit_i32};
use neoc::fmt::{FmtConfig, format_source};
use neoc::link::{
    emit_coff_object, emit_elf_object, emit_elf_with_symbols, emit_symbol_map, emit_uefi_pe,
};
use std::path::Path;

fn uefi_opts(arch: TargetArch) -> CompileOptions {
    CompileOptions {
        target: arch,
        target_os: TargetOs::Uefi,
        aot: true,
        freestanding: true,
        emit_asm: true,
        ..Default::default()
    }
}

#[test]
fn x64_interrupt_emits_cld_and_iretq_and_no_simd() {
    let src = r#"
@repr(c)
struct Frame:
    rip: u64
    cs: u64
    rflags: u64
    rsp: u64
    ss: u64

@repr(c)
struct Big512:
    words: [u64, 64]

@arch(x64)
@interrupt
@requires(no_traps, max_stack_bytes(2048))
fn bp_isr(frame: Ptr[Frame]):
    _ = frame
    mut a = Big512(words: splat(0))
    mut b = Big512(words: splat(0))
    b = a
    _ = b.words[0]

@arch(x64)
@interrupt(error_code)
@requires(no_traps, max_stack_bytes(512))
fn pf_isr(frame: Ptr[Frame], err: u64):
    _ = frame
    _ = err

@entry
fn efi_main() -> u64:
    unsafe:
        p1 = (bp_isr as Ptr[void]) as u64
        p2 = (pf_isr as Ptr[void]) as u64
        return p1 +% p2
"#;
    let prog = compile_source("isr_x64.neo", src, uefi_opts(TargetArch::X86_64))
        .unwrap_or_else(|e| panic!("x64 ISR compile failed:\n{e}"));
    assert!(prog.linked.imports.is_empty());
    let bp_asm = prog
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "bp_isr")
        .map(|(_, a)| a.as_str())
        .expect("bp_isr emitted");
    assert!(bp_asm.contains("cld"), "x64 @interrupt must emit cld:\n{bp_asm}");
    assert!(bp_asm.contains("iretq"), "x64 @interrupt must emit iretq:\n{bp_asm}");
    assert!(!bp_asm.contains("xmm") && !bp_asm.contains("ymm"), "no SIMD allowed:\n{bp_asm}");

    let pf_asm = prog
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "pf_isr")
        .map(|(_, a)| a.as_str())
        .expect("pf_isr emitted");
    assert!(pf_asm.contains("cld"), "x64 @interrupt(error_code) must emit cld:\n{pf_asm}");
    assert!(pf_asm.contains("add rsp, 8"), "error_code ISR must pop error code:\n{pf_asm}");
    assert!(pf_asm.contains("iretq"));
}

#[test]
fn arm64_interrupt_restores_elr_before_x16_and_vbar_aligns_2048() {
    let src = r#"
@repr(c)
struct Frame:
    elr: u64
    spsr: u64

@arch(arm64)
@interrupt
@requires(no_traps, max_stack_bytes(512))
fn sync_handler(frame: Ptr[Frame]):
    _ = frame

@arch(arm64)
@naked
@align(2048)
fn el1_vectors():
    unsafe:
        arm64.vector_table_16(
            (sync_handler as Ptr[void]) as u64,
            (sync_handler as Ptr[void]) as u64,
            (sync_handler as Ptr[void]) as u64,
            (sync_handler as Ptr[void]) as u64,
        )

@entry
fn efi_main() -> u64:
    unsafe:
        return (el1_vectors as Ptr[void]) as u64
"#;
    let prog = compile_source("isr_arm64.neo", src, uefi_opts(TargetArch::AArch64))
        .unwrap_or_else(|e| panic!("arm64 ISR compile failed:\n{e}"));
    let sync_asm = prog
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "sync_handler")
        .map(|(_, a)| a.as_str())
        .expect("sync_handler emitted");
    let msr_elr = sync_asm.find("msr elr_el1").expect("msr elr_el1 in epilogue");
    let ldp_x16 = sync_asm.rfind("ldp x16, x17").expect("ldp x16, x17 in epilogue");
    assert!(
        msr_elr < ldp_x16,
        "ELR_EL1/SPSR_EL1 must be restored BEFORE X16/X17:\n{sync_asm}"
    );
    assert!(sync_asm.contains("eret"));

    let vec_off = prog
        .linked
        .fn_symbols
        .iter()
        .find(|(n, _)| n == "el1_vectors")
        .map(|(_, o)| *o)
        .expect("el1_vectors symbol");
    assert_eq!(vec_off % 2048, 0, "el1_vectors must be 2048-byte aligned (got {vec_off})");
}

#[test]
fn freestanding_assert_volatile_copy_and_narrow_atomics_have_zero_neort_imports() {
    let src = r#"
@repr(c)
struct MmioBlock:
    a: u32
    b: u32
    c: u64

@entry
fn efi_main(ptr: mut Ptr[MmioBlock]) -> u64:
    mut a8 = Atomic[u8](1)
    mut a16 = Atomic[u16](2)
    mut a32 = Atomic[u32](3)
    mut a64 = Atomic[u64](4)
    _ = a8.fetch_add(1, Ordering.AcqRel)
    _ = a16.fetch_add(2, Ordering.AcqRel)
    _ = a32.fetch_xor(7, Ordering.AcqRel)
    _ = a64.fetch_xor(15, Ordering.AcqRel)
    assert(a8.load(Ordering.Acquire) == 2)
    assert(a16.load(Ordering.Acquire) == 4)
    assert(a32.load(Ordering.Acquire) == 4)
    assert(a64.load(Ordering.Acquire) == 11)

    mut src_arr: [u32, 4] = [10, 20, 30, 40]
    mut dst_arr: [Volatile[u32], 4] = [Volatile[u32](0), Volatile[u32](0), Volatile[u32](0), Volatile[u32](0)]
    unsafe:
        volatile_copy(dst_arr.as_mut_ptr() as mut Ptr[Volatile[u32]], src_arr, 4)
        mut vp = ptr as mut Ptr[Volatile[MmioBlock]]
        blk = MmioBlock(a: 1, b: 2, c: 3)
        vp[0].store(blk)
        got = vp[0].load()
        return got.c
"#;
    for arch in [TargetArch::X86_64, TargetArch::AArch64] {
        let mut opts = uefi_opts(arch);
        opts.arm64_lse = false;
        let prog = compile_source("freestanding_ops.neo", src, opts)
            .unwrap_or_else(|e| panic!("freestanding_ops failed on {arch:?}:\n{e}"));
        assert!(
            prog.linked.imports.is_empty(),
            "expected 0 neort imports on {arch:?}, got {:?}",
            prog.linked.imports
        );
        if arch == TargetArch::AArch64 {
            let asm = &prog.asm_funcs[0].1;
            assert!(
                asm.contains("ldaxr") && asm.contains("stlxr"),
                "aarch64-v8 must emit LL/SC atomics:\n{asm}"
            );
            assert!(
                !asm.contains("ldadd") && !asm.contains("ldeor"),
                "aarch64-v8 must not emit LSE atomics:\n{asm}"
            );
        }
    }
}

#[test]
fn narrow_atomics_and_fetch_xor_execute_correctly_in_jit() {
    let src = r#"
fn main() -> i32:
    mut a8 = Atomic[u8](0x10)
    mut a16 = Atomic[u16](0x1234)
    mut a64 = Atomic[u64](0xFF00)
    assert(a8.fetch_add(5, Ordering.SeqCst) == 0x10)
    assert(a8.load(Ordering.SeqCst) == 0x15)
    assert(a8.fetch_xor(0x0F, Ordering.SeqCst) == 0x15)
    assert(a8.load(Ordering.SeqCst) == 0x1A)
    assert(a16.fetch_add(0x0010, Ordering.SeqCst) == 0x1234)
    assert(a16.load(Ordering.SeqCst) == 0x1244)
    assert(a16.fetch_xor(0x00FF, Ordering.SeqCst) == 0x1244)
    assert(a16.load(Ordering.SeqCst) == 0x12BB)
    assert(a64.fetch_xor(0x0FF0, Ordering.SeqCst) == 0xFF00)
    assert(a64.load(Ordering.SeqCst) == 0xF0F0)
    return 0
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);
    let mut no_opt = CompileOptions::default();
    no_opt.opt = OptConfig::none();
    assert_eq!(run_jit_i32(src, no_opt).unwrap(), 0);
}

#[test]
fn strict_no_simd_rejects_simd_intrinsics_and_x64_syscall_trampoline_has_no_preamble() {
    let bad_simd = r#"
@!requires(no_simd)

@simd
struct Vec4:
    x: f32
    y: f32
    z: f32
    w: f32

@entry
fn efi_main(a: f32, b: f32) -> f32:
    v1 = Vec4(x: a, y: b, z: a, w: b)
    v2 = Vec4(x: b, y: a, z: b, w: a)
    v3 = v1 + v2
    return v3.x
"#;
    let err = compile_source("bad_simd.neo", bad_simd, uefi_opts(TargetArch::X86_64));
    assert!(err.is_err(), "@!requires(no_simd) must reject SIMD ops");

    let tramp = r#"
@arch(x64)
fn handler(frame: u64):
    _ = frame

@arch(x64)
@naked
fn syscall_entry():
    unsafe:
        x64.syscall_trampoline((handler as Ptr[void]) as u64, 16, 24)

@entry
fn efi_main() -> u64:
    unsafe:
        return (syscall_entry as Ptr[void]) as u64
"#;
    let prog = compile_source("tramp.neo", tramp, uefi_opts(TargetArch::X86_64))
        .unwrap_or_else(|e| panic!("tramp failed:\n{e}"));
    let asm = prog
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "syscall_entry")
        .map(|(_, a)| a.as_str())
        .expect("syscall_entry emitted");
    let first_insn = asm
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.ends_with(':'))
        .unwrap_or("");
    assert_eq!(first_insn, "swapgs", "syscall_entry must start immediately with swapgs:\n{asm}");
    assert!(asm.contains("call handler"), "syscall_entry must call handler:\n{asm}");
    assert!(asm.contains("sysretq"), "syscall_entry must end with sysretq:\n{asm}");
}

#[test]
fn debug_sym_elf_symbol_map_and_elf_coff_objects_are_valid() {
    let src = r#"
@entry
fn efi_main() -> u64:
    return 42
"#;
    let mut opts = uefi_opts(TargetArch::X86_64);
    opts.record_lines = true;
    let prog = compile_source("objs.neo", src, opts).unwrap();

    let map = emit_symbol_map(&prog.linked);
    assert!(map.contains("efi_main"), "symbol map missing efi_main:\n{map}");

    let sym_elf = emit_elf_with_symbols(&prog.linked, 0x1000, false);
    assert_eq!(&sym_elf[0..4], b"\x7FELF");
    assert_eq!(u16::from_le_bytes([sym_elf[16], sym_elf[17]]), 2); // ET_EXEC
    assert_eq!(u16::from_le_bytes([sym_elf[60], sym_elf[61]]), 6); // 6 section headers

    let elf_o = emit_elf_object(&prog.linked);
    assert_eq!(&elf_o[0..4], b"\x7FELF");
    assert_eq!(u16::from_le_bytes([elf_o[16], elf_o[17]]), 1); // ET_REL

    let coff = emit_coff_object(&prog.linked);
    assert_eq!(u16::from_le_bytes([coff[0], coff[1]]), 0x8664); // AMD64 COFF

    let pe = emit_uefi_pe(&prog.linked);
    assert_eq!(&pe[0..2], b"MZ");
}

#[test]
fn neokernel_x64_builds_and_boots_in_qemu() {
    let entry = Path::new("examples/neokernel/main.neo");

    // Compile x86-64 UEFI image and verify zero imports + zero SIMD instructions
    let mut x64_opts = uefi_opts(TargetArch::X86_64);
    x64_opts.record_lines = true;
    let x64_prog = compile_file(entry, x64_opts)
        .unwrap_or_else(|e| panic!("neokernel x64 build failed:\n{e}"));
    assert!(x64_prog.linked.imports.is_empty());
    for (name, asm) in &x64_prog.asm_funcs {
        if name == "efi_main" {
            continue;
        }
        assert!(
            !asm.contains("xmm") && !asm.contains("ymm"),
            "SIMD leaked into x64 `{name}`:\n{asm}"
        );
    }

    // Boot x86-64 UEFI kernel in 4-core QEMU if QEMU + OVMF are installed on host
    let qemu_x64 = Path::new(r"C:\Program Files\qemu\qemu-system-x86_64.exe");
    let ovmf_x64 = Path::new(r"C:\Program Files\qemu\share\edk2-x86_64-code.fd");
    if qemu_x64.is_file() && ovmf_x64.is_file() {
        let pid = std::process::id();
        let esp = std::env::temp_dir().join(format!("neoc_test_esp_x64_{pid}"));
        let log_path = std::env::temp_dir().join(format!("neoc_test_serial_x64_{pid}.log"));
        let _ = std::fs::remove_dir_all(&esp);
        let boot_dir = esp.join("EFI").join("BOOT");
        std::fs::create_dir_all(&boot_dir).unwrap();
        std::fs::write(boot_dir.join("BOOTX64.EFI"), emit_uefi_pe(&x64_prog.linked)).unwrap();
        let log_file = std::fs::File::create(&log_path).unwrap();

        let mut child = std::process::Command::new(qemu_x64)
            .args([
                "-machine", "pc",
                "-cpu", "max",
                "-smp", "4",
                "-m", "128M",
                "-net", "none",
                "-boot", "menu=on,splash-time=0",
                "-drive", &format!("if=pflash,format=raw,readonly=on,file={}", ovmf_x64.display()),
                "-drive", &format!("if=virtio,format=raw,readonly=on,file=fat:ro:{}", esp.display()),
                "-serial", "stdio",
                "-display", "none",
                "-no-reboot",
                "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
            ])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::from(log_file))
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("failed to launch qemu-system-x86_64");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while child.try_wait().unwrap().is_none() {
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                let serial = std::fs::read_to_string(&log_path).unwrap_or_default();
                let _ = std::fs::remove_dir_all(&esp);
                let _ = std::fs::remove_file(&log_path);
                panic!("qemu-system-x86_64 timed out after 20s:\n{serial}");
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let serial = std::fs::read_to_string(&log_path).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&esp);
        let _ = std::fs::remove_file(&log_path);
        for expected in [
            "[PASS] per_cpu_gs_root",
            "[PASS] mmio_volatile_and_pci",
            "[PASS] stack_align_4096",
            "[PASS] isr_breakpoint_df1_cld",
            "[PASS] freestanding_assert_ud2_recovery",
            "[PASS] vmm_4level_demand_pf",
            "[PASS] apic_timer_irq",
            "[PASS] sched_context_switch_mpmc_ipc",
            "[PASS] smp_multicore_atomics_ipi",
            "[PASS] ring3_syscall_sysretq",
            "[PASS] ALL",
        ] {
            assert!(
                serial.contains(expected),
                "missing `{expected}` in QEMU x64 serial output:\n{serial}"
            );
        }
    }
}

#[test]
fn neokernel_arm64_builds_and_boots_in_qemu() {
    let entry = Path::new("examples/neokernel/main.neo");

    // Compile AArch64-v8 UEFI image and verify zero imports + zero LSE + 2048B vector alignment
    let mut arm_opts = uefi_opts(TargetArch::AArch64);
    arm_opts.arm64_lse = false;
    let arm_prog = compile_file(entry, arm_opts)
        .unwrap_or_else(|e| panic!("neokernel arm64-v8 build failed:\n{e}"));
    assert!(arm_prog.linked.imports.is_empty());
    let vbar_off = arm_prog
        .linked
        .fn_symbols
        .iter()
        .find(|(n, _)| n == "arm64_el1_vectors")
        .map(|(_, o)| *o)
        .expect("arm64_el1_vectors symbol");
    assert_eq!(vbar_off % 2048, 0, "arm64_el1_vectors must be 2048-byte aligned");

    // Boot AArch64-v8 UEFI kernel in QEMU (`cortex-a53`) if QEMU + AArch64 OVMF are installed
    let qemu_arm = Path::new(r"C:\Program Files\qemu\qemu-system-aarch64.exe");
    let ovmf_arm = Path::new(r"C:\Program Files\qemu\share\edk2-aarch64-code.fd");
    if qemu_arm.is_file() && ovmf_arm.is_file() {
        let pid = std::process::id();
        let esp = std::env::temp_dir().join(format!("neoc_test_esp_arm64_{pid}"));
        let log_path = std::env::temp_dir().join(format!("neoc_test_serial_arm64_{pid}.log"));
        let _ = std::fs::remove_dir_all(&esp);
        let boot_dir = esp.join("EFI").join("BOOT");
        std::fs::create_dir_all(&boot_dir).unwrap();
        std::fs::write(boot_dir.join("BOOTAA64.EFI"), emit_uefi_pe(&arm_prog.linked)).unwrap();
        let log_file = std::fs::File::create(&log_path).unwrap();

        let mut child = std::process::Command::new(qemu_arm)
            .args([
                "-machine", "virt",
                "-cpu", "cortex-a53",
                "-m", "128M",
                "-net", "none",
                "-boot", "menu=on,splash-time=0",
                "-drive", &format!("if=pflash,format=raw,readonly=on,file={}", ovmf_arm.display()),
                "-drive", &format!("format=raw,readonly=on,file=fat:ro:{}", esp.display()),
                "-serial", "stdio",
                "-display", "none",
                "-no-reboot",
            ])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::from(log_file))
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("failed to launch qemu-system-aarch64");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while child.try_wait().unwrap().is_none() {
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                let serial = std::fs::read_to_string(&log_path).unwrap_or_default();
                let _ = std::fs::remove_dir_all(&esp);
                let _ = std::fs::remove_file(&log_path);
                panic!("qemu-system-aarch64 timed out after 20s:\n{serial}");
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let serial = std::fs::read_to_string(&log_path).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&esp);
        let _ = std::fs::remove_file(&log_path);
        for expected in [
            "[PASS] arm64_tpidr_el1_root",
            "[PASS] stack_align_4096",
            "[PASS] arm64_vbar_align_2048",
            "[PASS] sched_context_switch_mpmc_ipc",
            "[PASS] arm64_atomics_slab",
            "[PASS] ALL",
        ] {
            assert!(
                serial.contains(expected),
                "missing `{expected}` in QEMU arm64 serial output:\n{serial}"
            );
        }
    }
}

#[test]
fn file_attributes_enforced_formatted_and_validated() {
    // 1. `@!requires(no_alloc, no_float)` enforces across all fns in the file
    let ok_src = r#"@!requires(no_alloc, no_float, no_simd)
@!allow(unused)

fn helper(x: u64) -> u64:
    return x + 1

fn main() -> i32:
    return helper(41) as i32
"#;
    assert_eq!(run_jit_i32(ok_src, CompileOptions::default()).unwrap(), 42);

    // Formatter preserves `@!...` idempotently
    let formatted = format_source(ok_src, FmtConfig::default()).expect("format_source");
    assert!(formatted.starts_with("@!requires(no_alloc, no_float, no_simd)\n@!allow(unused)\n"));
    let formatted2 = format_source(&formatted, FmtConfig::default()).expect("format_source 2");
    assert_eq!(formatted, formatted2);

    // 2. Float inside a `@!requires(no_float)` file is rejected even without fn-level `@requires`
    let bad_float = r#"@!requires(no_float)

fn add_f(x: f32, y: f32) -> f32:
    return x + y

fn main() -> i32:
    return add_f(1.5, 2.5) as i32
"#;
    assert!(compile_source("bad_float.neo", bad_float, CompileOptions::default()).is_err());

    // 3. Misplaced `@!` after a declaration is rejected
    let bad_place = r#"fn foo():
    return

@!requires(no_alloc)

fn main() -> i32:
    return 0
"#;
    assert!(compile_source("bad_place.neo", bad_place, CompileOptions::default()).is_err());

    // 4. Conflicting `@arch` inside `@!arch(x64)` file is rejected
    let bad_arch = r#"@!arch(x64)

@arch(arm64)
fn wrong():
    return

fn main() -> i32:
    return 0
"#;
    assert!(compile_source("bad_arch.neo", bad_arch, CompileOptions::default()).is_err());

    // 5. Unsupported file attribute is rejected
    let bad_attr = r#"@!inline

fn main() -> i32:
    return 0
"#;
    assert!(compile_source("bad_attr.neo", bad_attr, CompileOptions::default()).is_err());
}

#[test]
fn array_ptrs_place_addrs_mut_ptr_writes_field_offset_and_chained_is() {
    let src = r#"
@repr(c)
struct Inner:
    vals: [u64, 4]

@repr(c)
struct Outer:
    tag: u64
    inner: Inner
    tail: u64

static_assert(field_offset(Outer, tag) == 0)
static_assert(field_offset(Outer, inner) == 8)
static_assert(field_offset(Outer, tail) == 40)
static_assert(field_offset(Outer, 2) == 40)

fn mutate_via_ptr(p: mut Ptr[Outer], idx: u64):
    unsafe:
        p.inner.vals[idx] = 100
        elem_p = p.inner.vals[idx].as_mut_ptr()
        elem_p.write(elem_p.read() + 23)
        p.tail = field_offset(Outer, tail)

fn check_chained_is(a: Option[u64], b: Option[u64]) -> u64:
    if a is Option.Some(x) && b is Option.Some(y) && x + y == 30:
        return x * y
    return 0

fn main() -> i32:
    mut o = Outer(tag: 1, inner: Inner(vals: [1, 2, 3, 4]), tail: 0)
    unsafe:
        # `array.as_ptr()` returns `Ptr[u64]`, stepping by 8 bytes per element
        ap: Ptr[u64] = o.inner.vals.as_ptr()
        assert(ap.add(2).read() == 3)
        sl = o.inner.vals.as_slice()
        assert(sl.len() == 4 && sl[3] == 4)
        mutate_via_ptr(o.as_mut_ptr(), 2)
    assert(o.inner.vals[2] == 123)
    assert(o.tail == 40)
    assert(check_chained_is(Option.Some(10), Option.Some(20)) == 200)
    assert(check_chained_is(Option.Some(10), Option.None) == 0)
    assert(check_chained_is(Option.None, Option.Some(20)) == 0)
    return 0
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);
    let mut no_opt = CompileOptions::default();
    no_opt.opt = OptConfig::none();
    assert_eq!(run_jit_i32(src, no_opt).unwrap(), 0);

    // Read-only `Ptr[Outer]` must still reject nested writes
    let bad_ro = r#"
@repr(c)
struct Inner:
    vals: [u64, 4]

@repr(c)
struct Outer:
    inner: Inner

fn bad(p: Ptr[Outer]):
    unsafe:
        p.inner.vals[0] = 5

fn main() -> i32:
    return 0
"#;
    assert!(compile_source("bad_ro.neo", bad_ro, CompileOptions::default()).is_err());
}

#[test]
fn cross_abi_win64_sysv_callee_saved_preserved() {
    let src = r#"
@extern("sysv")
fn sysv_clobber(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64:
    # Touch plenty of SysV caller-saved GP & FP regs (`rdi`, `rsi`, `xmm6..`).
    x = a * 3 + b * 5 + c * 7 + d * 11 + e * 13 + f * 17
    f1 = (a as f64) * 1.5 + (b as f64) * 2.5
    f2 = (c as f64) * 3.5 + (d as f64) * 4.5
    return x + ((f1 + f2) as u64)

@extern("win64")
fn win64_caller(a: u64, b: u64, c: u64, d: u64) -> u64:
    # Keep values (including floats) live across the `@extern("sysv")` call.
    k1 = a + 10
    k2 = b + 20
    k3 = c + 30
    k4 = d + 40
    k5 = a ^ b
    k6 = c ^ d
    k7 = a + c
    k8 = b + d
    fa = (a as f64) + 0.25
    fb = (b as f64) + 0.5
    r = sysv_clobber(a, b, c, d, k5, k6)
    return r + k1 + k2 + k3 + k4 + k5 + k6 + k7 + k8 + ((fa + fb) as u64)

fn main() -> i32:
    got = win64_caller(1, 2, 3, 4)
    # sysv_clobber(1,2,3,4,3,7):
    #   x = 3 + 10 + 21 + 44 + 39 + 119 = 236
    #   f1 = 1.5 + 5.0 = 6.5, f2 = 10.5 + 18.0 = 28.5, f1+f2 = 35.0 -> r = 271
    # k1..k8 = 11+22+33+44+3+7+4+6 = 130, fa+fb = 1.25+2.5 = 3.75 -> 3
    # total = 271 + 130 + 3 = 404
    assert(got == 404)
    return 0
"#;
    // Execute under native JIT (Win64 host calling SysV callee and vice-versa).
    #[cfg(target_arch = "x86_64")]
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);

    // Also verify compiling `@extern("win64")` on Linux target saves Win64 callee-saved regs when used.
    let mut linux_opts = CompileOptions::default();
    linux_opts.target = TargetArch::X86_64;
    linux_opts.target_os = TargetOs::Linux;
    linux_opts.emit_asm = true;
    let prog = compile_source("cross_abi_linux.neo", src, linux_opts).unwrap();
    let win_asm = prog
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "win64_caller")
        .map(|(_, a)| a.as_str())
        .unwrap();
    // Win64 function calling a SysV callee must preserve Win64 callee-saved regs clobbered by SysV.
    assert!(win_asm.contains("push rdi"), "win64_caller must save rdi:\n{win_asm}");
    assert!(win_asm.contains("push rsi"), "win64_caller must save rsi:\n{win_asm}");
    assert!(win_asm.contains("xmm6"), "win64_caller must save Win64 callee-saved xmm6..xmm15:\n{win_asm}");
    // Scratch FP regs in Win64 ABI must be xmm4/xmm5, not SysV's xmm14/xmm15 (which are only saved/restored).
    assert!(win_asm.contains("xmm4"), "win64_caller should use Win64 scratch xmm4:\n{win_asm}");
}

#[test]
fn cache_align_on_structs_fields_locals_fns_and_formatting() {
    let x64_src = r#"
@cache_align
@repr(c)
struct Slot:
    seq: Atomic[u64]
    val: u64

@repr(c)
struct Counters:
    prefix: u8
    @cache_align
    head: Atomic[u64]
    @cache_align
    tail: Atomic[u64]
    after: u8

struct Reordered:
    small_a: u8
    @cache_align
    hot: Atomic[u64]
    small_b: u8

static_assert(size_of(Slot) == 64)
static_assert(align_of(Slot) == 64)
static_assert(align_of(Counters) == 64)
static_assert(field_offset(Counters, prefix) == 0)
static_assert(field_offset(Counters, head) == 64)
static_assert(field_offset(Counters, tail) == 128)
static_assert(field_offset(Counters, after) == 192)
static_assert(size_of(Counters) == 256)
static_assert(align_of(Reordered) == 64)
static_assert(field_offset(Reordered, hot) == 0)
static_assert(field_offset(Reordered, small_a) == 64)
static_assert(field_offset(Reordered, small_b) == 65)

@cache_align
fn check_local() -> u64:
    @cache_align
    mut buf: [u64, 4] = splat(0)
    unsafe:
        return (buf.as_ptr() as u64) & 63

fn main() -> i32:
    assert(check_local() == 0)
    return 0
"#;
    let mut x64_opts = CompileOptions::default();
    x64_opts.target = TargetArch::X86_64;
    compile_source("cache_align_x64.neo", x64_src, x64_opts).expect("x64 @cache_align compiles");
    #[cfg(target_arch = "x86_64")]
    assert_eq!(run_jit_i32(x64_src, CompileOptions::default()).unwrap(), 0);

    // On AArch64, `@cache_align` uses 128-byte destructive-interference lines.
    let arm_src = r#"
@cache_align
@repr(c)
struct Slot:
    seq: Atomic[u64]
    val: u64

@repr(c)
struct Counters:
    prefix: u8
    @cache_align
    head: Atomic[u64]
    after: u8

static_assert(size_of(Slot) == 128)
static_assert(align_of(Slot) == 128)
static_assert(field_offset(Counters, head) == 128)
static_assert(field_offset(Counters, after) == 256)
static_assert(size_of(Counters) == 384)

fn main() -> i32:
    return 0
"#;
    let mut arm_opts = CompileOptions::default();
    arm_opts.target = TargetArch::AArch64;
    arm_opts.target_os = TargetOs::Linux;
    compile_source("cache_align_arm64.neo", arm_src, arm_opts).expect("arm64 @cache_align compiles");

    // Formatter must preserve `@cache_align` idempotently.
    let formatted = neoc::fmt::format_source(x64_src, neoc::fmt::FmtConfig::default()).expect("format @cache_align");
    assert!(formatted.contains("@cache_align\n"));
    let formatted2 = neoc::fmt::format_source(&formatted, neoc::fmt::FmtConfig::default()).expect("reformat @cache_align");
    assert_eq!(formatted, formatted2);

    // Negative: `@cache_align` on field of `@repr(packed)` struct is rejected.
    let bad_packed = r#"
@repr(packed)
struct BadPacked:
    @cache_align
    x: u64

fn main() -> i32:
    return 0
"#;
    assert!(compile_source("bad_packed_cache_align.neo", bad_packed, CompileOptions::default()).is_err());

    // Negative: `@cache_align(64)` rejects arguments.
    let bad_args = r#"
@cache_align(64)
struct BadArgs:
    x: u64

fn main() -> i32:
    return 0
"#;
    assert!(compile_source("bad_args_cache_align.neo", bad_args, CompileOptions::default()).is_err());
}
