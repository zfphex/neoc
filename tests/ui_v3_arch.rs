//! Verification & Adversarial Concurrency Suite for Implementation Plan v3
//! (Compiler-Integrated Zero-ID UI Architecture).

use neoc::aarch64::{Arm64EmitScratch, emit_arm64_with_mode};
use neoc::config::{CompileOptions, OptConfig, TargetArch};
use neoc::driver::{compile_file, compile_source};
use neoc::ir::*;
use neoc::link::{CodeBuf, jit::JitMemory};
use neoc::opt::{OptScratch, run_ir_opts};
use neoc::regalloc::{FramePlan, RegAllocScratch, RegAllocation, TargetDesc, allocate_regs, plan_frame_into};
use neoc::runtime::rt_ui_power_frame_report;
use neoc::x86_64::emit_x64_with_mode;

fn run_jit_src(src: &str) -> i32 {
    let compiled = compile_source("test.neo", src, CompileOptions::default())
        .unwrap_or_else(|e| panic!("compile_source failed:\n{e}"));
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    jit.call_i32(compiled.linked.entry_offset.expect("entry"))
}

#[test]
fn test_v3_callconv_ui_atomics_shrink_wrap_both_backends() {
    // Build an IR function with CallConv::Ui (pinned params 0 & 1, user param 2),
    // bb0 doing Acquire loads + fast-exit BrIf (no cross-call live-outs!),
    // bb_body (slow_entry) using a StackSlot + AtomicOrAcqRel64 + StoreRelease32 + cold block.
    let mut f = IrFunc::new();
    f.fn_id = 0;
    f.call_conv = CallConv::Ui;
    f.param_types = vec![IrType::Ptr, IrType::I64, IrType::Ptr];
    f.ret_types = vec![IrType::I64];

    let slot = f.new_slot(16, 8);
    let bb0 = f.create_block(&[IrType::Ptr, IrType::I64, IrType::Ptr]);
    let bb_fast = f.create_block(&[]);
    let bb_slow = f.create_block(&[]);
    let bb_cold = f.create_block(&[]);
    f.blocks[bb_cold.0 as usize].is_cold = true;

    let p_ui = f.block_param(bb0, 0);
    let p_tick = f.block_param(bb0, 1);
    let p_state = f.block_param(bb0, 2);

    // bb0: read Acquire32 from p_state, compare with trunc(p_tick), branch to fast_exit or slow_entry.
    f.begin_block(bb0);
    let st = f.push_inst(bb0, IrType::I32, Op::LoadAcquire32 { ptr: p_state, offset: 0 });
    let t32 = f.push_inst(bb0, IrType::I32, Op::Trunc(p_tick));
    let same = f.push_inst(bb0, IrType::I8, Op::ICmp(ICmpCond::Eq, st, t32));
    f.set_term(
        bb0,
        Term::BrIf {
            cond: same,
            then_bb: bb_fast,
            then_args: ArgRange::EMPTY,
            else_bb: bb_slow,
            else_args: ArgRange::EMPTY,
        },
    );

    // bb_fast: return 0 (no prologue, no stack slot!)
    f.begin_block(bb_fast);
    let z = f.push_inst(bb_fast, IrType::I64, Op::ConstInt(0));
    let r_fast = f.push_args(&[z]);
    f.set_term(bb_fast, Term::Ret(r_fast));

    // bb_slow: uses stack slot (escaping via runtime call) + AtomicOrAcqRel64 + StoreRelease32 + cold block.
    f.begin_block(bb_slow);
    let sp = f.push_inst(bb_slow, IrType::Ptr, Op::SlotAddr(slot));
    let one = f.push_inst(bb_slow, IrType::I64, Op::ConstInt(1));
    f.push_inst(bb_slow, IrType::Void, Op::Store { ptr: sp, offset: 0, val: p_tick });
    let rt_args = f.push_args(&[one]);
    f.push_inst(
        bb_slow,
        IrType::Void,
        Op::CallRuntime {
            func: neoc::runtime::RuntimeFn::UiDirtyMaskOr,
            args: rt_args,
        },
    );
    f.push_inst(bb_slow, IrType::Void, Op::AtomicOrAcqRel64 { ptr: p_state, offset: 8, val: one });
    let t32_b = f.push_inst(bb_slow, IrType::I32, Op::Trunc(p_tick));
    f.push_inst(bb_slow, IrType::Void, Op::StoreRelease32 { ptr: p_state, offset: 0, val: t32_b });
    let ui_val = f.push_inst(bb_slow, IrType::I64, Op::LoadAcquire64 { ptr: p_ui, offset: 0 });
    let cond_cold = f.push_inst(bb_slow, IrType::I8, Op::ICmp(ICmpCond::Eq, ui_val, one));
    f.set_term(
        bb_slow,
        Term::BrIf {
            cond: cond_cold,
            then_bb: bb_cold,
            then_args: ArgRange::EMPTY,
            else_bb: bb_cold,
            else_args: ArgRange::EMPTY,
        },
    );

    // bb_cold: return 1
    f.begin_block(bb_cold);
    let c1 = f.push_inst(bb_cold, IrType::I64, Op::ConstInt(1));
    let r_cold = f.push_args(&[c1]);
    f.set_term(bb_cold, Term::Ret(r_cold));

    verify_ir(&f).expect("Firewall #1 verify_ir must pass");
    let mut opt_sc = OptScratch::default();
    let cfg = OptConfig::default();
    run_ir_opts(&mut f, &cfg, &mut opt_sc);
    verify_ir(&f).expect("verify_ir after opt must pass");

    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let target = TargetDesc::for_arch(arch);
        let mut ra_sc = RegAllocScratch::default();
        let mut alloc = RegAllocation::default();
        allocate_regs(&f, &target, &cfg, &mut ra_sc, &mut alloc);
        let mut frame = FramePlan::default();
        plan_frame_into(&f, &target, &alloc, &cfg, &mut ra_sc, &mut frame);
        assert!(
            frame.shrink_wrap.is_some(),
            "CallConv::Ui with stack slot only in bb_slow must shrink-wrap on {arch:?}"
        );
        // Verify pinned regs are NOT saved in frame.saved_gp.
        let pinned = target.ui_pinned_gp();
        assert!(
            !frame.saved_gp.iter().any(|r| r.0 == pinned[0] || r.0 == pinned[1]),
            "CallConv::Ui must exclude pinned regs from saved_gp on {arch:?}"
        );
        let mut code = CodeBuf::new();
        match arch {
            TargetArch::AArch64 => {
                let mut esc = Arm64EmitScratch::default();
                emit_arm64_with_mode(&f, &target, &alloc, &frame, &cfg, false, &mut esc, &mut code)
                    .expect("arm64 emit failed");
            }
            TargetArch::X86_64 => {
                emit_x64_with_mode(&f, &target, &alloc, &frame, &cfg, false, &mut code)
                    .expect("x86_64 emit failed");
            }
        }
        assert!(!code.bytes().is_empty());
    }
}

#[test]
fn test_v3_frontend_ui_attrs_and_summary_prepass() {
    let src = r#"
@state
struct CounterState:
    count: i32 = 0
    label: i32 = 0

@ui
fn child_panel(s: CounterState) -> i32:
    return s.count

@ui(always)
fn root_panel(s: CounterState) -> i32:
    mut acc = child_panel(s)
    arr = [1, 2, 3]
    @positional
    loop x in arr:
        acc += x
    return acc

fn main() -> i32:
    s = CounterState(count: 10, label: 5)
    if root_panel(s) != 16:
        return 1
    return 0
"#;
    let rc = run_jit_src(src);
    assert_eq!(rc, 0);
}

#[test]
fn test_v3_gpu_uniform_skip_msl_and_spirv() {
    let src = r#"
use gpu
use math

@repr(c)
struct TileRoot:
    out: GpuSliceRw[u32]

@gpu(compute, 64, 1, 1)
fn shade_tile(root: Gpu[TileRoot]):
    tid = gpu.thread_id().x
    @uniform_skip
    if tid < 16:
        root.out[tid] = 0xFFFFFFFF as u32

fn main() -> i32:
    return 0
"#;
    let tmp = std::path::Path::new("examples/_tmp_gpu_uniform_skip.neo");
    std::fs::write(tmp, src).unwrap();
    let mut opts = CompileOptions::default();
    opts.profile = neoc::config::CompileProfile::Native;
    let res = compile_file(tmp, opts);
    let _ = std::fs::remove_file(tmp);

    let res = res.unwrap_or_else(|e| panic!("GPU compile_file failed:\n{e}"));
    assert!(!res.index.gpu_shaders.is_empty(), "expected compiled GPU shader");
    for (_, sh) in &res.index.gpu_shaders {
        match sh {
            neoc::sema::CompiledShader::Msl(msl) => {
                assert!(
                    msl.contains("simd_any("),
                    "MSL shader must emit `simd_any(` for `@uniform_skip`: {msl}"
                );
            }
            neoc::sema::CompiledShader::Spirv(spv_bytes) => {
                let words: Vec<u32> = spv_bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let has_vote_cap =
                    words.windows(2).any(|w| w[0] == ((2 << 16) | 17) && w[1] == 4428);
                let has_any_op = words.iter().any(|&w| (w & 0xFFFF) == 340);
                assert!(has_vote_cap, "SPIR-V must declare OpCapability GroupNonUniformVote (4428)");
                assert!(has_any_op, "SPIR-V must emit OpGroupNonUniformAny (340)");
            }
        }
    }
}

#[test]
fn test_v3_std_ui_z_order_sort() {
    let src = r#"
use ui.schema
use ui.tiles

fn main() -> i32:
    # Per-tile exact Z-order insertion sort
    mut prims = Table[UiPrim]()
    # Push high-Z popup FIRST (idx 0), low-Z background SECOND (idx 1)
    prims.push(UiPrim(x: 4.0, y: 4.0, w: 20.0, h: 20.0, color: UI_RED, z_key: pack_z_key(2, 0, 0), ..default))
    prims.push(UiPrim(x: 4.0, y: 4.0, w: 20.0, h: 20.0, color: UI_BLUE, z_key: pack_z_key(0, 0, 1), ..default))
    mut g = tile_grid_new(64, 64)
    tile_grid_mark_rect(mut g, 4.0, 4.0, 20.0, 20.0)
    tile_grid_bin_dirty(mut g, prims)
    assert(g.dirty_list.len == 1 && g.dirty_list[0] == 0)
    start = g.tile_offs[0] as u64
    # Low-Z background (idx 1) must be sorted BEFORE high-Z popup (idx 0)!
    assert(g.tile_prims[start] == 1)
    assert(g.tile_prims[start + 1] == 0)
    return 0
"#;
    let tmp = std::path::Path::new("examples/_tmp_ui_v3_arena_test.neo");
    std::fs::write(tmp, src).unwrap();
    let compiled = compile_file(tmp, CompileOptions::default());
    let _ = std::fs::remove_file(tmp);
    let compiled = compiled.unwrap_or_else(|e| panic!("compile_file failed:\n{e}"));
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    assert_eq!(jit.call_i32(compiled.linked.entry_offset.expect("entry")), 0);
}

#[test]
fn test_v3_power_governor_tiers_and_hysteresis() {
    assert_eq!(rt_ui_power_frame_report(0, 0), 0); // Sleep
    assert_eq!(rt_ui_power_frame_report(8, 200), 1); // CPU SIMD
    assert_eq!(rt_ui_power_frame_report(120, 4000), 2); // GPU + escalate QoS
    // 4 quiet frames de-escalate cleanly
    for _ in 0..4 {
        assert_eq!(rt_ui_power_frame_report(4, 150), 1);
    }
}

#[test]
fn test_v3_studio_demo_compiles_both_targets() {
    let demo = std::path::Path::new("examples/ui_studio_demo.neo");
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let mut opts = CompileOptions::default();
        opts.profile = neoc::config::CompileProfile::Native;
        opts.target = arch;
        let _compiled = compile_file(demo, opts)
            .unwrap_or_else(|e| panic!("ui_studio_demo.neo failed on {arch:?}:\n{e}"));
    }
}
