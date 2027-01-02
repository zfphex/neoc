//! Driver: parallel byte-range Pass 1 + lock-free multi-threaded Pass 1.5
//! with L1-hot reusable `WorkerScratch` arenas and `LocalInterner` overlays.

use crate::aarch64::{Arm64EmitScratch, Arm64Enc, Gpr as ArmGpr, emit_arm64_with_mode};
use crate::ast::{AstArena, TopItem, remap_top_item};
use crate::config::{CompileOptions, TargetArch};
use crate::diag::render_diagnostics;
use crate::ir::{IrFunc, VerifyScratch};
#[cfg(any(debug_assertions, test))]
use crate::ir::verify_ir_with;
use crate::lexer::{
    Tokens, split_top_level_chunks, split_top_level_chunks_exact,
    split_top_level_chunks_speculative,
};
use crate::link::{
    ChunkFnEntry, ChunkThunkEntry, CodeBuf, LineEntry, LinkedProgram, RelocKind, WORKER_THUNK_TAG,
    WorkerCodeChunk, compute_live_in_chunks, jit::JitMemory, link_worker_chunks_full,
};
use crate::lower::lower_fn_with_outlining;
use crate::lower::LowerScratch;
use crate::opt::{OptScratch, pass_inline_with, run_ir_opts};
use crate::parser::{
    ParserScratch, parse_body_with_scratch, scan_top_level, scan_top_level_detect_raw,
};
use crate::regalloc::{
    FramePlan, RegAllocScratch, RegAllocation, TargetDesc, allocate_regs_with_loops,
    plan_frame_into,
};
use crate::sema::{
    FnId, ProgramIndex, SemaScratch, TypedBody, check_body_with_scratch, collect_used_fns_atomic,
    emit_unused_fn_warnings,
};
use crate::span::{DiagBag, FileId, Interner, LocalInterner, SourceMap, Span};
use crate::x86_64::{Gpr as X64Gpr, X64EmitScratch, X64Enc, emit_x64_with_mode};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[inline]
fn asm_target_matches_opts(kind: crate::ast::FnKind, opts: CompileOptions) -> bool {
    match kind {
        crate::ast::FnKind::Normal | crate::ast::FnKind::Kernel => true,
        crate::ast::FnKind::Asm(crate::ast::AsmTarget::Arm64) => opts.target == TargetArch::AArch64,
        crate::ast::FnKind::Asm(crate::ast::AsmTarget::X64) => opts.target == TargetArch::X86_64,
        crate::ast::FnKind::Asm(crate::ast::AsmTarget::Avx2) => {
            opts.target == TargetArch::X86_64 && opts.use_avx2()
        }
    }
}

pub(crate) fn inline_required(
    ir: &mut IrFunc,
    callees: &[Option<IrFunc>],
    index: &ProgramIndex,
    opt_scratch: &mut OptScratch,
    diags: &mut DiagBag,
) {
    if callees.is_empty() {
        return;
    }
    if (ir.ir_flags & (crate::ir::IR_FLAG_HAS_CALLS | crate::ir::IR_FLAG_HAS_CALL_INDIRECT)) == 0 {
        return;
    }
    let maybe_remaining = pass_inline_with(ir, callees, opt_scratch);
    if !maybe_remaining {
        return;
    }
    for block in &ir.blocks {
        for i in block.insts_range() {
            let crate::ir::Op::Call { target_fn, .. } = ir.insts[i].op else {
                continue;
            };
            let Some(sig) = index.fns.get(target_fn as usize) else {
                continue;
            };
            if sig.is_inline_always {
                let span = ir.inst_meta.get(i).map_or(sig.header_span, |m| m.0);
                diags.error(
                    span,
                    "codegen.inline",
                    format!(
                        "cannot satisfy mandatory `@inline` for `{}`",
                        index.interner.resolve(sig.name)
                    ),
                );
                return;
            }
        }
    }
}

/// Precompiles `@inline` functions to optimized IR for mandatory inlining.
fn run_inline_chunk(
    chunk: &[usize],
    index: &ProgramIndex,
    file_srcs: &[&str],
    opts: CompileOptions,
    inline_opt: crate::config::OptConfig,
    used_ref: &[AtomicBool],
    scratch: &mut WorkerScratch,
    local_interner: &mut LocalInterner<'_>,
) -> (Vec<(usize, IrFunc, bool)>, Vec<Vec<u8>>) {
    let mut extra_thunks: Vec<IrFunc> = Vec::new();
    let mut w_rodata: Vec<Vec<u8>> = Vec::new();
    let mut w_out: Vec<(usize, IrFunc, bool)> = Vec::with_capacity(chunk.len());

    for &fi in chunk {
        let sig = &index.fns[fi];
        let fsrc = file_srcs
            .get(sig.header_span.file.0 as usize)
            .copied()
            .unwrap_or("");
        scratch.clear();
        local_interner.clear();
        extra_thunks.clear();
        let parsed = parse_body_with_scratch(
            fsrc,
            sig.body_span,
            &mut scratch.tokens,
            &mut scratch.ast,
            &mut scratch.parser,
            local_interner,
            &mut scratch.diags,
        );
        if scratch.diags.has_errors() {
            continue;
        }
        let fid = FnId(fi as u32);
        check_body_with_scratch(
            fsrc,
            index,
            local_interner,
            fid,
            &scratch.ast,
            parsed,
            &mut scratch.sema,
            &mut scratch.typed,
            &mut scratch.diags,
        );
        if scratch.diags.has_errors() {
            continue;
        }
        collect_used_fns_atomic(&scratch.typed, used_ref);
        if !asm_target_matches_opts(index.fns[fi].kind, opts)
            || (sig.os_mask & opts.target_os.mask()) == 0
            || (sig.arch_mask & opts.target.mask()) == 0
        {
            continue;
        }
        let has_loop_req = !scratch.ast.loop_requirements.is_empty();
        // If parse/sema emitted warnings or the function has IR/codegen contracts,
        // force the standalone copy through the full path so warnings and contracts are always checked.
        let needs_full = has_loop_req
            || !scratch.diags.items().is_empty()
            || sig.contracts.needs_inspect()
            || sig.contracts.assert_no_traps
            || (sig.forbids & (crate::config::CAP_NO_FLOAT | crate::config::CAP_NO_SIMD)) != 0;
        let ro_before = w_rodata.len();
        scratch.lower.enable_avx2 = opts.use_avx2();
        scratch.lower.freestanding = opts.is_freestanding();
        scratch.lower.target_arch = Some(opts.target);
        scratch.lower.ro_base = 0;
        scratch.lower.preinterned_file_cstrs = true;
        scratch.ir.record_meta = sig.contracts.needs_meta() || has_loop_req;
        lower_fn_with_outlining(
            fsrc,
            index,
            local_interner,
            fid,
            &scratch.ast,
            parsed,
            &mut scratch.typed,
            &mut scratch.lower,
            opts.enable_profiling,
            opts.overflow_checks_enabled(),
            &mut w_rodata,
            index.fns.len() as u32,
            &mut extra_thunks,
            true,
            &mut scratch.ir,
        );
        if !extra_thunks.is_empty() {
            w_rodata.truncate(ro_before);
            continue;
        }
        let entry_is_target = scratch.ir.blocks.iter().any(|b| match b.term {
            crate::ir::Term::Br { target, .. } => target.0 == 0,
            crate::ir::Term::BrIf {
                then_bb, else_bb, ..
            } => then_bb.0 == 0 || else_bb.0 == 0,
            _ => false,
        });
        if entry_is_target {
            w_rodata.truncate(ro_before);
            continue;
        }
        run_ir_opts(&mut scratch.ir, &inline_opt, &mut scratch.opt);
        if scratch
            .ir
            .blocks
            .iter()
            .any(|b| matches!(b.term, crate::ir::Term::TailCall { .. }))
        {
            w_rodata.truncate(ro_before);
            continue;
        }
        w_out.push((fi, scratch.ir.clone(), needs_full));
    }
    (w_out, w_rodata)
}

fn finalize_inline_irs(
    index: &ProgramIndex,
    inline_fns: &[usize],
    inline_opt: crate::config::OptConfig,
    worker_results: Vec<(Vec<(usize, IrFunc, bool)>, Vec<Vec<u8>>)>,
    rodata: &mut Vec<Vec<u8>>,
    opt_scratch: &mut OptScratch,
) -> (Vec<Option<IrFunc>>, Vec<bool>) {
    let mut out: Vec<Option<IrFunc>> = vec![None; index.fns.len()];
    let mut needs_full: Vec<bool> = vec![false; index.fns.len()];
    for (w_out, w_rodata) in worker_results {
        let ro_base = rodata.len() as u32;
        if ro_base != 0 && !w_rodata.is_empty() {
            for (fi, mut ir, nf) in w_out {
                if (ir.ir_flags & crate::ir::IR_FLAG_HAS_DATA) != 0 {
                    for inst in &mut ir.insts {
                        match &mut inst.op {
                            crate::ir::Op::DataAddr(d)
                            | crate::ir::Op::ObjcSelRef(d)
                            | crate::ir::Op::ObjcClassRef(d)
                            | crate::ir::Op::ExternDataAddr(d) => d.0 += ro_base,
                            _ => {}
                        }
                    }
                }
                out[fi] = Some(ir);
                needs_full[fi] = nf;
            }
        } else {
            for (fi, ir, nf) in w_out {
                out[fi] = Some(ir);
                needs_full[fi] = nf;
            }
        }
        rodata.extend(w_rodata);
    }

    // Flatten nested `@inline` calls (up to 8 levels deep, capped at 16K insts to prevent diamond blowup).
    const MAX_FLATTENED_INSTS: usize = 16_384;
    for _ in 0..8 {
        let mut any = false;
        for &fi in inline_fns {
            let calls_inline = out[fi].as_ref().is_some_and(|ir| {
                ir.insts.len() < MAX_FLATTENED_INSTS
                    && ir.blocks.iter().any(|b| {
                        ir.insts[b.insts_range()].iter().any(|inst| {
                            matches!(
                                inst.op,
                                crate::ir::Op::Call { target_fn, .. }
                                    if target_fn != fi as u32
                                        && out.get(target_fn as usize).is_some_and(|s| s.is_some())
                            )
                        })
                    })
            });
            if !calls_inline {
                continue;
            }
            if let Some(mut ir) = out[fi].take() {
                let before = ir.blocks.len() + ir.insts.len();
                pass_inline_with(&mut ir, &out, opt_scratch);
                if ir.blocks.len() + ir.insts.len() != before {
                    run_ir_opts(&mut ir, &inline_opt, opt_scratch);
                    any = true;
                }
                out[fi] = Some(ir);
            }
        }
        if !any {
            break;
        }
    }

    // Drop any recursive/cyclic or oversized `@inline` function so callers fail immediately in
    // `inline_required` instead of unrolling recursion up to the inline limit.
    let mut cyclic = Vec::new();
    for &fi in inline_fns {
        let has_cycle = out[fi].as_ref().is_some_and(|ir| {
            ir.blocks.iter().any(|b| {
                ir.insts[b.insts_range()].iter().any(|inst| {
                    matches!(
                        inst.op,
                        crate::ir::Op::Call { target_fn, .. }
                            if index
                                .fns
                                .get(target_fn as usize)
                                .is_some_and(|s| s.is_inline_always)
                    )
                })
            })
        });
        if has_cycle {
            cyclic.push(fi);
        }
    }
    for fi in cyclic {
        out[fi] = None;
    }

    (out, needs_full)
}

/// Runs `@inline` precompilation and Pass 1.5 codegen inside a single `std::thread::scope`
/// so each worker reuses its warmed `WorkerScratch` and `LocalInterner` across both phases.
#[allow(clippy::too_many_arguments)]
fn run_inline_and_codegen(
    index: &ProgramIndex,
    file_srcs: &[&str],
    opts: CompileOptions,
    workers: usize,
    keep_ir: bool,
    collect_stats: bool,
    used_fns: &[AtomicBool],
    inline_rodata: &mut Vec<Vec<u8>>,
    timings: &mut CompileTimings,
    mut defer_drop_items: Vec<TopItem>,
) -> Vec<WorkerCodegenOut> {
    // Pre-intern canonical file-name C strings at DataId(0..=file_names.len()) so every
    // worker and inlined callee shares identical trap_locs IDs deterministically.
    debug_assert!(inline_rodata.is_empty());
    inline_rodata.reserve(index.file_names.len() + 1);
    for name in &index.file_names {
        let mut bytes = Vec::with_capacity(name.len() + 1);
        bytes.extend_from_slice(name.as_bytes());
        bytes.push(0);
        inline_rodata.push(bytes);
    }
    inline_rodata.push(vec![0]);

    let num_fns = index.fns.len();
    let inline_fns: Vec<usize> = if opts.opt.inline {
        (0..num_fns)
            .filter(|&fi| {
                let sig = &index.fns[fi];
                sig.is_inline_always
                    && !sig.is_extern
                    && sig.gpu_stage.is_none()
                    && !(sig.test_name.is_some() && !opts.test_mode)
                    && !(sig.bench_name.is_some() && !opts.bench_mode)
                    && (!index.is_std_file(sig.header_span.file)
                        || ((sig.os_mask & opts.target_os.mask()) != 0
                            && (sig.arch_mask & opts.target.mask()) != 0
                            && asm_target_matches_opts(sig.kind, opts)))
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut inline_opt = opts.opt;
    inline_opt.tail_call = false;

    let fn_order: Option<Vec<usize>> = if workers > 1 && num_fns <= 4096 {
        let mut order: Vec<usize> = (0..num_fns).collect();
        order.sort_unstable_by(|&a, &b| {
            let la = index.fns[a]
                .body_span
                .end
                .saturating_sub(index.fns[a].body_span.start);
            let lb = index.fns[b]
                .body_span
                .end
                .saturating_sub(index.fns[b].body_span.start);
            lb.cmp(&la)
        });
        Some(order)
    } else {
        None
    };

    let next_fn = AtomicUsize::new(0);
    let fn_order_ref = fn_order.as_deref();
    let next_ref = &next_fn;

    let mut scratches = take_scratches(workers);
    let mut chunks_in = take_chunks(workers);

    if workers == 1 {
        let mut scratch = scratches.pop().unwrap();
        let chunk = chunks_in.pop().unwrap();
        let mut local_interner = LocalInterner::new(&index.interner);
        let t_inline = Instant::now();
        let (inline_irs, inline_needs_full) = if inline_fns.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let chunk_res = run_inline_chunk(
                &inline_fns,
                index,
                file_srcs,
                opts,
                inline_opt,
                used_fns,
                &mut scratch,
                &mut local_interner,
            );
            finalize_inline_irs(
                index,
                &inline_fns,
                inline_opt,
                vec![chunk_res],
                inline_rodata,
                &mut scratch.opt,
            )
        };
        let inline_ro_len = inline_rodata.len() as u32;
        timings.inline_ir = t_inline.elapsed();

        let t_cg = Instant::now();
        let res = run_codegen_worker(
            0,
            1,
            num_fns,
            inline_ro_len,
            opts,
            keep_ir,
            collect_stats,
            index,
            file_srcs,
            &inline_irs,
            &inline_needs_full,
            fn_order_ref,
            next_ref,
            used_fns,
            &mut scratch,
            &mut local_interner,
            chunk,
        );
        return_scratches(vec![scratch]);
        timings.pass15_codegen = t_cg.elapsed();
        return vec![res];
    }

    if inline_fns.len() < 8 {
        let mut scratch0 = scratches.pop().unwrap();
        let chunk0 = chunks_in.pop().unwrap();
        let mut local_interner0 = LocalInterner::new(&index.interner);
        let t_inline = Instant::now();
        let (inline_irs, inline_needs_full) = if inline_fns.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let chunk_res = run_inline_chunk(
                &inline_fns,
                index,
                file_srcs,
                opts,
                inline_opt,
                used_fns,
                &mut scratch0,
                &mut local_interner0,
            );
            finalize_inline_irs(
                index,
                &inline_fns,
                inline_opt,
                vec![chunk_res],
                inline_rodata,
                &mut scratch0.opt,
            )
        };
        let inline_ro_len = inline_rodata.len() as u32;
        timings.inline_ir = t_inline.elapsed();

        let t_cg = Instant::now();
        let inline_irs_ref = inline_irs.as_slice();
        let inline_nf_ref = inline_needs_full.as_slice();
        let (out, used_scratches) = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers - 1);
            for w in 1..workers {
                let mut scratch = scratches.pop().unwrap();
                let chunk = chunks_in.pop().unwrap();
                let drop_items = if w == 1 {
                    std::mem::take(&mut defer_drop_items)
                } else {
                    Vec::new()
                };
                handles.push(
                    std::thread::Builder::new()
                        .stack_size(4 * 1024 * 1024)
                        .spawn_scoped(s, move || {
                            if !drop_items.is_empty() {
                                drop(drop_items);
                            }
                            let mut local_interner = LocalInterner::new(&index.interner);
                            let res = run_codegen_worker(
                                w,
                                workers,
                                num_fns,
                                inline_ro_len,
                                opts,
                                keep_ir,
                                collect_stats,
                                index,
                                file_srcs,
                                inline_irs_ref,
                                inline_nf_ref,
                                fn_order_ref,
                                next_ref,
                                used_fns,
                                &mut scratch,
                                &mut local_interner,
                                chunk,
                            );
                            (res, scratch)
                        })
                        .unwrap(),
                );
            }
            let first = run_codegen_worker(
                0,
                workers,
                num_fns,
                inline_ro_len,
                opts,
                keep_ir,
                collect_stats,
                index,
                file_srcs,
                inline_irs_ref,
                inline_nf_ref,
                fn_order_ref,
                next_ref,
                used_fns,
                &mut scratch0,
                &mut local_interner0,
                chunk0,
            );
            let mut out = Vec::with_capacity(workers);
            let mut ret_scratches = Vec::with_capacity(workers);
            out.push(first);
            ret_scratches.push(scratch0);
            for h in handles {
                let (wo, sc) = h.join().unwrap();
                out.push(wo);
                ret_scratches.push(sc);
            }
            (out, ret_scratches)
        });
        return_scratches(used_scratches);
        timings.pass15_codegen = t_cg.elapsed();
        return out;
    }

    // Parallel inline + codegen in ONE `std::thread::scope`: 100% safe, zero `Arc`, zero `Mutex`,
    // warm `WorkerScratch` + `LocalInterner` carried straight from inline precompile into codegen.
    let inline_workers = workers.min(inline_fns.len().div_ceil(4)).max(1);
    let inline_chunk_size = inline_fns.len().div_ceil(inline_workers);
    type InlineChunkRes = Result<
        (Vec<(usize, IrFunc, bool)>, Vec<Vec<u8>>),
        Box<dyn std::any::Any + Send>,
    >;
    let (tx, rx) = std::sync::mpsc::channel::<(usize, InlineChunkRes)>();
    let inline_ready: std::sync::OnceLock<Option<(Vec<Option<IrFunc>>, Vec<bool>, u32)>> =
        std::sync::OnceLock::new();
    let ready_gate = (Mutex::new(false), std::sync::Condvar::new());
    let inline_fns_ref = inline_fns.as_slice();
    let inline_ready_ref = &inline_ready;
    let ready_gate_ref = &ready_gate;

    let t_inline = Instant::now();
    let mut panic_payload: Option<Box<dyn std::any::Any + Send>> = None;
    let mut t_cg = Instant::now();
    let mut scratch0 = scratches.pop().unwrap();
    let chunk0 = chunks_in.pop().unwrap();
    let (out, used_scratches) = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers - 1);
        for w in 1..inline_workers {
            let mut scratch = scratches.pop().unwrap();
            let chunk = chunks_in.pop().unwrap();
            let tx_w = tx.clone();
            let drop_items = if w == 1 {
                std::mem::take(&mut defer_drop_items)
            } else {
                Vec::new()
            };
            handles.push(s.spawn(move || {
                let mut local_interner = LocalInterner::new(&index.interner);
                let start = (w * inline_chunk_size).min(inline_fns_ref.len());
                let end = (start + inline_chunk_size).min(inline_fns_ref.len());
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_inline_chunk(
                        &inline_fns_ref[start..end],
                        index,
                        file_srcs,
                        opts,
                        inline_opt,
                        used_fns,
                        &mut scratch,
                        &mut local_interner,
                    )
                }));
                let _ = tx_w.send((w, res));
                if !drop_items.is_empty() {
                    drop(drop_items);
                }
                {
                    let mut ready = ready_gate_ref.0.lock().unwrap();
                    while !*ready {
                        ready = ready_gate_ref.1.wait(ready).unwrap();
                    }
                }
                let Some((inline_irs, inline_needs_full, inline_ro_len)) =
                    inline_ready_ref.get().and_then(|o| o.as_ref())
                else {
                    return (None, scratch);
                };
                let wo = run_codegen_worker(
                    w,
                    workers,
                    num_fns,
                    *inline_ro_len,
                    opts,
                    keep_ir,
                    collect_stats,
                    index,
                    file_srcs,
                    inline_irs,
                    inline_needs_full,
                    fn_order_ref,
                    next_ref,
                    used_fns,
                    &mut scratch,
                    &mut local_interner,
                    chunk,
                );
                (Some(wo), scratch)
            }));
        }
        drop(tx);

        let mut local_interner0 = LocalInterner::new(&index.interner);
        let end0 = inline_chunk_size.min(inline_fns_ref.len());
        let res0 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_inline_chunk(
                &inline_fns_ref[..end0],
                index,
                file_srcs,
                opts,
                inline_opt,
                used_fns,
                &mut scratch0,
                &mut local_interner0,
            )
        }));
        let mut collected: Vec<(usize, (Vec<(usize, IrFunc, bool)>, Vec<Vec<u8>>))> =
            Vec::with_capacity(inline_workers);
        match res0 {
            Ok(v) => collected.push((0, v)),
            Err(p) => panic_payload = Some(p),
        }
        for _ in 1..inline_workers {
            if let Ok((w, res)) = rx.recv() {
                match res {
                    Ok(v) => collected.push((w, v)),
                    Err(p) => {
                        if panic_payload.is_none() {
                            panic_payload = Some(p);
                        }
                    }
                }
            }
        }
        if panic_payload.is_none() {
            collected.sort_by_key(|x| x.0);
            let worker_results = collected.into_iter().map(|(_, v)| v).collect();
            let (inline_irs, inline_needs_full) = finalize_inline_irs(
                index,
                inline_fns_ref,
                inline_opt,
                worker_results,
                inline_rodata,
                &mut scratch0.opt,
            );
            let inline_ro_len = inline_rodata.len() as u32;
            let _ = inline_ready_ref.set(Some((inline_irs, inline_needs_full, inline_ro_len)));
        } else {
            let _ = inline_ready_ref.set(None);
        }
        timings.inline_ir = t_inline.elapsed();
        t_cg = Instant::now();
        {
            let mut ready = ready_gate_ref.0.lock().unwrap();
            *ready = true;
            ready_gate_ref.1.notify_all();
        }

        let first = if let Some((inline_irs, inline_needs_full, inline_ro_len)) =
            inline_ready_ref.get().and_then(|o| o.as_ref())
        {
            for w in inline_workers..workers {
                let mut scratch = scratches.pop().unwrap();
                let chunk = chunks_in.pop().unwrap();
                handles.push(s.spawn(move || {
                    let mut local_interner = LocalInterner::new(&index.interner);
                    let wo = run_codegen_worker(
                        w,
                        workers,
                        num_fns,
                        *inline_ro_len,
                        opts,
                        keep_ir,
                        collect_stats,
                        index,
                        file_srcs,
                        inline_irs,
                        inline_needs_full,
                        fn_order_ref,
                        next_ref,
                        used_fns,
                        &mut scratch,
                        &mut local_interner,
                        chunk,
                    );
                    (Some(wo), scratch)
                }));
            }
            Some(run_codegen_worker(
                0,
                workers,
                num_fns,
                *inline_ro_len,
                opts,
                keep_ir,
                collect_stats,
                index,
                file_srcs,
                inline_irs,
                inline_needs_full,
                fn_order_ref,
                next_ref,
                used_fns,
                &mut scratch0,
                &mut local_interner0,
                chunk0,
            ))
        } else {
            return_scratches(scratches);
            return_chunks(chunks_in);
            None
        };
        let mut out = Vec::with_capacity(workers);
        let mut ret_scratches = Vec::with_capacity(workers);
        if let Some(f) = first {
            out.push(f);
        }
        ret_scratches.push(scratch0);
        for h in handles {
            let (wo_opt, sc) = h.join().unwrap();
            if let Some(wo) = wo_opt {
                out.push(wo);
            }
            ret_scratches.push(sc);
        }
        (out, ret_scratches)
    });
    return_scratches(used_scratches);
    if let Some(p) = panic_payload {
        std::panic::resume_unwind(p);
    }
    timings.pass15_codegen = t_cg.elapsed();
    out
}

/// Static worst-case stack usage (WCSU) checker for `@requires(max_stack_bytes(N))`.
fn check_wcsu_contracts(index: &ProgramIndex, chunks: &[WorkerCodeChunk], diags: &mut DiagBag) {
    if !index.fns.iter().any(|s| s.contracts.max_stack_bytes.is_some()) {
        return;
    }
    let n = index.fns.len();
    let mut own_stack = vec![0u32; n];
    let mut unknown_call = vec![false; n];
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for c in chunks {
        for e in &c.fn_entries {
            if e.fn_id >= n {
                continue;
            }
            own_stack[e.fn_id] = e.stack_bytes;
            unknown_call[e.fn_id] = e.has_unknown_call;
            let rs = e.reloc_start as usize;
            let re = rs + e.reloc_len as usize;
            for &(_, tgt, kind) in &c.relocs[rs..re] {
                if matches!(kind, RelocKind::X86Rel32 | RelocKind::Arm64Branch26)
                    && (tgt & WORKER_THUNK_TAG) == 0
                    && (tgt as usize) < n
                {
                    if index.fns[tgt as usize].is_extern {
                        unknown_call[e.fn_id] = true;
                    } else {
                        edges[e.fn_id].push(tgt as usize);
                    }
                } else if matches!(kind, RelocKind::X86RuntimeRel32 | RelocKind::Arm64RuntimeBranch26) {
                    unknown_call[e.fn_id] = true;
                }
            }
        }
    }
    enum WcsuErr {
        Cycle(usize),
        UnknownCall(usize),
    }
    // Memoized DFS: 0 = unvisited, 1 = on stack (cycle), 2 = done.
    let mut state = vec![0u8; n];
    let mut memo = vec![0u64; n];
    fn dfs(
        u: usize,
        own: &[u32],
        unknown: &[bool],
        edges: &[Vec<usize>],
        state: &mut [u8],
        memo: &mut [u64],
    ) -> Result<u64, WcsuErr> {
        if state[u] == 2 {
            return Ok(memo[u]);
        }
        if state[u] == 1 {
            return Err(WcsuErr::Cycle(u));
        }
        if unknown[u] {
            return Err(WcsuErr::UnknownCall(u));
        }
        state[u] = 1;
        let mut max_child = 0u64;
        for &v in &edges[u] {
            match dfs(v, own, unknown, edges, state, memo) {
                Ok(child) => {
                    if child > max_child {
                        max_child = child;
                    }
                }
                Err(e) => {
                    state[u] = 0;
                    return Err(e);
                }
            }
        }
        let total = own[u] as u64 + max_child;
        state[u] = 2;
        memo[u] = total;
        Ok(total)
    }
    for (fi, sig) in index.fns.iter().enumerate() {
        let Some(limit) = sig.contracts.max_stack_bytes else {
            continue;
        };
        let fname = index.interner.resolve(sig.name);
        match dfs(fi, &own_stack, &unknown_call, &edges, &mut state, &mut memo) {
            Err(WcsuErr::Cycle(cyc)) => {
                let cname = index.interner.resolve(index.fns[cyc].name);
                diags.error(
                    sig.header_span,
                    "codegen.contract",
                    format!(
                        "`@requires(max_stack_bytes({limit}))` violated in `{fname}`: unbounded recursion through `{cname}`"
                    ),
                );
            }
            Err(WcsuErr::UnknownCall(unk)) => {
                let uname = index.interner.resolve(index.fns[unk].name);
                diags.error(
                    sig.header_span,
                    "codegen.contract",
                    format!(
                        "`@requires(max_stack_bytes({limit}))` violated in `{fname}`: indirect, extern, or runtime call in `{uname}` has unbounded stack usage"
                    ),
                );
            }
            Ok(total) if total > limit as u64 => {
                diags.error(
                    sig.header_span,
                    "codegen.contract",
                    format!(
                        "`@requires(max_stack_bytes({limit}))` violated in `{fname}`: worst-case stack usage is {total} bytes"
                    ),
                );
            }
            Ok(_) => {}
        }
    }
}

/// Emits a zero-frame tail-branch trampoline stub for an `extern:` function in JIT mode.
/// Returns `true` if `sym_name` resolved, `false` if unresolved.
fn emit_jit_extern_trampoline(arch: TargetArch, sym_name: &str, buf: &mut CodeBuf) -> bool {
    buf.clear();
    if let Some(addr) = crate::runtime::resolve_extern_symbol(sym_name) {
        match arch {
            TargetArch::AArch64 => {
                let mut e = Arm64Enc::new(buf);
                e.mov_imm64(ArmGpr::X16, addr as u64);
                e.br(ArmGpr::X16);
            }
            TargetArch::X86_64 => {
                let mut e = X64Enc::new(buf);
                e.mov_imm64(X64Gpr::R11, addr as u64);
                e.jmp_reg(X64Gpr::R11);
            }
        }
        true
    } else {
        match arch {
            TargetArch::AArch64 => Arm64Enc::new(buf).brk(0xFFF0),
            TargetArch::X86_64 => X64Enc::new(buf).ud2(),
        }
        false
    }
}

/// L1-hot reusable arenas owned by each Pass 1.5 worker thread.
#[repr(align(128))]
#[derive(Debug, Default)]
pub struct WorkerScratch {
    pub tokens: Tokens,
    pub ast: AstArena,
    pub parser: ParserScratch,
    pub sema: SemaScratch,
    pub typed: TypedBody,
    pub lower: LowerScratch,
    pub ir: IrFunc,
    pub verify: VerifyScratch,
    pub opt: OptScratch,
    pub ra_scratch: RegAllocScratch,
    pub alloc: RegAllocation,
    pub frame: FramePlan,
    pub arm_emit: Arm64EmitScratch,
    pub x64_emit: X64EmitScratch,
    pub diags: DiagBag,
    pub code: CodeBuf,
}

impl WorkerScratch {
    pub fn new() -> Self {
        let mut s = Self::default();
        s.tokens.items.reserve(2048);
        s.ast.exprs.reserve(512);
        s.ast.stmts.reserve(256);
        s.ast.expr_ids.reserve(512);
        s.ast.stmt_ids.reserve(256);
        s.typed.expr_types.reserve(512);
        s.typed.expr_locals.reserve(512);
        s.typed.call_targets.reserve(512);
        s.typed.field_targets.reserve(512);
        s.typed.stmt_locals.reserve(256);
        s.ir.blocks.reserve(64);
        s.ir.insts.reserve(512);
        s.ir.value_types.reserve(512);
        s.ir.val_def.reserve(512);
        s.ir.args.reserve(512);
        s.alloc.locs.reserve(512);
        s.alloc.intervals.reserve(512);
        s
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.ast.clear();
        self.parser.clear();
        self.sema.clear();
        self.typed.clear();
        self.lower.clear();
        self.ir.clear();
        self.opt.clear();
        self.ra_scratch.clear();
        self.alloc.clear();
        self.diags.clear();
        self.code.clear();
    }
}

/// Phase-by-phase compile telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompileTimings {
    pub io_load: Duration,
    pub source_map: Duration,
    pub pass1_scan: Duration,
    pub pass1_merge: Duration,
    pub pass1_sema: Duration,
    pub preload_libs: Duration,
    pub inline_ir: Duration,
    pub pass15_codegen: Duration,
    pub cg_merge: Duration,
    pub link: Duration,
    /// Worker-0 sub-phase breakdown: [parse, sema, lower, opt, regalloc, emit].
    pub p15_sub: [Duration; 6],
}

/// Compilation output including linked machine code and telemetry.
pub struct CompiledProgram {
    pub sources: SourceMap,
    pub index: ProgramIndex,
    pub linked: LinkedProgram,
    pub rodata: Vec<Vec<u8>>,
    /// Per-function assembly listings `(fn_name, asm_text)` populated when `CompileOptions::emit_asm` is `true`.
    pub asm_funcs: Vec<(String, String)>,
    pub inspect_reports: Vec<crate::inspect::FnLoweringReport>,
    pub fn_stats: Vec<(u32, u16)>,
    pub total_spills: usize,
    pub timings: CompileTimings,
    pub diags: DiagBag,
}

impl CompiledProgram {
    /// Registers this compiled JIT image with the OS crash handler (Windows VEH / macOS signals).
    pub fn install_crash_guard(&self, jit: &JitMemory) -> crate::link::jit::CrashGuard<'_> {
        fn lookup(prog: &CompiledProgram, rel_pc: usize) -> Option<crate::link::jit::CrashSym<'_>> {
            let mut best_fi: Option<usize> = None;
            let mut best_off: usize = 0;
            for (fi, &off) in prog.linked.fn_offsets.iter().enumerate() {
                if off <= rel_pc && (best_fi.is_none() || off >= best_off) {
                    best_fi = Some(fi);
                    best_off = off;
                }
            }
            let fi = best_fi?;
            if let Some(sig) = prog.index.fns.get(fi) {
                let name = prog.index.interner.resolve(sig.name);
                let (file, line) = match prog.sources.line_col(sig.header_span) {
                    Some((sf, lc)) => (sf, lc.line),
                    None => ("", 0),
                };
                Some(crate::link::jit::CrashSym {
                    name,
                    file,
                    line,
                    fn_offset: best_off,
                })
            } else {
                Some(crate::link::jit::CrashSym {
                    name: "__thunk",
                    file: "",
                    line: 0,
                    fn_offset: best_off,
                })
            }
        }
        crate::link::jit::CrashGuard::install(jit.base_addr(), jit.code_len(), self, lookup)
    }
}

/// Resolves `@fn#<id>` placeholders emitted by `Arm64Enc` / `X64Enc` into function names.
fn resolve_asm_fn_refs(raw: &str, index: &ProgramIndex) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(pos) = rest.find("@fn#") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 4..];
        let digits_len = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len > 0 {
            if let Ok(id) = after[..digits_len].parse::<usize>() {
                if let Some(sig) = index.fns.get(id) {
                    out.push_str(index.interner.resolve(sig.name));
                } else {
                    use std::fmt::Write;
                    let _ = write!(out, "__thunk_{}", id.saturating_sub(index.fns.len()));
                }
                rest = &after[digits_len..];
                continue;
            }
        }
        out.push_str("@fn#");
        rest = after;
    }
    out.push_str(rest);
    out
}

struct WorkerCodegenOut {
    chunk: WorkerCodeChunk,
    fn_irs: Vec<(usize, IrFunc)>,
    thunk_irs: Vec<IrFunc>,
    diags: DiagBag,
    inspect: Vec<crate::inspect::FnLoweringReport>,
    asm_fns: Vec<(usize, String)>,
    thunk_asm: Vec<String>,
    fn_stats: Vec<(usize, (u32, u16))>,
    unresolved: Vec<usize>,
    sub: [Duration; 6],
}

static SCRATCH_CACHE: Mutex<Vec<Box<WorkerScratch>>> = Mutex::new(Vec::new());
static CHUNK_CACHE: Mutex<Vec<WorkerCodeChunk>> = Mutex::new(Vec::new());

fn take_scratches(n: usize) -> Vec<Box<WorkerScratch>> {
    let mut cache = SCRATCH_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(cache.pop().unwrap_or_else(|| Box::new(WorkerScratch::new())));
    }
    out
}

fn return_scratches(items: Vec<Box<WorkerScratch>>) {
    let cap = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut cache = SCRATCH_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    for s in items {
        if cache.len() >= cap {
            break;
        }
        cache.push(s);
    }
}

fn take_chunks(n: usize) -> Vec<WorkerCodeChunk> {
    let mut cache = CHUNK_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if let Some(mut c) = cache.pop() {
            c.clear();
            out.push(c);
        } else {
            out.push(WorkerCodeChunk::default());
        }
    }
    out
}

fn return_chunks(chunks: Vec<WorkerCodeChunk>) {
    let cap = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut cache = CHUNK_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    for mut c in chunks {
        if cache.len() >= cap {
            break;
        }
        c.clear();
        cache.push(c);
    }
}

/// Compilation failure bundling diagnostics together with the `SourceMap`
/// needed to render exact file/line/column snippets and underlines.
#[derive(Debug)]
pub struct CompileError {
    pub sources: SourceMap,
    pub diags: DiagBag,
}

impl CompileError {
    pub fn new(sources: SourceMap, diags: DiagBag) -> Self {
        Self { sources, diags }
    }

    pub fn from_source(name: &str, src: &str, diags: DiagBag) -> Self {
        let mut sources = SourceMap::new();
        sources.add_file(name, src);
        Self { sources, diags }
    }

    pub fn items(&self) -> &[crate::span::Diagnostic] {
        self.diags.items()
    }

    pub fn has_errors(&self) -> bool {
        self.diags.has_errors()
    }

    pub fn has_rule(&self, rule: &str) -> bool {
        self.diags.has_rule(rule)
    }

    pub fn error_count(&self) -> usize {
        self.diags.error_count()
    }

    pub fn warning_count(&self) -> usize {
        self.diags.warning_count()
    }

    pub fn render(&self) -> String {
        render_diagnostics(&self.diags, &self.sources)
    }
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.render())
    }
}

impl std::error::Error for CompileError {}

fn compile_source_multi(
    name: &str,
    src: &str,
    opts: CompileOptions,
    keep_ir: bool,
) -> Result<(CompiledProgram, Vec<IrFunc>), CompileError> {
    let mut timings = CompileTimings::default();
    let t_sm = Instant::now();
    let mut sources = SourceMap::new();
    let file_id = sources.add_file(name, src);
    timings.source_map = t_sm.elapsed();
    let mut diags = DiagBag::new();
    let mut interner = Interner::with_capacity(256);

    let t_p1 = Instant::now();
    let items = scan_top_level(src, 0, src.len(), file_id, &mut interner, &mut diags);
    timings.pass1_scan = t_p1.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }

    let index = ProgramIndex::new(interner, opts.profile, opts.target_simd_bytes);
    compile_files_core(sources, index, items, opts, timings, diags, keep_ir)
}

/// Compiles a Neolang source string. Automatically engages parallel Pass 1 &
/// Pass 1.5 when the input is large enough to benefit from multi-threading.
pub fn compile_source(
    name: &str,
    src: &str,
    opts: CompileOptions,
) -> Result<CompiledProgram, CompileError> {
    if !opts.aot && !opts.emit_asm && !opts.inspect && !opts.bench_mode && src.len() >= 128 * 1024 {
        compile_source_parallel(name, src, opts)
    } else {
        let (prog, _) = compile_source_multi(name, src, opts, false)?;
        Ok(prog)
    }
}

/// Compiles a source string and returns both native code and optimized IR
/// (used by Firewall #3 differential interpreter tests).
pub fn compile_source_with_ir(
    name: &str,
    src: &str,
    opts: CompileOptions,
) -> Result<(CompiledProgram, Vec<IrFunc>), CompileError> {
    compile_source_multi(name, src, opts, true)
}

/// Compilation output with code linked directly into executable `JitMemory`
/// (zero intermediate code buffer copy).
pub struct CompiledJitProgram {
    pub index: ProgramIndex,
    pub jit: JitMemory,
    pub entry_offset: Option<usize>,
    pub total_spills: usize,
    pub timings: CompileTimings,
    pub diags: DiagBag,
}

/// Populates AOT/JIT link metadata and enforces freestanding zero-import rules.
fn finish_linked_program(
    index: &ProgramIndex,
    opts: CompileOptions,
    linked: &mut LinkedProgram,
    diags: &mut DiagBag,
) {
    populate_link_metadata(index, opts.target_os.mask(), linked);
    if opts.is_freestanding() && !linked.imports.is_empty() {
        let syms: Vec<&str> = linked.imports.iter().map(|i| i.name.as_str()).collect();
        diags.error(
            Span::DUMMY,
            "link.freestanding",
            format!(
                "freestanding build cannot depend on external or runtime symbol(s): {}",
                syms.join(", ")
            ),
        );
    }
}

/// Multi-threaded parallel 1.5-pass compiler linking directly into `JitMemory`
/// (zero intermediate code buffer copy; ideal for `neoc run` & JIT benchmarks).
pub fn compile_source_parallel_jit(
    src: &str,
    opts: CompileOptions,
) -> Result<CompiledJitProgram, CompileError> {
    let (index, chunks, inline_rodata, total_spills, mut timings, mut diags) =
        compile_borrowed_core("<input>", src, opts)
            .map_err(|d| CompileError::from_source("<input>", src, d))?;
    check_wcsu_contracts(&index, &chunks, &mut diags);
    if diags.has_errors() {
        return Err(CompileError::from_source("<input>", src, diags));
    }
    let t_link = Instant::now();
    let num_fns = index.fns.len();
    let entry_idx = index.entry_fn.map(|f| f.0 as usize);
    let (jit, entry_offset) =
        JitMemory::link_worker_chunks(opts.target, &chunks, &inline_rodata, num_fns, entry_idx)
            .map_err(|e| {
                diags.error(Span::DUMMY, "link", e);
                CompileError::from_source("<input>", src, diags.clone())
            })?;
    return_chunks(chunks);
    timings.link = t_link.elapsed();
    Ok(CompiledJitProgram {
        index,
        jit,
        entry_offset,
        total_spills,
        timings,
        diags,
    })
}

/// Multi-threaded parallel 1.5-pass compiler designed for millisecond-scale builds
/// on multi-million-line codebases (zero global token array, zero global AST).
pub fn compile_source_parallel(
    name: &str,
    src: &str,
    opts: CompileOptions,
) -> Result<CompiledProgram, CompileError> {
    let (index, chunks, inline_rodata, total_spills, mut timings, mut diags) =
        compile_borrowed_core(name, src, opts)
            .map_err(|d| CompileError::from_source(name, src, d))?;
    check_wcsu_contracts(&index, &chunks, &mut diags);
    if diags.has_errors() {
        return Err(CompileError::from_source(name, src, diags));
    }

    // --- Linear Link ---
    let t_link = Instant::now();
    let num_fns = index.fns.len();
    let entry_idx = index.entry_fn.map(|f| f.0 as usize);
    let mut linked = link_worker_chunks_full(
        opts.target,
        &chunks,
        &inline_rodata,
        num_fns,
        entry_idx,
        &[],
        false,
        None,
    )
    .map_err(|e| {
        diags.error(Span::DUMMY, "link", e);
        CompileError::from_source(name, src, diags.clone())
    })?;
    finish_linked_program(&index, opts, &mut linked, &mut diags);
    if diags.has_errors() {
        return Err(CompileError::from_source(name, src, diags));
    }
    return_chunks(chunks);
    timings.link = t_link.elapsed();

    let mut sources = SourceMap::new();
    if diags.items().is_empty() {
        sources.add_file(name, String::new()); // Don't duplicate 50 MB source string on clean builds!
    } else {
        sources.add_file(name, src);
    }

    Ok(CompiledProgram {
        sources,
        index,
        linked,
        rodata: Vec::new(),
        asm_funcs: Vec::new(),
        inspect_reports: Vec::new(),
        fn_stats: Vec::new(),
        total_spills,
        timings,
        diags,
    })
}

/// Zero-copy borrowed-`&str` frontend feeding the unified `run_codegen_worker` backend
/// (preserves zero-copy mmap for multi-million-line single-file inputs).
#[allow(clippy::type_complexity)]
fn compile_borrowed_core(
    name: &str,
    src: &str,
    opts: CompileOptions,
) -> Result<
    (
        ProgramIndex,
        Vec<WorkerCodeChunk>,
        Vec<Vec<u8>>,
        usize,
        CompileTimings,
        DiagBag,
    ),
    DiagBag,
> {
    let mut timings = CompileTimings::default();
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let file_id = FileId(0);
    let mut diags = DiagBag::new();

    // --- Pass 1: Parallel Column-0 Byte-Range Scan (skips all function bodies!) ---
    let t_p1 = Instant::now();
    let mut byte_chunks = split_top_level_chunks_speculative(src.as_bytes(), num_threads);
    let mut exact_raw = false;
    let (all_items, master_interner) = loop {
        let Some((&(start0, end0), rest)) = byte_chunks.split_first() else {
            timings.pass1_scan = t_p1.elapsed();
            break (Vec::new(), Interner::with_capacity(256));
        };
        let (items0, mut master_interner, diags0, rest_results, any_raw) = if rest.is_empty() {
            let mut local_interner = Interner::with_capacity(1024);
            let mut local_diags = DiagBag::new();
            let (items, saw_raw) = scan_top_level_detect_raw(
                src,
                start0,
                end0,
                file_id,
                exact_raw,
                &mut local_interner,
                &mut local_diags,
            );
            (items, local_interner, local_diags, Vec::new(), saw_raw)
        } else {
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(rest.len());
                for &(start, end) in rest {
                    handles.push(s.spawn(move || {
                        let mut local_interner = Interner::with_capacity(1024);
                        let mut local_diags = DiagBag::new();
                        let (items, saw_raw) = scan_top_level_detect_raw(
                            src,
                            start,
                            end,
                            file_id,
                            exact_raw,
                            &mut local_interner,
                            &mut local_diags,
                        );
                        (items, local_interner, local_diags, saw_raw)
                    }));
                }
                let mut int0 = Interner::with_capacity(1024);
                let mut d0 = DiagBag::new();
                let (items0, mut any_raw) = scan_top_level_detect_raw(
                    src,
                    start0,
                    end0,
                    file_id,
                    exact_raw,
                    &mut int0,
                    &mut d0,
                );
                let mut rest_out = Vec::with_capacity(handles.len());
                for h in handles {
                    let (it, li, ld, sr) = h.join().unwrap();
                    any_raw |= sr;
                    rest_out.push((it, li, ld));
                }
                (items0, int0, d0, rest_out, any_raw)
            })
        };
        if !exact_raw && any_raw && byte_chunks.len() > 1 {
            byte_chunks = split_top_level_chunks_exact(src.as_bytes(), num_threads);
            exact_raw = true;
            continue;
        }
        timings.pass1_scan = t_p1.elapsed();
        let t_p1_merge = Instant::now();
        diags = diags0;
        let extra_items: usize = rest_results.iter().map(|(it, _, _)| it.len()).sum();
        let mut all_items = items0;
        all_items.reserve(extra_items);
        for (mut items, local_int, local_diags) in rest_results {
            diags.extend(local_diags);
            let remap = master_interner.merge_from(&local_int);
            for item in &mut items {
                remap_top_item(item, &remap);
            }
            all_items.extend(items);
        }
        timings.pass1_merge = t_p1_merge.elapsed();
        break (all_items, master_interner);
    };
    if diags.has_errors() {
        return Err(diags);
    }

    // --- Pass 1 Sema: Immutable ProgramIndex (TypeMeta + FnSigs) ---
    let t_sema = Instant::now();
    let mut index = ProgramIndex::new(master_interner, opts.profile, opts.target_simd_bytes);
    index.set_target_os(opts.target_os);
    index.set_target_arch(opts.target);
    index.file_names.push(name.to_string());
    if src.len() <= 8 * 1024 * 1024 {
        index
            .file_line_starts
            .push(std::sync::Arc::new(crate::span::compute_line_starts(src.as_bytes())));
    }
    index.register_items(src, &all_items, &mut diags);
    drop(all_items);
    if !diags.has_errors() && index.has_gpu_fns {
        crate::gpu_msl::compile_all_gpu_shaders(&mut index, src, &mut diags);
    }
    timings.pass1_sema = t_sema.elapsed();
    if diags.has_errors() {
        return Err(diags);
    }

    let t_preload = Instant::now();
    if !opts.aot && opts.preload_jit_libs {
        preload_jit_link_libs(&index, opts.target_os.mask());
    }
    timings.preload_libs = t_preload.elapsed();

    let num_fns = index.fns.len();
    let workers = num_threads.min(num_fns.max(1));
    let used_fns: Vec<AtomicBool> = (0..num_fns).map(|_| AtomicBool::new(false)).collect();
    let mut inline_rodata = Vec::new();
    let worker_outputs = run_inline_and_codegen(
        &index,
        &[src],
        opts,
        workers,
        false,
        false,
        &used_fns,
        &mut inline_rodata,
        &mut timings,
        Vec::new(),
    );

    let t_cg_merge = Instant::now();
    let mut chunks = Vec::with_capacity(worker_outputs.len());
    let mut total_spills = 0usize;
    let mut unresolved_externs: Vec<usize> = Vec::new();
    timings.p15_sub = [Duration::ZERO; 6];
    for wo in worker_outputs {
        for i in 0..6 {
            timings.p15_sub[i] += wo.sub[i];
        }
        diags.extend(wo.diags);
        total_spills += wo.chunk.total_spills;
        unresolved_externs.extend(wo.unresolved);
        chunks.push(wo.chunk);
    }
    if !unresolved_externs.is_empty() {
        for fi in unresolved_externs {
            let fid = fi as u32;
            let reachable = index.entry_fn.map(|e| e.0) == Some(fid)
                || chunks.iter().any(|c| c.relocs.iter().any(|r| r.1 == fid));
            if reachable {
                let sig = &index.fns[fi];
                let sym_name = index.interner.resolve(sig.name);
                diags.error(
                    sig.header_span,
                    "link",
                    format!(
                        "unresolved extern symbol `{sym_name}` (pass `--load=<lib>` or check the exported name)"
                    ),
                );
            }
        }
    }
    if diags.has_errors() {
        return Err(diags);
    }
    emit_unused_fn_warnings(
        &index,
        |i| used_fns[i].load(Ordering::Relaxed),
        None,
        &mut diags,
    );
    timings.cg_merge = t_cg_merge.elapsed();

    Ok((index, chunks, inline_rodata, total_spills, timings, diags))
}

/// Compiles and executes `fn main() -> i32` via JIT on the host architecture.
pub fn run_jit_i32(src: &str, opts: CompileOptions) -> Result<i32, String> {
    let compiled = compile_source("<jit>", src, opts).map_err(|e| e.to_string())?;
    let entry = compiled
        .linked
        .entry_offset
        .ok_or_else(|| "no `main` function found".to_string())?;
    let jit = JitMemory::from_linked(&compiled.linked)?;
    let _guard = compiled.install_crash_guard(&jit);
    Ok(jit.call_i32(entry))
}

/// Compiles and executes `fn main() -> i64` via JIT on the host architecture.
pub fn run_jit_i64(src: &str, opts: CompileOptions) -> Result<i64, String> {
    let compiled = compile_source("<jit>", src, opts).map_err(|e| e.to_string())?;
    let entry = compiled
        .linked
        .entry_offset
        .ok_or_else(|| "no `main` function found".to_string())?;
    let jit = JitMemory::from_linked(&compiled.linked)?;
    let _guard = compiled.install_crash_guard(&jit);
    Ok(jit.call_i64(entry))
}

/// Result of executing a single `@test` function via the JIT.
#[derive(Clone, Debug)]
pub struct TestRunResult {
    pub name: String,
    pub passed: bool,
    pub error: Option<String>,
    pub elapsed: Duration,
}

/// Summary of a `@test` suite execution (`neoc test`).
#[derive(Clone, Debug)]
pub struct TestSuiteReport {
    pub compile_time: Duration,
    pub results: Vec<TestRunResult>,
}

impl TestSuiteReport {
    pub fn passed_count(&self) -> usize {
        self.results.iter().filter(|r| r.passed).count()
    }
    pub fn failed_count(&self) -> usize {
        self.results.iter().filter(|r| !r.passed).count()
    }
    pub fn all_passed(&self) -> bool {
        self.results.iter().all(|r| r.passed)
    }
}

pub fn run_compiled_tests(prog: &CompiledProgram) -> Result<TestSuiteReport, String> {
    run_compiled_tests_filtered(prog, None)
}

pub fn run_compiled_tests_filtered(
    prog: &CompiledProgram,
    fn_filter: Option<&str>,
) -> Result<TestSuiteReport, String> {
    let compile_time = prog.timings.pass1_scan
        + prog.timings.pass1_sema
        + prog.timings.pass15_codegen
        + prog.timings.link;
    if prog.index.test_fns.is_empty() {
        return Ok(TestSuiteReport {
            compile_time,
            results: Vec::new(),
        });
    }
    let jit = JitMemory::from_linked(&prog.linked)?;
    let _guard = prog.install_crash_guard(&jit);
    let mut results = Vec::with_capacity(prog.index.test_fns.len());
    for (fid, tname) in &prog.index.test_fns {
        if let Some(f) = fn_filter {
            let fn_name = prog.index.interner.resolve(prog.index.fns[fid.0 as usize].name);
            if f != tname && f != fn_name {
                continue;
            }
        }
        let off = prog
            .linked
            .fn_offsets
            .get(fid.0 as usize)
            .copied()
            .ok_or_else(|| format!("missing linked code offset for `@test` `{tname}`"))?;
        let fn_ptr = jit.fn_ptr(off);
        let ret_ty = prog.index.fns[fid.0 as usize].ret_ty;
        let result_size = if ret_ty != crate::sema::TypeId::VOID {
            Some(prog.index.type_meta(ret_ty).size as usize)
        } else {
            None
        };
        let t0 = Instant::now();
        let outcome = crate::runtime::run_jit_test_catching(fn_ptr, result_size);
        let elapsed = t0.elapsed();
        match outcome {
            Ok(()) => results.push(TestRunResult {
                name: tname.clone(),
                passed: true,
                error: None,
                elapsed,
            }),
            Err(msg) => results.push(TestRunResult {
                name: tname.clone(),
                passed: false,
                error: Some(msg),
                elapsed,
            }),
        }
    }
    Ok(TestSuiteReport {
        compile_time,
        results,
    })
}

pub fn run_jit_tests(src: &str, mut opts: CompileOptions) -> Result<TestSuiteReport, String> {
    opts.test_mode = true;
    let compiled = compile_source("<test>", src, opts).map_err(|e| e.to_string())?;
    run_compiled_tests(&compiled)
}

pub fn run_jit_tests_filtered(
    src: &str,
    mut opts: CompileOptions,
    fn_filter: Option<&str>,
) -> Result<TestSuiteReport, String> {
    opts.test_mode = true;
    let compiled = compile_source("<test>", src, opts).map_err(|e| e.to_string())?;
    run_compiled_tests_filtered(&compiled, fn_filter)
}

#[derive(Clone, Debug)]
pub struct BenchRunResult {
    pub name: String,
    pub fn_name: String,
    pub iters: u64,
    pub ns_per_iter: f64,
    pub cyc_per_iter: f64,
    pub code_bytes: u32,
    pub num_spills: u16,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct BenchSuiteReport {
    pub compile_time: Duration,
    pub results: Vec<BenchRunResult>,
}

/// Executes all `@bench` functions in an already-compiled program via the JIT,
/// measuring wall time and calibrated hardware `clock_cycles()`.
pub fn run_compiled_benches(
    prog: &CompiledProgram,
    fn_filter: Option<&str>,
) -> Result<BenchSuiteReport, String> {
    let compile_time = prog.timings.pass1_scan
        + prog.timings.pass1_sema
        + prog.timings.pass15_codegen
        + prog.timings.link;
    if prog.index.bench_fns.is_empty() {
        return Ok(BenchSuiteReport {
            compile_time,
            results: Vec::new(),
        });
    }
    let jit = JitMemory::from_linked(&prog.linked)?;
    let _guard = prog.install_crash_guard(&jit);
    let mut results = Vec::with_capacity(prog.index.bench_fns.len());
    for (fid, bname) in &prog.index.bench_fns {
        let fn_name = prog
            .index
            .interner
            .resolve(prog.index.fns[fid.0 as usize].name)
            .to_string();
        if let Some(f) = fn_filter {
            if f != bname && f != fn_name {
                continue;
            }
        }
        let off = prog
            .linked
            .fn_offsets
            .get(fid.0 as usize)
            .copied()
            .ok_or_else(|| format!("missing linked code offset for `@bench` `{bname}`"))?;
        let (code_bytes, num_spills) = prog.fn_stats.get(fid.0 as usize).copied().unwrap_or((0, 0));

        let fn_ptr = jit.fn_ptr(off);
        if let Err(msg) = crate::runtime::run_jit_test_catching(fn_ptr, None) {
            results.push(BenchRunResult {
                name: bname.clone(),
                fn_name,
                iters: 0,
                ns_per_iter: 0.0,
                cyc_per_iter: 0.0,
                code_bytes,
                num_spills,
                error: Some(msg),
            });
            continue;
        }

        let iters = if let Some(n) = prog.index.fns[fid.0 as usize].bench_iters {
            n
        } else {
            // Warmup + calibration to span ~15ms.
            let cal_t0 = Instant::now();
            let _ = jit.call_i64(off);
            let _ = jit.call_i64(off);
            let _ = jit.call_i64(off);
            let cal_ns = cal_t0.elapsed().as_nanos().max(1) as u64;
            let single_ns = (cal_ns / 3).max(1);
            (15_000_000u64 / single_ns).clamp(10, 500_000)
        };

        let c0 = crate::runtime::core::rt_clock_cycles();
        let t0 = Instant::now();
        let mut sink = 0i64;
        for _ in 0..iters {
            sink = sink.wrapping_add(jit.call_i64(off));
        }
        let elapsed = t0.elapsed();
        let c1 = crate::runtime::core::rt_clock_cycles();
        std::hint::black_box(sink);

        let ns_per_iter = (elapsed.as_nanos() as f64) / (iters as f64);
        let cyc_per_iter = (c1.saturating_sub(c0) as f64) / (iters as f64);
        results.push(BenchRunResult {
            name: bname.clone(),
            fn_name,
            iters,
            ns_per_iter,
            cyc_per_iter,
            code_bytes,
            num_spills,
            error: None,
        });
    }
    Ok(BenchSuiteReport {
        compile_time,
        results,
    })
}

pub fn run_jit_benches(
    src: &str,
    mut opts: CompileOptions,
    fn_filter: Option<&str>,
) -> Result<BenchSuiteReport, String> {
    opts.bench_mode = true;
    let compiled = compile_source("<bench>", src, opts).map_err(|e| e.to_string())?;
    run_compiled_benches(&compiled, fn_filter)
}

/// Directory-as-package compiler with Go-style imports (`items.use.package`, `items.use.forms`):
/// Loads all `.neo` files in `pkg_dir` (package 0) and any imported packages (`use a.b` or
/// `use a.b as alias`) into separate `FileId`s and `PackageId`s with per-file import tables.
pub fn compile_package(
    pkg_dir: &std::path::Path,
    opts: CompileOptions,
) -> Result<CompiledProgram, CompileError> {
    use crate::ast::UseForm;
    use crate::sema::PackageId;
    use rustc_hash::FxHashMap;
    use std::path::{Path, PathBuf};

    let mut sources = SourceMap::new();
    let mut diags = DiagBag::new();
    let mut interner = Interner::with_capacity(512);
    let mut pkg_map: FxHashMap<PathBuf, PackageId> = FxHashMap::default();
    let mut file_pkgs: Vec<PackageId> = Vec::new();
    let mut file_is_std: Vec<bool> = Vec::new();
    let mut file_imports: Vec<Vec<(crate::span::SymId, PackageId)>> = Vec::new();
    let mut all_items: Vec<TopItem> = Vec::new();

    fn resolve_pkg_target(root: &Path, segs: &[String]) -> Option<(PathBuf, bool)> {
        let mut rel = PathBuf::new();
        for s in segs {
            rel.push(s);
        }
        let local_cands = [root.join(&rel), root.join(&rel).with_extension("neo")];
        if let Some(c) = local_cands.into_iter().find(|c| c.is_dir() || c.is_file()) {
            return Some((c, false));
        }
        let std_cands = [
            PathBuf::from("std").join(&rel),
            PathBuf::from("std").join(&rel).with_extension("neo"),
        ];
        std_cands
            .into_iter()
            .find(|c| c.is_dir() || c.is_file())
            .map(|c| (c, true))
    }

    #[allow(clippy::too_many_arguments)]
    fn load_pkg(
        root: &Path,
        target: &Path,
        is_std: bool,
        pkg_map: &mut FxHashMap<PathBuf, PackageId>,
        sources: &mut SourceMap,
        file_pkgs: &mut Vec<PackageId>,
        file_is_std: &mut Vec<bool>,
        file_imports: &mut Vec<Vec<(crate::span::SymId, PackageId)>>,
        all_items: &mut Vec<TopItem>,
        interner: &mut Interner,
        diags: &mut DiagBag,
    ) -> PackageId {
        let canon = target.canonicalize().unwrap_or_else(|_| target.to_path_buf());
        if let Some(&pid) = pkg_map.get(&canon) {
            return pid;
        }
        let pid = PackageId(pkg_map.len() as u32);
        pkg_map.insert(canon, pid);

        let files: Vec<PathBuf> = if target.is_file() {
            vec![target.to_path_buf()]
        } else {
            let Ok(entries) = std::fs::read_dir(target) else {
                diags.error(
                    Span::DUMMY,
                    "items.use.package",
                    format!("cannot read package directory `{}`", target.display()),
                );
                return pid;
            };
            let mut fs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("neo"))
                .collect();
            fs.sort();
            fs
        };

        let mut pending_uses: Vec<(FileId, Vec<String>, crate::span::SymId, Span)> = Vec::new();
        for fpath in files {
            let Ok(text) = std::fs::read_to_string(&fpath) else {
                continue;
            };
            let fid = sources.add_file(fpath.display().to_string(), text);
            file_pkgs.push(pid);
            file_is_std.push(is_std);
            file_imports.push(Vec::new());
            let src_ref = sources.files()[fid.0 as usize].text.as_str();
            let items = scan_top_level(src_ref, 0, src_ref.len(), fid, interner, diags);
            for item in &items {
                if let TopItem::Use(u) = item {
                    if matches!(u.form, UseForm::Glob) {
                        continue;
                    }
                    let segs: Vec<String> = u
                        .path
                        .iter()
                        .map(|&s| interner.resolve(s).to_string())
                        .collect();
                    let alias = match u.form {
                        UseForm::Alias(a) => a,
                        UseForm::Default => *u.path.last().unwrap(),
                        UseForm::Glob => continue,
                    };
                    pending_uses.push((fid, segs, alias, u.span));
                }
            }
            all_items.extend(items);
        }

        for (fid, segs, alias, sp) in pending_uses {
            if let Some((sub_target, sub_is_std)) = resolve_pkg_target(root, &segs) {
                let sub_pid = load_pkg(
                    root,
                    &sub_target,
                    sub_is_std,
                    pkg_map,
                    sources,
                    file_pkgs,
                    file_is_std,
                    file_imports,
                    all_items,
                    interner,
                    diags,
                );
                let imports = &mut file_imports[fid.0 as usize];
                if let Some(entry) = imports.iter_mut().find(|(a, _)| *a == alias) {
                    entry.1 = sub_pid;
                } else {
                    imports.push((alias, sub_pid));
                }
            } else {
                diags.error(
                    sp,
                    "items.use.package",
                    format!("cannot find package `{}`", segs.join(".")),
                );
            }
        }
        pid
    }

    let t_p1 = Instant::now();
    load_pkg(
        pkg_dir,
        pkg_dir,
        false,
        &mut pkg_map,
        &mut sources,
        &mut file_pkgs,
        &mut file_is_std,
        &mut file_imports,
        &mut all_items,
        &mut interner,
        &mut diags,
    );
    let mut timings = CompileTimings::default();
    timings.pass1_scan = t_p1.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }

    let mut index = ProgramIndex::new(interner, opts.profile, opts.target_simd_bytes);
    index.set_target_os(opts.target_os);
    index.set_target_arch(opts.target);
    index.configure_packages(file_pkgs, &file_imports);
    index.std_files = file_is_std;
    let (prog, _) = compile_files_core(sources, index, all_items, opts, timings, diags, false)?;
    Ok(prog)
}

/// Runs mandatory inlining, IR verification (debug/test), IR optimizations,
/// register allocation, frame planning, and machine code emission into `scratch.code`.
#[allow(clippy::too_many_arguments)]
fn compile_ir_to_code(
    target: &TargetDesc,
    opts: &CompileOptions,
    inline_irs: &[Option<IrFunc>],
    index: &ProgramIndex,
    scratch: &mut WorkerScratch,
    diags: &mut DiagBag,
    mut sub: Option<&mut [Duration; 6]>,
    sample_mult: u32,
) -> Result<(), String> {
    let t3 = if sub.is_some() { Some(Instant::now()) } else { None };
    if opts.opt.inline {
        inline_required(&mut scratch.ir, inline_irs, index, &mut scratch.opt, diags);
    }
    #[cfg(any(debug_assertions, test))]
    if let Err(e) = verify_ir_with(&scratch.ir, &mut scratch.verify) {
        panic!("IR verifier failed: {e}\n{}", scratch.ir.dump());
    }
    run_ir_opts(&mut scratch.ir, &opts.opt, &mut scratch.opt);
    if let (Some(t), Some(s)) = (t3, sub.as_deref_mut()) {
        s[3] += t.elapsed() * sample_mult;
    }

    let t4 = if sub.is_some() { Some(Instant::now()) } else { None };
    allocate_regs_with_loops(
        &scratch.ir,
        target,
        &opts.opt,
        scratch.opt.loop_forest(),
        scratch.opt.acyclic_rpo(),
        &mut scratch.ra_scratch,
        &mut scratch.alloc,
    );
    plan_frame_into(
        &scratch.ir,
        target,
        &scratch.alloc,
        &opts.opt,
        scratch.opt.loop_forest(),
        &mut scratch.ra_scratch,
        &mut scratch.frame,
    );
    if let (Some(t), Some(s)) = (t4, sub.as_deref_mut()) {
        s[4] += t.elapsed() * sample_mult;
    }

    let t5 = if sub.is_some() { Some(Instant::now()) } else { None };
    let res = match opts.target {
        TargetArch::AArch64 => emit_arm64_with_mode(
            &scratch.ir,
            target,
            &scratch.alloc,
            &scratch.frame,
            &opts.opt,
            opts.aot,
            scratch.opt.use_counts(),
            &mut scratch.arm_emit,
            &mut scratch.code,
        ),
        TargetArch::X86_64 => emit_x64_with_mode(
            &scratch.ir,
            target,
            &scratch.alloc,
            &scratch.frame,
            &opts.opt,
            opts.aot,
            scratch.opt.use_counts(),
            &mut scratch.x64_emit,
            &mut scratch.code,
        ),
    };
    if let (Some(t), Some(s)) = (t5, sub) {
        s[5] += t.elapsed() * sample_mult;
    }
    res
}

/// Unified Pass 1.5 worker emitting directly into a contiguous `WorkerCodeChunk`.
#[allow(clippy::too_many_arguments)]
fn run_codegen_worker(
    _w: usize,
    workers: usize,
    num_fns: usize,
    inline_ro_len: u32,
    opts: CompileOptions,
    keep_ir: bool,
    collect_stats: bool,
    index_ref: &ProgramIndex,
    file_srcs_ref: &[&str],
    inline_irs_ref: &[Option<IrFunc>],
    inline_needs_full: &[bool],
    fn_order_ref: Option<&[usize]>,
    next_ref: &AtomicUsize,
    used_ref: &[AtomicBool],
    scratch: &mut WorkerScratch,
    local_interner: &mut LocalInterner<'_>,
    mut chunk: WorkerCodeChunk,
) -> WorkerCodegenOut {
    let target = TargetDesc::for_opts(opts);
    if opts.record_lines {
        scratch.code.enable_lines();
    } else {
        scratch.code.disable_lines();
    }
    chunk.clear();
    let est_fns = num_fns.div_ceil(workers);
    chunk.code.reserve(est_fns * 1664);
    chunk.fn_entries.reserve(est_fns);
    chunk.relocs.reserve(est_fns);
    let mut w_fn_irs: Vec<(usize, IrFunc)> = if keep_ir {
        Vec::with_capacity(est_fns)
    } else {
        Vec::new()
    };
    let mut w_thunk_irs: Vec<IrFunc> = Vec::new();
    let mut w_thunks: Vec<IrFunc> = Vec::new();
    let mut w_diags = DiagBag::new();
    let mut w_inspect = Vec::new();
    let mut w_asm_fns: Vec<(usize, String)> = Vec::new();
    let mut w_thunk_asm: Vec<String> = Vec::new();
    let mut w_fn_stats: Vec<(usize, (u32, u16))> = if collect_stats {
        Vec::with_capacity(est_fns)
    } else {
        Vec::new()
    };
    let mut w_unresolved: Vec<usize> = Vec::new();
    let mut sub = [Duration::ZERO; 6];
    let sample_stride = num_fns >= 4096;
    let sample_mult: u32 = if sample_stride { 16 } else { 1 };
    let mut w_fn_idx = 0usize;
    let sorted = fn_order_ref.is_some();

    loop {
        let cur = next_ref.load(Ordering::Relaxed);
        if cur >= num_fns {
            break;
        }
        let bs = if sorted {
            if cur < workers * 4 || num_fns.saturating_sub(cur) <= workers * 8 {
                1
            } else {
                4
            }
        } else {
            let rem = num_fns.saturating_sub(cur);
            if rem > workers * 64 {
                16
            } else if rem > workers * 16 {
                4
            } else {
                1
            }
        };
        let b_start = next_ref.fetch_add(bs, Ordering::Relaxed);
        if b_start >= num_fns {
            break;
        }
        let b_end = (b_start + bs).min(num_fns);

        for idx in b_start..b_end {
            let fi = match fn_order_ref {
                Some(order) => order[idx],
                None => idx,
            };
            let fid = FnId(fi as u32);
            let sig = &index_ref.fns[fi];
            if (sig.test_name.is_some() && !opts.test_mode)
                || (sig.bench_name.is_some() && !opts.bench_mode)
                || sig.gpu_stage.is_some()
            {
                continue;
            }
            if sig.is_extern {
                if (sig.os_mask & opts.target_os.mask()) == 0 {
                    continue;
                }
                while chunk.code.len() & 15 != 0 {
                    match opts.target {
                        TargetArch::X86_64 => chunk.code.push(0x90),
                        TargetArch::AArch64 => chunk
                            .code
                            .extend_from_slice(&0xD503_201Fu32.to_le_bytes()),
                    }
                }
                let code_start = chunk.code.len() as u32;
                let reloc_start = chunk.relocs.len() as u32;
                if !opts.aot {
                    let sym_name = index_ref.extern_symbol_name(sig);
                    if !emit_jit_extern_trampoline(opts.target, sym_name, &mut scratch.code)
                        && opts.require_externs
                    {
                        w_unresolved.push(fi);
                    }
                    chunk.code.extend_from_slice(scratch.code.bytes());
                }
                let code_len = chunk.code.len() as u32 - code_start;
                chunk.fn_entries.push(ChunkFnEntry {
                    fn_id: fi,
                    code_start,
                    code_len,
                    reloc_start,
                    reloc_len: 0,
                    prolog_start: 0,
                    prolog_size: 0,
                    unwind_start: 0,
                    unwind_len: 0,
                    line_start: 0,
                    line_len: 0,
                    stack_bytes: 0,
                    has_unknown_call: true,
                    fn_align: 16,
                });
                continue;
            }

            // Fast path: reuse already-parsed/checked/lowered/optimized IR for `@inline` functions.
            let cached_inline = if sig.is_inline_always
                && opts.opt.inline
                && !opts.inspect
                && !opts.record_lines
                && !keep_ir
                && !sig.contracts.needs_inspect()
                && !sig.contracts.needs_meta()
                && !sig.contracts.assert_no_traps
                && (sig.forbids & (crate::config::CAP_NO_FLOAT | crate::config::CAP_NO_SIMD)) == 0
                && !inline_needs_full.get(fi).copied().unwrap_or(false)
            {
                inline_irs_ref.get(fi).and_then(|o| o.as_ref())
            } else {
                None
            };
            w_thunks.clear();
            let emit_res = if let Some(cached_ir) = cached_inline {
                scratch.code.clear();
                if opts.emit_asm {
                    scratch.code.enable_asm();
                }
                allocate_regs_with_loops(
                    cached_ir,
                    &target,
                    &opts.opt,
                    None,
                    None,
                    &mut scratch.ra_scratch,
                    &mut scratch.alloc,
                );
                plan_frame_into(
                    cached_ir,
                    &target,
                    &scratch.alloc,
                    &opts.opt,
                    None,
                    &mut scratch.ra_scratch,
                    &mut scratch.frame,
                );
                match opts.target {
                    TargetArch::AArch64 => emit_arm64_with_mode(
                        cached_ir,
                        &target,
                        &scratch.alloc,
                        &scratch.frame,
                        &opts.opt,
                        opts.aot,
                        None,
                        &mut scratch.arm_emit,
                        &mut scratch.code,
                    ),
                    TargetArch::X86_64 => emit_x64_with_mode(
                        cached_ir,
                        &target,
                        &scratch.alloc,
                        &scratch.frame,
                        &opts.opt,
                        opts.aot,
                        None,
                        &mut scratch.x64_emit,
                        &mut scratch.code,
                    ),
                }
            } else {
                let fsrc = file_srcs_ref
                    .get(sig.header_span.file.0 as usize)
                    .copied()
                    .unwrap_or("");
                scratch.clear();
                let body_bytes = sig.body_span.end.saturating_sub(sig.body_span.start) as usize;
                if body_bytes > 8192 {
                    let est_exprs = body_bytes / 12;
                    let est_stmts = body_bytes / 32;
                    let est_insts = body_bytes / 5;
                    scratch.ast.exprs.reserve(est_exprs);
                    scratch.ast.stmts.reserve(est_stmts);
                    scratch.ast.expr_ids.reserve(est_exprs);
                    scratch.ast.stmt_ids.reserve(est_stmts);
                    scratch.typed.expr_types.reserve(est_exprs);
                    scratch.typed.expr_locals.reserve(est_exprs);
                    scratch.typed.call_targets.reserve(est_exprs);
                    scratch.typed.field_targets.reserve(est_exprs);
                    scratch.typed.stmt_locals.reserve(est_stmts);
                    scratch.ir.insts.reserve(est_insts);
                    scratch.ir.value_types.reserve(est_insts);
                    scratch.ir.val_def.reserve(est_insts);
                    scratch.ir.args.reserve(est_insts);
                    scratch.alloc.locs.reserve(est_insts);
                    scratch.alloc.intervals.reserve(est_insts);
                }
                if opts.emit_asm {
                    scratch.code.enable_asm();
                }
                if opts.inspect {
                    scratch.code.enable_inspect();
                }
                local_interner.clear();
                let sample = !sample_stride || (w_fn_idx & 15) == 15;
                w_fn_idx += 1;

                let t0 = if sample { Some(Instant::now()) } else { None };
                let parsed = parse_body_with_scratch(
                    fsrc,
                    sig.body_span,
                    &mut scratch.tokens,
                    &mut scratch.ast,
                    &mut scratch.parser,
                    local_interner,
                    &mut scratch.diags,
                );
                if let Some(t) = t0 {
                    sub[0] += t.elapsed() * sample_mult;
                }
                let parse_err = scratch.diags.has_errors();
                if !scratch.diags.items().is_empty() {
                    w_diags.extend(std::mem::take(&mut scratch.diags));
                }
                if parse_err {
                    continue;
                }

                let t1 = if sample { Some(Instant::now()) } else { None };
                check_body_with_scratch(
                    fsrc,
                    index_ref,
                    local_interner,
                    fid,
                    &scratch.ast,
                    parsed,
                    &mut scratch.sema,
                    &mut scratch.typed,
                    &mut scratch.diags,
                );
                collect_used_fns_atomic(&scratch.typed, used_ref);
                if let Some(t) = t1 {
                    sub[1] += t.elapsed() * sample_mult;
                }
                let sema_err = scratch.diags.has_errors();
                if !scratch.diags.items().is_empty() {
                    w_diags.extend(std::mem::take(&mut scratch.diags));
                }
                if sema_err {
                    continue;
                }
                if !asm_target_matches_opts(sig.kind, opts)
                    || (sig.os_mask & opts.target_os.mask()) == 0
                    || (sig.arch_mask & opts.target.mask()) == 0
                {
                    continue;
                }

                let thunk_base_id = if keep_ir {
                    (num_fns + chunk.thunk_entries.len()) as u32
                } else {
                    WORKER_THUNK_TAG | (chunk.thunk_entries.len() as u32)
                };
                scratch.lower.enable_avx2 = opts.use_avx2();
                scratch.lower.freestanding = opts.is_freestanding();
                scratch.lower.target_arch = Some(opts.target);
                scratch.lower.ro_base = inline_ro_len;
                scratch.lower.preinterned_file_cstrs = true;
                scratch.ir.record_meta = opts.inspect
                    || opts.record_lines
                    || sig.contracts.needs_meta()
                    || !scratch.ast.loop_requirements.is_empty();
                let t2 = if sample { Some(Instant::now()) } else { None };
                lower_fn_with_outlining(
                    fsrc,
                    index_ref,
                    local_interner,
                    fid,
                    &scratch.ast,
                    parsed,
                    &mut scratch.typed,
                    &mut scratch.lower,
                    opts.enable_profiling,
                    opts.overflow_checks_enabled(),
                    &mut chunk.rodata,
                    thunk_base_id,
                    &mut w_thunks,
                    true,
                    &mut scratch.ir,
                );
                if let Some(t) = t2 {
                    sub[2] += t.elapsed() * sample_mult;
                }

                compile_ir_to_code(
                    &target,
                    &opts,
                    inline_irs_ref,
                    index_ref,
                    scratch,
                    &mut w_diags,
                    if sample { Some(&mut sub) } else { None },
                    sample_mult,
                )
            };
            match emit_res {
                Ok(()) => {
                    if keep_ir {
                        w_fn_irs.push((fi, scratch.ir.clone()));
                    }
                    chunk.total_spills += scratch.alloc.num_spills as usize;
                    if collect_stats {
                        w_fn_stats.push((fi, (scratch.code.len() as u32, scratch.alloc.num_spills)));
                    }
                    if cached_inline.is_none() {
                        crate::inspect::check_loop_contracts(
                            &scratch.ast,
                            &scratch.ir,
                            &scratch.alloc,
                            &mut w_diags,
                        );
                        if opts.inspect {
                            let fname = index_ref.interner.resolve(sig.name).to_string();
                            let mut rep = crate::inspect::build_fn_report(
                                fname,
                                fi as u32,
                                sig.header_span,
                                &scratch.ir,
                                &target,
                                &scratch.alloc,
                                &scratch.frame,
                                &mut scratch.code,
                            );
                            rep.elisions = crate::inspect::collect_elision_summary(
                                index_ref,
                                &scratch.ast,
                                &scratch.typed,
                            );
                            crate::inspect::check_codegen_contracts(sig, &rep, &mut w_diags);
                            w_inspect.push(rep);
                        } else if sig.contracts.needs_inspect() {
                            crate::inspect::check_codegen_contracts_fast(
                                sig,
                                index_ref.interner.resolve(sig.name),
                                &scratch.ir,
                                &scratch.alloc,
                                scratch.code.len() as u32,
                                &mut w_diags,
                            );
                        }
                        if sig.contracts.assert_no_traps
                            || (sig.forbids
                                & (crate::config::CAP_NO_FLOAT | crate::config::CAP_NO_SIMD))
                                != 0
                        {
                            crate::inspect::check_kernel_ir_contracts(
                                sig,
                                index_ref.interner.resolve(sig.name),
                                &scratch.ir,
                                &mut w_diags,
                            );
                        }
                    }
                    if opts.emit_asm {
                        if let Some(asm) = scratch.code.asm() {
                            if !asm.is_empty() {
                                w_asm_fns.push((fi, asm.to_string()));
                            }
                        }
                    }
                    let fn_align_sz = sig.fn_align.max(16) as usize;
                    let align_mask = fn_align_sz - 1;
                    let target_len = (chunk.code.len() + align_mask) & !align_mask;
                    if target_len > chunk.code.len() {
                        match opts.target {
                            TargetArch::X86_64 => chunk.code.resize(target_len, 0x90),
                            TargetArch::AArch64 => {
                                let nops = (target_len - chunk.code.len()) / 4;
                                chunk.code.reserve(target_len - chunk.code.len());
                                for _ in 0..nops {
                                    chunk
                                        .code
                                        .extend_from_slice(&0xD503_201Fu32.to_le_bytes());
                                }
                            }
                        }
                    }
                    let fn_base = chunk.code.len();
                    let reloc_start = chunk.relocs.len() as u32;
                    chunk.code.extend_from_slice(scratch.code.bytes());
                    for &rel in scratch.code.relocs() {
                        let mut tid = rel.target_fn;
                        if keep_ir
                            && matches!(
                                rel.kind,
                                RelocKind::X86Rel32
                                    | RelocKind::Arm64Branch26
                                    | RelocKind::Arm64FnAdr
                                    | RelocKind::X86FnRipRel32
                            )
                            && tid >= num_fns as u32
                            && (tid & WORKER_THUNK_TAG) == 0
                        {
                            tid = WORKER_THUNK_TAG | (tid - num_fns as u32);
                        }
                        chunk
                            .relocs
                            .push((fn_base + rel.offset as usize, tid, rel.kind));
                    }
                    let (prolog_start, prolog_size, uw_codes) = scratch.code.win64_unwind();
                    let unwind_start = chunk.unwind_codes.len() as u32;
                    let unwind_len = uw_codes.len() as u16;
                    if unwind_len > 0 {
                        chunk.unwind_codes.extend_from_slice(uw_codes);
                    }
                    let line_start = chunk.line_spans.len() as u32;
                    let lspans = scratch.code.line_spans();
                    let line_len = lspans.len() as u32;
                    if line_len > 0 {
                        chunk.line_spans.extend_from_slice(lspans);
                    }
                    let cur_ir = cached_inline.unwrap_or(&scratch.ir);
                    let is_interrupt = matches!(
                        cur_ir.call_conv,
                        crate::ir::CallConv::Interrupt | crate::ir::CallConv::InterruptErrorCode
                    );
                    let over_align = scratch.frame.stack_align > 16;
                    let stack_bytes = match opts.target {
                        TargetArch::AArch64 => {
                            if scratch.frame.omit_frame {
                                0
                            } else {
                                let save_fp = scratch.alloc.has_calls
                                    || target.frame_pointers
                                    || over_align
                                    || is_interrupt;
                                let lr_bytes = if save_fp { 16 } else { 0 };
                                let isr_extra = if is_interrupt { 16 } else { 0 };
                                let base = (scratch.frame.stack_size + lr_bytes + 15) & !15;
                                base + isr_extra
                                    + if over_align { scratch.frame.stack_align - 16 } else { 0 }
                            }
                        }
                        TargetArch::X86_64 => {
                            let entry_bytes: u32 = match cur_ir.call_conv {
                                crate::ir::CallConv::InterruptErrorCode => 48,
                                crate::ir::CallConv::Interrupt => 40,
                                _ => 8,
                            };
                            if scratch.frame.omit_frame {
                                entry_bytes
                            } else {
                                let use_fp = (target.frame_pointers || over_align) && !is_interrupt;
                                let pushed = scratch.frame.saved_gp.len() + usize::from(use_fp);
                                let entry_misalign = usize::from(
                                    cur_ir.call_conv != crate::ir::CallConv::InterruptErrorCode,
                                );
                                let align_pad = if (pushed + entry_misalign) % 2 == 1 { 8 } else { 0 };
                                entry_bytes
                                    + (pushed as u32) * 8
                                    + scratch.frame.stack_size
                                    + align_pad
                                    + if over_align { scratch.frame.stack_align - 16 } else { 0 }
                            }
                        }
                    };
                    let has_unknown_call = cur_ir.blocks.iter().any(|b| {
                        cur_ir.insts[b.insts_range()].iter().any(|inst| {
                            matches!(
                                inst.op,
                                crate::ir::Op::CallIndirect { .. }
                                    | crate::ir::Op::CallRuntime { .. }
                            )
                        })
                    });
                    chunk.fn_entries.push(ChunkFnEntry {
                        fn_id: fi,
                        code_start: fn_base as u32,
                        code_len: scratch.code.len() as u32,
                        reloc_start,
                        reloc_len: chunk.relocs.len() as u32 - reloc_start,
                        prolog_start,
                        prolog_size,
                        unwind_start,
                        unwind_len,
                        line_start,
                        line_len,
                        stack_bytes,
                        has_unknown_call,
                        fn_align: fn_align_sz as u16,
                    });
                }
                Err(e) => w_diags.error(sig.header_span, "codegen.emit", e),
            }

            for mut thunk_ir in w_thunks.drain(..) {
                std::mem::swap(&mut scratch.ir, &mut thunk_ir);
                let t_emit = compile_ir_to_code(
                    &target,
                    &opts,
                    inline_irs_ref,
                    index_ref,
                    scratch,
                    &mut w_diags,
                    None,
                    1,
                );
                if keep_ir {
                    w_thunk_irs.push(scratch.ir.clone());
                }
                match t_emit {
                    Ok(()) => {
                        chunk.total_spills += scratch.alloc.num_spills as usize;
                        if opts.emit_asm {
                            w_thunk_asm
                                .push(scratch.code.asm().unwrap_or_default().to_string());
                        }
                        while chunk.code.len() & 15 != 0 {
                            match opts.target {
                                TargetArch::X86_64 => chunk.code.push(0x90),
                                TargetArch::AArch64 => chunk
                                    .code
                                    .extend_from_slice(&0xD503_201Fu32.to_le_bytes()),
                            }
                        }
                        let t_base = chunk.code.len();
                        let reloc_start = chunk.relocs.len() as u32;
                        chunk.code.extend_from_slice(scratch.code.bytes());
                        for &rel in scratch.code.relocs() {
                            let mut tid = rel.target_fn;
                            if keep_ir
                                && matches!(
                                    rel.kind,
                                    RelocKind::X86Rel32
                                        | RelocKind::Arm64Branch26
                                        | RelocKind::Arm64FnAdr
                                        | RelocKind::X86FnRipRel32
                                )
                                && tid >= num_fns as u32
                                && (tid & WORKER_THUNK_TAG) == 0
                            {
                                tid = WORKER_THUNK_TAG | (tid - num_fns as u32);
                            }
                            chunk
                                .relocs
                                .push((t_base + rel.offset as usize, tid, rel.kind));
                        }
                        let (prolog_start, prolog_size, uw_codes) = scratch.code.win64_unwind();
                        let unwind_start = chunk.unwind_codes.len() as u32;
                        let unwind_len = uw_codes.len() as u16;
                        if unwind_len > 0 {
                            chunk.unwind_codes.extend_from_slice(uw_codes);
                        }
                        let line_start = chunk.line_spans.len() as u32;
                        let lspans = scratch.code.line_spans();
                        let line_len = lspans.len() as u32;
                        if line_len > 0 {
                            chunk.line_spans.extend_from_slice(lspans);
                        }
                        chunk.thunk_entries.push(ChunkThunkEntry {
                            code_start: t_base as u32,
                            code_len: scratch.code.len() as u32,
                            reloc_start,
                            reloc_len: chunk.relocs.len() as u32 - reloc_start,
                            prolog_start,
                            prolog_size,
                            unwind_start,
                            unwind_len,
                            line_start,
                            line_len,
                        });
                    }
                    Err(e) => {
                        w_diags.error(Span::DUMMY, "codegen.emit", e);
                        chunk.thunk_entries.push(ChunkThunkEntry {
                            code_start: chunk.code.len() as u32,
                            code_len: 0,
                            reloc_start: chunk.relocs.len() as u32,
                            reloc_len: 0,
                            prolog_start: 0,
                            prolog_size: 0,
                            unwind_start: 0,
                            unwind_len: 0,
                            line_start: 0,
                            line_len: 0,
                        });
                    }
                }
            }
        }
    }

    WorkerCodegenOut {
        chunk,
        fn_irs: w_fn_irs,
        thunk_irs: w_thunk_irs,
        diags: w_diags,
        inspect: w_inspect,
        asm_fns: w_asm_fns,
        thunk_asm: w_thunk_asm,
        fn_stats: w_fn_stats,
        unresolved: w_unresolved,
        sub,
    }
}

/// Shared Pass 1.5 + codegen + link pipeline for single-file and multi-file compilations
/// (`compile_source`, `compile_source_with_ir`, `compile_package`, and `compile_file`).
fn compile_files_core(
    sources: SourceMap,
    mut index: ProgramIndex,
    all_items: Vec<TopItem>,
    opts: CompileOptions,
    mut timings: CompileTimings,
    mut diags: DiagBag,
    keep_ir: bool,
) -> Result<(CompiledProgram, Vec<IrFunc>), CompileError> {
    let t_sm = Instant::now();
    let file_srcs: Vec<&str> = sources.files().iter().map(|f| f.text.as_str()).collect();
    index.set_target_os(opts.target_os);
    index.set_target_arch(opts.target);
    index.file_names = sources.files().iter().map(|f| f.name.clone()).collect();
    index.file_line_starts = sources
        .files()
        .iter()
        .map(|f| f.line_starts_arc())
        .collect();
    if index.std_files.len() < sources.files().len() {
        index.std_files.resize(sources.files().len(), false);
    }
    timings.source_map += t_sm.elapsed();
    let t_sema = Instant::now();
    index.register_items_multi(&file_srcs, &all_items, &mut diags);
    if !diags.has_errors() && index.has_gpu_fns {
        crate::gpu_msl::compile_all_gpu_shaders_multi(&mut index, &file_srcs, &mut diags);
    }
    timings.pass1_sema = t_sema.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }
    let t_preload = Instant::now();
    if !opts.aot && opts.preload_jit_libs {
        preload_jit_link_libs(&index, opts.target_os.mask());
    }
    timings.preload_libs = t_preload.elapsed();

    let num_fns = index.fns.len();
    let workers = if keep_ir || num_fns < 16 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(num_fns)
    };
    let used_fns: Vec<AtomicBool> = (0..num_fns).map(|_| AtomicBool::new(false)).collect();
    let mut inline_rodata: Vec<Vec<u8>> = Vec::new();
    let worker_outputs = run_inline_and_codegen(
        &index,
        &file_srcs,
        opts,
        workers,
        keep_ir,
        true,
        &used_fns,
        &mut inline_rodata,
        &mut timings,
        all_items,
    );
    let t_cg_merge = Instant::now();

    let mut chunks: Vec<WorkerCodeChunk> = Vec::with_capacity(worker_outputs.len());
    let mut ir_funcs: Vec<IrFunc> = if keep_ir {
        (0..num_fns).map(|_| IrFunc::new()).collect()
    } else {
        Vec::new()
    };
    let mut all_thunk_irs: Vec<IrFunc> = Vec::new();
    let mut inspect_reports = Vec::new();
    let mut asm_raw_fns: Vec<(usize, String)> = Vec::new();
    let mut asm_raw_thunks: Vec<(usize, usize, String)> = Vec::new();
    let mut fn_stats = vec![(0u32, 0u16); num_fns];
    let mut total_spills = 0usize;
    let mut unresolved_externs: Vec<usize> = Vec::new();
    timings.p15_sub = [Duration::ZERO; 6];

    for (ci, wo) in worker_outputs.into_iter().enumerate() {
        for i in 0..6 {
            timings.p15_sub[i] += wo.sub[i];
        }
        for (fi, st) in wo.fn_stats {
            fn_stats[fi] = st;
        }
        if keep_ir {
            for (fi, ir) in wo.fn_irs {
                ir_funcs[fi] = ir;
            }
            all_thunk_irs.extend(wo.thunk_irs);
        }
        if opts.emit_asm {
            asm_raw_fns.extend(wo.asm_fns);
            for (ti, raw) in wo.thunk_asm.into_iter().enumerate() {
                if !raw.is_empty() {
                    asm_raw_thunks.push((ci, ti, raw));
                }
            }
        }
        diags.extend(wo.diags);
        inspect_reports.extend(wo.inspect);
        unresolved_externs.extend(wo.unresolved);
        total_spills += wo.chunk.total_spills;
        chunks.push(wo.chunk);
    }
    if keep_ir {
        ir_funcs.extend(all_thunk_irs);
    }
    if opts.inspect {
        inspect_reports.sort_by_key(|r| r.fn_id);
    }
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }
    check_wcsu_contracts(&index, &chunks, &mut diags);
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }
    emit_unused_fn_warnings(
        &index,
        |i| used_fns[i].load(Ordering::Relaxed),
        None,
        &mut diags,
    );
    timings.cg_merge = t_cg_merge.elapsed();

    let t_link = Instant::now();
    let mut roots: Vec<usize> = Vec::new();
    if let Some(entry) = index.entry_fn {
        roots.push(entry.0 as usize);
    }
    if opts.test_mode {
        for &(fid, _) in &index.test_fns {
            roots.push(fid.0 as usize);
        }
    }
    if opts.bench_mode {
        for &(fid, _) in &index.bench_fns {
            roots.push(fid.0 as usize);
        }
    }
    let live_info = if !roots.is_empty() {
        Some(compute_live_in_chunks(&chunks, num_fns, &roots))
    } else {
        None
    };

    if !unresolved_externs.is_empty() {
        for fi in unresolved_externs {
            let is_live = match &live_info {
                Some((lf, _)) => lf[fi],
                None => true,
            };
            if is_live {
                let sig = &index.fns[fi];
                let sym_name = index.interner.resolve(sig.name);
                diags.error(
                    sig.header_span,
                    "link",
                    format!(
                        "unresolved extern symbol `{sym_name}` (pass `--load=<lib>` or check the exported name)"
                    ),
                );
            }
        }
        if diags.has_errors() {
            return Err(CompileError::new(sources, diags));
        }
    }

    let entry_idx = index.entry_fn.map(|f| f.0 as usize);
    let extern_fn_names: Vec<Option<&str>> = if opts.aot {
        index
            .fns
            .iter()
            .map(|f| {
                if f.is_extern && (f.os_mask & opts.target_os.mask()) != 0 {
                    Some(index.extern_symbol_name(f))
                } else {
                    None
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let live_ref = live_info.as_ref().map(|(lf, lt)| (lf.as_slice(), lt.as_slice()));
    let mut linked = match link_worker_chunks_full(
        opts.target,
        &chunks,
        &inline_rodata,
        num_fns,
        entry_idx,
        &extern_fn_names,
        opts.aot,
        live_ref,
    ) {
        Ok(l) => l,
        Err(e) => {
            diags.error(Span::DUMMY, "link", e);
            return Err(CompileError::new(sources, diags));
        }
    };
    finish_linked_program(&index, opts, &mut linked, &mut diags);
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }
    if opts.aot {
        for sf in sources.files() {
            linked.source_files.push(sf.name.clone());
        }
        for (fi, sig) in index.fns.iter().enumerate() {
            if sig.is_extern {
                continue;
            }
            if let Some(&pc_off) = linked.fn_offsets.get(fi) {
                let fname = index.interner.resolve(sig.name).to_string();
                linked.fn_symbols.push((fname, pc_off));
                if !opts.record_lines {
                    if let Some((_, lc)) = sources.line_col(sig.header_span) {
                        linked.line_entries.push(LineEntry {
                            pc_offset: pc_off,
                            line: lc.line,
                            col: lc.col,
                            file_idx: sig.header_span.file.0,
                        });
                    }
                }
            }
        }
    }
    if opts.record_lines {
        let raw_spans = std::mem::take(&mut linked.raw_line_spans);
        linked.line_entries.reserve(raw_spans.len());
        for (pc_off, sp) in raw_spans {
            if let Some((_, lc)) = sources.line_col(sp) {
                linked.line_entries.push(LineEntry {
                    pc_offset: pc_off,
                    line: lc.line,
                    col: lc.col,
                    file_idx: sp.file.0,
                });
            }
        }
        linked.line_entries.sort_unstable_by_key(|e| e.pc_offset);
    }
    let asm_funcs = if opts.emit_asm {
        asm_raw_fns.sort_by_key(|x| x.0);
        let mut out = Vec::with_capacity(asm_raw_fns.len() + asm_raw_thunks.len());
        for (fi, raw) in asm_raw_fns {
            if let Some((lf, _)) = &live_info {
                if !lf[fi] {
                    continue;
                }
            }
            let sig = &index.fns[fi];
            if sig.is_extern {
                continue;
            }
            let name = index.interner.resolve(sig.name).to_string();
            out.push((name, resolve_asm_fn_refs(&raw, &index)));
        }
        let mut thunk_num = 0usize;
        for (ci, ti, raw) in asm_raw_thunks {
            if let Some((_, lt)) = &live_info {
                if !lt[ci][ti] {
                    continue;
                }
            }
            out.push((
                format!("__thunk_{thunk_num}"),
                resolve_asm_fn_refs(&raw, &index),
            ));
            thunk_num += 1;
        }
        out
    } else {
        Vec::new()
    };
    let rodata = if keep_ir {
        let mut all_ro = inline_rodata;
        for c in &mut chunks {
            all_ro.append(&mut c.rodata);
        }
        all_ro
    } else {
        Vec::new()
    };
    return_chunks(chunks);
    if opts.inspect {
        crate::inspect::resolve_report_fn_refs(&mut inspect_reports, &index);
    }
    timings.link = t_link.elapsed();

    Ok((
        CompiledProgram {
            sources,
            index,
            linked,
            rodata,
            asm_funcs,
            inspect_reports,
            fn_stats,
            total_spills,
            timings,
            diags,
        },
        ir_funcs,
    ))
}

/// Compiles a single `.neo` entry file while automatically resolving `use <mod>`
/// imports against the file's parent directory, `./std/`, and `../std/`.
/// Each loaded file receives its own `FileId` in `SourceMap` so all diagnostics
/// report exact filenames and 1-based line numbers.
pub fn compile_file(
    entry_path: &std::path::Path,
    opts: CompileOptions,
) -> Result<CompiledProgram, CompileError> {
    use rustc_hash::{FxHashMap, FxHashSet};
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    let t_io = Instant::now();
    let mut diags = DiagBag::new();
    let entry_text = match std::fs::read_to_string(entry_path) {
        Ok(t) => t,
        Err(_) => {
            diags.error(
                Span::DUMMY,
                "items.use.package",
                format!("cannot read `{}`", entry_path.display()),
            );
            return Err(CompileError::new(SourceMap::new(), diags));
        }
    };

    let base_dir = entry_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    let mut visited: FxHashSet<PathBuf> = FxHashSet::default();
    visited.insert(entry_path.to_path_buf());
    let mut seen_imports: FxHashSet<(PathBuf, String)> = FxHashSet::default();
    let mut dir_cache: FxHashMap<PathBuf, Option<FxHashMap<OsString, bool>>> = FxHashMap::default();
    let mut std_dirs: Option<Vec<PathBuf>> = None;

    fn lookup_dir_entry(
        dir_cache: &mut FxHashMap<PathBuf, Option<FxHashMap<OsString, bool>>>,
        dir: &Path,
        name: &std::ffi::OsStr,
    ) -> Option<bool> {
        let entry = dir_cache.entry(dir.to_path_buf()).or_insert_with(|| {
            let rd = std::fs::read_dir(dir).ok()?;
            let mut map = FxHashMap::default();
            for e in rd.flatten() {
                if let Ok(ft) = e.file_type() {
                    map.insert(e.file_name(), ft.is_dir());
                }
            }
            Some(map)
        });
        entry.as_ref().and_then(|m| m.get(name).copied())
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_imports(
        fpath: &Path,
        from_std: bool,
        sf: &crate::span::SourceFile,
        base_dir: &Path,
        std_dirs: &mut Option<Vec<PathBuf>>,
        dir_cache: &mut FxHashMap<PathBuf, Option<FxHashMap<OsString, bool>>>,
        visited: &mut FxHashSet<PathBuf>,
        seen_imports: &mut FxHashSet<(PathBuf, String)>,
        next_wave: &mut Vec<(PathBuf, bool)>,
    ) {
        let cur_dir = fpath
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(base_dir);
        let text = sf.text.as_str();
        let bytes = text.as_bytes();
        let ls = sf.line_starts();
        for (li, &start_u32) in ls.iter().enumerate() {
            let mut pos = start_u32 as usize;
            if li == 0 && bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
                pos = 3;
            }
            if pos + 4 > bytes.len() || &bytes[pos..pos + 4] != b"use " {
                continue;
            }
            let nl = if li + 1 < ls.len() {
                (ls[li + 1] as usize).saturating_sub(1)
            } else {
                bytes.len()
            };
            let rest = text[pos + 4..nl].trim();
            let path_part = rest
                .strip_suffix(".*")
                .unwrap_or_else(|| rest.split(" as ").next().unwrap_or(rest))
                .trim();
            if path_part.is_empty() {
                continue;
            }
            if !seen_imports.insert((cur_dir.to_path_buf(), path_part.to_string())) {
                continue;
            }
            let mut rel = PathBuf::new();
            let mut valid_path = true;
            for seg in path_part.split('.') {
                let seg = seg.trim();
                let sb = seg.as_bytes();
                if sb.is_empty()
                    || !(sb[0].is_ascii_alphabetic() || sb[0] == b'_')
                    || !sb.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    valid_path = false;
                    break;
                }
                rel.push(seg);
            }
            if !valid_path || rel.as_os_str().is_empty() {
                continue;
            }
            let rel_neo = rel.with_extension("neo");

            let local_cands: [(Option<PathBuf>, bool, bool); 3] = [
                (Some(cur_dir.join(&rel_neo)), false, from_std),
                (
                    if base_dir != cur_dir {
                        Some(base_dir.join(&rel_neo))
                    } else {
                        None
                    },
                    false,
                    false,
                ),
                (Some(cur_dir.join(&rel)), true, from_std),
            ];
            let mut resolved = false;
            for (cand_opt, dir_only, cand_is_std) in local_cands {
                let Some(cand) = cand_opt else {
                    continue;
                };
                let (Some(parent), Some(name)) = (cand.parent(), cand.file_name()) else {
                    continue;
                };
                let parent = if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                };
                match lookup_dir_entry(dir_cache, parent, name) {
                    Some(false) if !dir_only => {
                        if visited.insert(cand.clone()) {
                            next_wave.push((cand, cand_is_std));
                        }
                        resolved = true;
                        break;
                    }
                    Some(false) => {}
                    Some(true) => {
                        let _ = lookup_dir_entry(dir_cache, &cand, std::ffi::OsStr::new(""));
                        if let Some(Some(map)) = dir_cache.get(&cand) {
                            let mut sub_files: Vec<PathBuf> = map
                                .iter()
                                .filter(|(k, is_dir)| {
                                    !**is_dir
                                        && Path::new(k).extension().and_then(|s| s.to_str())
                                            == Some("neo")
                                })
                                .map(|(k, _)| cand.join(k))
                                .collect();
                            sub_files.sort();
                            for sf in sub_files {
                                if visited.insert(sf.clone()) {
                                    next_wave.push((sf, cand_is_std));
                                }
                            }
                        }
                        resolved = true;
                        break;
                    }
                    None => {}
                }
            }
            if resolved {
                continue;
            }

            let sdirs = std_dirs.get_or_insert_with(|| {
                let mut out = Vec::new();
                let mut seen_canon: FxHashSet<PathBuf> = FxHashSet::default();
                let mut cands = vec![
                    base_dir.join("std"),
                    base_dir.parent().unwrap_or(base_dir).join("std"),
                    PathBuf::from("std"),
                ];
                if let Ok(exe) = std::env::current_exe() {
                    let mut dir_opt = exe.parent();
                    for _ in 0..3 {
                        if let Some(d) = dir_opt {
                            cands.push(d.join("std"));
                            dir_opt = d.parent();
                        } else {
                            break;
                        }
                    }
                }
                for d in cands {
                    if let Ok(rd) = std::fs::read_dir(&d) {
                        let canon = d.canonicalize().unwrap_or_else(|_| d.clone());
                        if seen_canon.insert(canon) {
                            let mut map = FxHashMap::default();
                            for e in rd.flatten() {
                                if let Ok(ft) = e.file_type() {
                                    map.insert(e.file_name(), ft.is_dir());
                                }
                            }
                            dir_cache.insert(d.clone(), Some(map));
                            out.push(d);
                        }
                    }
                }
                out
            });
            for sd in sdirs.iter() {
                let cand = sd.join(&rel_neo);
                let (Some(parent), Some(name)) = (cand.parent(), cand.file_name()) else {
                    continue;
                };
                if lookup_dir_entry(dir_cache, parent, name) == Some(false) {
                    if visited.insert(cand.clone()) {
                        next_wave.push((cand, true));
                    }
                    break;
                }
            }
        }
    }

    let entry_sf = crate::span::SourceFile::new(
        FileId(0),
        entry_path.display().to_string(),
        entry_text,
    );
    let mut wave: Vec<(PathBuf, bool)> = Vec::new();
    collect_imports(
        entry_path,
        false,
        &entry_sf,
        &base_dir,
        &mut std_dirs,
        &mut dir_cache,
        &mut visited,
        &mut seen_imports,
        &mut wave,
    );
    if wave.is_empty() {
        let io_load = t_io.elapsed();
        let mut prog = compile_source(&entry_sf.name, &entry_sf.text, opts)?;
        prog.timings.io_load = io_load;
        return Ok(prog);
    }

    let mut modules: Vec<crate::span::SourceFile> = Vec::new();
    let mut file_is_std: Vec<bool> = Vec::new();
    modules.push(entry_sf);
    file_is_std.push(false);

    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let pool_workers = avail.clamp(1, 8);

    fn scan_task_worker(
        files: &[crate::span::SourceFile],
        tasks: &[(u32, usize, usize)],
        next: &AtomicUsize,
    ) -> (Vec<TopItem>, Interner, DiagBag) {
        let mut local_int = Interner::with_capacity(512);
        let mut local_diags = DiagBag::new();
        let mut items = Vec::new();
        loop {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            if idx >= tasks.len() {
                break;
            }
            let (fi, cs, ce) = tasks[idx];
            let sf = &files[fi as usize];
            let f_items = scan_top_level(
                sf.text.as_str(),
                cs,
                ce,
                FileId(fi),
                &mut local_int,
                &mut local_diags,
            );
            items.extend(f_items);
        }
        (items, local_int, local_diags)
    }

    enum LoadScanJob {
        Idle,
        LoadWave(std::sync::Arc<[(PathBuf, bool)]>),
        Scan,
        Shutdown,
    }

    let phase_gate: (Mutex<(u64, LoadScanJob)>, std::sync::Condvar) =
        (Mutex::new((0, LoadScanJob::Idle)), std::sync::Condvar::new());
    let done_gate: (Mutex<usize>, std::sync::Condvar) = (Mutex::new(0), std::sync::Condvar::new());
    let wave_next = AtomicUsize::new(0);
    let wave_out: Mutex<Vec<Vec<(usize, PathBuf, bool, std::io::Result<crate::span::SourceFile>)>>> =
        Mutex::new(Vec::new());
    let sources_slot: std::sync::OnceLock<SourceMap> = std::sync::OnceLock::new();
    let scan_tasks_slot: std::sync::OnceLock<Vec<(u32, usize, usize)>> = std::sync::OnceLock::new();
    let scan_next = AtomicUsize::new(0);
    let scan_out: Mutex<Vec<(Vec<TopItem>, Interner, DiagBag)>> = Mutex::new(Vec::new());

    let n_bg = if pool_workers > 1 && wave.len() >= 4 {
        pool_workers - 1
    } else {
        0
    };

    let (timings, interner, all_items) = std::thread::scope(|s| {
        let phase_gate_ref = &phase_gate;
        let done_gate_ref = &done_gate;
        let wave_next_ref = &wave_next;
        let wave_out_ref = &wave_out;
        let sources_ref = &sources_slot;
        let scan_tasks_ref = &scan_tasks_slot;
        let scan_next_ref = &scan_next;
        let scan_out_ref = &scan_out;

        for _ in 0..n_bg {
            std::thread::Builder::new()
                .stack_size(2 * 1024 * 1024)
                .spawn_scoped(s, move || {
                    let mut seen_epoch = 0u64;
                    loop {
                        let job_wave: Option<std::sync::Arc<[(PathBuf, bool)]>>;
                        let is_scan: bool;
                        {
                            let mut guard = phase_gate_ref.0.lock().unwrap();
                            while guard.0 == seen_epoch {
                                guard = phase_gate_ref.1.wait(guard).unwrap();
                            }
                            seen_epoch = guard.0;
                            match &guard.1 {
                                LoadScanJob::Shutdown => break,
                                LoadScanJob::LoadWave(w) => {
                                    job_wave = Some(std::sync::Arc::clone(w));
                                    is_scan = false;
                                }
                                LoadScanJob::Scan => {
                                    job_wave = None;
                                    is_scan = true;
                                }
                                LoadScanJob::Idle => continue,
                            }
                        }
                        if let Some(w) = job_wave {
                            let mut local = Vec::new();
                            loop {
                                let idx = wave_next_ref.fetch_add(1, Ordering::Relaxed);
                                if idx >= w.len() {
                                    break;
                                }
                                let (p, is_std) = &w[idx];
                                let res = std::fs::read_to_string(p).map(|text| {
                                    crate::span::SourceFile::new(
                                        FileId(0),
                                        p.display().to_string(),
                                        text,
                                    )
                                });
                                local.push((idx, p.clone(), *is_std, res));
                            }
                            if !local.is_empty() {
                                wave_out_ref.lock().unwrap().push(local);
                            }
                        } else if is_scan {
                            let files = sources_ref.get().unwrap().files();
                            let tasks = scan_tasks_ref.get().unwrap().as_slice();
                            let res = scan_task_worker(files, tasks, scan_next_ref);
                            scan_out_ref.lock().unwrap().push(res);
                        }
                        let mut d = done_gate_ref.0.lock().unwrap();
                        *d += 1;
                        if *d == n_bg {
                            done_gate_ref.1.notify_one();
                        }
                    }
                })
                .unwrap();
        }

        let mut cur_epoch = 0u64;
        let dispatch_and_wait = |job: LoadScanJob,
                                 cur_epoch: &mut u64,
                                 main_work: &mut dyn FnMut()| {
            if n_bg == 0 {
                main_work();
                return;
            }
            *done_gate_ref.0.lock().unwrap() = 0;
            {
                let mut g = phase_gate_ref.0.lock().unwrap();
                *cur_epoch += 1;
                g.0 = *cur_epoch;
                g.1 = job;
                phase_gate_ref.1.notify_all();
            }
            main_work();
            let mut d = done_gate_ref.0.lock().unwrap();
            while *d < n_bg {
                d = done_gate_ref.1.wait(d).unwrap();
            }
        };

        while !wave.is_empty() {
            let loaded: Vec<(PathBuf, bool, std::io::Result<crate::span::SourceFile>)> =
                if wave.len() < 4 || n_bg == 0 {
                    wave.into_iter()
                        .map(|(p, is_std)| {
                            let res = std::fs::read_to_string(&p).map(|text| {
                                crate::span::SourceFile::new(
                                    FileId(0),
                                    p.display().to_string(),
                                    text,
                                )
                            });
                            (p, is_std, res)
                        })
                        .collect()
                } else {
                    let wave_len = wave.len();
                    let wave_arc: std::sync::Arc<[(PathBuf, bool)]> = wave.into();
                    let wave_main = std::sync::Arc::clone(&wave_arc);
                    wave_next_ref.store(0, Ordering::Relaxed);
                    wave_out_ref.lock().unwrap().clear();
                    let mut main_local = Vec::new();
                    dispatch_and_wait(
                        LoadScanJob::LoadWave(wave_arc),
                        &mut cur_epoch,
                        &mut || {
                            loop {
                                let idx = wave_next_ref.fetch_add(1, Ordering::Relaxed);
                                if idx >= wave_main.len() {
                                    break;
                                }
                                let (p, is_std) = &wave_main[idx];
                                let res = std::fs::read_to_string(p).map(|text| {
                                    crate::span::SourceFile::new(
                                        FileId(0),
                                        p.display().to_string(),
                                        text,
                                    )
                                });
                                main_local.push((idx, p.clone(), *is_std, res));
                            }
                        },
                    );
                    let mut ordered: Vec<
                        Option<(PathBuf, bool, std::io::Result<crate::span::SourceFile>)>,
                    > = (0..wave_len).map(|_| None).collect();
                    for (idx, p, is_std, res) in main_local {
                        ordered[idx] = Some((p, is_std, res));
                    }
                    for batch in wave_out_ref.lock().unwrap().drain(..) {
                        for (idx, p, is_std, res) in batch {
                            ordered[idx] = Some((p, is_std, res));
                        }
                    }
                    ordered.into_iter().flatten().collect()
                };

            let mut next_wave: Vec<(PathBuf, bool)> = Vec::new();
            for (p, is_std, res) in loaded {
                match res {
                    Ok(sf) => {
                        collect_imports(
                            &p,
                            is_std,
                            &sf,
                            &base_dir,
                            &mut std_dirs,
                            &mut dir_cache,
                            &mut visited,
                            &mut seen_imports,
                            &mut next_wave,
                        );
                        modules.push(sf);
                        file_is_std.push(is_std);
                    }
                    Err(_) => {
                        diags.error(
                            Span::DUMMY,
                            "items.use.package",
                            format!("cannot read `{}`", p.display()),
                        );
                    }
                }
            }
            wave = next_wave;
        }

        let io_load = t_io.elapsed();
        let mut timings = CompileTimings {
            io_load,
            ..CompileTimings::default()
        };
        if diags.has_errors() {
            if n_bg > 0 {
                let mut g = phase_gate_ref.0.lock().unwrap();
                cur_epoch += 1;
                g.0 = cur_epoch;
                g.1 = LoadScanJob::Shutdown;
                phase_gate_ref.1.notify_all();
            }
            return (timings, Interner::new(), Vec::new());
        }

        // Multi-file flat compilation with exact per-file SourceMap spans.
        let t_sm = Instant::now();
        let _ = sources_ref.set(SourceMap::from_files(modules));
        timings.source_map = t_sm.elapsed();
        let files = sources_ref.get().unwrap().files();
        let num_files = files.len();
        let total_bytes: usize = files.iter().map(|f| f.text.len()).sum();

        let t_p1 = Instant::now();
        let (interner, all_items) = if num_files < 4 || total_bytes < 64 * 1024 || n_bg == 0 {
            if n_bg > 0 {
                let mut g = phase_gate_ref.0.lock().unwrap();
                cur_epoch += 1;
                g.0 = cur_epoch;
                g.1 = LoadScanJob::Shutdown;
                phase_gate_ref.1.notify_all();
            }
            let mut interner = Interner::with_capacity(512);
            let mut all_items: Vec<TopItem> = Vec::new();
            for (i, sf) in files.iter().enumerate() {
                let items = scan_top_level(
                    sf.text.as_str(),
                    0,
                    sf.text.len(),
                    FileId(i as u32),
                    &mut interner,
                    &mut diags,
                );
                all_items.extend(items);
            }
            timings.pass1_scan = t_p1.elapsed();
            (interner, all_items)
        } else {
            let workers = (total_bytes / (256 * 1024)).clamp(2, avail.min(num_files));
            let mut tasks: Vec<(u32, usize, usize)> = Vec::with_capacity(num_files + 8);
            for (i, sf) in files.iter().enumerate() {
                let len = sf.text.len();
                if len > 256 * 1024 {
                    let n_parts = (len / (160 * 1024)).clamp(2, workers);
                    for (cs, ce) in split_top_level_chunks(sf.text.as_bytes(), n_parts) {
                        if cs < ce {
                            tasks.push((i as u32, cs, ce));
                        }
                    }
                } else {
                    tasks.push((i as u32, 0, len));
                }
            }
            tasks.sort_unstable_by(|a, b| (b.2 - b.1).cmp(&(a.2 - a.1)));
            let _ = scan_tasks_ref.set(tasks);
            scan_next_ref.store(0, Ordering::Relaxed);
            let mut main_res: Option<(Vec<TopItem>, Interner, DiagBag)> = None;
            dispatch_and_wait(LoadScanJob::Scan, &mut cur_epoch, &mut || {
                main_res = Some(scan_task_worker(
                    files,
                    scan_tasks_ref.get().unwrap().as_slice(),
                    scan_next_ref,
                ));
            });
            // Shut down worker threads now so thread teardown overlaps with `p1merge`.
            {
                let mut g = phase_gate_ref.0.lock().unwrap();
                cur_epoch += 1;
                g.0 = cur_epoch;
                g.1 = LoadScanJob::Shutdown;
                phase_gate_ref.1.notify_all();
            }
            timings.pass1_scan = t_p1.elapsed();
            let t_p1_merge = Instant::now();
            let (items0, mut master_int, diags0) = main_res.unwrap();
            let rest: Vec<_> = scan_out_ref.lock().unwrap().drain(..).collect();
            diags.extend(diags0);
            let extra: usize = rest.iter().map(|(it, _, _)| it.len()).sum();
            let mut all_items = items0;
            all_items.reserve(extra);
            for (mut items, local_int, local_diags) in rest {
                diags.extend(local_diags);
                let remap = master_int.merge_from(&local_int);
                for item in &mut items {
                    remap_top_item(item, &remap);
                }
                all_items.extend(items);
            }
            timings.pass1_merge = t_p1_merge.elapsed();
            (master_int, all_items)
        };
        (timings, interner, all_items)
    });

    if diags.has_errors() {
        return Err(CompileError::new(
            sources_slot.into_inner().unwrap_or_else(SourceMap::new),
            diags,
        ));
    }
    let sources = sources_slot.into_inner().unwrap();

    let mut index = ProgramIndex::new(interner, opts.profile, opts.target_simd_bytes);
    index.std_files = file_is_std;
    let (prog, _) = compile_files_core(sources, index, all_items, opts, timings, diags, false)?;
    Ok(prog)
}

fn c_type_for_abi(index: &ProgramIndex, tid: crate::sema::TypeId) -> Option<String> {
    let tid = index.peel_distinct(tid);
    Some(match tid {
        crate::sema::TypeId::VOID => "void".to_string(),
        crate::sema::TypeId::BOOL => "bool".to_string(),
        crate::sema::TypeId::I8 => "int8_t".to_string(),
        crate::sema::TypeId::U8 => "uint8_t".to_string(),
        crate::sema::TypeId::I16 => "int16_t".to_string(),
        crate::sema::TypeId::U16 => "uint16_t".to_string(),
        crate::sema::TypeId::I32 => "int32_t".to_string(),
        crate::sema::TypeId::U32 => "uint32_t".to_string(),
        crate::sema::TypeId::I64 => "int64_t".to_string(),
        crate::sema::TypeId::U64 => "uint64_t".to_string(),
        crate::sema::TypeId::F32 => "float".to_string(),
        crate::sema::TypeId::F64 => "double".to_string(),
        crate::sema::TypeId::CSTR => "const char*".to_string(),
        crate::sema::TypeId::WSTR => "const uint16_t*".to_string(),
        _ => match &index.type_meta(tid).kind {
            crate::sema::TypeKind::Ptr { elem, is_mut }
            | crate::sema::TypeKind::Slice { elem, is_mut } => {
                let inner = c_type_for_abi(index, *elem).unwrap_or_else(|| "void".to_string());
                if *is_mut {
                    format!("{inner}*")
                } else {
                    format!("const {inner}*")
                }
            }
            crate::sema::TypeKind::Option(inner) => c_type_for_abi(index, *inner)?,
            crate::sema::TypeKind::Result(_, err_ty) => c_type_for_abi(index, *err_ty)?,
            crate::sema::TypeKind::Struct(sm) => sm
                .abi_verify
                .as_ref()
                .and_then(|(_, cn)| cn.clone())
                .unwrap_or_else(|| index.interner.resolve(index.type_meta(tid).name).to_string()),
            crate::sema::TypeKind::Enum(em) => c_type_for_abi(index, em.repr_ty)?,
            crate::sema::TypeKind::Flags(fm) => c_type_for_abi(index, fm.repr_ty)?,
            crate::sema::TypeKind::Com(_) | crate::sema::TypeKind::ComRef(_) | crate::sema::TypeKind::Id(_) | crate::sema::TypeKind::Objc(_) => {
                "void*".to_string()
            }
            _ => return None,
        },
    })
}

/// Generates a single batched C++20 `static_assert` verification unit for all active-OS
/// `@abi_verify(...)` structs, `extern:` functions, and `vtable`s (`ffi.verify`).
pub fn generate_abi_verify_cpp(index: &ProgramIndex) -> (String, usize) {
    use std::fmt::Write as _;
    let active_os = index.target_os.mask();
    let mut headers: Vec<String> = Vec::new();
    let mut checks = String::new();
    let mut count = 0usize;

    let mut add_header = |h: &str| {
        if !headers.iter().any(|x| x == h) {
            headers.push(h.to_string());
        }
    };

    for tm in &index.types {
        match &tm.kind {
            crate::sema::TypeKind::Struct(sm) if (sm.os_mask & active_os) != 0 => {
                if let Some((hdr, cname_opt)) = &sm.abi_verify {
                    add_header(hdr);
                    let c_ty = cname_opt
                        .as_deref()
                        .unwrap_or_else(|| index.interner.resolve(tm.name));
                    let _ = writeln!(
                        checks,
                        "static_assert(sizeof({c_ty}) == {}, \"sizeof mismatch for {c_ty}\");",
                        tm.size
                    );
                    let _ = writeln!(
                        checks,
                        "static_assert(alignof({c_ty}) == {}, \"alignof mismatch for {c_ty}\");",
                        tm.align
                    );
                    for f in &sm.fields {
                        if f.flex_len_field.is_some() {
                            continue;
                        }
                        let fname = f
                            .cname
                            .as_deref()
                            .unwrap_or_else(|| index.interner.resolve(f.name));
                        let fsize = index.type_meta(f.ty).size;
                        let _ = writeln!(
                            checks,
                            "static_assert(offsetof({c_ty}, {fname}) == {}, \"offsetof mismatch for {c_ty}::{fname}\");",
                            f.offset
                        );
                        let _ = writeln!(
                            checks,
                            "static_assert(sizeof((({c_ty}*)0)->{fname}) == {}, \"field size mismatch for {c_ty}::{fname}\");",
                            fsize
                        );
                    }
                    count += 1;
                }
            }
            crate::sema::TypeKind::Vtable(vm) if (vm.os_mask & active_os) != 0 => {
                if let Some((hdr, cname_opt)) = &vm.abi_verify {
                    add_header(hdr);
                    let c_ty = cname_opt
                        .as_deref()
                        .unwrap_or_else(|| index.interner.resolve(tm.name));
                    let _ = writeln!(
                        checks,
                        "static_assert(sizeof({c_ty}*) == 8, \"vtable pointer size for {c_ty}\");"
                    );
                    if vm.mode == crate::sema::VtableMode::Inline {
                        let _ = writeln!(
                            checks,
                            "static_assert(sizeof({c_ty}) == {}, \"sizeof mismatch for inline vtable {c_ty}\");",
                            tm.size
                        );
                        for slot in &vm.slots {
                            let sname = slot
                                .fn_id
                                .and_then(|fid| index.fns[fid.0 as usize].cname.as_deref())
                                .unwrap_or_else(|| index.interner.resolve(slot.name));
                            let _ = writeln!(
                                checks,
                                "static_assert(offsetof({c_ty}, {sname}) == {}, \"slot offset mismatch for {c_ty}::{sname}\");",
                                slot.offset
                            );
                        }
                    } else {
                        for slot in &vm.slots {
                            if slot.is_field {
                                continue;
                            }
                            let sname = slot
                                .fn_id
                                .and_then(|fid| index.fns[fid.0 as usize].cname.as_deref())
                                .unwrap_or_else(|| index.interner.resolve(slot.name));
                            let _ = writeln!(
                                checks,
                                "static_assert(&{c_ty}::{sname} != nullptr, \"COM method {c_ty}::{sname} missing\");"
                            );
                        }
                    }
                    count += 1;
                }
            }
            _ => {}
        }
    }

    for sig in &index.fns {
        if sig.is_extern && sig.owner_type.is_none() && (sig.os_mask & active_os) != 0 {
            if let Some((hdr, _)) = &sig.abi_verify {
                add_header(hdr);
                let sym = index.extern_symbol_name(sig);
                let ret_c = c_type_for_abi(index, sig.ret_ty);
                let params_c: Option<Vec<String>> = sig
                    .params
                    .iter()
                    .map(|p| c_type_for_abi(index, p.ty))
                    .collect();
                if let (Some(rc), Some(pc)) = (ret_c, params_c) {
                    let plist = pc.join(", ");
                    let _ = writeln!(
                        checks,
                        "static_assert(std::is_invocable_r_v<{rc}, decltype(&{sym}){}{plist}>, \"extern signature mismatch for {sym}\");",
                        if plist.is_empty() { "" } else { ", " }
                    );
                } else {
                    let _ = writeln!(
                        checks,
                        "static_assert(&{sym} != nullptr, \"extern symbol {sym} missing in {hdr}\");"
                    );
                }
                count += 1;
            }
        }
    }

    let mut out = String::new();
    out.push_str("#include <cstddef>\n#include <cstdint>\n#include <type_traits>\n");
    for h in &headers {
        let _ = writeln!(out, "#include <{h}>");
    }
    out.push('\n');
    out.push_str(&checks);
    (out, count)
}

fn preload_jit_link_libs(index: &ProgramIndex, active_os: u8) {
    let mut seen: Vec<String> = Vec::new();
    let mut try_load = |raw: &str| {
        if seen.iter().any(|s| s == raw) {
            return;
        }
        seen.push(raw.to_string());
        #[cfg(target_os = "macos")]
        let resolved = crate::link::resolve_macho_link_path(raw);
        #[cfg(target_os = "windows")]
        let resolved = if raw.ends_with(".dll") || raw.ends_with(".DLL") {
            raw.to_string()
        } else {
            format!("{raw}.dll")
        };
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        let resolved = raw.to_string();
        let _ = crate::runtime::load_dynamic_library(&resolved);
    };
    for sig in &index.fns {
        if (sig.os_mask & active_os) != 0 {
            for ls in &sig.link_libs {
                try_load(&ls.target);
            }
        }
    }
    for es in &index.extern_statics {
        if (es.os_mask & active_os) != 0 {
            for ls in &es.link_libs {
                try_load(&ls.target);
            }
        }
    }
    for tm in &index.types {
        if let crate::sema::TypeKind::ObjcClass(om) = &tm.kind
            && (om.os_mask & active_os) != 0
        {
            for ls in &om.link_libs {
                try_load(&ls.target);
            }
        }
    }
}

fn push_link_lib(link_libs: &mut Vec<(String, bool)>, target: &str, weak: bool) {
    if let Some(existing) = link_libs.iter_mut().find(|(t, _)| t == target) {
        existing.1 &= weak; // strong wins over weak
    } else {
        link_libs.push((target.to_string(), weak));
    }
}

fn populate_link_metadata(
    index: &ProgramIndex,
    active_os: u8,
    linked: &mut crate::link::LinkedProgram,
) {
    // Map extern symbol name -> first `@link("target")` on that active-OS extern fn.
    let mut sym_to_lib: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for sig in &index.fns {
        if (sig.os_mask & active_os) != 0 {
            for ls in &sig.link_libs {
                push_link_lib(&mut linked.link_libs, &ls.target, ls.weak);
            }
            if sig.is_extern
                && sig.objc_sel.is_none()
                && let Some(first_lib) = sig.link_libs.first()
            {
                let sym_name = index.extern_symbol_name(sig).to_string();
                sym_to_lib.insert(sym_name, first_lib.target.clone());
            }
            if let Some(sel) = &sig.objc_sel {
                if !linked.objc_selectors.contains(sel) {
                    linked.objc_selectors.push(sel.clone());
                }
            }
        }
    }
    for es in &index.extern_statics {
        if (es.os_mask & active_os) != 0 {
            for ls in &es.link_libs {
                push_link_lib(&mut linked.link_libs, &ls.target, ls.weak);
            }
            if let Some(first_lib) = es.link_libs.first() {
                let sym_name = es
                    .cname
                    .as_deref()
                    .unwrap_or_else(|| index.interner.resolve(es.name))
                    .to_string();
                sym_to_lib.insert(sym_name, first_lib.target.clone());
            }
        }
    }
    // Bind AOT `ImportEntry` items to their declared `@link(...)` library/framework/DLL.
    for imp in &mut linked.imports {
        if imp.lib == crate::link::ImportLib::System
            && let Some(target_lib) = sym_to_lib.get(&imp.name)
        {
            imp.lib = crate::link::ImportLib::Named(target_lib.clone());
        }
    }
    for (ti, tm) in index.types.iter().enumerate() {
        if let crate::sema::TypeKind::ObjcClass(om) = &tm.kind
            && (om.os_mask & active_os) != 0
        {
            for ls in &om.link_libs {
                push_link_lib(&mut linked.link_libs, &ls.target, ls.weak);
            }
            // Only foreign ObjC classes (not Neolang-defined subclasses with bodies or `@ivar`)
            // have external `_OBJC_CLASS_$_<Name>` symbols in `__DATA,__objc_classrefs`.
            let tid = crate::sema::TypeId(ti as u32);
            let is_subclass = om.ivar_ty.is_some()
                || index
                    .objc_impl_fns
                    .iter()
                    .any(|&fid| index.fns[fid.0 as usize].objc_owner == Some(tid));
            if !is_subclass {
                let cname = index.objc_class_name(tid);
                if !linked.objc_classes.iter().any(|(c, _)| c == &cname) {
                    linked
                        .objc_classes
                        .push((cname, om.link_libs.first().map(|l| l.target.clone())));
                }
            }
        }
    }
    if (!linked.objc_selectors.is_empty()
        || !linked.objc_classes.is_empty()
        || !linked.objc_selref_patches.is_empty()
        || !linked.objc_classref_patches.is_empty())
        && (active_os & crate::config::OS_MACOS) != 0
    {
        push_link_lib(&mut linked.link_libs, "libobjc.A.dylib", false);
    }
}

/// Runs sidecar C++ ABI verification (`neoc test --verify-abi`) in a single host compiler invocation.
pub fn run_abi_verify(index: &ProgramIndex, include_dirs: &[String]) -> Result<usize, String> {
    let (cpp_src, count) = generate_abi_verify_cpp(index);
    if count == 0 {
        return Ok(0);
    }
    #[cfg(windows)]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static ABI_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = ABI_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir()
            .join(format!("neoc_abi_verify_{}_{seq}.cpp", std::process::id()));
        std::fs::write(&tmp, &cpp_src)
            .map_err(|e| format!("failed to write temp C++ file: {e}"))?;
        let candidates: &[(&str, bool)] = &[
            ("cl.exe", true),
            ("clang-cl.exe", true),
            ("clang++.exe", false),
            ("g++.exe", false),
        ];
        let mut out_res = None;
        for &(exe, is_msvc) in candidates {
            let mut cmd = std::process::Command::new(exe);
            if is_msvc {
                cmd.args(["/nologo", "/std:c++20", "/Zs", "/TP", "/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"]);
                for dir in include_dirs {
                    cmd.arg(format!("/I{dir}"));
                }
            } else {
                cmd.args(["-x", "c++", "-std=c++20", "-fsyntax-only", "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"]);
                for dir in include_dirs {
                    cmd.arg(format!("-I{dir}"));
                }
            }
            cmd.arg(&tmp);
            match cmd.output() {
                Ok(output) => {
                    out_res = Some(Ok(output));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    out_res = Some(Err(format!("failed to invoke `{exe}` for `@abi_verify`: {e}")));
                    break;
                }
            }
        }
        let _ = std::fs::remove_file(&tmp);
        let output = match out_res {
            Some(Ok(o)) => o,
            Some(Err(e)) => return Err(e),
            None => {
                return Err(
                    "failed to invoke host C++ compiler for `@abi_verify`: tried `cl.exe`, `clang-cl.exe`, `clang++.exe`, `g++.exe`"
                        .to_string(),
                );
            }
        };
        if !output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("ABI verification failed:\n{stdout}{stderr}"));
        }
        return Ok(count);
    }
    #[cfg(not(windows))]
    {
        let mut cmd = std::process::Command::new("c++");
        cmd.args(["-x", "c++", "-std=c++20", "-fsyntax-only"]);
        for dir in include_dirs {
            cmd.arg(format!("-I{dir}"));
        }
        cmd.arg("-")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to invoke host `c++` compiler: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            stdin
                .write_all(cpp_src.as_bytes())
                .map_err(|e| format!("failed to pipe C++ source to `c++`: {e}"))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| format!("failed to wait for host `c++` compiler: {e}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("ABI verification failed:\n{stderr}"));
        }
        Ok(count)
    }
}

#[cfg(test)]
mod asm_tests {
    use super::*;

    const SAMPLE: &str = r#"
fn helper(a: i32, b: i32) -> i32:
    if a > b:
        return a - b
    return a + b

fn main() -> i32:
    x: i32 = helper(10, 3)
    return x + 1
"#;

    #[test]
    fn emit_asm_matches_bytes_and_resolves_symbols() {
        let mut opt = crate::config::OptConfig::default();
        opt.inline = false;
        for arch in [TargetArch::AArch64, TargetArch::X86_64] {
            let base_opts = CompileOptions {
                target: arch,
                opt,
                aot: true,
                emit_asm: false,
                ..CompileOptions::default()
            };
            let asm_opts = CompileOptions {
                emit_asm: true,
                ..base_opts
            };

            let p_plain = compile_source("test.neo", SAMPLE, base_opts).unwrap();
            let p_asm = compile_source("test.neo", SAMPLE, asm_opts).unwrap();

            assert!(p_plain.asm_funcs.is_empty());
            assert_eq!(p_plain.linked.code, p_asm.linked.code);
            assert_eq!(p_asm.asm_funcs.len(), 2);

            let (_, main_asm) = p_asm
                .asm_funcs
                .iter()
                .find(|(n, _)| n == "main")
                .expect("main asm missing");
            assert!(main_asm.contains(".L0:"));
            assert!(main_asm.contains("ret"));
            assert!(!main_asm.contains("@fn#"));
            match arch {
                TargetArch::AArch64 => assert!(main_asm.contains("bl helper")),
                TargetArch::X86_64 => assert!(main_asm.contains("call helper")),
            }

            let (_, helper_asm) = p_asm
                .asm_funcs
                .iter()
                .find(|(n, _)| n == "helper")
                .expect("helper asm missing");
            assert!(helper_asm.contains(".L0:"));
            assert!(helper_asm.contains("ret"));
        }
    }
}
