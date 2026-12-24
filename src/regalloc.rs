//! Target-independent Register Allocator (`LinearScan` & `ReverseSweep`),
//! Firewall #2 (`verify_regalloc`), parallel-copy cycle resolver, and `FramePlan`
//! (with toggleable `leaf_pruning` and `shrink_wrap`).

use crate::config::{OptConfig, RegAllocKind, TargetArch};
use crate::ir::*;

/// Physical register index (interpretation depends on `TargetArch` and `RegClass`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PReg(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegClass {
    Gp,
    Fp,
}

/// Cheap zero-side-effect value that can be rematerialized on demand instead of
/// occupying a spill slot or callee-saved register under register pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RematOp {
    ConstInt(i64),
    ConstFloat(u64, bool), // (bits, is_f64)
    VZero,
    SlotAddr(SlotId, i32),
    DataAddr(DataId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Loc {
    None,
    Reg(PReg),
    Spill(u16), // 8-byte aligned spill slot index
    Remat(u16), // index into `RegAllocation::remats`
}

/// Architecture register & ABI descriptor shared across all allocators.
#[derive(Clone, Debug)]
pub struct TargetDesc {
    pub arch: TargetArch,
    pub gp_caller: &'static [u8],
    pub gp_callee: &'static [u8],
    pub gp_caller_mask: u64,
    pub gp_callee_mask: u64,
    pub gp_args: &'static [u8],
    pub gp_rets: &'static [u8],
    pub gp_ret: u8,
    pub gp_scratch0: u8,
    pub gp_scratch1: u8,
    pub fp_caller: &'static [u8],
    pub fp_callee: &'static [u8],
    pub fp_caller_mask: u64,
    pub fp_callee_mask: u64,
    pub fp_args: &'static [u8],
    pub fp_rets: &'static [u8],
    pub fp_ret: u8,
    pub fp_scratch0: u8,
    pub fp_scratch1: u8,
}

const fn regs_mask(regs: &[u8]) -> u64 {
    let mut m = 0u64;
    let mut i = 0;
    while i < regs.len() {
        m |= 1u64 << regs[i];
        i += 1;
    }
    m
}

impl TargetDesc {
    pub fn for_arch(arch: TargetArch) -> Self {
        match arch {
            TargetArch::AArch64 => {
                const GP_CALLER: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                const GP_CALLEE: &[u8] = &[19, 20, 21, 22, 23, 24, 25, 26, 27, 28];
                const FP_CALLER: &[u8] = &[
                    0, 1, 2, 3, 4, 5, 6, 7, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                ];
                const FP_CALLEE: &[u8] = &[8, 9, 10, 11, 12, 13, 14, 15];
                Self {
                    arch,
                    gp_caller: GP_CALLER,
                    gp_callee: GP_CALLEE,
                    gp_caller_mask: regs_mask(GP_CALLER),
                    gp_callee_mask: regs_mask(GP_CALLEE),
                    gp_args: &[0, 1, 2, 3, 4, 5, 6, 7],
                    gp_rets: &[0, 1, 2, 3],
                    gp_ret: 0,
                    gp_scratch0: 16,
                    gp_scratch1: 17,
                    fp_caller: FP_CALLER,
                    fp_callee: FP_CALLEE,
                    fp_caller_mask: regs_mask(FP_CALLER),
                    fp_callee_mask: regs_mask(FP_CALLEE),
                    fp_args: &[0, 1, 2, 3, 4, 5, 6, 7],
                    fp_rets: &[0, 1, 2, 3],
                    fp_ret: 0,
                    fp_scratch0: 16,
                    fp_scratch1: 17,
                }
            }
            TargetArch::X86_64 => {
                #[cfg(windows)]
                const GP_CALLER: &[u8] = &[0, 1, 2, 8, 9];
                #[cfg(windows)]
                const GP_CALLEE: &[u8] = &[3, 5, 6, 7, 12, 13, 14, 15];
                #[cfg(windows)]
                const FP_CALLER: &[u8] = &[0, 1, 2, 3];
                #[cfg(windows)]
                const FP_CALLEE: &[u8] = &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                #[cfg(windows)]
                const GP_ARGS: &[u8] = &[1, 2, 8, 9];
                #[cfg(windows)]
                const FP_ARGS: &[u8] = &[0, 1, 2, 3];
                #[cfg(windows)]
                const FP_SCRATCH0: u8 = 4;
                #[cfg(windows)]
                const FP_SCRATCH1: u8 = 5;

                #[cfg(not(windows))]
                const GP_CALLER: &[u8] = &[0, 7, 6, 2, 1, 8, 9];
                #[cfg(not(windows))]
                const GP_CALLEE: &[u8] = &[3, 5, 12, 13, 14, 15];
                #[cfg(not(windows))]
                const FP_CALLER: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
                #[cfg(not(windows))]
                const FP_CALLEE: &[u8] = &[];
                #[cfg(not(windows))]
                const GP_ARGS: &[u8] = &[7, 6, 2, 1, 8, 9];
                #[cfg(not(windows))]
                const FP_ARGS: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7];
                #[cfg(not(windows))]
                const FP_SCRATCH0: u8 = 14;
                #[cfg(not(windows))]
                const FP_SCRATCH1: u8 = 15;

                Self {
                    arch,
                    gp_caller: GP_CALLER,
                    gp_callee: GP_CALLEE,
                    gp_caller_mask: regs_mask(GP_CALLER),
                    gp_callee_mask: regs_mask(GP_CALLEE),
                    gp_args: GP_ARGS,
                    gp_rets: &[0, 2, 8, 9],
                    gp_ret: 0,
                    gp_scratch0: 10,
                    gp_scratch1: 11,
                    fp_caller: FP_CALLER,
                    fp_callee: FP_CALLEE,
                    fp_caller_mask: regs_mask(FP_CALLER),
                    fp_callee_mask: regs_mask(FP_CALLEE),
                    fp_args: FP_ARGS,
                    fp_rets: &[0, 1, 2, 3],
                    fp_ret: 0,
                    fp_scratch0: FP_SCRATCH0,
                    fp_scratch1: FP_SCRATCH1,
                }
            }
        }
    }

    #[inline]
    pub fn is_caller_saved(&self, cls: RegClass, r: PReg) -> bool {
        let m = match cls {
            RegClass::Gp => self.gp_caller_mask,
            RegClass::Fp => self.fp_caller_mask,
        };
        (m & (1u64 << r.0)) != 0
    }

    #[inline]
    pub fn is_callee_saved(&self, cls: RegClass, r: PReg) -> bool {
        let m = match cls {
            RegClass::Gp => self.gp_callee_mask,
            RegClass::Fp => self.fp_callee_mask,
        };
        (m & (1u64 << r.0)) != 0
    }

    #[inline]
    pub fn reg_class(ty: IrType) -> Option<RegClass> {
        match ty {
            IrType::Void => None,
            IrType::F32 | IrType::F64 | IrType::V128(_) | IrType::V256(_) => Some(RegClass::Fp),
            _ => Some(RegClass::Gp),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LiveInterval {
    pub start: u32,
    pub end: u32,
    pub val: ValueId,
    pub cls: RegClass,
    pub crosses_call: bool,
    /// True when the value's ABI width exceeds the callee-saved portion of registers
    /// (`V256` on all targets; `V128` on AArch64 where AAPCS64 only preserves `d8..d15`).
    pub no_callee_save: bool,
    pub hint: Option<PReg>,
}

/// Output of either `LinearScan` or `ReverseSweep`.
#[derive(Debug, Default)]
pub struct RegAllocation {
    pub locs: Vec<Loc>,
    pub remats: Vec<RematOp>,
    pub intervals: Vec<LiveInterval>,
    /// Reachable blocks in loop-grouped RPO order (reused by backend code layout).
    pub block_order: Vec<u32>,
    pub num_spills: u16,
    pub used_callee_gp: Vec<PReg>,
    pub used_callee_fp: Vec<PReg>,
    pub has_calls: bool,
    pub has_v128: bool,
    pub has_v256: bool,
    pub max_out_bytes: u32,
}

impl RegAllocation {
    pub fn clear(&mut self) {
        self.locs.clear();
        self.remats.clear();
        self.intervals.clear();
        self.block_order.clear();
        self.num_spills = 0;
        self.used_callee_gp.clear();
        self.used_callee_fp.clear();
        self.has_calls = false;
        self.has_v128 = false;
        self.has_v256 = false;
        self.max_out_bytes = 0;
    }

    #[inline]
    pub fn loc(&self, v: ValueId) -> Loc {
        self.locs[v.0 as usize]
    }
}

/// Reusable scratch buffers for liveness & register allocation.
#[derive(Debug, Default)]
pub struct RegAllocScratch {
    block_start: Vec<u32>,
    block_end: Vec<u32>,
    call_positions: Vec<u32>,
    val_start: Vec<u32>,
    val_end: Vec<u32>,
    val_weight: Vec<u32>,
    val_def_lpos: Vec<u32>,
    val_ext_block: Vec<u32>,
    loop_forest: LoopForest,
    loop_forest_valid: bool,
    val_hint: Vec<Option<PReg>>,
    /// Coalescing peer: `peer[dst] = Some(src)` so `dst` inherits `src`'s assigned reg.
    val_peer: Vec<Option<ValueId>>,
    spill_ends: Vec<u32>,
    active: Vec<(u32, u32, PReg, ValueId)>, // (start, end, preg, val)
    has_gp: bool,
    has_fp: bool,
    /// Bitmask of `SlotId(0..64)` seen via `Op::SlotAddr` during `compute_liveness`.
    slot_used_mask: u64,
    slot_used_valid: bool,
    // Reusable scratch buffers for `layout_stack_slots` & lazy remat (zero per-function heap allocs).
    slot_val: Vec<u32>,
    slot_start: Vec<u32>,
    slot_end: Vec<u32>,
    slot_escaping: Vec<bool>,
    slot_live: Vec<usize>,
    slot_active: Vec<(u32, u32, u32)>, // (end_pos, byte_start, byte_end)
    slot_conflicts: Vec<(u32, u32)>,
    // Cold-path scratch for branch-aware regalloc (untouched when `num_spills == 0`).
    dom: DomEulerScratch,
    val_needed_arms: Vec<u64>,
    block_arm_mask: Vec<u64>,
    block_live_through_arms: Vec<u64>,
    call_arm_mask: Vec<u64>,
    #[cfg(any(debug_assertions, test))]
    parked_ok: Vec<(ValueId, u32, u32)>,
}

impl RegAllocScratch {
    pub fn clear(&mut self) {
        self.block_start.clear();
        self.block_end.clear();
        self.call_positions.clear();
        self.val_start.clear();
        self.val_end.clear();
        self.val_weight.clear();
        self.val_def_lpos.clear();
        self.val_ext_block.clear();
        self.loop_forest.clear();
        self.loop_forest_valid = false;
        self.val_hint.clear();
        self.val_peer.clear();
        self.spill_ends.clear();
        self.active.clear();
        self.has_gp = false;
        self.has_fp = false;
        self.slot_used_mask = 0;
        self.slot_used_valid = false;
        self.slot_val.clear();
        self.slot_start.clear();
        self.slot_end.clear();
        self.slot_escaping.clear();
        self.slot_live.clear();
        self.slot_active.clear();
        self.slot_conflicts.clear();
    }
}

/// Runs shared liveness + the selected allocator (`LinearScan` or `ReverseSweep`),
/// and verifies the allocation with Firewall #2 in debug/test builds.
pub fn allocate_regs(
    func: &IrFunc,
    target: &TargetDesc,
    cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
) {
    out.clear();
    let nvals = func.value_types.len();
    out.locs.resize(nvals, Loc::None);

    compute_liveness(func, target, cfg, scratch, out);

    #[cfg(any(debug_assertions, test))]
    scratch.parked_ok.clear();

    let (mut used_gp_mask, mut used_fp_mask) = match cfg.regalloc {
        RegAllocKind::LinearScan => run_linear_scan(func, target, cfg, scratch, out, &[]),
        RegAllocKind::ReverseSweep => run_reverse_sweep(func, target, cfg, scratch, out),
    };

    // Cold-gated branch-aware re-allocation: zero overhead on non-spilling functions
    // (0% impact on `massive_bench`), avoids false `crosses_call` and sibling-branch
    // register hoarding across mutually exclusive `if / else if` arms.
    if matches!(cfg.regalloc, RegAllocKind::LinearScan)
        && out.num_spills > 0
        && func.blocks.len() >= 4
    {
        if let Some((gp_m, fp_m)) =
            try_branch_aware_linear_scan(func, target, cfg, scratch, out)
        {
            used_gp_mask = gp_m;
            used_fp_mask = fp_m;
        }
    }

    // Record sorted callee-saved regs actually used (O(1) bitmask check, zero value scan!).
    let gp_mask = used_gp_mask & target.gp_callee_mask;
    if gp_mask != 0 {
        for &r in target.gp_callee {
            if (gp_mask & (1u64 << r)) != 0 {
                out.used_callee_gp.push(PReg(r));
            }
        }
    }
    let fp_mask = used_fp_mask & target.fp_callee_mask;
    if fp_mask != 0 {
        for &r in target.fp_callee {
            if (fp_mask & (1u64 << r)) != 0 {
                out.used_callee_fp.push(PReg(r));
            }
        }
    }

    #[cfg(any(debug_assertions, test))]
    if let Err(e) = verify_regalloc_with(func, target, out, &scratch.parked_ok) {
        panic!("Post-regalloc verifier failed: {e}\n{}", func.dump());
    }
}

fn compute_liveness(
    func: &IrFunc,
    target: &TargetDesc,
    cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
) {
    let nblocks = func.blocks.len();
    let nvals = func.value_types.len();

    scratch.block_start.clear();
    scratch.block_end.clear();
    scratch.call_positions.clear();
    scratch.val_start.clear();
    scratch.val_start.resize(nvals, u32::MAX);
    scratch.val_end.clear();
    scratch.val_end.resize(nvals, 0);
    scratch.val_weight.clear();
    scratch.val_weight.resize(nvals, 0);
    scratch.val_hint.clear();
    scratch.val_hint.resize(nvals, None);
    scratch.val_peer.clear();
    scratch.val_peer.resize(nvals, None);
    scratch.slot_used_mask = 0;
    scratch.slot_used_valid = func.slots.len() <= 64;
    scratch.loop_forest_valid = false;

    if nblocks == 0 {
        return;
    }

    // Build Wei et al. loop forest and loop-grouped RPO layout (O(B), zero bitsets).
    scratch.loop_forest.analyze(func);
    scratch.loop_forest_valid = true;
    out.block_order
        .extend_from_slice(&scratch.loop_forest.layout[..scratch.loop_forest.num_reachable]);
    if out.block_order.iter().any(|&bi| func.blocks[bi as usize].is_cold) {
        let mut hot: Vec<u32> = Vec::with_capacity(out.block_order.len());
        let mut cold: Vec<u32> = Vec::new();
        for &bi in &out.block_order {
            if bi == 0 || !func.blocks[bi as usize].is_cold {
                hot.push(bi);
            } else {
                cold.push(bi);
            }
        }
        out.block_order.clear();
        out.block_order.extend_from_slice(&hot);
        out.block_order.extend_from_slice(&cold);
    }
    let has_loops = scratch.loop_forest.loops.len() > 1;
    if has_loops {
        scratch.val_def_lpos.clear();
        scratch.val_def_lpos.resize(nvals, u32::MAX);
        scratch.val_ext_block.clear();
        scratch.val_ext_block.resize(nvals, u32::MAX);
    }

    // Single O(B + I) pass in loop-grouped RPO layout order:
    // - assigns monotonic program points so every loop occupies a contiguous interval
    // - records def/use endpoints, call positions, register hints, and loop-weighted spill priority
    // - for any use inside a loop of a value defined outside that loop, extends the value's
    //   end to the end of the outermost loop containing the use but not the definition (Kohn et al.).
    let mut pos = 0u32;
    let layout = &scratch.loop_forest.layout;
    let layout_loop = &scratch.loop_forest.layout_loop;
    let block_depth = &scratch.loop_forest.block_depth;
    let loops = &scratch.loop_forest.loops;

    for li in 0..layout.len() {
        let bi = layout[li] as usize;
        let b = &func.blocks[bi];
        let u_loop = layout_loop[li];
        scratch.block_start.push(pos);

        for (pi, &pv) in func.block_params[b.params_range()].iter().enumerate() {
            let pvi = pv.0 as usize;
            scratch.val_start[pvi] = scratch.val_start[pvi].min(pos);
            scratch.val_end[pvi] = scratch.val_end[pvi].max(pos);
            if has_loops {
                scratch.val_def_lpos[pvi] = li as u32;
            }
            if bi == 0 && cfg.reg_hints {
                let ty = func.val_ty(pv);
                let hint = match TargetDesc::reg_class(ty) {
                    Some(RegClass::Gp) => target.gp_args.get(pi).copied().map(PReg),
                    Some(RegClass::Fp) => target.fp_args.get(pi).copied().map(PReg),
                    None => None,
                };
                scratch.val_hint[pvi] = hint;
            }
        }
        pos += 2;

        let blk_w = if b.is_cold {
            1u32
        } else {
            20u32 << ((block_depth[bi].min(3) as u32) * 3)
        };
        for inst in &func.insts[b.insts_range()] {
            if matches!(inst.op, Op::Nop) {
                continue;
            }
            let cur_pos = pos;
            func.for_each_op_use(inst.op, |u| {
                let ui = u.0 as usize;
                if cur_pos > scratch.val_end[ui] {
                    scratch.val_end[ui] = cur_pos;
                }
                scratch.val_weight[ui] = scratch.val_weight[ui].saturating_add(blk_w);
                if u_loop != 0 {
                    let d = scratch.val_def_lpos[ui];
                    let mut lp = u_loop;
                    let mut outer = 0u32;
                    while lp != 0 {
                        let linfo = loops[lp as usize];
                        if linfo.contains_lpos(d) {
                            break;
                        }
                        outer = lp;
                        lp = linfo.parent;
                    }
                    if outer != 0 {
                        let end_li = loops[outer as usize].end - 1;
                        let cur_ext = scratch.val_ext_block[ui];
                        if cur_ext == u32::MAX || end_li > cur_ext {
                            scratch.val_ext_block[ui] = end_li;
                        }
                    }
                }
            });
            if let Op::Call { args, .. }
            | Op::CallIndirect { args, .. }
            | Op::CallRuntime { args, .. } = inst.op
            {
                out.has_calls = true;
                let is_noreturn_trap = matches!(
                    inst.op,
                    Op::CallRuntime {
                        func: crate::runtime::RuntimeFn::TrapBounds
                            | crate::runtime::RuntimeFn::TrapBoundsAt
                            | crate::runtime::RuntimeFn::TrapDivZero
                            | crate::runtime::RuntimeFn::TrapOverflow,
                        ..
                    }
                );
                if !is_noreturn_trap {
                    scratch.call_positions.push(cur_pos);
                }
                let is_win64 = target.arch == TargetArch::X86_64 && cfg!(windows);
                let mut gp_i = 0usize;
                let mut fp_i = 0usize;
                let mut stack_n = 0u32;
                let mut win_pos = 0u32;
                for &a in &func.args[args.as_usize()] {
                    match TargetDesc::reg_class(func.val_ty(a)) {
                        Some(RegClass::Gp) => {
                            if is_win64 {
                                win_pos += 1;
                            } else if gp_i >= target.gp_args.len() {
                                stack_n += 1;
                            }
                            if cfg.reg_hints && scratch.val_hint[a.0 as usize].is_none() {
                                if let Some(&r) = target.gp_args.get(gp_i) {
                                    scratch.val_hint[a.0 as usize] = Some(PReg(r));
                                }
                            }
                            gp_i += 1;
                        }
                        Some(RegClass::Fp) => {
                            if is_win64 {
                                win_pos += 1;
                            } else if fp_i >= target.fp_args.len() {
                                stack_n += 1;
                            }
                            if cfg.reg_hints && scratch.val_hint[a.0 as usize].is_none() {
                                if let Some(&r) = target.fp_args.get(fp_i) {
                                    scratch.val_hint[a.0 as usize] = Some(PReg(r));
                                }
                            }
                            fp_i += 1;
                        }
                        None => {}
                    }
                }
                let call_out = if is_win64 {
                    win_pos.max(4) * 8
                } else {
                    stack_n * 8
                };
                if call_out > out.max_out_bytes {
                    out.max_out_bytes = call_out;
                }
            }
            if inst.dst != ValueId::NONE {
                let dpos = cur_pos + 1;
                let di = inst.dst.0 as usize;
                scratch.val_start[di] = scratch.val_start[di].min(dpos);
                scratch.val_end[di] = scratch.val_end[di].max(dpos);
                if has_loops {
                    scratch.val_def_lpos[di] = li as u32;
                }
                if let Op::SlotAddr(sid) = inst.op {
                    if sid.0 < 64 {
                        scratch.slot_used_mask |= 1u64 << sid.0;
                    }
                }
                if cfg.reg_hints {
                    match inst.op {
                        Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. } => {
                            let r = match TargetDesc::reg_class(inst.ty) {
                                Some(RegClass::Gp) => Some(PReg(target.gp_ret)),
                                Some(RegClass::Fp) => Some(PReg(target.fp_ret)),
                                None => None,
                            };
                            scratch.val_hint[di] = r;
                        }
                        Op::CallRet(idx) => {
                            let r = match TargetDesc::reg_class(inst.ty) {
                                Some(RegClass::Gp) => target.gp_rets.get(idx as usize).copied().map(PReg),
                                Some(RegClass::Fp) => target.fp_rets.get(idx as usize).copied().map(PReg),
                                None => None,
                            };
                            scratch.val_hint[di] = r;
                        }
                        Op::Arm64ShrnHiU16 { lo, src, .. } => {
                            // Coalesce `shrn2` destination with `lo` and early-clobber `src`.
                            scratch.val_peer[di] = Some(lo);
                            let si = src.0 as usize;
                            scratch.val_end[si] = scratch.val_end[si].max(dpos + 1);
                        }
                        Op::Arm64UmlalLoU8 { a, b, .. } | Op::Arm64UmlalHiU8 { a, b, .. } => {
                            // Early-clobber `a` and `b` so `umlal`/`umlal2` never aliases `dst` with `a`/`b`.
                            let ai = a.0 as usize;
                            let bi_u = b.0 as usize;
                            scratch.val_end[ai] = scratch.val_end[ai].max(dpos + 1);
                            scratch.val_end[bi_u] = scratch.val_end[bi_u].max(dpos + 1);
                        }
                        _ => {}
                    }
                }
            }
            pos += 2;
        }

        let end_pos = pos;
        func.for_each_term_use(b.term, |u| {
            let ui = u.0 as usize;
            if end_pos > scratch.val_end[ui] {
                scratch.val_end[ui] = end_pos;
            }
            if u_loop != 0 {
                let d = scratch.val_def_lpos[ui];
                let mut lp = u_loop;
                let mut outer = 0u32;
                while lp != 0 {
                    let linfo = loops[lp as usize];
                    if linfo.contains_lpos(d) {
                        break;
                    }
                    outer = lp;
                    lp = linfo.parent;
                }
                if outer != 0 {
                    let end_li = loops[outer as usize].end - 1;
                    let cur_ext = scratch.val_ext_block[ui];
                    if cur_ext == u32::MAX || end_li > cur_ext {
                        scratch.val_ext_block[ui] = end_li;
                    }
                }
            }
        });
        if cfg.reg_hints {
            match b.term {
                Term::Ret(args) => {
                    let mut gp_i = 0;
                    let mut fp_i = 0;
                    for &v in &func.args[args.as_usize()] {
                        if scratch.val_hint[v.0 as usize].is_none() {
                            scratch.val_hint[v.0 as usize] =
                                match TargetDesc::reg_class(func.val_ty(v)) {
                                    Some(RegClass::Gp) => {
                                        let r = target.gp_rets.get(gp_i).copied().map(PReg);
                                        gp_i += 1;
                                        r
                                    }
                                    Some(RegClass::Fp) => {
                                        let r = target.fp_rets.get(fp_i).copied().map(PReg);
                                        fp_i += 1;
                                        r
                                    }
                                    None => None,
                                };
                        }
                    }
                }
                Term::Br { target: tb, args } => {
                    for (&a, &p) in func.args[args.as_usize()].iter().zip(func.block_params(tb)) {
                        if scratch.val_peer[p.0 as usize].is_none() {
                            scratch.val_peer[p.0 as usize] = Some(a);
                        }
                    }
                }
                _ => {}
            }
        }
        scratch.block_end.push(end_pos);
        pos += 2;
    }

    // Build final live interval list.
    // Every defined value occupies at least `[start, start + 1)` so two simultaneous
    // definitions (e.g. block parameters at the same entry point) can never share a register.
    let has_calls = !scratch.call_positions.is_empty();
    scratch.has_gp = false;
    scratch.has_fp = false;
    for vi in 0..nvals {
        let ty = func.value_types[vi];
        if matches!(ty, IrType::V128(_)) {
            out.has_v128 = true;
        }
        if matches!(ty, IrType::V256(_)) {
            out.has_v256 = true;
        }
        let start = scratch.val_start[vi];
        if start == u32::MAX {
            continue;
        }
        let mut end = scratch.val_end[vi];
        if has_loops {
            let eb = scratch.val_ext_block[vi];
            if eb != u32::MAX {
                end = end.max(scratch.block_end[eb as usize]);
            }
        }
        let end = end.max(start + 1);
        let Some(cls) = TargetDesc::reg_class(ty) else {
            continue;
        };
        match cls {
            RegClass::Gp => scratch.has_gp = true,
            RegClass::Fp => scratch.has_fp = true,
        }
        let crosses_call = if !has_calls {
            false
        } else if scratch.call_positions.len() == 1 {
            let cp = scratch.call_positions[0];
            start < cp && end > cp
        } else {
            let idx = scratch.call_positions.partition_point(|&cp| cp <= start);
            idx < scratch.call_positions.len() && scratch.call_positions[idx] < end
        };
        let is_v256 = matches!(ty, IrType::V256(_));
        let no_callee_save =
            is_v256 || (target.arch == TargetArch::AArch64 && matches!(ty, IrType::V128(_)));
        out.intervals.push(LiveInterval {
            val: ValueId(vi as u32),
            cls,
            start,
            end,
            crosses_call,
            no_callee_save,
            hint: scratch.val_hint[vi],
        });
    }
}

// ---------------------------------------------------------------------------
// Strategy 1: Hinted Linear-Scan Allocator
// ---------------------------------------------------------------------------

#[inline]
fn ensure_val_def(func: &IrFunc, val_def: &mut Vec<u32>, ready: &mut bool) {
    if *ready {
        return;
    }
    let nvals = func.value_types.len();
    val_def.clear();
    val_def.resize(nvals, u32::MAX);
    for (ii, inst) in func.insts.iter().enumerate() {
        if inst.dst != ValueId::NONE {
            val_def[inst.dst.0 as usize] = ii as u32;
        }
    }
    *ready = true;
}

fn remat_op_for(func: &IrFunc, val_def: &[u32], v: ValueId) -> Option<RematOp> {
    let ii = val_def[v.0 as usize];
    if ii == u32::MAX {
        return None;
    }
    let inst = func.insts[ii as usize];
    match inst.op {
        Op::ConstInt(c) => Some(RematOp::ConstInt(c)),
        Op::ConstFloat(bits) if matches!(inst.ty, IrType::F32 | IrType::F64) => {
            Some(RematOp::ConstFloat(bits, inst.ty == IrType::F64))
        }
        Op::VSplat(s) if matches!(inst.ty, IrType::V128(_) | IrType::V256(_)) => {
            let si = val_def[s.0 as usize];
            if si == u32::MAX {
                return None;
            }
            match func.insts[si as usize].op {
                Op::ConstInt(0) | Op::ConstFloat(0) => Some(RematOp::VZero),
                _ => None,
            }
        }
        Op::SlotAddr(sid) => Some(RematOp::SlotAddr(sid, 0)),
        Op::DataAddr(did) => Some(RematOp::DataAddr(did)),
        Op::Add(a, b) if matches!(inst.ty, IrType::Ptr | IrType::I64) => {
            let ai = val_def[a.0 as usize];
            let bi = val_def[b.0 as usize];
            if ai == u32::MAX || bi == u32::MAX {
                return None;
            }
            match (func.insts[ai as usize].op, func.insts[bi as usize].op) {
                (Op::SlotAddr(sid), Op::ConstInt(c)) | (Op::ConstInt(c), Op::SlotAddr(sid))
                    if c >= 0 && c <= i32::MAX as i64 =>
                {
                    Some(RematOp::SlotAddr(sid, c as i32))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct BranchArm {
    start_pos: u32,
    end_pos: u32,
    root: usize,
    else_root: usize,
    reaches_outside: bool,
    start_li: usize,
    end_li: usize,
}

#[derive(Clone, Copy)]
struct ParkedReg {
    r: usize,
    start: u32,
    end: u32,
    density: u64,
    val: ValueId,
}

/// Cold-gated O(B + I) branch-aware re-allocator for functions that actually spill.
/// Detects disjoint loop-depth-0 single-entry `BrIf` arms in `loop_forest.layout`,
/// eliminates false `crosses_call` across dead sibling arms, and parks outer registers
/// that are dead inside an arm so sibling branches can reuse them without spilling.
fn try_branch_aware_linear_scan(
    func: &IrFunc,
    target: &TargetDesc,
    cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
) -> Option<(u64, u64)> {
    let nblocks = func.blocks.len();
    let num_reach = scratch.loop_forest.num_reachable;
    if num_reach < 4 || scratch.block_start.len() < num_reach {
        return None;
    }

    compute_dom_euler(func, &mut scratch.dom);

    // 1. Discover up to 64 disjoint/nested loop-depth-0 single-entry `then` arms in RPO.
    let mut arms = [BranchArm {
        start_pos: 0,
        end_pos: 0,
        root: 0,
        else_root: 0,
        reaches_outside: false,
        start_li: 0,
        end_li: 0,
    }; 64];
    let mut narms = 0usize;

    for li in 0..num_reach {
        if narms >= 64 {
            break;
        }
        let p = scratch.loop_forest.layout[li] as usize;
        if scratch.loop_forest.block_depth[p] != 0 {
            continue;
        }
        let Term::BrIf {
            then_bb, else_bb, ..
        } = func.blocks[p].term
        else {
            continue;
        };
        let t = then_bb.0 as usize;
        let e = else_bb.0 as usize;
        if t == e || t >= nblocks || e >= nblocks {
            continue;
        }
        let t_preds = scratch.dom.pred_offsets[t + 1] - scratch.dom.pred_offsets[t];
        if t_preds != 1 || scratch.dom.dom_in[t] == 0 {
            continue;
        }
        let t_li = scratch.loop_forest.block_lpos[t] as usize;
        if t_li != li + 1 || t_li >= num_reach {
            continue;
        }
        // Check contiguous RPO span of all blocks dominated by `t`.
        let mut end_li = t_li;
        while end_li < num_reach {
            let bi = scratch.loop_forest.layout[end_li] as usize;
            if !scratch.dom.dominates(t, bi) {
                break;
            }
            end_li += 1;
        }
        let dom_size = (scratch.dom.dom_out[t] - scratch.dom.dom_in[t] + 1) as usize;
        if end_li <= t_li || (end_li - t_li) != dom_size {
            continue;
        }
        // Check exits of arm `t`: reject any weird backward jump before `t_li`,
        // and check if any block in `t` exits to a block outside `t`.
        let mut reaches_outside = false;
        let mut has_back_jump = false;
        for k in t_li..end_li {
            let bi = scratch.loop_forest.layout[k] as usize;
            let succs: [Option<BlockId>; 2] = match func.blocks[bi].term {
                Term::Br { target, .. } => [Some(target), None],
                Term::BrIf {
                    then_bb, else_bb, ..
                } => [Some(then_bb), Some(else_bb)],
                _ => [None, None],
            };
            for sopt in succs {
                if let Some(sb) = sopt {
                    let s = sb.0 as usize;
                    if s < nblocks && !scratch.dom.dominates(t, s) {
                        let s_li = scratch.loop_forest.block_lpos[s] as usize;
                        if s_li < t_li {
                            has_back_jump = true;
                            break;
                        }
                        reaches_outside = true;
                    }
                }
            }
            if has_back_jump {
                break;
            }
        }
        if has_back_jump {
            continue;
        }
        if reaches_outside {
            let e_preds = scratch.dom.pred_offsets[e + 1] - scratch.dom.pred_offsets[e];
            if e_preds != 1 || scratch.dom.dom_in[e] == 0 {
                continue;
            }
        }
        let start_pos = scratch.block_start[t_li];
        let end_pos = scratch.block_end[end_li - 1] + 1;
        arms[narms] = BranchArm {
            start_pos,
            end_pos,
            root: t,
            else_root: e,
            reaches_outside,
            start_li: t_li,
            end_li,
        };
        narms += 1;
    }

    if narms == 0 {
        return None;
    }

    // 2. Precompute per-layout-block arm containment & live-through masks (O(B * arms)).
    scratch.block_arm_mask.clear();
    scratch.block_arm_mask.resize(num_reach, 0);
    scratch.block_live_through_arms.clear();
    scratch.block_live_through_arms.resize(num_reach, 0);
    for a in 0..narms {
        let bit = 1u64 << a;
        let arm = arms[a];
        for li in arm.start_li..arm.end_li {
            scratch.block_arm_mask[li] |= bit;
        }
        if arm.reaches_outside {
            for li in arm.end_li..num_reach {
                let bi = scratch.loop_forest.layout[li] as usize;
                if !scratch.dom.dominates(arm.else_root, bi) {
                    scratch.block_live_through_arms[li] |= bit;
                }
            }
        }
    }

    // 3. Single O(B + I) pass over blocks to compute `val_needed_arms[v]` and `call_arm_mask`.
    let nvals = func.value_types.len();
    scratch.val_needed_arms.clear();
    scratch.val_needed_arms.resize(nvals, 0);
    scratch.call_arm_mask.clear();
    let has_loops = scratch.loop_forest.loops.len() > 1;
    for li in 0..num_reach {
        let bi = scratch.loop_forest.layout[li] as usize;
        let b = &func.blocks[bi];
        let use_mask = scratch.block_arm_mask[li] | scratch.block_live_through_arms[li];
        let arm_mask = scratch.block_arm_mask[li];
        for inst in &func.insts[b.insts_range()] {
            if matches!(inst.op, Op::Nop) {
                continue;
            }
            if use_mask != 0 {
                func.for_each_op_use(inst.op, |u| {
                    scratch.val_needed_arms[u.0 as usize] |= use_mask;
                });
            }
            if let Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. } = inst.op {
                let is_noreturn_trap = matches!(
                    inst.op,
                    Op::CallRuntime {
                        func: crate::runtime::RuntimeFn::TrapBounds
                            | crate::runtime::RuntimeFn::TrapBoundsAt
                            | crate::runtime::RuntimeFn::TrapDivZero
                            | crate::runtime::RuntimeFn::TrapOverflow,
                        ..
                    }
                );
                if !is_noreturn_trap {
                    scratch.call_arm_mask.push(arm_mask);
                }
            }
        }
        if use_mask != 0 {
            func.for_each_term_use(b.term, |u| {
                scratch.val_needed_arms[u.0 as usize] |= use_mask;
            });
        }
    }
    if has_loops {
        for vi in 0..nvals {
            let eb = scratch.val_ext_block[vi];
            if eb != u32::MAX && (eb as usize) < num_reach {
                scratch.val_needed_arms[vi] |=
                    scratch.block_arm_mask[eb as usize] | scratch.block_live_through_arms[eb as usize];
            }
        }
    }

    // Verify no interval starting inside arm `a` extends past `arm.end_pos`.
    let mut valid_mask: u64 = if narms == 64 {
        u64::MAX
    } else {
        (1u64 << narms) - 1
    };
    for iv in &out.intervals {
        let mut m = valid_mask;
        while m != 0 {
            let a = m.trailing_zeros() as usize;
            m &= m - 1;
            if iv.start >= arms[a].start_pos && iv.start < arms[a].end_pos && iv.end > arms[a].end_pos
            {
                valid_mask &= !(1u64 << a);
            }
        }
    }
    if valid_mask == 0 {
        return None;
    }

    // 4. Snapshot previous allocation so we can revert cleanly if spills don't improve.
    let old_spills = out.num_spills;
    let old_spill_cost: u64 = out
        .intervals
        .iter()
        .filter(|iv| matches!(out.locs[iv.val.0 as usize], Loc::Spill(_)))
        .map(|iv| (scratch.val_weight[iv.val.0 as usize] as u64).max(1))
        .sum();
    let old_locs = out.locs.clone();
    let old_remats = out.remats.clone();
    let old_crosses: Vec<bool> = out.intervals.iter().map(|iv| iv.crosses_call).collect();

    // Recompute `crosses_call` excluding calls inside arms where the value is dead.
    let ncalls = scratch.call_positions.len();
    if ncalls > 0 && scratch.call_arm_mask.len() == ncalls {
        for iv in &mut out.intervals {
            if !iv.crosses_call {
                continue;
            }
            let vi = iv.val.0 as usize;
            let needed = scratch.val_needed_arms[vi];
            let mut dead_arms = valid_mask & !needed;
            // Only arms that start after `iv.start` and before `iv.end` can shelter `iv`.
            let mut m = dead_arms;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                m &= m - 1;
                if !(iv.start < arms[a].start_pos && iv.end > arms[a].start_pos) {
                    dead_arms &= !(1u64 << a);
                }
            }
            if dead_arms == 0 {
                continue;
            }
            let first = scratch.call_positions.partition_point(|&cp| cp <= iv.start);
            let mut still_crosses = false;
            for ci in first..ncalls {
                let cp = scratch.call_positions[ci];
                if cp >= iv.end {
                    break;
                }
                if (scratch.call_arm_mask[ci] & dead_arms) == 0 {
                    still_crosses = true;
                    break;
                }
            }
            iv.crosses_call = still_crosses;
        }
    }

    // Compact valid arms into a tight slice (preserve original bit index via `root`? No: keep
    // original indices and just skip invalid arms using `valid_mask`).
    let mut active_arm_list = [BranchArm {
        start_pos: 0,
        end_pos: 0,
        root: 0,
        else_root: 0,
        reaches_outside: false,
        start_li: 0,
        end_li: 0,
    }; 64];
    let mut active_narms = 0usize;
    for a in 0..narms {
        if (valid_mask & (1u64 << a)) != 0 {
            let mut arm = arms[a];
            // Stash original bit index in `root` for O(1) lookup into `val_needed_arms`.
            arm.root = a;
            active_arm_list[active_narms] = arm;
            active_narms += 1;
        }
    }

    // Re-run linear scan with arm parking enabled.
    out.locs.fill(Loc::None);
    out.remats.clear();
    out.num_spills = 0;
    #[cfg(any(debug_assertions, test))]
    scratch.parked_ok.clear();

    let (gp_m, fp_m) = run_linear_scan(func, target, cfg, scratch, out, &active_arm_list[..active_narms]);
    let new_spill_cost: u64 = out
        .intervals
        .iter()
        .filter(|iv| matches!(out.locs[iv.val.0 as usize], Loc::Spill(_)))
        .map(|iv| (scratch.val_weight[iv.val.0 as usize] as u64).max(1))
        .sum();
    if new_spill_cost < old_spill_cost
        || (new_spill_cost == old_spill_cost && out.num_spills < old_spills)
    {
        Some((gp_m, fp_m))
    } else {
        // Revert cleanly so we never regress.
        out.locs = old_locs;
        out.remats = old_remats;
        out.num_spills = old_spills;
        for (iv, old_cc) in out.intervals.iter_mut().zip(old_crosses) {
            iv.crosses_call = old_cc;
        }
        #[cfg(any(debug_assertions, test))]
        scratch.parked_ok.clear();
        None
    }
}

fn run_linear_scan(
    func: &IrFunc,
    target: &TargetDesc,
    cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
    branch_arms: &[BranchArm],
) -> (u64, u64) {
    let mut val_def_ready = false;
    // Linear scan only requires intervals sorted by `start` (O(N) fast path for SSA;
    // falls back to driftsort `sort_unstable_by_key` when out-of-order blocks pull starts earlier).
    let already_sorted = out.intervals.windows(2).all(|w| w[0].start <= w[1].start);
    if !already_sorted {
        out.intervals.sort_unstable_by_key(|iv| iv.start);
    }

    let mut ever_used_gp = 0u64;
    let mut ever_used_fp = 0u64;

    for cls in [RegClass::Gp, RegClass::Fp] {
        if (cls == RegClass::Gp && !scratch.has_gp) || (cls == RegClass::Fp && !scratch.has_fp) {
            continue;
        }
        let (caller_mask, callee_mask) = match cls {
            RegClass::Gp => (target.gp_caller_mask, target.gp_callee_mask),
            RegClass::Fp => (target.fp_caller_mask, target.fp_callee_mask),
        };
        // Avoid clobbering incoming ABI arg regs with `bb0` fast-exit temporaries so shrink-wrapping triggers!
        let (bb0_end, sw_entry_arg_mask) = if cfg.shrink_wrap
            && func.blocks.len() >= 3
            && !scratch.block_end.is_empty()
            && matches!(func.blocks[0].term, Term::BrIf { .. })
        {
            let mut m = 0u64;
            let mut gp_i = 0usize;
            let mut fp_i = 0usize;
            for &pv in &func.block_params[func.blocks[0].params_range()] {
                match (cls, TargetDesc::reg_class(func.val_ty(pv))) {
                    (RegClass::Gp, Some(RegClass::Gp)) => {
                        if let Some(&r) = target.gp_args.get(gp_i) {
                            m |= 1u64 << r;
                        }
                        gp_i += 1;
                    }
                    (RegClass::Fp, Some(RegClass::Fp)) => {
                        if let Some(&r) = target.fp_args.get(fp_i) {
                            m |= 1u64 << r;
                        }
                        fp_i += 1;
                    }
                    _ => {}
                }
            }
            (scratch.block_end[0], m)
        } else {
            (0, 0)
        };
        let mut reg_start = [0u32; 32];
        let mut reg_end = [0u32; 32];
        let mut reg_density = [0u64; 32];
        let mut reg_val = [ValueId::NONE; 32];
        let mut used_mask: u64 = 0;
        let mut ever_used: u64 = 0;
        let mut min_active_end: u32 = u32::MAX;
        let slot_base = out.num_spills;
        scratch.spill_ends.clear();
        let mut next_arm = 0usize;
        let mut arm_stack: Vec<(u32, Vec<ParkedReg>)> = Vec::new();

        for idx in 0..out.intervals.len() {
            let iv = out.intervals[idx];
            if iv.cls != cls {
                continue;
            }
            // Pop finished sibling arms and restore any outer registers parked on entry.
            if !branch_arms.is_empty() {
                while let Some(&(a_end, _)) = arm_stack.last() {
                    if a_end > iv.start {
                        break;
                    }
                    // Expire all arm-local active regs (guaranteed `reg_end <= a_end`).
                    let mut m = used_mask;
                    while m != 0 {
                        let r = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if reg_end[r] <= a_end {
                            used_mask &= !(1u64 << r);
                        }
                    }
                    let (_, parked) = arm_stack.pop().unwrap();
                    for p in parked {
                        used_mask |= 1u64 << p.r;
                        reg_start[p.r] = p.start;
                        reg_end[p.r] = p.end;
                        reg_density[p.r] = p.density;
                        reg_val[p.r] = p.val;
                    }
                    // Recompute `min_active_end`.
                    let mut nm = used_mask;
                    let mut next_min = u32::MAX;
                    while nm != 0 {
                        let r = nm.trailing_zeros() as usize;
                        nm &= nm - 1;
                        if reg_end[r] < next_min {
                            next_min = reg_end[r];
                        }
                    }
                    min_active_end = next_min;
                }
            }
            // Expire active registers ending at or before `iv.start` via set-bit iteration.
            if iv.start >= min_active_end {
                let mut m = used_mask;
                let mut next_min = u32::MAX;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let aend = reg_end[r];
                    if aend <= iv.start {
                        used_mask &= !(1u64 << r);
                    } else if aend < next_min {
                        next_min = aend;
                    }
                }
                min_active_end = next_min;
            }
            // Enter any sibling arms starting at or before `iv.start` and park dead outer regs.
            if !branch_arms.is_empty() {
                while next_arm < branch_arms.len() && branch_arms[next_arm].start_pos <= iv.start {
                    let arm = branch_arms[next_arm];
                    next_arm += 1;
                    if arm.end_pos <= iv.start {
                        continue;
                    }
                    let arm_bit = 1u64 << arm.root;
                    let mut parked = Vec::new();
                    let mut m = used_mask;
                    while m != 0 {
                        let r = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let v = reg_val[r];
                        if reg_start[r] < arm.start_pos
                            && (scratch.val_needed_arms[v.0 as usize] & arm_bit) == 0
                        {
                            parked.push(ParkedReg {
                                r,
                                start: reg_start[r],
                                end: reg_end[r],
                                density: reg_density[r],
                                val: v,
                            });
                            used_mask &= !(1u64 << r);
                            #[cfg(any(debug_assertions, test))]
                            scratch.parked_ok.push((v, arm.start_pos, arm.end_pos));
                        }
                    }
                    if !parked.is_empty() {
                        let mut nm = used_mask;
                        let mut next_min = u32::MAX;
                        while nm != 0 {
                            let r = nm.trailing_zeros() as usize;
                            nm &= nm - 1;
                            if reg_end[r] < next_min {
                                next_min = reg_end[r];
                            }
                        }
                        min_active_end = next_min;
                    }
                    arm_stack.push((arm.end_pos, parked));
                }
            }

            // Pick a free register: try explicit hint or coalescing peer hint first.
            let peer_hint = if cfg.reg_hints {
                scratch.val_peer[iv.val.0 as usize].and_then(|p| match out.locs[p.0 as usize] {
                    Loc::Reg(r) => Some(r),
                    _ => None,
                })
            } else {
                None
            };
            // Windows x64: upper 128 bits of YMM6..YMM15 are volatile across calls.
            // AArch64 (AAPCS64): upper 64 bits of Q8..Q15 (V8..V15) are volatile across calls.
            if iv.crosses_call && iv.no_callee_save {
                let slot = out.num_spills;
                out.num_spills += 1;
                out.locs[iv.val.0 as usize] = Loc::Spill(slot);
                continue;
            }
            let pref_caller_mask = if sw_entry_arg_mask != 0
                && !iv.crosses_call
                && iv.start > 0
                && iv.start <= bb0_end
                && ((caller_mask & !sw_entry_arg_mask) & !used_mask) != 0
            {
                caller_mask & !sw_entry_arg_mask
            } else {
                caller_mask
            };
            let def_op = if cls == RegClass::Fp {
                ensure_val_def(func, &mut scratch.slot_val, &mut val_def_ready);
                let di = scratch.slot_val[iv.val.0 as usize];
                if di != u32::MAX {
                    Some(func.insts[di as usize].op)
                } else {
                    None
                }
            } else {
                None
            };
            let ld4_quad_reg = if matches!(def_op, Some(Op::Arm64Ld4U8 { .. })) {
                let avail = (caller_mask | callee_mask) & !used_mask;
                let mut found = None;
                // Prefer high caller-saved FP regs (v18..v31) to keep v0..v7 free for constants,
                // then fall back to v0..v15. Never overlap scratch v16/v17.
                for r in (18u8..=28).chain(0u8..=12) {
                    if ((avail >> r) & 0xFu64) == 0xFu64 {
                        found = Some(PReg(r));
                        break;
                    }
                }
                found
            } else {
                None
            };
            let ld4_lane_hint = if let Some(Op::Arm64Ld4Lane { ld4, lane }) = def_op {
                match out.locs[ld4.0 as usize] {
                    Loc::Reg(PReg(base)) => Some(PReg(base + lane)),
                    _ => None,
                }
            } else {
                None
            };
            let chosen = ld4_quad_reg.or_else(|| {
                pick_free_reg(
                    used_mask,
                    iv.crosses_call,
                    ld4_lane_hint.or(iv.hint).or(peer_hint),
                    pref_caller_mask,
                    callee_mask,
                )
            });

            if let Some(reg) = chosen {
                let r = reg.0 as usize;
                let bit = 1u64 << r;
                used_mask |= bit;
                ever_used |= bit;
                out.locs[iv.val.0 as usize] = Loc::Reg(reg);
                let iv_len = (iv.end.saturating_sub(iv.start)).max(1) as u64;
                let iv_d = (scratch.val_weight[iv.val.0 as usize] as u64 * 1024) / iv_len;
                reg_start[r] = iv.start;
                reg_end[r] = iv.end;
                reg_density[r] = iv_d;
                reg_val[r] = iv.val;
                if iv.end < min_active_end {
                    min_active_end = iv.end;
                }
            } else {
                // First prefer evicting any rematerializable candidate (constants/SlotAddr/DataAddr)
                // before ever spilling a real variable to the stack. Zero cost on non-spilling fns.
                let elig_mask = if iv.crosses_call {
                    used_mask & callee_mask
                } else {
                    used_mask
                };
                let iv_len = (iv.end.saturating_sub(iv.start)).max(1) as u64;
                let iv_d = (scratch.val_weight[iv.val.0 as usize] as u64 * 1024) / iv_len;
                if cfg.reg_hints && out.remats.len() < u16::MAX as usize {
                    ensure_val_def(func, &mut scratch.slot_val, &mut val_def_ready);
                    let iv_rop = remat_op_for(func, &scratch.slot_val, iv.val);
                    let mut remat_r = usize::MAX;
                    let mut remat_op = iv_rop;
                    let mut remat_d = if iv_rop.is_some() { iv_d } else { u64::MAX };
                    let mut remat_end = if iv_rop.is_some() { iv.end } else { 0 };
                    let mut rm = elig_mask;
                    while rm != 0 {
                        let r = rm.trailing_zeros() as usize;
                        rm &= rm - 1;
                        if let Some(rop) = remat_op_for(func, &scratch.slot_val, reg_val[r]) {
                            let rd = reg_density[r];
                            if remat_op.is_none()
                                || rd < remat_d
                                || (rd == remat_d && reg_end[r] > remat_end)
                            {
                                remat_r = r;
                                remat_op = Some(rop);
                                remat_d = rd;
                                remat_end = reg_end[r];
                            }
                        }
                    }
                    if let Some(rop) = remat_op {
                        let idx = out.remats.len() as u16;
                        out.remats.push(rop);
                        if remat_r != usize::MAX {
                            let ev = reg_val[remat_r];
                            reg_start[remat_r] = iv.start;
                            reg_end[remat_r] = iv.end;
                            reg_density[remat_r] = iv_d;
                            reg_val[remat_r] = iv.val;
                            out.locs[iv.val.0 as usize] = Loc::Reg(PReg(remat_r as u8));
                            out.locs[ev.0 as usize] = Loc::Remat(idx);
                            if iv.end < min_active_end {
                                min_active_end = iv.end;
                            }
                        } else {
                            out.locs[iv.val.0 as usize] = Loc::Remat(idx);
                        }
                        continue;
                    }
                }
                // Spill the lowest use-density interval (weight / length, tie-breaking by farthest end),
                // respecting `crosses_call` eligibility so inner-loop values and hot pointers stay in regs.
                let mut m = elig_mask;
                let mut best_r = usize::MAX;
                let mut best_d = iv_d;
                let mut best_end = iv.end;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let rd = reg_density[r];
                    if rd < best_d || (rd == best_d && reg_end[r] > best_end) {
                        best_d = rd;
                        best_end = reg_end[r];
                        best_r = r;
                    }
                }
                let (spill_val, sp_start, sp_end) = if best_r != usize::MAX {
                    let ev = reg_val[best_r];
                    let es = reg_start[best_r];
                    let ee = reg_end[best_r];
                    reg_start[best_r] = iv.start;
                    reg_end[best_r] = iv.end;
                    reg_density[best_r] = iv_d;
                    reg_val[best_r] = iv.val;
                    out.locs[iv.val.0 as usize] = Loc::Reg(PReg(best_r as u8));
                    if iv.end < min_active_end {
                        min_active_end = iv.end;
                    }
                    (ev, es, ee)
                } else {
                    (iv.val, iv.start, iv.end)
                };
                let mut slot = u16::MAX;
                for (si, se) in scratch.spill_ends.iter_mut().enumerate() {
                    if *se <= sp_start {
                        *se = sp_end;
                        slot = slot_base + si as u16;
                        break;
                    }
                }
                if slot == u16::MAX {
                    slot = out.num_spills;
                    out.num_spills += 1;
                    scratch.spill_ends.push(sp_end);
                }
                out.locs[spill_val.0 as usize] = Loc::Spill(slot);
            }
        }
        match cls {
            RegClass::Gp => ever_used_gp = ever_used,
            RegClass::Fp => ever_used_fp = ever_used,
        }
    }
    (ever_used_gp, ever_used_fp)
}

// ---------------------------------------------------------------------------
// Strategy 2: Hinted Reverse-Sweep Allocator (Backward Liveness Scan)
// ---------------------------------------------------------------------------

fn run_reverse_sweep(
    func: &IrFunc,
    target: &TargetDesc,
    cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
) -> (u64, u64) {
    let mut val_def_ready = false;
    // Sweep backward from highest `end` to lowest `end`.
    out.intervals
        .sort_unstable_by(|a, b| b.end.cmp(&a.end).then(b.start.cmp(&a.start)));

    let mut ever_used_gp = 0u64;
    let mut ever_used_fp = 0u64;

    for cls in [RegClass::Gp, RegClass::Fp] {
        if (cls == RegClass::Gp && !scratch.has_gp) || (cls == RegClass::Fp && !scratch.has_fp) {
            continue;
        }
        scratch.active.clear();
        let (caller_mask, callee_mask) = match cls {
            RegClass::Gp => (target.gp_caller_mask, target.gp_callee_mask),
            RegClass::Fp => (target.fp_caller_mask, target.fp_callee_mask),
        };
        let mut used_mask: u64 = 0;
        let mut ever_used: u64 = 0;

        for idx in 0..out.intervals.len() {
            let iv = out.intervals[idx];
            if iv.cls != cls {
                continue;
            }
            // Expire intervals whose `start >= iv.end` (defined after `iv` dies).
            let mut i = 0;
            while i < scratch.active.len() {
                if scratch.active[i].0 >= iv.end {
                    used_mask &= !(1u64 << scratch.active[i].2.0);
                    scratch.active.swap_remove(i);
                } else {
                    i += 1;
                }
            }

            if iv.crosses_call && iv.no_callee_save {
                let slot = out.num_spills;
                out.num_spills += 1;
                out.locs[iv.val.0 as usize] = Loc::Spill(slot);
                continue;
            }
            if let Some(reg) = pick_free_reg(
                used_mask,
                iv.crosses_call,
                iv.hint,
                caller_mask,
                callee_mask,
            ) {
                let bit = 1u64 << reg.0;
                used_mask |= bit;
                ever_used |= bit;
                out.locs[iv.val.0 as usize] = Loc::Reg(reg);
                scratch.active.push((iv.start, iv.end, reg, iv.val));
            } else {
                // Spill whichever interval starts earliest (longest remaining backward span).
                let spill_candidate = scratch
                    .active
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, _, r, _))| !iv.crosses_call || target.is_callee_saved(cls, *r))
                    .min_by_key(|(_, (start, _, _, _))| *start);

                let spill_val = if let Some((ai, &(astart, _, areg, aval))) = spill_candidate {
                    if astart < iv.start {
                        scratch.active[ai] = (iv.start, iv.end, areg, iv.val);
                        out.locs[iv.val.0 as usize] = Loc::Reg(areg);
                        aval
                    } else {
                        iv.val
                    }
                } else {
                    iv.val
                };
                if cfg.reg_hints && out.remats.len() < u16::MAX as usize {
                    ensure_val_def(func, &mut scratch.slot_val, &mut val_def_ready);
                    if let Some(rop) = remat_op_for(func, &scratch.slot_val, spill_val) {
                        let idx = out.remats.len() as u16;
                        out.remats.push(rop);
                        out.locs[spill_val.0 as usize] = Loc::Remat(idx);
                        continue;
                    }
                }
                let slot = out.num_spills;
                out.num_spills += 1;
                out.locs[spill_val.0 as usize] = Loc::Spill(slot);
            }
        }
        match cls {
            RegClass::Gp => ever_used_gp = ever_used,
            RegClass::Fp => ever_used_fp = ever_used,
        }
    }
    (ever_used_gp, ever_used_fp)
}

#[inline]
fn pick_free_reg(
    used_mask: u64,
    crosses_call: bool,
    hint: Option<PReg>,
    caller_mask: u64,
    callee_mask: u64,
) -> Option<PReg> {
    if let Some(h) = hint {
        let bit = 1u64 << h.0;
        let allowed_mask = if crosses_call {
            callee_mask
        } else {
            caller_mask | callee_mask
        };
        if (allowed_mask & bit) != 0 && (used_mask & bit) == 0 {
            return Some(h);
        }
    }
    if !crosses_call {
        let avail = caller_mask & !used_mask;
        if avail != 0 {
            return Some(PReg(avail.trailing_zeros() as u8));
        }
    }
    let avail = callee_mask & !used_mask;
    if avail != 0 {
        return Some(PReg(avail.trailing_zeros() as u8));
    }
    None
}

// ---------------------------------------------------------------------------
// Firewall #2: Post-RegAlloc Verifier (`verify_regalloc`)
// ---------------------------------------------------------------------------

pub fn verify_regalloc(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
) -> Result<(), String> {
    verify_regalloc_with(func, target, alloc, &[])
}

fn verify_regalloc_with(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    parked_ok: &[(ValueId, u32, u32)],
) -> Result<(), String> {
    for iv in &alloc.intervals {
        let loc = alloc.loc(iv.val);
        match loc {
            Loc::None => return Err(format!("live value v{} has Loc::None", iv.val.0)),
            Loc::Reg(r) => {
                if iv.crosses_call && (target.is_caller_saved(iv.cls, r) || iv.no_callee_save) {
                    return Err(format!(
                        "v{} crosses call but is assigned non-preserved reg {:?}",
                        iv.val.0, r
                    ));
                }
            }
            Loc::Spill(s) => {
                if s >= alloc.num_spills {
                    return Err(format!("v{} spill slot {s} >= num_spills", iv.val.0));
                }
            }
            Loc::Remat(idx) => {
                if (idx as usize) >= alloc.remats.len() {
                    return Err(format!(
                        "v{} remat idx {idx} >= remats.len() ({})",
                        iv.val.0,
                        alloc.remats.len()
                    ));
                }
            }
        }
    }

    // Check pairwise non-overlap for every physical register.
    for i in 0..alloc.intervals.len() {
        let a = alloc.intervals[i];
        let Loc::Reg(ra) = alloc.loc(a.val) else {
            continue;
        };
        for j in (i + 1)..alloc.intervals.len() {
            let b = alloc.intervals[j];
            if a.cls != b.cls {
                continue;
            }
            if alloc.loc(b.val) == Loc::Reg(ra) && a.start < b.end && b.start < a.end {
                let sheltered = parked_ok.iter().any(|&(pv, s, e)| {
                    (pv == a.val && b.start >= s && b.end <= e)
                        || (pv == b.val && a.start >= s && a.end <= e)
                });
                if !sheltered {
                    return Err(format!(
                        "register overlap on {:?} {:?}: v{} [{}..{}] vs v{} [{}..{}]",
                        a.cls, ra, a.val.0, a.start, a.end, b.val.0, b.start, b.end
                    ));
                }
            }
        }
    }

    let _ = func;
    Ok(())
}

// ---------------------------------------------------------------------------
// Unified FramePlan (with Toggleable `leaf_pruning` & `shrink_wrap`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct FramePlan {
    /// True when the function needs zero prologue/epilogue (`leaf_pruning`).
    pub omit_frame: bool,
    /// When `shrink_wrap` triggers, `bb0` and `fast_exit_bb` run BEFORE the
    /// prologue (returning directly with zero frame setup), and the prologue is
    /// emitted at `slow_entry_bb`!
    pub shrink_wrap: Option<ShrinkWrapPlan>,
    /// Total 16-byte-aligned stack frame size in bytes (excluding saved FP/LR pair on ARM64
    /// or return address on x86-64).
    pub stack_size: u32,
    /// Byte offset from SP where spill slot `i` lives (`spill_base + i * spill_stride`).
    pub spill_base: u32,
    pub spill_stride: u32,
    pub fp_save_base: u32,
    /// Byte offset from SP for each IR `StackSlot`.
    pub slot_offsets: Vec<u32>,
    /// Callee-saved GP registers to save/restore.
    pub saved_gp: Vec<PReg>,
    /// Callee-saved FP registers to save/restore.
    pub saved_fp: Vec<PReg>,
    /// Rematerialization table copied from `RegAllocation::remats` (empty when nothing remats).
    pub remats: Vec<RematOp>,
}

#[derive(Clone, Copy, Debug)]
pub struct ShrinkWrapPlan {
    pub fast_exit_bb: BlockId,
    pub slow_entry_bb: BlockId,
}

/// Computes the exact stack layout & prologue/epilogue strategy once after regalloc.
pub fn plan_frame(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    cfg: &OptConfig,
) -> FramePlan {
    let mut scratch = RegAllocScratch::default();
    let mut out = FramePlan::default();
    plan_frame_into(func, target, alloc, cfg, &mut scratch, &mut out);
    out
}

/// Zero-allocation reusable version of `plan_frame` for `WorkerScratch`.
pub fn plan_frame_into(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut FramePlan,
) {
    // 1. Outgoing call stack arguments at [SP + 0 .. max_out_bytes].
    let mut off = if alloc.has_calls {
        alloc.max_out_bytes
    } else {
        0u32
    };

    // 2. Spill slots (8 bytes each, 16 when V128 present, 32 when V256 present).
    // Placed before local IR StackSlots so hot spills stay in short SP-relative
    // immediate range even when a function has large local structs/arrays.
    let spill_stride = if alloc.has_v256 {
        32u32
    } else if alloc.has_v128 {
        16u32
    } else {
        8u32
    };
    off = (off + spill_stride - 1) & !(spill_stride - 1);
    let spill_base = off;
    off += (alloc.num_spills as u32) * spill_stride;

    out.saved_gp.clear();
    out.saved_gp.extend_from_slice(&alloc.used_callee_gp);
    out.saved_fp.clear();
    out.saved_fp.extend_from_slice(&alloc.used_callee_fp);
    out.remats.clear();
    if !alloc.remats.is_empty() {
        out.remats.extend_from_slice(&alloc.remats);
    }

    // 3. Space for callee-saved saves (paired on ARM64; GP pushed and FP saved on stack on x86-64).
    // Placed right after spill slots so STP/LDP (ARM64) and disp8 (x86-64) stay in range.
    let mut fp_save_base = 0u32;
    match target.arch {
        TargetArch::AArch64 => {
            if !out.saved_gp.is_empty() || !out.saved_fp.is_empty() {
                off = (off + 15) & !15;
                let gp_pairs = (out.saved_gp.len() + 1) / 2;
                let fp_pairs = (out.saved_fp.len() + 1) / 2;
                off += ((gp_pairs + fp_pairs) * 16) as u32;
            }
        }
        TargetArch::X86_64 => {
            if !out.saved_fp.is_empty() {
                off = (off + 15) & !15;
                fp_save_base = off;
                off += (out.saved_fp.len() as u32) * 16;
            }
        }
    }

    // 4. Local IR StackSlots (arrays/structs) above spills & callee-saves.
    // Use lifetime-based interval coloring when enabled (`cfg.sroa`) and the function
    // has blocks so non-overlapping temporaries (e.g. per-callsite `set` props / sret)
    // share stack space and dead SROA'd slots consume 0 bytes.
    off = layout_stack_slots(func, off, cfg.sroa, scratch, &mut out.slot_offsets);

    let stack_size = (off + 15) & !15;

    let is_pure_leaf =
        !alloc.has_calls && out.saved_gp.is_empty() && out.saved_fp.is_empty() && stack_size == 0;

    let omit_frame = cfg.leaf_pruning && is_pure_leaf;

    let shrink_wrap = if cfg.shrink_wrap && !omit_frame {
        detect_shrink_wrap(func, target, alloc)
    } else {
        None
    };

    out.omit_frame = omit_frame;
    out.shrink_wrap = shrink_wrap;
    out.stack_size = stack_size;
    out.spill_base = spill_base;
    out.spill_stride = spill_stride;
    out.fp_save_base = fp_save_base;
}

/// Lifetime-based stack slot coloring (zero per-function heap allocations).
/// Dead slots (no remaining `Op::SlotAddr`) get 0 bytes; non-overlapping live
/// slots reuse the same stack offsets; escaping slots stay live across the
/// entire function. Falls back to sequential layout when disabled or for empty synthetic funcs.
fn layout_stack_slots(
    func: &IrFunc,
    base_off: u32,
    enable_coloring: bool,
    scratch: &mut RegAllocScratch,
    slot_offsets: &mut Vec<u32>,
) -> u32 {
    let nslots = func.slots.len();
    slot_offsets.clear();
    if nslots == 0 {
        return base_off;
    }
    if !enable_coloring || func.blocks.is_empty() {
        let mut off = base_off;
        for s in &func.slots {
            let a = s.align.max(1);
            off = (off + a - 1) & !(a - 1);
            slot_offsets.push(off);
            off += s.size;
        }
        return off;
    }
    // O(1) fast path using `slot_used_mask` from `compute_liveness`:
    // dead slots get 0 bytes; if <= 1 live slot or total live bytes <= 128, skip coloring IR scan!
    if scratch.slot_used_valid && nslots <= 64 {
        let mask = scratch.slot_used_mask;
        let mut live_count = 0u32;
        let mut total_live_bytes = 0u32;
        for (si, s) in func.slots.iter().enumerate() {
            if (mask & (1u64 << si)) != 0 {
                live_count += 1;
                total_live_bytes = total_live_bytes.saturating_add(s.size);
            }
        }
        if live_count <= 1 || total_live_bytes <= 128 {
            let mut off = base_off;
            for (si, s) in func.slots.iter().enumerate() {
                if (mask & (1u64 << si)) == 0 {
                    slot_offsets.push(0);
                } else {
                    let a = s.align.max(1);
                    off = (off + a - 1) & !(a - 1);
                    slot_offsets.push(off);
                    off += s.size;
                }
            }
            return off;
        }
    } else if nslots == 1 {
        let live = func.blocks.iter().any(|b| {
            func.insts[b.insts_range()]
                .iter()
                .any(|inst| matches!(inst.op, Op::SlotAddr(SlotId(0))))
        });
        if !live {
            slot_offsets.push(0);
            return base_off;
        }
        let s = func.slots[0];
        let a = s.align.max(1);
        let off = (base_off + a - 1) & !(a - 1);
        slot_offsets.push(off);
        return off + s.size;
    }

    let nvals = func.value_types.len();
    let nblocks = func.blocks.len();
    const NO_SLOT: u32 = u32::MAX;
    scratch.slot_val.clear();
    scratch.slot_val.resize(nvals, NO_SLOT);
    scratch.slot_start.clear();
    scratch.slot_start.resize(nslots, u32::MAX);
    scratch.slot_end.clear();
    scratch.slot_end.resize(nslots, 0);
    scratch.slot_escaping.clear();
    scratch.slot_escaping.resize(nslots, false);
    if !scratch.loop_forest_valid || scratch.loop_forest.layout.len() != nblocks {
        scratch.loop_forest.analyze(func);
    }
    scratch.block_start.clear();
    scratch.block_start.resize(nblocks, 0);
    scratch.block_end.clear();
    scratch.block_end.resize(nblocks, 0);

    let val_slot = &mut scratch.slot_val;
    let slot_start = &mut scratch.slot_start;
    let slot_end = &mut scratch.slot_end;
    let slot_escaping = &mut scratch.slot_escaping;
    let block_start = &mut scratch.block_start;
    let block_end = &mut scratch.block_end;
    let layout = &scratch.loop_forest.layout;

    let mut pos = 0u32;
    for li in 0..layout.len() {
        let bi = layout[li] as usize;
        let b = &func.blocks[bi];
        block_start[li] = pos;
        for inst in &func.insts[b.insts_range()] {
            if matches!(inst.op, Op::Nop) {
                continue;
            }
            let p = pos;
            pos += 1;
            // Propagate slot provenance through known address-deriving ops.
            let mut op_escapes_uses = false;
            match inst.op {
                Op::SlotAddr(sid) => {
                    if inst.dst != ValueId::NONE {
                        let s = sid.0 as usize;
                        val_slot[inst.dst.0 as usize] = sid.0;
                        if p < slot_start[s] {
                            slot_start[s] = p;
                        }
                        if p > slot_end[s] {
                            slot_end[s] = p;
                        }
                    }
                }
                Op::Copy(a) => {
                    if inst.dst != ValueId::NONE {
                        val_slot[inst.dst.0 as usize] = val_slot[a.0 as usize];
                    }
                }
                Op::Add(a, b) | Op::Sub(a, b) => {
                    let sa = val_slot[a.0 as usize];
                    let sb = val_slot[b.0 as usize];
                    if sa != NO_SLOT && sb == NO_SLOT {
                        if inst.dst != ValueId::NONE {
                            val_slot[inst.dst.0 as usize] = sa;
                        }
                    } else if sb != NO_SLOT && sa == NO_SLOT {
                        if inst.dst != ValueId::NONE {
                            val_slot[inst.dst.0 as usize] = sb;
                        }
                    } else if sa != NO_SLOT && sb != NO_SLOT {
                        if sa == sb {
                            if inst.dst != ValueId::NONE {
                                val_slot[inst.dst.0 as usize] = sa;
                            }
                        } else {
                            slot_escaping[sa as usize] = true;
                            slot_escaping[sb as usize] = true;
                        }
                    }
                }
                Op::Select { a, b, .. } => {
                    let sa = val_slot[a.0 as usize];
                    let sb = val_slot[b.0 as usize];
                    if sa != NO_SLOT && sb == sa {
                        if inst.dst != ValueId::NONE {
                            val_slot[inst.dst.0 as usize] = sa;
                        }
                    } else {
                        if sa != NO_SLOT {
                            slot_escaping[sa as usize] = true;
                        }
                        if sb != NO_SLOT {
                            slot_escaping[sb as usize] = true;
                        }
                    }
                }
                Op::Store { val, .. }
                | Op::VStore { val, .. }
                | Op::VStreamStore { val, .. }
                | Op::VTruncStore { val, .. } => {
                    // Writing through `ptr` does not escape `ptr`, but storing a slot pointer
                    // as `val` into memory DOES escape `val`.
                    let vs = val_slot[val.0 as usize];
                    if vs != NO_SLOT {
                        slot_escaping[vs as usize] = true;
                    }
                }
                Op::Load { .. }
                | Op::VLoad { .. }
                | Op::Memcpy { .. }
                | Op::MemZero { .. }
                | Op::ICmp(_, _, _) => {}
                Op::Call { .. } => {
                    // A direct call that returns a pointer may return a pointer derived from
                    // a stack slot argument; conservatively mark such slot args escaping.
                    if matches!(inst.ty, IrType::Ptr | IrType::I64) {
                        op_escapes_uses = inst.ty == IrType::Ptr;
                    }
                }
                // Any other op (Bitcast, PtrToInt, IntToPtr, CallIndirect, CallRuntime,
                // bitwise ops on pointers, etc.) conservatively marks slot-derived uses escaping.
                _ => {
                    op_escapes_uses = true;
                }
            }
            func.for_each_op_use(inst.op, |u| {
                let s = val_slot[u.0 as usize];
                if s != NO_SLOT {
                    let si = s as usize;
                    if op_escapes_uses {
                        slot_escaping[si] = true;
                    }
                    if p < slot_start[si] {
                        slot_start[si] = p;
                    }
                    if p > slot_end[si] {
                        slot_end[si] = p;
                    }
                }
            });
        }
        let tp = pos;
        pos += 1;
        block_end[li] = tp;
        // Any slot address passed through a terminator (block arg or return) is conservatively escaping.
        func.for_each_term_use(b.term, |u| {
            let s = val_slot[u.0 as usize];
            if s != NO_SLOT {
                let si = s as usize;
                slot_escaping[si] = true;
                if tp < slot_start[si] {
                    slot_start[si] = tp;
                }
                if tp > slot_end[si] {
                    slot_end[si] = tp;
                }
            }
        });
    }
    let total_pos = pos;

    // Extend slots live across loop headers using the exact loop forest (innermost-to-outermost).
    if scratch.loop_forest.loops.len() > 1 {
        for lp in scratch.loop_forest.loops[1..].iter().rev() {
            let hdr_p = block_start[lp.begin as usize];
            let back_p = block_end[(lp.end - 1) as usize];
            for s in 0..nslots {
                if slot_start[s] == u32::MAX || slot_escaping[s] {
                    continue;
                }
                if slot_start[s] < hdr_p && slot_end[s] >= hdr_p && slot_end[s] < back_p {
                    slot_end[s] = back_p;
                }
            }
        }
    }

    for s in 0..nslots {
        if slot_escaping[s] && slot_start[s] != u32::MAX {
            slot_start[s] = 0;
            slot_end[s] = total_pos;
        }
    }

    slot_offsets.resize(nslots, 0);
    scratch.slot_live.clear();
    for s in 0..nslots {
        if slot_start[s] != u32::MAX {
            scratch.slot_live.push(s);
        }
    }
    if scratch.slot_live.is_empty() {
        return base_off;
    }

    // Active-list interval coloring sorted by start asc, size desc, align desc:
    // O(S log S + S * A log A) where A is max simultaneously live slots.
    scratch.slot_live.sort_unstable_by(|&a, &b| {
        slot_start[a]
            .cmp(&slot_start[b])
            .then_with(|| func.slots[b].size.cmp(&func.slots[a].size))
            .then_with(|| func.slots[b].align.cmp(&func.slots[a].align))
            .then_with(|| a.cmp(&b))
    });

    scratch.slot_active.clear();
    let mut max_off = base_off;

    for i in 0..scratch.slot_live.len() {
        let s = scratch.slot_live[i];
        let sz = func.slots[s].size;
        let al = func.slots[s].align.max(1);
        let s_lo = slot_start[s];
        let s_hi = slot_end[s];

        // Expire slots that died strictly before `s` starts.
        let mut ai = 0;
        while ai < scratch.slot_active.len() {
            if scratch.slot_active[ai].0 < s_lo {
                scratch.slot_active.swap_remove(ai);
            } else {
                ai += 1;
            }
        }

        scratch.slot_conflicts.clear();
        for &(_, t_off, t_end) in &scratch.slot_active {
            scratch.slot_conflicts.push((t_off, t_end));
        }
        scratch.slot_conflicts.sort_unstable_by_key(|&(o, _)| o);

        let mut cand = (base_off + al - 1) & !(al - 1);
        for &(co, ce) in &scratch.slot_conflicts {
            if cand + sz <= co {
                break;
            }
            if cand < ce {
                cand = (ce + al - 1) & !(al - 1);
            }
        }
        slot_offsets[s] = cand;
        let end = cand + sz;
        if end > max_off {
            max_off = end;
        }
        scratch.slot_active.push((s_hi, cand, end));
    }

    max_off
}

fn detect_shrink_wrap(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
) -> Option<ShrinkWrapPlan> {
    if func.blocks.len() < 3 {
        return None;
    }
    let bb0 = &func.blocks[0];
    let Term::BrIf {
        then_bb,
        then_args,
        else_bb,
        else_args,
        ..
    } = bb0.term
    else {
        return None;
    };
    if then_args.len != 0 || else_args.len != 0 || then_bb == else_bb {
        return None;
    }
    // Collect entry block parameters (live in ABI arg registers before prologue!).
    let entry_params = &func.block_params[bb0.params_range()];
    let mut entry_gp_mask = 0u64;
    let mut entry_fp_mask = 0u64;
    let mut gp_i = 0usize;
    let mut fp_i = 0usize;
    let mut pos = 0usize;
    let win64 = cfg!(windows) && target.arch == TargetArch::X86_64;
    for &pv in entry_params {
        if win64 {
            match TargetDesc::reg_class(func.val_ty(pv)) {
                Some(RegClass::Gp) => {
                    if pos >= target.gp_args.len() {
                        return None;
                    }
                    entry_gp_mask |= 1u64 << target.gp_args[pos];
                    pos += 1;
                }
                Some(RegClass::Fp) => {
                    if pos >= target.fp_args.len() {
                        return None;
                    }
                    entry_fp_mask |= 1u64 << target.fp_args[pos];
                    pos += 1;
                }
                None => {}
            }
        } else {
            match TargetDesc::reg_class(func.val_ty(pv)) {
                Some(RegClass::Gp) => {
                    if gp_i >= target.gp_args.len() {
                        return None;
                    }
                    entry_gp_mask |= 1u64 << target.gp_args[gp_i];
                    gp_i += 1;
                }
                Some(RegClass::Fp) => {
                    if fp_i >= target.fp_args.len() {
                        return None;
                    }
                    entry_fp_mask |= 1u64 << target.fp_args[fp_i];
                    fp_i += 1;
                }
                None => {}
            }
        }
    }
    let is_entry_param = |v: ValueId| entry_params.contains(&v);

    // Entry block & fast-return block may only touch entry params + caller-saved temps
    // (never calls, stack slots, or spills). We execute them BEFORE the prologue using
    // incoming ABI arg registers directly, then copy entry params into their allocated
    // callee-saved regs at the start of `slow_entry_bb`!
    if !block_is_shrink_wrap_safe(
        func,
        target,
        alloc,
        0,
        &is_entry_param,
        entry_gp_mask,
        entry_fp_mask,
        false,
    ) {
        return None;
    }

    let is_fast_ret = |bb: BlockId| -> Option<BlockId> {
        let cbi = bb.0 as usize;
        if matches!(func.blocks[cbi].term, Term::Ret(_))
            && block_is_shrink_wrap_safe(
                func,
                target,
                alloc,
                cbi,
                &is_entry_param,
                entry_gp_mask,
                entry_fp_mask,
                true,
            )
            && count_predecessors(func, bb) == 1
        {
            Some(bb)
        } else {
            None
        }
    };

    if let Some(fast) = is_fast_ret(then_bb) {
        if count_predecessors(func, else_bb) == 1 {
            return Some(ShrinkWrapPlan {
                fast_exit_bb: fast,
                slow_entry_bb: else_bb,
            });
        }
    }
    if let Some(fast) = is_fast_ret(else_bb) {
        if count_predecessors(func, then_bb) == 1 {
            return Some(ShrinkWrapPlan {
                fast_exit_bb: fast,
                slow_entry_bb: then_bb,
            });
        }
    }
    None
}

fn block_is_shrink_wrap_safe(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    bi: usize,
    is_entry_param: &impl Fn(ValueId) -> bool,
    entry_gp_mask: u64,
    entry_fp_mask: u64,
    is_fast_ret_bb: bool,
) -> bool {
    let b = &func.blocks[bi];
    // On `fast_exit_bb`, overwriting an incoming ABI arg reg is safe as long as `fast_exit_bb`
    // itself does not read any entry parameter (it returns immediately without entering `slow_entry_bb`).
    let mut fast_uses_entry = false;
    if is_fast_ret_bb {
        for inst in &func.insts[b.insts_range()] {
            func.for_each_op_use(inst.op, |u| {
                if is_entry_param(u) {
                    fast_uses_entry = true;
                }
            });
        }
        func.for_each_term_use(b.term, |u| {
            if is_entry_param(u) {
                fast_uses_entry = true;
            }
        });
    }
    let ok_val = |v: ValueId, is_def: bool| -> bool {
        if v == ValueId::NONE || is_entry_param(v) {
            return true;
        }
        match alloc.loc(v) {
            Loc::Reg(r) => match TargetDesc::reg_class(func.val_ty(v)) {
                Some(c) => {
                    if !target.is_caller_saved(c, r) {
                        return false;
                    }
                    if is_def && !(is_fast_ret_bb && !fast_uses_entry) {
                        let mask = match c {
                            RegClass::Gp => entry_gp_mask,
                            RegClass::Fp => entry_fp_mask,
                        };
                        if (mask & (1u64 << r.0)) != 0 {
                            return false;
                        }
                    }
                    true
                }
                None => true,
            },
            Loc::Spill(_) | Loc::Remat(_) => false,
            Loc::None => true,
        }
    };
    for inst in &func.insts[b.insts_range()] {
        if matches!(
            inst.op,
            Op::Call { .. }
                | Op::CallIndirect { .. }
                | Op::CallRuntime { .. }
                | Op::SlotAddr(_)
        ) {
            return false;
        }
        if !ok_val(inst.dst, true) {
            return false;
        }
        let mut all_ok = true;
        func.for_each_op_use(inst.op, |u| {
            if !ok_val(u, false) {
                all_ok = false;
            }
        });
        if !all_ok {
            return false;
        }
    }
    let mut term_ok = true;
    func.for_each_term_use(b.term, |u| {
        if !ok_val(u, false) {
            term_ok = false;
        }
    });
    term_ok
}

fn count_predecessors(func: &IrFunc, target: BlockId) -> usize {
    let mut count = 0;
    for b in &func.blocks {
        match b.term {
            Term::Br { target: t, .. } if t == target => count += 1,
            Term::BrIf {
                then_bb, else_bb, ..
            } => {
                if then_bb == target {
                    count += 1;
                }
                if else_bb == target {
                    count += 1;
                }
            }
            _ => {}
        }
    }
    count
}

// ---------------------------------------------------------------------------
// Cycle-Safe Parallel Copy Resolver (Shared by AArch64 & x86-64)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyMove {
    pub dst: Loc,
    pub src: Loc,
    pub ty: IrType,
}

#[inline]
fn loc_conflicts(a: Loc, ty_a: IrType, b: Loc, ty_b: IrType) -> bool {
    match (a, b) {
        (Loc::Reg(ra), Loc::Reg(rb)) => {
            ra == rb && TargetDesc::reg_class(ty_a) == TargetDesc::reg_class(ty_b)
        }
        _ => a == b,
    }
}

/// Resolves simultaneous `(dst_i <- src_i)` assignments into an ordered sequence
/// of non-clobbering moves, breaking cycles via `scratch_reg` (`PReg`).
/// Zero heap allocations for <= 16 copies (99.99% of calls and block edges!).
pub fn resolve_parallel_copies(
    copies: &[(Loc, Loc, IrType)],
    scratch_gp: PReg,
    scratch_fp: PReg,
    out: &mut Vec<CopyMove>,
) {
    out.clear();
    if copies.is_empty() {
        return;
    }
    let mut stack_buf = [(Loc::None, Loc::None, IrType::Void); 16];
    let mut stack_len = 0usize;
    let mut overflow: Vec<(Loc, Loc, IrType)> = Vec::new();
    let mut use_heap = false;
    for &(d, s, ty) in copies {
        if d == s || d == Loc::None || s == Loc::None {
            continue;
        }
        if !use_heap && stack_len < 16 {
            stack_buf[stack_len] = (d, s, ty);
            stack_len += 1;
        } else {
            if !use_heap {
                overflow.extend_from_slice(&stack_buf[..stack_len]);
                use_heap = true;
            }
            overflow.push((d, s, ty));
        }
    }

    if !use_heap {
        if stack_len == 0 {
            return;
        }
        if stack_len == 1 {
            let (dst, src, ty) = stack_buf[0];
            out.push(CopyMove { dst, src, ty });
            return;
        }
        while stack_len > 0 {
            let mut found = None;
            for i in 0..stack_len {
                let (d, _, dty) = stack_buf[i];
                if !stack_buf[..stack_len]
                    .iter()
                    .any(|&(_, s, sty)| loc_conflicts(s, sty, d, dty))
                {
                    found = Some(i);
                    break;
                }
            }
            if let Some(idx) = found {
                let (dst, src, ty) = stack_buf[idx];
                stack_len -= 1;
                stack_buf[idx] = stack_buf[stack_len];
                out.push(CopyMove { dst, src, ty });
            } else {
                let (_, src, ty) = stack_buf[0];
                let scratch = match TargetDesc::reg_class(ty) {
                    Some(RegClass::Fp) => Loc::Reg(scratch_fp),
                    _ => Loc::Reg(scratch_gp),
                };
                out.push(CopyMove {
                    dst: scratch,
                    src,
                    ty,
                });
                for item in &mut stack_buf[..stack_len] {
                    if loc_conflicts(item.1, item.2, src, ty) {
                        item.1 = scratch;
                    }
                }
            }
        }
        return;
    }

    let mut pending = overflow;
    while !pending.is_empty() {
        if let Some(idx) = pending.iter().position(|&(d, _, dty)| {
            !pending
                .iter()
                .any(|&(_, s, sty)| loc_conflicts(s, sty, d, dty))
        }) {
            let (dst, src, ty) = pending.swap_remove(idx);
            out.push(CopyMove { dst, src, ty });
        } else {
            let (_, src, ty) = pending[0];
            let scratch = match TargetDesc::reg_class(ty) {
                Some(RegClass::Fp) => Loc::Reg(scratch_fp),
                _ => Loc::Reg(scratch_gp),
            };
            out.push(CopyMove {
                dst: scratch,
                src,
                ty,
            });
            for item in &mut pending {
                if loc_conflicts(item.1, item.2, src, ty) {
                    item.1 = scratch;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_copy_breaks_swap_cycle() {
        let copies = [
            (Loc::Reg(PReg(0)), Loc::Reg(PReg(1)), IrType::I64),
            (Loc::Reg(PReg(1)), Loc::Reg(PReg(0)), IrType::I64),
        ];
        let mut moves = Vec::new();
        resolve_parallel_copies(&copies, PReg(16), PReg(16), &mut moves);
        assert_eq!(moves.len(), 3);
        // Simulate execution: r0 = 10, r1 = 20 -> must become r0 = 20, r1 = 10
        let mut regs = [0i64; 32];
        regs[0] = 10;
        regs[1] = 20;
        for m in moves {
            let Loc::Reg(d) = m.dst else { panic!() };
            let Loc::Reg(s) = m.src else { panic!() };
            regs[d.0 as usize] = regs[s.0 as usize];
        }
        assert_eq!(regs[0], 20);
        assert_eq!(regs[1], 10);
    }

    #[test]
    fn loop_forest_reordered_nested_and_irreducible() {
        // 1. Reordered loop: entry=bb0 -> pre=bb1 -> hdr=bb3 -> body=bb2 -> hdr=bb3; hdr -> exit=bb4.
        //    Notice `hdr (3) > body (2)` and `pre (1) != hdr - 1 (2)`.
        let mut func = IrFunc::new();
        func.param_types.push(IrType::I64);
        func.ret_types.push(IrType::F64);
        let bb0 = func.create_block(&[IrType::I64]);
        let bb1 = func.create_block(&[]);
        let bb2 = func.create_block(&[]);
        let bb3 = func.create_block(&[IrType::I64, IrType::F64]);
        let bb4 = func.create_block(&[IrType::F64]);

        let n = func.block_param(bb0, 0);
        func.begin_block(bb0);
        let c0 = func.push_inst(bb0, IrType::I64, Op::ConstInt(0));
        let f0 = func.push_inst(bb0, IrType::F64, Op::ConstFloat(0));
        func.set_term(bb0, Term::Br { target: bb1, args: ArgRange::EMPTY });

        func.begin_block(bb1);
        let a_init = func.push_args(&[c0, f0]);
        func.set_term(bb1, Term::Br { target: bb3, args: a_init });

        // Body (bb2) has a loop-invariant non-zero ConstFloat and backedge to bb3.
        let iv = func.block_param(bb3, 0);
        let acc = func.block_param(bb3, 1);
        func.begin_block(bb2);
        let inv_f = func.push_inst(bb2, IrType::F64, Op::ConstFloat(1.5f64.to_bits()));
        let acc2 = func.push_inst(bb2, IrType::F64, Op::FAdd(acc, inv_f));
        let c1 = func.push_inst(bb2, IrType::I64, Op::ConstInt(1));
        let iv2 = func.push_inst(bb2, IrType::I64, Op::Add(iv, c1));
        let a_back = func.push_args(&[iv2, acc2]);
        func.set_term(bb2, Term::Br { target: bb3, args: a_back });

        // Header (bb3) branches to body (bb2) or exit (bb4).
        func.begin_block(bb3);
        let cond = func.push_inst(bb3, IrType::I8, Op::ICmp(ICmpCond::Slt, iv, n));
        let a_exit = func.push_args(&[acc]);
        func.set_term(
            bb3,
            Term::BrIf {
                cond,
                then_bb: bb2,
                then_args: ArgRange::EMPTY,
                else_bb: bb4,
                else_args: a_exit,
            },
        );

        let ret_v = func.block_param(bb4, 0);
        func.begin_block(bb4);
        let a_ret = func.push_args(&[ret_v]);
        func.set_term(bb4, Term::Ret(a_ret));

        verify_ir(&func).unwrap();

        let mut lf = LoopForest::default();
        lf.analyze(&func);
        assert_eq!(lf.loops.len(), 2);
        assert_eq!(lf.loops[1].header, 3);
        assert!(!lf.loops[1].irreducible);
        assert_eq!(lf.loops[1].end - lf.loops[1].begin, 2);
        assert_eq!(lf.block_depth, vec![0, 0, 1, 1, 0]);
        assert!(lf.loops[1].contains_lpos(lf.block_lpos[3]));
        assert!(lf.loops[1].contains_lpos(lf.block_lpos[2]));
        assert!(!lf.loops[1].contains_lpos(lf.block_lpos[4]));

        // LICM must hoist `inv_f` into `bb1` even though `pre (1) != hdr - 1 (2)` and `hdr > body`.
        let mut opt_scratch = crate::opt::OptScratch::new();
        let cfg = OptConfig {
            licm: true,
            ..OptConfig::none()
        };
        crate::opt::run_ir_opts(&mut func, &cfg, &mut opt_scratch);
        assert!(
            func.insts[func.blocks[1].insts_range()]
                .iter()
                .any(|i| matches!(i.op, Op::ConstFloat(bits) if bits == 1.5f64.to_bits())),
            "LICM should hoist ConstFloat into non-adjacent preheader bb1"
        );

        // Liveness must extend `n` (defined in bb0, used in header bb3) through the entire loop [bb3, bb2].
        let target = TargetDesc::for_arch(TargetArch::X86_64);
        let mut ra_scratch = RegAllocScratch::default();
        let mut alloc = RegAllocation::default();
        allocate_regs(&func, &target, &OptConfig::default(), &mut ra_scratch, &mut alloc);
        let n_iv = alloc.intervals.iter().find(|iv| iv.val == n).unwrap();
        let body_lpos = ra_scratch.loop_forest.block_lpos[2] as usize;
        assert!(
            n_iv.end >= ra_scratch.block_end[body_lpos],
            "loop-invariant `n` must stay live through loop latch bb2"
        );

        // 2. Irreducible CFG: bb0 -> {bb1, bb2}, bb1 <-> bb2, bb2 -> bb3.
        let mut irr = IrFunc::new();
        irr.param_types.push(IrType::I64);
        irr.ret_types.push(IrType::I64);
        let e0 = irr.create_block(&[IrType::I64]);
        let h1 = irr.create_block(&[]);
        let h2 = irr.create_block(&[]);
        let ex = irr.create_block(&[]);

        let p = irr.block_param(e0, 0);
        irr.begin_block(e0);
        let z = irr.push_inst(e0, IrType::I64, Op::ConstInt(0));
        let c = irr.push_inst(e0, IrType::I8, Op::ICmp(ICmpCond::Eq, p, z));
        irr.set_term(
            e0,
            Term::BrIf {
                cond: c,
                then_bb: h1,
                then_args: ArgRange::EMPTY,
                else_bb: h2,
                else_args: ArgRange::EMPTY,
            },
        );
        irr.begin_block(h1);
        irr.set_term(h1, Term::Br { target: h2, args: ArgRange::EMPTY });
        irr.begin_block(h2);
        let c2 = irr.push_inst(h2, IrType::I8, Op::ICmp(ICmpCond::Sgt, p, z));
        irr.set_term(
            h2,
            Term::BrIf {
                cond: c2,
                then_bb: h1,
                then_args: ArgRange::EMPTY,
                else_bb: ex,
                else_args: ArgRange::EMPTY,
            },
        );
        irr.begin_block(ex);
        let ra = irr.push_args(&[p]);
        irr.set_term(ex, Term::Ret(ra));

        verify_ir(&irr).unwrap();
        lf.analyze(&irr);
        assert_eq!(lf.loops.len(), 2);
        assert!(lf.loops[1].irreducible);
        allocate_regs(&irr, &target, &OptConfig::default(), &mut ra_scratch, &mut alloc);
    }

    #[test]
    fn test_aarch64_v128_crosses_call_must_spill() {
        // Under AAPCS64, v8..v15 only preserve their lower 64 bits (d8..d15) across calls.
        // A 128-bit V128 value live across a call must NEVER be assigned to a register.
        let mut func = IrFunc::new();
        func.param_types.push(IrType::I32);
        func.ret_types.push(IrType::V128(crate::ir::V128Lane::I32x4));
        let bb0 = func.create_block(&[IrType::I32]);
        let x = func.block_param(bb0, 0);
        func.begin_block(bb0);
        let v = func.push_inst(bb0, IrType::V128(crate::ir::V128Lane::I32x4), Op::VSplat(x));
        let _call = func.push_inst(
            bb0,
            IrType::Void,
            Op::Call {
                target_fn: 1,
                args: ArgRange::EMPTY,
                call_conv: crate::ir::CallConv::Default,
            },
        );
        let ret_args = func.push_args(&[v]);
        func.set_term(bb0, Term::Ret(ret_args));

        let target = TargetDesc::for_arch(TargetArch::AArch64);
        for kind in [RegAllocKind::LinearScan, RegAllocKind::ReverseSweep] {
            let mut cfg = OptConfig::default();
            cfg.regalloc = kind;
            let mut scratch = RegAllocScratch::default();
            let mut alloc = RegAllocation::default();
            allocate_regs(&func, &target, &cfg, &mut scratch, &mut alloc);
            assert!(
                matches!(alloc.loc(v), Loc::Spill(_)),
                "V128 value live across call on AArch64 must spill (got {:?} with {:?})",
                alloc.loc(v),
                kind
            );
            assert!(alloc.has_v128);
        }
    }
}
