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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Loc {
    None,
    Reg(PReg),
    Spill(u16), // 8-byte aligned spill slot index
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
    pub is_v256: bool,
    pub hint: Option<PReg>,
}

/// Output of either `LinearScan` or `ReverseSweep`.
#[derive(Debug, Default)]
pub struct RegAllocation {
    pub locs: Vec<Loc>,
    pub intervals: Vec<LiveInterval>,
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
        self.intervals.clear();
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
    block_loop_depth: Vec<u8>,
    val_hint: Vec<Option<PReg>>,
    /// Coalescing peer: `peer[dst] = Some(src)` so `dst` inherits `src`'s assigned reg.
    val_peer: Vec<Option<ValueId>>,
    spill_ends: Vec<u32>,
    live_in: Vec<u64>,
    live_out: Vec<u64>,
    use_bits: Vec<u64>,
    def_bits: Vec<u64>,
    active: Vec<(u32, u32, PReg, ValueId)>, // (start, end, preg, val)
    has_gp: bool,
    has_fp: bool,
}

impl RegAllocScratch {
    pub fn clear(&mut self) {
        self.block_start.clear();
        self.block_end.clear();
        self.call_positions.clear();
        self.val_start.clear();
        self.val_end.clear();
        self.val_weight.clear();
        self.block_loop_depth.clear();
        self.val_hint.clear();
        self.val_peer.clear();
        self.spill_ends.clear();
        self.live_in.clear();
        self.live_out.clear();
        self.use_bits.clear();
        self.def_bits.clear();
        self.active.clear();
        self.has_gp = false;
        self.has_fp = false;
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

    let (used_gp_mask, used_fp_mask) = match cfg.regalloc {
        RegAllocKind::LinearScan => run_linear_scan(target, cfg, scratch, out),
        RegAllocKind::ReverseSweep => run_reverse_sweep(target, cfg, scratch, out),
    };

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
    if let Err(e) = verify_regalloc(func, target, out) {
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
    let words = (nvals + 63) / 64;

    scratch.block_start.clear();
    scratch.block_end.clear();
    scratch.call_positions.clear();
    scratch.val_start.clear();
    scratch.val_start.resize(nvals, u32::MAX);
    scratch.val_end.clear();
    scratch.val_end.resize(nvals, 0);
    scratch.val_weight.clear();
    scratch.val_weight.resize(nvals, 0);
    scratch.block_loop_depth.clear();
    scratch.block_loop_depth.resize(nblocks, 0);
    for (bi, b) in func.blocks.iter().enumerate() {
        let targets: [Option<usize>; 2] = match b.term {
            Term::Br { target, .. } => [Some(target.0 as usize), None],
            Term::BrIf {
                then_bb, else_bb, ..
            } => [Some(then_bb.0 as usize), Some(else_bb.0 as usize)],
            _ => [None, None],
        };
        for t in targets.into_iter().flatten() {
            if t <= bi {
                for lb in t..=bi {
                    scratch.block_loop_depth[lb] = scratch.block_loop_depth[lb].saturating_add(1);
                }
            }
        }
    }
    scratch.val_hint.clear();
    scratch.val_hint.resize(nvals, None);
    scratch.val_peer.clear();
    scratch.val_peer.resize(nvals, None);

    let multi_block = nblocks > 1;
    if multi_block {
        scratch.live_in.clear();
        scratch.live_in.resize(nblocks * words, 0);
        scratch.live_out.clear();
        scratch.live_out.resize(nblocks * words, 0);
        scratch.use_bits.clear();
        scratch.use_bits.resize(nblocks * words, 0);
        scratch.def_bits.clear();
        scratch.def_bits.resize(nblocks * words, 0);
    }

    let set_bit = |bits: &mut [u64], bi: usize, v: ValueId| {
        let vi = v.0 as usize;
        bits[bi * words + (vi >> 6)] |= 1u64 << (vi & 63);
    };
    let has_bit = |bits: &[u64], bi: usize, v: ValueId| -> bool {
        let vi = v.0 as usize;
        (bits[bi * words + (vi >> 6)] & (1u64 << (vi & 63))) != 0
    };

    // Assign monotonic program points and build per-block use/def sets + hints.
    let mut pos = 0u32;
    let mut has_backedge = false;
    for (bi, b) in func.blocks.iter().enumerate() {
        scratch.block_start.push(pos);
        for (pi, &pv) in func.block_params[b.params_range()].iter().enumerate() {
            if multi_block {
                set_bit(&mut scratch.def_bits, bi, pv);
            }
            scratch.val_start[pv.0 as usize] = scratch.val_start[pv.0 as usize].min(pos);
            scratch.val_end[pv.0 as usize] = scratch.val_end[pv.0 as usize].max(pos);
            if bi == 0 && cfg.reg_hints {
                let ty = func.val_ty(pv);
                let hint = match TargetDesc::reg_class(ty) {
                    Some(RegClass::Gp) => target.gp_args.get(pi).copied().map(PReg),
                    Some(RegClass::Fp) => target.fp_args.get(pi).copied().map(PReg),
                    None => None,
                };
                scratch.val_hint[pv.0 as usize] = hint;
            }
        }
        pos += 2;

        let blk_w = 1u32 << ((scratch.block_loop_depth[bi].min(3) as u32) * 3);
        for inst in &func.insts[b.insts_range()] {
            if matches!(inst.op, Op::Nop) {
                continue;
            }
            let cur_pos = pos;
            func.for_each_op_use(inst.op, |u| {
                if multi_block && !has_bit(&scratch.def_bits, bi, u) {
                    set_bit(&mut scratch.use_bits, bi, u);
                }
                scratch.val_end[u.0 as usize] = scratch.val_end[u.0 as usize].max(cur_pos);
                scratch.val_weight[u.0 as usize] =
                    scratch.val_weight[u.0 as usize].saturating_add(blk_w);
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
                if multi_block {
                    set_bit(&mut scratch.def_bits, bi, inst.dst);
                }
                scratch.val_start[inst.dst.0 as usize] =
                    scratch.val_start[inst.dst.0 as usize].min(dpos);
                scratch.val_end[inst.dst.0 as usize] =
                    scratch.val_end[inst.dst.0 as usize].max(dpos);
                if cfg.reg_hints
                    && matches!(
                        inst.op,
                        Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. }
                    )
                {
                    let r = match TargetDesc::reg_class(inst.ty) {
                        Some(RegClass::Gp) => Some(PReg(target.gp_ret)),
                        Some(RegClass::Fp) => Some(PReg(target.fp_ret)),
                        None => None,
                    };
                    scratch.val_hint[inst.dst.0 as usize] = r;
                }
            }
            pos += 2;
        }

        let end_pos = pos;
        func.for_each_term_use(b.term, |u| {
            if multi_block && !has_bit(&scratch.def_bits, bi, u) {
                set_bit(&mut scratch.use_bits, bi, u);
            }
            scratch.val_end[u.0 as usize] = scratch.val_end[u.0 as usize].max(end_pos);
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
        match b.term {
            Term::Br { target, .. } => {
                if (target.0 as usize) <= bi {
                    has_backedge = true;
                }
            }
            Term::BrIf {
                then_bb, else_bb, ..
            } => {
                if (then_bb.0 as usize) <= bi || (else_bb.0 as usize) <= bi {
                    has_backedge = true;
                }
            }
            _ => {}
        }
        scratch.block_end.push(end_pos);
        pos += 2;
    }

    // Fixed-point backward liveness over bitsets (skip completely for 1-block functions,
    // and run a single exact backward pass for acyclic CFGs with no backedges!).
    // Note: block parameters are in `def_bits[s]` and never in `use_bits[s]`, so they are
    // already absent from `live_in[s]` without per-iteration clearing.
    if multi_block {
        if !has_backedge {
            for bi in (0..nblocks).rev() {
                let base = bi * words;
                match func.blocks[bi].term {
                    Term::Br { target, .. } => {
                        let tbase = (target.0 as usize) * words;
                        for w in 0..words {
                            let new_out = scratch.live_in[tbase + w];
                            let idx = base + w;
                            scratch.live_out[idx] = new_out;
                            scratch.live_in[idx] =
                                scratch.use_bits[idx] | (new_out & !scratch.def_bits[idx]);
                        }
                    }
                    Term::BrIf {
                        then_bb, else_bb, ..
                    } => {
                        let tbase = (then_bb.0 as usize) * words;
                        let ebase = (else_bb.0 as usize) * words;
                        for w in 0..words {
                            let new_out = scratch.live_in[tbase + w] | scratch.live_in[ebase + w];
                            let idx = base + w;
                            scratch.live_out[idx] = new_out;
                            scratch.live_in[idx] =
                                scratch.use_bits[idx] | (new_out & !scratch.def_bits[idx]);
                        }
                    }
                    _ => {
                        for w in 0..words {
                            let idx = base + w;
                            scratch.live_in[idx] = scratch.use_bits[idx];
                        }
                    }
                }
            }
        } else {
            let mut changed = true;
            while changed {
                changed = false;
                for bi in (0..nblocks).rev() {
                    let base = bi * words;
                    match func.blocks[bi].term {
                        Term::Br { target, .. } => {
                            let tbase = (target.0 as usize) * words;
                            for w in 0..words {
                                let new_out = scratch.live_in[tbase + w];
                                let idx = base + w;
                                let new_in =
                                    scratch.use_bits[idx] | (new_out & !scratch.def_bits[idx]);
                                if new_out != scratch.live_out[idx] || new_in != scratch.live_in[idx]
                                {
                                    scratch.live_out[idx] = new_out;
                                    scratch.live_in[idx] = new_in;
                                    changed = true;
                                }
                            }
                        }
                        Term::BrIf {
                            then_bb, else_bb, ..
                        } => {
                            let tbase = (then_bb.0 as usize) * words;
                            let ebase = (else_bb.0 as usize) * words;
                            for w in 0..words {
                                let new_out =
                                    scratch.live_in[tbase + w] | scratch.live_in[ebase + w];
                                let idx = base + w;
                                let new_in =
                                    scratch.use_bits[idx] | (new_out & !scratch.def_bits[idx]);
                                if new_out != scratch.live_out[idx] || new_in != scratch.live_in[idx]
                                {
                                    scratch.live_out[idx] = new_out;
                                    scratch.live_in[idx] = new_in;
                                    changed = true;
                                }
                            }
                        }
                        _ => {
                            for w in 0..words {
                                let idx = base + w;
                                let new_in = scratch.use_bits[idx];
                                if new_in != scratch.live_in[idx] {
                                    scratch.live_in[idx] = new_in;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Extend every value's `[start, end]` across all blocks where it is live-in or live-out.
        for bi in 0..nblocks {
            let bs = scratch.block_start[bi];
            let be = scratch.block_end[bi];
            let base = bi * words;
            for w in 0..words {
                let in_w = scratch.live_in[base + w];
                let out_w = scratch.live_out[base + w];
                let mut both = in_w | out_w;
                while both != 0 {
                    let tz = both.trailing_zeros() as usize;
                    let bit = 1u64 << tz;
                    both &= both - 1;
                    let vi = (w << 6) + tz;
                    if vi < nvals {
                        scratch.val_start[vi] = scratch.val_start[vi].min(bs);
                        let ext = if (out_w & bit) != 0 { be } else { bs };
                        scratch.val_end[vi] = scratch.val_end[vi].max(ext);
                    }
                }
            }
        }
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
        let end = scratch.val_end[vi].max(start + 1);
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
        out.intervals.push(LiveInterval {
            val: ValueId(vi as u32),
            cls,
            start,
            end,
            crosses_call,
            is_v256: matches!(ty, IrType::V256(_)),
            hint: scratch.val_hint[vi],
        });
    }
}

// ---------------------------------------------------------------------------
// Strategy 1: Hinted Linear-Scan Allocator
// ---------------------------------------------------------------------------

fn run_linear_scan(
    target: &TargetDesc,
    cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
) -> (u64, u64) {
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
        let mut reg_start = [0u32; 32];
        let mut reg_end = [0u32; 32];
        let mut reg_density = [0u64; 32];
        let mut reg_val = [ValueId::NONE; 32];
        let mut used_mask: u64 = 0;
        let mut ever_used: u64 = 0;
        let mut min_active_end: u32 = u32::MAX;
        let slot_base = out.num_spills;
        scratch.spill_ends.clear();

        for idx in 0..out.intervals.len() {
            let iv = out.intervals[idx];
            if iv.cls != cls {
                continue;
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
            if iv.crosses_call && iv.is_v256 {
                let slot = out.num_spills;
                out.num_spills += 1;
                out.locs[iv.val.0 as usize] = Loc::Spill(slot);
                continue;
            }
            let chosen = pick_free_reg(
                used_mask,
                iv.crosses_call,
                iv.hint.or(peer_hint),
                caller_mask,
                callee_mask,
            );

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
                // Spill the lowest use-density interval (weight / length, tie-breaking by farthest end),
                // respecting `crosses_call` eligibility so inner-loop values and hot pointers stay in regs.
                let mut m = if iv.crosses_call {
                    used_mask & callee_mask
                } else {
                    used_mask
                };
                let iv_len = (iv.end.saturating_sub(iv.start)).max(1) as u64;
                let iv_d = (scratch.val_weight[iv.val.0 as usize] as u64 * 1024) / iv_len;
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
    target: &TargetDesc,
    _cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
) -> (u64, u64) {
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

            if iv.crosses_call && iv.is_v256 {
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

                if let Some((ai, &(astart, _, areg, aval))) = spill_candidate {
                    if astart < iv.start {
                        let slot = out.num_spills;
                        out.num_spills += 1;
                        out.locs[aval.0 as usize] = Loc::Spill(slot);
                        scratch.active[ai] = (iv.start, iv.end, areg, iv.val);
                        out.locs[iv.val.0 as usize] = Loc::Reg(areg);
                    } else {
                        let slot = out.num_spills;
                        out.num_spills += 1;
                        out.locs[iv.val.0 as usize] = Loc::Spill(slot);
                    }
                } else {
                    let slot = out.num_spills;
                    out.num_spills += 1;
                    out.locs[iv.val.0 as usize] = Loc::Spill(slot);
                }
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
    for iv in &alloc.intervals {
        let loc = alloc.loc(iv.val);
        match loc {
            Loc::None => return Err(format!("live value v{} has Loc::None", iv.val.0)),
            Loc::Reg(r) => {
                if iv.crosses_call && target.is_caller_saved(iv.cls, r) {
                    return Err(format!(
                        "v{} crosses call but is assigned caller-saved reg {:?}",
                        iv.val.0, r
                    ));
                }
            }
            Loc::Spill(s) => {
                if s >= alloc.num_spills {
                    return Err(format!("v{} spill slot {s} >= num_spills", iv.val.0));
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
                return Err(format!(
                    "register overlap on {:?} {:?}: v{} [{}..{}] vs v{} [{}..{}]",
                    a.cls, ra, a.val.0, a.start, a.end, b.val.0, b.start, b.end
                ));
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
    let mut out = FramePlan::default();
    plan_frame_into(func, target, alloc, cfg, &mut out);
    out
}

/// Zero-allocation reusable version of `plan_frame` for `WorkerScratch`.
pub fn plan_frame_into(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    cfg: &OptConfig,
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
    out.slot_offsets.clear();
    for s in &func.slots {
        let a = s.align.max(1);
        off = (off + a - 1) & !(a - 1);
        out.slot_offsets.push(off);
        off += s.size;
    }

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

fn detect_shrink_wrap(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
) -> Option<ShrinkWrapPlan> {
    if func.blocks.len() < 3 || !func.slots.is_empty() {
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
) -> bool {
    let b = &func.blocks[bi];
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
                    if is_def {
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
            Loc::Spill(_) => false,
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
}
