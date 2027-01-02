//! Target-independent Register Allocator (`LinearScan` & `ReverseSweep`),
//! Firewall #2 (`verify_regalloc`), parallel-copy cycle resolver, and `FramePlan`
//! (with toggleable `leaf_pruning` and `shrink_wrap`).

use crate::config::{OptConfig, RegAllocKind, TargetArch};
use crate::ir::*;

/// Physical register index (interpretation depends on `TargetArch` and `RegClass`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PReg(pub u8);

impl PReg {
    pub const NONE: Self = Self(u8::MAX);
}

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
    pub target_os: crate::config::TargetOs,
    pub abi_is_win64: bool,
    pub frame_pointers: bool,
    pub freestanding: bool,
    pub arm64_lse: bool,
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
    const WIN64_GP_ARGS: &'static [u8] = &[1, 2, 8, 9];
    const WIN64_FP_ARGS: &'static [u8] = &[0, 1, 2, 3];
    const SYSV_GP_ARGS: &'static [u8] = &[7, 6, 2, 1, 8, 9];
    const SYSV_FP_ARGS: &'static [u8] = &[0, 1, 2, 3, 4, 5, 6, 7];

    pub fn for_arch(arch: TargetArch) -> Self {
        Self::for_arch_os(arch, crate::config::TargetOs::host())
    }

    pub fn for_arch_os(arch: TargetArch, target_os: crate::config::TargetOs) -> Self {
        Self::for_arch_os_fp(arch, target_os, false)
    }

    pub fn for_opts(opts: crate::config::CompileOptions) -> Self {
        let mut d = Self::for_arch_os_fp(opts.target, opts.target_os, opts.frame_pointers);
        d.freestanding = opts.is_freestanding();
        d.arm64_lse = opts.arm64_lse;
        d
    }

    pub fn for_arch_os_fp(
        arch: TargetArch,
        target_os: crate::config::TargetOs,
        frame_pointers: bool,
    ) -> Self {
        let freestanding = target_os == crate::config::TargetOs::Uefi;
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
                    target_os,
                    abi_is_win64: false,
                    frame_pointers,
                    freestanding,
                    arm64_lse: true,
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
                const WIN_GP_CALLER: &[u8] = &[0, 1, 2, 8, 9];
                const WIN_GP_CALLEE: &[u8] = &[3, 5, 6, 7, 12, 13, 14, 15];
                const WIN_GP_CALLEE_FP: &[u8] = &[3, 6, 7, 12, 13, 14, 15];
                const WIN_FP_CALLER: &[u8] = &[0, 1, 2, 3];
                const WIN_FP_CALLEE: &[u8] = &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

                const SYSV_GP_CALLER: &[u8] = &[0, 7, 6, 2, 1, 8, 9];
                const SYSV_GP_CALLEE: &[u8] = &[3, 5, 12, 13, 14, 15];
                const SYSV_GP_CALLEE_FP: &[u8] = &[3, 12, 13, 14, 15];
                const SYSV_FP_CALLER: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
                const SYSV_FP_CALLEE: &[u8] = &[];

                let is_win = matches!(
                    target_os,
                    crate::config::TargetOs::Windows | crate::config::TargetOs::Uefi
                );
                let gp_caller = if is_win { WIN_GP_CALLER } else { SYSV_GP_CALLER };
                let gp_callee = match (is_win, frame_pointers) {
                    (true, false) => WIN_GP_CALLEE,
                    (true, true) => WIN_GP_CALLEE_FP,
                    (false, false) => SYSV_GP_CALLEE,
                    (false, true) => SYSV_GP_CALLEE_FP,
                };
                let fp_caller = if is_win { WIN_FP_CALLER } else { SYSV_FP_CALLER };
                let fp_callee = if is_win { WIN_FP_CALLEE } else { SYSV_FP_CALLEE };
                let gp_args = if is_win { Self::WIN64_GP_ARGS } else { Self::SYSV_GP_ARGS };
                let fp_args = if is_win { Self::WIN64_FP_ARGS } else { Self::SYSV_FP_ARGS };
                let (fp_scratch0, fp_scratch1) = if is_win { (4, 5) } else { (14, 15) };

                Self {
                    arch,
                    target_os,
                    abi_is_win64: is_win,
                    frame_pointers,
                    freestanding,
                    arm64_lse: true,
                    gp_caller,
                    gp_callee,
                    gp_caller_mask: regs_mask(gp_caller),
                    gp_callee_mask: regs_mask(gp_callee),
                    gp_args,
                    gp_rets: &[0, 2, 8, 9],
                    gp_ret: 0,
                    gp_scratch0: 10,
                    gp_scratch1: 11,
                    fp_caller,
                    fp_callee,
                    fp_caller_mask: regs_mask(fp_caller),
                    fp_callee_mask: regs_mask(fp_callee),
                    fp_args,
                    fp_rets: &[0, 1, 2, 3],
                    fp_ret: 0,
                    fp_scratch0,
                    fp_scratch1,
                }
            }
        }
    }

    #[inline]
    pub fn is_win64(&self) -> bool {
        self.arch == TargetArch::X86_64
            && matches!(
                self.target_os,
                crate::config::TargetOs::Windows | crate::config::TargetOs::Uefi
            )
    }

    #[inline]
    pub fn for_func_abi(&self, call_conv: CallConv, force_fp: bool) -> Option<Self> {
        if self.arch != TargetArch::X86_64 {
            return None;
        }
        let abi_is_win = match call_conv {
            CallConv::ExternWin64 => true,
            CallConv::ExternSysV => false,
            _ => self.is_win64(),
        };
        let fp = self.frame_pointers || force_fp;
        if abi_is_win == self.is_win64() && fp == self.frame_pointers {
            return None;
        }
        let abi_os = if abi_is_win {
            crate::config::TargetOs::Windows
        } else {
            crate::config::TargetOs::Linux
        };
        let mut t = Self::for_arch_os_fp(self.arch, abi_os, fp);
        t.target_os = self.target_os;
        t.freestanding = self.freestanding;
        t.arm64_lse = self.arm64_lse;
        Some(t)
    }

    #[inline]
    pub fn call_conv_args(&self, cc: CallConv) -> (bool, &'static [u8], &'static [u8]) {
        if self.arch == TargetArch::X86_64 {
            let win = match cc {
                CallConv::ExternWin64 => true,
                CallConv::ExternSysV => false,
                _ => self.is_win64(),
            };
            return if win {
                (true, Self::WIN64_GP_ARGS, Self::WIN64_FP_ARGS)
            } else {
                (false, Self::SYSV_GP_ARGS, Self::SYSV_FP_ARGS)
            };
        }
        (false, self.gp_args, self.fp_args)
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
    pub hint: PReg,
}

const _: () = assert!(std::mem::size_of::<LiveInterval>() == 16);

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

#[derive(Clone, Copy, Debug)]
struct ValLive {
    start: u32,
    end: u32,
    weight: u32,
    def_lpos: u32,
    ext_block: u32,
}

impl ValLive {
    const INIT: Self = Self {
        start: u32::MAX,
        end: 0,
        weight: 0,
        def_lpos: u32::MAX,
        ext_block: u32::MAX,
    };
}

/// Reusable scratch buffers for liveness & register allocation.
#[derive(Debug, Default)]
pub struct RegAllocScratch {
    block_start: Vec<u32>,
    block_end: Vec<u32>,
    cold_blocks: Vec<u32>,
    call_positions: Vec<u32>,
    val_live: Vec<ValLive>,
    def_order: Vec<u32>,
    loop_forest: LoopForest,
    loop_forest_valid: bool,
    val_hint: Vec<PReg>,
    /// Coalescing peer: `peer[dst] = src` (`ValueId::NONE` if none) so `dst` inherits `src`'s assigned reg.
    val_peer: Vec<ValueId>,
    spill_ends: Vec<u32>,
    has_gp: bool,
    has_fp: bool,
    has_arm64_ld4: bool,
    has_sysv_call: bool,
    /// Bitmask of `SlotId(0..64)` seen via `Op::SlotAddr` during `compute_liveness`.
    slot_used_mask: u64,
    slot_used_valid: bool,
    // Reusable scratch buffers for `layout_stack_slots` & lazy remat (zero per-function heap allocs).
    slot_val: Vec<u32>,
    slot_start: Vec<u32>,
    slot_end: Vec<u32>,
    slot_dead: Vec<u32>,
    slot_escaping: Vec<bool>,
    slot_call_escaping: Vec<bool>,
    slot_live: Vec<usize>,
    slot_active: Vec<(u32, u32, u32)>, // (end_pos, byte_start, byte_end), kept sorted by byte_start
    // Cold-path scratch for branch-aware regalloc (untouched when `num_spills == 0`).
    dom: DomEulerScratch,
    val_needed_arms: Vec<u64>,
    block_arm_mask: Vec<u64>,
    block_live_through_arms: Vec<u64>,
    call_arm_mask: Vec<u64>,
    ba_old_locs: Vec<Loc>,
    ba_old_remats: Vec<RematOp>,
    ba_old_crosses: Vec<bool>,
    ba_arm_stack: Vec<(u32, u32)>,
    ba_parked: Vec<ParkedReg>,
    #[cfg(any(debug_assertions, test))]
    parked_ok: Vec<(ValueId, u32, u32)>,
}

impl RegAllocScratch {
    pub fn clear(&mut self) {
        self.block_start.clear();
        self.block_end.clear();
        self.cold_blocks.clear();
        self.call_positions.clear();
        self.val_live.clear();
        self.def_order.clear();
        self.loop_forest.clear();
        self.loop_forest_valid = false;
        self.val_hint.clear();
        self.val_peer.clear();
        self.spill_ends.clear();
        self.has_gp = false;
        self.has_fp = false;
        self.has_arm64_ld4 = false;
        self.has_sysv_call = false;
        self.slot_used_mask = 0;
        self.slot_used_valid = false;
        self.slot_val.clear();
        self.slot_start.clear();
        self.slot_end.clear();
        self.slot_dead.clear();
        self.slot_escaping.clear();
        self.slot_call_escaping.clear();
        self.slot_live.clear();
        self.slot_active.clear();
        self.ba_old_locs.clear();
        self.ba_old_remats.clear();
        self.ba_old_crosses.clear();
        self.ba_arm_stack.clear();
        self.ba_parked.clear();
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
    allocate_regs_with_loops(func, target, cfg, None, None, scratch, out);
}

/// Same as `allocate_regs`, reusing an already-computed `LoopForest` or acyclic RPO order
/// from `OptScratch` to skip redundant loop-forest analysis.
pub fn allocate_regs_with_loops(
    func: &IrFunc,
    target: &TargetDesc,
    cfg: &OptConfig,
    precomputed_loops: Option<&LoopForest>,
    acyclic_rpo: Option<&[u32]>,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
) {
    out.clear();
    let nvals = func.value_types.len();
    out.locs.resize(nvals, Loc::None);

    let mut abi_target_storage = None;
    let force_fp = target.arch == TargetArch::X86_64
        && !target.frame_pointers
        && func.slots.iter().any(|s| s.align > 16);
    let target = if let Some(t) = target.for_func_abi(func.call_conv, force_fp) {
        abi_target_storage.insert(t)
    } else {
        target
    };

    compute_liveness(func, target, cfg, precomputed_loops, acyclic_rpo, scratch, out);

    #[cfg(any(debug_assertions, test))]
    scratch.parked_ok.clear();

    let (mut used_gp_mask, mut used_fp_mask) = match cfg.regalloc {
        RegAllocKind::LinearScan => run_linear_scan(func, target, cfg, scratch, out, &[]),
        RegAllocKind::ReverseSweep => run_reverse_sweep(func, target, cfg, scratch, out),
    };

    // Cold-gated branch-aware re-allocation: zero overhead on non-spilling functions
    // (0% impact on `massive_bench`), avoids false `crosses_call` and sibling-branch
    // register hoarding across mutually exclusive `if / else if` arms.
    if cfg.reg_hints
        && matches!(cfg.regalloc, RegAllocKind::LinearScan)
        && out.num_spills > 0
        && func.blocks.len() >= 4
    {
        if let Some((gp_m, fp_m)) =
            try_branch_aware_linear_scan(func, target, cfg, precomputed_loops, scratch, out)
        {
            used_gp_mask = gp_m;
            used_fp_mask = fp_m;
        }
    }

    // A Win64 function calling a SysV callee must preserve the Win64 callee-saved regs
    // (`rsi`, `rdi`, and `xmm6..xmm15`) that the SysV callee is free to clobber.
    if scratch.has_sysv_call {
        used_gp_mask |= (1u64 << 6) | (1u64 << 7);
        if !matches!(
            func.call_conv,
            CallConv::Interrupt | CallConv::InterruptErrorCode
        ) {
            used_fp_mask |= target.fp_callee_mask;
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
    if let Err(e) = verify_regalloc_with(func, target, out, &scratch.parked_ok, scratch.has_sysv_call) {
        panic!("Post-regalloc verifier failed: {e}\n{}", func.dump());
    }
}

fn compute_liveness(
    func: &IrFunc,
    target: &TargetDesc,
    cfg: &OptConfig,
    precomputed_loops: Option<&LoopForest>,
    acyclic_rpo: Option<&[u32]>,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
) {
    let nblocks = func.blocks.len();
    let nvals = func.value_types.len();

    scratch.block_start.clear();
    scratch.block_end.clear();
    scratch.call_positions.clear();
    scratch.has_sysv_call = false;
    scratch.val_live.clear();
    scratch.val_live.resize(nvals, ValLive::INIT);
    scratch.def_order.clear();
    if cfg.reg_hints {
        scratch.val_hint.clear();
        scratch.val_hint.resize(nvals, PReg::NONE);
        scratch.val_peer.clear();
        scratch.val_peer.resize(nvals, ValueId::NONE);
    }
    scratch.has_arm64_ld4 = false;
    scratch.slot_used_mask = 0;
    scratch.slot_used_valid = func.slots.len() <= 64;
    scratch.loop_forest_valid = false;

    if nblocks == 0 {
        return;
    }

    // Reuse precomputed loop forest when valid, skip Wei et al. completely on acyclic functions,
    // or build Wei et al. loop forest (O(B), zero bitsets).
    let lf: &LoopForest = match precomputed_loops {
        Some(pre) => pre,
        None => {
            if let Some(rpo) = acyclic_rpo {
                scratch.loop_forest.set_acyclic_rpo(rpo, nblocks);
            } else {
                scratch.loop_forest.analyze(func);
            }
            scratch.loop_forest_valid = true;
            &scratch.loop_forest
        }
    };
    out.block_order
        .extend_from_slice(&lf.layout[..lf.num_reachable]);
    if out
        .block_order
        .iter()
        .any(|&bi| bi != 0 && func.blocks[bi as usize].is_cold)
    {
        scratch.cold_blocks.clear();
        let mut w = 0usize;
        for i in 0..out.block_order.len() {
            let bi = out.block_order[i];
            if bi == 0 || !func.blocks[bi as usize].is_cold {
                out.block_order[w] = bi;
                w += 1;
            } else {
                scratch.cold_blocks.push(bi);
            }
        }
        out.block_order.truncate(w);
        out.block_order.extend_from_slice(&scratch.cold_blocks);
    }
    let has_loops = lf.loops.len() > 1;

    // Single O(B + I) pass in loop-grouped RPO layout order:
    // - assigns monotonic program points so every loop occupies a contiguous interval
    // - records def/use endpoints, call positions, register hints, and loop-weighted spill priority
    // - for any use inside a loop of a value defined outside that loop, extends the value's
    //   end to the end of the outermost loop containing the use but not the definition (Kohn et al.).
    let mut pos = 0u32;
    let layout = &lf.layout;
    let layout_loop = &lf.layout_loop;
    let block_depth = &lf.block_depth;
    let loops = &lf.loops;

    let mut has_ctx_switch = false;
    for li in 0..layout.len() {
        let bi = layout[li] as usize;
        let b = &func.blocks[bi];
        let u_loop = layout_loop[li];
        scratch.block_start.push(pos);

        let is_sret_x8_entry = bi == 0
            && target.arch == TargetArch::AArch64
            && func.call_conv == CallConv::ExternCSretX8;
        let mut e_gp = 0usize;
        let mut e_fp = 0usize;
        for (pi, &pv) in func.block_params[b.params_range()].iter().enumerate() {
            let pvi = pv.0 as usize;
            let vl = &mut scratch.val_live[pvi];
            if vl.start == u32::MAX {
                vl.start = pos;
                scratch.def_order.push(pv.0);
            }
            vl.end = vl.end.max(pos);
            if has_loops {
                vl.def_lpos = li as u32;
            }
            if bi == 0 && cfg.reg_hints {
                let hint = if is_sret_x8_entry && pi == 0 {
                    PReg(8)
                } else {
                    let ty = func.val_ty(pv);
                    match TargetDesc::reg_class(ty) {
                        Some(RegClass::Gp) => {
                            let idx = if target.abi_is_win64 { pi } else { e_gp };
                            e_gp += 1;
                            target.gp_args.get(idx).copied().map_or(PReg::NONE, PReg)
                        }
                        Some(RegClass::Fp) => {
                            let idx = if target.abi_is_win64 { pi } else { e_fp };
                            e_fp += 1;
                            target.fp_args.get(idx).copied().map_or(PReg::NONE, PReg)
                        }
                        None => PReg::NONE,
                    }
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
        for &inst in &func.insts[b.insts_range()] {
            if inst.is_nop() {
                continue;
            }
            let cur_pos = pos;
            func.for_each_inst_use(inst, |u| {
                let vl = &mut scratch.val_live[u.0 as usize];
                if cur_pos > vl.end {
                    vl.end = cur_pos;
                }
                vl.weight = vl.weight.saturating_add(blk_w);
                if u_loop != 0 {
                    let d = vl.def_lpos;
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
                        let cur_ext = vl.ext_block;
                        if cur_ext == u32::MAX || end_li > cur_ext {
                            vl.ext_block = end_li;
                        }
                    }
                }
            });
            if let Op::Call { .. }
            | Op::CallIndirect { .. }
            | Op::CallRuntime { .. } = inst.op
            {
                out.has_calls = true;
                let is_noreturn_trap = matches!(
                    inst.op,
                    Op::CallRuntime {
                        func: crate::runtime::RuntimeFn::TrapBounds
                            | crate::runtime::RuntimeFn::TrapBoundsAt
                            | crate::runtime::RuntimeFn::TrapBoundsLoc
                            | crate::runtime::RuntimeFn::TrapContractLoc
                            | crate::runtime::RuntimeFn::TrapDivZero
                            | crate::runtime::RuntimeFn::TrapOverflow
                            | crate::runtime::RuntimeFn::TrapUtf8
                            | crate::runtime::RuntimeFn::TrapUtf8Loc,
                        ..
                    }
                );
                if !is_noreturn_trap {
                    scratch.call_positions.push(cur_pos);
                }
            } else if matches!(
                inst.op,
                Op::AsmOp {
                    op: crate::asm_verify::AsmIntrinsic::X86ContextSwitch
                        | crate::asm_verify::AsmIntrinsic::Arm64ContextSwitch,
                    ..
                }
            ) {
                out.has_calls = true;
                has_ctx_switch = true;
                scratch.call_positions.push(cur_pos);
            }
            if let Some((args, call_cc)) = match inst.op {
                Op::Call { args, call_conv, .. } => Some((args, call_conv)),
                Op::CallIndirect { args, call_conv, .. } => Some((args, call_conv)),
                Op::CallRuntime { args, .. } => Some((args, CallConv::ExternC)),
                _ => None,
            } {
                let (call_is_win64, call_gp_args, call_fp_args) = target.call_conv_args(call_cc);
                if target.arch == TargetArch::X86_64 && target.abi_is_win64 && !call_is_win64 {
                    scratch.has_sysv_call = true;
                }
                let is_arm64_sret_x8 =
                    target.arch == TargetArch::AArch64 && call_cc == CallConv::ExternCSretX8;
                let mut gp_i = 0usize;
                let mut fp_i = 0usize;
                let mut win_pos = 0usize;
                let mut stack_bytes = 0u32;
                let mut win_bytes = 32u32;
                for (ai, &a) in func.args[args.as_usize()].iter().enumerate() {
                    if is_arm64_sret_x8 && ai == 0 {
                        if cfg.reg_hints && scratch.val_hint[a.0 as usize] == PReg::NONE {
                            scratch.val_hint[a.0 as usize] = PReg(8);
                        }
                        continue;
                    }
                    let aty = func.val_ty(a);
                    let (slot_sz, slot_align): (u32, u32) = match aty {
                        IrType::V128(_) => (16, 16),
                        IrType::V256(_) => (32, 32),
                        _ => (8, 8),
                    };
                    match TargetDesc::reg_class(aty) {
                        Some(RegClass::Gp) => {
                            let reg_idx = if call_is_win64 {
                                let idx = win_pos;
                                if win_pos >= call_gp_args.len() {
                                    win_bytes = (win_bytes + slot_align - 1) & !(slot_align - 1);
                                    win_bytes += slot_sz;
                                }
                                win_pos += 1;
                                idx
                            } else {
                                if gp_i >= call_gp_args.len() {
                                    stack_bytes =
                                        (stack_bytes + slot_align - 1) & !(slot_align - 1);
                                    stack_bytes += slot_sz;
                                }
                                gp_i
                            };
                            if cfg.reg_hints && scratch.val_hint[a.0 as usize] == PReg::NONE {
                                if let Some(&r) = call_gp_args.get(reg_idx) {
                                    scratch.val_hint[a.0 as usize] = PReg(r);
                                }
                            }
                            gp_i += 1;
                        }
                        Some(RegClass::Fp) => {
                            let reg_idx = if call_is_win64 {
                                let idx = win_pos;
                                if win_pos >= call_fp_args.len() {
                                    win_bytes = (win_bytes + slot_align - 1) & !(slot_align - 1);
                                    win_bytes += slot_sz;
                                }
                                win_pos += 1;
                                idx
                            } else {
                                if fp_i >= call_fp_args.len() {
                                    stack_bytes =
                                        (stack_bytes + slot_align - 1) & !(slot_align - 1);
                                    stack_bytes += slot_sz;
                                }
                                fp_i
                            };
                            if cfg.reg_hints && scratch.val_hint[a.0 as usize] == PReg::NONE {
                                if let Some(&r) = call_fp_args.get(reg_idx) {
                                    scratch.val_hint[a.0 as usize] = PReg(r);
                                }
                            }
                            fp_i += 1;
                        }
                        None => {}
                    }
                }
                let call_out = if call_is_win64 {
                    win_bytes
                } else {
                    stack_bytes
                };
                if call_out > out.max_out_bytes {
                    out.max_out_bytes = call_out;
                }
            }
            if inst.dst != ValueId::NONE {
                let dpos = cur_pos + 1;
                let di = inst.dst.0 as usize;
                let vl = &mut scratch.val_live[di];
                if vl.start == u32::MAX {
                    vl.start = dpos;
                    scratch.def_order.push(inst.dst.0);
                }
                vl.end = vl.end.max(dpos);
                if has_loops {
                    vl.def_lpos = li as u32;
                }
                match inst.op {
                    Op::SlotAddr(s) => {
                        if s.0 < 64 {
                            scratch.slot_used_mask |= 1u64 << s.0;
                        }
                    }
                    Op::Arm64LdN { .. } | Op::Arm64LdNLane { .. } => {
                        scratch.has_arm64_ld4 = true;
                    }
                    Op::VInsertLane { vec, val, .. } => {
                        let vi = val.0 as usize;
                        scratch.val_live[vi].end = scratch.val_live[vi].end.max(dpos + 1);
                        if cfg.reg_hints {
                            scratch.val_peer[di] = vec;
                        }
                    }
                    Op::VSelect { mask, .. } => {
                        if cfg.reg_hints {
                            scratch.val_peer[di] = mask;
                        }
                    }
                    Op::AsmOp { op: aop, args_start, argc, .. } => {
                        let argc = argc as usize;
                        if aop.reg_constraint() == crate::asm_verify::AsmRegConstraint::TiedArg0
                            && argc >= 1
                        {
                            let s = args_start as usize;
                            let tied = func.args[s];
                            for &other in &func.args[s + 1..s + argc] {
                                let oi = other.0 as usize;
                                scratch.val_live[oi].end = scratch.val_live[oi].end.max(dpos + 1);
                            }
                            if cfg.reg_hints {
                                scratch.val_peer[di] = tied;
                            }
                        }
                    }
                    _ => {}
                }
                if cfg.reg_hints {
                    match inst.op {
                        Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. } => {
                            let r = match TargetDesc::reg_class(inst.ty) {
                                Some(RegClass::Gp) => PReg(target.gp_ret),
                                Some(RegClass::Fp) => PReg(target.fp_ret),
                                None => PReg::NONE,
                            };
                            scratch.val_hint[di] = r;
                        }
                        Op::CallRet(idx) => {
                            let r = match TargetDesc::reg_class(inst.ty) {
                                Some(RegClass::Gp) => target
                                    .gp_rets
                                    .get(idx as usize)
                                    .copied()
                                    .map_or(PReg::NONE, PReg),
                                Some(RegClass::Fp) => target
                                    .fp_rets
                                    .get(idx as usize)
                                    .copied()
                                    .map_or(PReg::NONE, PReg),
                                None => PReg::NONE,
                            };
                            scratch.val_hint[di] = r;
                        }
                        _ => {}
                    }
                }
            }
            pos += 2;
        }

        let end_pos = pos;
        func.for_each_term_use(b.term, |u| {
            let vl = &mut scratch.val_live[u.0 as usize];
            if end_pos > vl.end {
                vl.end = end_pos;
            }
            if u_loop != 0 {
                let d = vl.def_lpos;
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
                    let cur_ext = vl.ext_block;
                    if cur_ext == u32::MAX || end_li > cur_ext {
                        vl.ext_block = end_li;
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
                        if scratch.val_hint[v.0 as usize] == PReg::NONE {
                            scratch.val_hint[v.0 as usize] =
                                match TargetDesc::reg_class(func.val_ty(v)) {
                                    Some(RegClass::Gp) => {
                                        let r = target
                                            .gp_rets
                                            .get(gp_i)
                                            .copied()
                                            .map_or(PReg::NONE, PReg);
                                        gp_i += 1;
                                        r
                                    }
                                    Some(RegClass::Fp) => {
                                        let r = target
                                            .fp_rets
                                            .get(fp_i)
                                            .copied()
                                            .map_or(PReg::NONE, PReg);
                                        fp_i += 1;
                                        r
                                    }
                                    None => PReg::NONE,
                                };
                        }
                    }
                }
                Term::Br { target: tb, args } => {
                    for (&a, &p) in func.args[args.as_usize()].iter().zip(func.block_params(tb)) {
                        if scratch.val_peer[p.0 as usize] == ValueId::NONE {
                            scratch.val_peer[p.0 as usize] = a;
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
    let ncalls = scratch.call_positions.len();
    let mut call_hint = 0usize;
    scratch.has_gp = false;
    scratch.has_fp = false;
    out.intervals.reserve(scratch.def_order.len());
    for &vi_u32 in &scratch.def_order {
        let vi = vi_u32 as usize;
        let ty = func.value_types[vi];
        if matches!(ty, IrType::V128(_)) {
            out.has_v128 = true;
        }
        if matches!(ty, IrType::V256(_)) {
            out.has_v256 = true;
        }
        let vl = scratch.val_live[vi];
        let start = vl.start;
        let mut end = vl.end;
        if has_loops {
            let eb = vl.ext_block;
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
        } else if ncalls == 1 {
            let cp = scratch.call_positions[0];
            start < cp && end > cp
        } else {
            // `def_order` is strictly monotonic in `start`, so a single forward cursor is O(V + C).
            while call_hint < ncalls && scratch.call_positions[call_hint] <= start {
                call_hint += 1;
            }
            call_hint < ncalls && scratch.call_positions[call_hint] < end
        };
        let is_v256 = matches!(ty, IrType::V256(_));
        let no_callee_save = is_v256
            || (target.arch == TargetArch::AArch64 && matches!(ty, IrType::V128(_)))
            || (has_ctx_switch && cls == RegClass::Fp);
        out.intervals.push(LiveInterval {
            val: ValueId(vi_u32),
            cls,
            start,
            end,
            crosses_call,
            no_callee_save,
            hint: if cfg.reg_hints {
                scratch.val_hint[vi]
            } else {
                PReg::NONE
            },
        });
    }
}

// ---------------------------------------------------------------------------
// Strategy 1: Hinted Linear-Scan Allocator
// ---------------------------------------------------------------------------

fn remat_op_for(func: &IrFunc, v: ValueId) -> Option<RematOp> {
    let ii = *func.val_def.get(v.0 as usize)?;
    if ii == u32::MAX || (ii as usize) >= func.insts.len() {
        return None;
    }
    let inst = func.insts[ii as usize];
    let ty = inst.ty;
    match inst.op {
        Op::ConstInt(c) => Some(RematOp::ConstInt(c)),
        Op::ConstFloat(bits) if matches!(ty, IrType::F32 | IrType::F64) => {
            Some(RematOp::ConstFloat(bits, ty == IrType::F64))
        }
        Op::VSplat(a) if matches!(ty, IrType::V128(_) | IrType::V256(_)) => {
            let si = *func.val_def.get(a.0 as usize)?;
            if si == u32::MAX {
                return None;
            }
            if matches!(func.insts[si as usize].op, Op::ConstInt(0) | Op::ConstFloat(0)) {
                Some(RematOp::VZero)
            } else {
                None
            }
        }
        Op::SlotAddr(s) => Some(RematOp::SlotAddr(s, 0)),
        Op::DataAddr(d) => Some(RematOp::DataAddr(d)),
        Op::Add(a, b) if matches!(ty, IrType::Ptr | IrType::I64) => {
            let ai = *func.val_def.get(a.0 as usize)?;
            let bi = *func.val_def.get(b.0 as usize)?;
            if ai == u32::MAX || bi == u32::MAX {
                return None;
            }
            match (func.insts[ai as usize].op, func.insts[bi as usize].op) {
                (Op::SlotAddr(s), Op::ConstInt(c)) | (Op::ConstInt(c), Op::SlotAddr(s))
                    if c >= 0 && c <= i32::MAX as i64 =>
                {
                    Some(RematOp::SlotAddr(s, c as i32))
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

#[derive(Clone, Copy, Debug)]
struct ParkedReg {
    cls: u8,
    r: u8,
    start: u32,
    end: u32,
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
    precomputed_loops: Option<&LoopForest>,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
) -> Option<(u64, u64)> {
    let nblocks = func.blocks.len();
    let lf = precomputed_loops.unwrap_or(&scratch.loop_forest);
    let num_reach = lf.num_reachable;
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
        let p = lf.layout[li] as usize;
        if lf.block_depth[p] != 0 {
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
        let t_preds = scratch.dom.pred_counts[t];
        if t_preds != 1 || scratch.dom.dom_in[t] == 0 {
            continue;
        }
        let t_li = lf.block_lpos[t] as usize;
        if t_li != li + 1 || t_li >= num_reach {
            continue;
        }
        // Check contiguous RPO span of all blocks dominated by `t`.
        let mut end_li = t_li;
        while end_li < num_reach {
            let bi = lf.layout[end_li] as usize;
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
            let bi = lf.layout[k] as usize;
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
                        let s_li = lf.block_lpos[s] as usize;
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
            let e_preds = scratch.dom.pred_counts[e];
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
                let bi = lf.layout[li] as usize;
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
    let has_loops = lf.loops.len() > 1;
    for li in 0..num_reach {
        let bi = lf.layout[li] as usize;
        let b = &func.blocks[bi];
        let use_mask = scratch.block_arm_mask[li] | scratch.block_live_through_arms[li];
        let arm_mask = scratch.block_arm_mask[li];
        for &inst in &func.insts[b.insts_range()] {
            if inst.is_nop() {
                continue;
            }
            if use_mask != 0 {
                func.for_each_inst_use(inst, |u| {
                    scratch.val_needed_arms[u.0 as usize] |= use_mask;
                });
            }
            if matches!(
                inst.op,
                Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. }
            ) {
                let is_noreturn_trap = matches!(
                    inst.op,
                    Op::CallRuntime {
                        func: crate::runtime::RuntimeFn::TrapBounds
                            | crate::runtime::RuntimeFn::TrapBoundsAt
                            | crate::runtime::RuntimeFn::TrapBoundsLoc
                            | crate::runtime::RuntimeFn::TrapContractLoc
                            | crate::runtime::RuntimeFn::TrapDivZero
                            | crate::runtime::RuntimeFn::TrapOverflow
                            | crate::runtime::RuntimeFn::TrapUtf8
                            | crate::runtime::RuntimeFn::TrapUtf8Loc,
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
            let eb = scratch.val_live[vi].ext_block;
            if eb != u32::MAX && (eb as usize) < num_reach {
                scratch.val_needed_arms[vi] |=
                    scratch.block_arm_mask[eb as usize] | scratch.block_live_through_arms[eb as usize];
            }
        }
    }

    // Verify no interval starting inside arm `a` extends past `arm.end_pos` in O(V + narms)
    // using a monotonic active-arm sweep (both `out.intervals` and `arms` are sorted by `start_pos`).
    let mut valid_mask: u64 = if narms == 64 {
        u64::MAX
    } else {
        (1u64 << narms) - 1
    };
    {
        let mut next_arm = 0usize;
        let mut open_mask = 0u64;
        for iv in &out.intervals {
            while next_arm < narms && arms[next_arm].start_pos <= iv.start {
                if arms[next_arm].end_pos > iv.start {
                    open_mask |= 1u64 << next_arm;
                }
                next_arm += 1;
            }
            let mut m = open_mask & valid_mask;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                m &= m - 1;
                if arms[a].end_pos <= iv.start {
                    open_mask &= !(1u64 << a);
                } else if iv.end > arms[a].end_pos {
                    valid_mask &= !(1u64 << a);
                    open_mask &= !(1u64 << a);
                }
            }
        }
    }
    if valid_mask == 0 {
        return None;
    }

    // 4. Snapshot previous allocation into reusable scratch buffers so we can revert cleanly.
    let old_spills = out.num_spills;
    let old_spill_cost: u64 = out
        .intervals
        .iter()
        .filter(|iv| matches!(out.locs[iv.val.0 as usize], Loc::Spill(_)))
        .map(|iv| (scratch.val_live[iv.val.0 as usize].weight as u64).max(1))
        .sum();
    scratch.ba_old_locs.clear();
    scratch.ba_old_locs.extend_from_slice(&out.locs);
    scratch.ba_old_remats.clear();
    scratch.ba_old_remats.extend_from_slice(&out.remats);
    scratch.ba_old_crosses.clear();
    for iv in &out.intervals {
        scratch.ba_old_crosses.push(iv.crosses_call);
    }

    // Recompute `crosses_call` excluding calls inside arms where the value is dead.
    // Sweeps `first_after` and `call_cursor` monotonically in O(V + narms + ncalls).
    let ncalls = scratch.call_positions.len();
    if ncalls > 0 && scratch.call_arm_mask.len() == ncalls {
        let mut first_after = 0usize;
        let mut after_mask = valid_mask;
        let mut call_cursor = 0usize;
        for iv in &mut out.intervals {
            if !iv.crosses_call {
                continue;
            }
            while first_after < narms && arms[first_after].start_pos <= iv.start {
                after_mask &= !(1u64 << first_after);
                first_after += 1;
            }
            if first_after >= narms || iv.end <= arms[first_after].start_pos {
                continue;
            }
            let vi = iv.val.0 as usize;
            let needed = scratch.val_needed_arms[vi];
            let mut dead_arms = after_mask & !needed;
            if dead_arms == 0 {
                continue;
            }
            // Clear arms starting at or after `iv.end` (early exit since `arms` is sorted).
            let mut m = dead_arms;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                if arms[a].start_pos >= iv.end {
                    dead_arms &= !m;
                    break;
                }
                m &= m - 1;
            }
            if dead_arms == 0 {
                continue;
            }
            while call_cursor < ncalls && scratch.call_positions[call_cursor] <= iv.start {
                call_cursor += 1;
            }
            let mut still_crosses = false;
            for ci in call_cursor..ncalls {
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

    let (gp_m, fp_m) =
        run_linear_scan(func, target, cfg, scratch, out, &active_arm_list[..active_narms]);
    let new_spill_cost: u64 = out
        .intervals
        .iter()
        .filter(|iv| matches!(out.locs[iv.val.0 as usize], Loc::Spill(_)))
        .map(|iv| (scratch.val_live[iv.val.0 as usize].weight as u64).max(1))
        .sum();
    if new_spill_cost < old_spill_cost
        || (new_spill_cost == old_spill_cost && out.num_spills < old_spills)
    {
        Some((gp_m, fp_m))
    } else {
        // Revert cleanly so we never regress (zero heap allocs).
        std::mem::swap(&mut out.locs, &mut scratch.ba_old_locs);
        std::mem::swap(&mut out.remats, &mut scratch.ba_old_remats);
        out.num_spills = old_spills;
        for (iv, &old_cc) in out.intervals.iter_mut().zip(&scratch.ba_old_crosses) {
            iv.crosses_call = old_cc;
        }
        #[cfg(any(debug_assertions, test))]
        scratch.parked_ok.clear();
        None
    }
}

struct LinearScanClassState {
    caller_mask: u64,
    callee_mask: u64,
    sw_entry_arg_mask: u64,
    used_mask: u64,
    ever_used: u64,
    min_active_end: u32,
    reg_start: [u32; 32],
    reg_end: [u32; 32],
    reg_val: [ValueId; 32],
}

impl LinearScanClassState {
    fn new(caller_mask: u64, callee_mask: u64, sw_entry_arg_mask: u64) -> Self {
        Self {
            caller_mask,
            callee_mask,
            sw_entry_arg_mask,
            used_mask: 0,
            ever_used: 0,
            min_active_end: u32::MAX,
            reg_start: [0u32; 32],
            reg_end: [0u32; 32],
            reg_val: [ValueId::NONE; 32],
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn alloc_arm64_ldn_group(
    func: &IrFunc,
    cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
    st: &mut LinearScanClassState,
    idx: usize,
    iv: LiveInterval,
    count: u8,
) {
    let group_mask = (1u64 << count) - 1;
    let all_mask = st.caller_mask | st.callee_mask;
    let avail = all_mask & !st.used_mask;
    let hi_end = 32u8.saturating_sub(count);
    let lo_end = 16u8.saturating_sub(count);

    let mut lane_end = [iv.start + 1; 4];
    for next_iv in &out.intervals[idx + 1..] {
        if next_iv.start > iv.end + 1 {
            break;
        }
        let ndi = func.val_def.get(next_iv.val.0 as usize).copied().unwrap_or(u32::MAX);
        if ndi != u32::MAX && (ndi as usize) < func.insts.len() {
            if let Op::Arm64LdNLane { ld, lane } = func.insts[ndi as usize].op {
                if ld == iv.val && (lane as usize) < count as usize {
                    if next_iv.start > lane_end[lane as usize] {
                        lane_end[lane as usize] = next_iv.start;
                    }
                }
            }
        }
    }

    let mut base_r = u8::MAX;
    for r in (18u8..=hi_end).chain(0u8..=lo_end) {
        if ((avail >> r) & group_mask) == group_mask {
            base_r = r;
            break;
        }
    }

    if base_r == u8::MAX {
        let mut best_cost = u64::MAX;
        let mut best_occ = u8::MAX;
        for r in (18u8..=hi_end).chain(0u8..=lo_end) {
            if ((all_mask >> r) & group_mask) != group_mask {
                continue;
            }
            let mut ok = true;
            let mut occ = 0u8;
            let mut cost = 0u64;
            for k in 0..count as usize {
                let rk = r as usize + k;
                if (st.used_mask & (1u64 << rk)) != 0 {
                    let ev = st.reg_val[rk];
                    if ev == ValueId::NONE {
                        ok = false;
                        break;
                    }
                    let edi = func.val_def.get(ev.0 as usize).copied().unwrap_or(u32::MAX);
                    if edi != u32::MAX
                        && (edi as usize) < func.insts.len()
                        && matches!(func.insts[edi as usize].op, Op::Arm64LdN { .. })
                    {
                        ok = false;
                        break;
                    }
                    occ += 1;
                    if !(cfg.reg_hints
                        && out.remats.len() < u16::MAX as usize
                        && remat_op_for(func, ev).is_some())
                    {
                        let rlen =
                            (st.reg_end[rk].saturating_sub(st.reg_start[rk])).max(1) as u64;
                        let rd = (scratch.val_live[ev.0 as usize].weight as u64 * 1024)
                            / rlen;
                        cost = cost.saturating_add(rd.max(1));
                    }
                }
            }
            if ok && (cost < best_cost || (cost == best_cost && occ < best_occ)) {
                best_cost = cost;
                best_occ = occ;
                base_r = r;
            }
        }
        debug_assert!(base_r != u8::MAX, "no evictable Arm64LdN register window");
        for k in 0..count as usize {
            let rk = base_r as usize + k;
            if (st.used_mask & (1u64 << rk)) != 0 {
                let ev = st.reg_val[rk];
                let es = st.reg_start[rk];
                let ee = st.reg_end[rk];
                if cfg.reg_hints && out.remats.len() < u16::MAX as usize {
                    if let Some(rop) = remat_op_for(func, ev) {
                        let ridx = out.remats.len() as u16;
                        out.remats.push(rop);
                        out.locs[ev.0 as usize] = Loc::Remat(ridx);
                        continue;
                    }
                }
                let mut slot = u16::MAX;
                for (si, se) in scratch.spill_ends.iter_mut().enumerate() {
                    if *se <= es {
                        *se = ee;
                        slot = si as u16;
                        break;
                    }
                }
                if slot == u16::MAX {
                    slot = scratch.spill_ends.len() as u16;
                    scratch.spill_ends.push(ee);
                    out.num_spills = scratch.spill_ends.len() as u16;
                }
                out.locs[ev.0 as usize] = Loc::Spill(slot);
            }
        }
    }

    let r = base_r as usize;
    let mask = group_mask << r;
    st.used_mask |= mask;
    st.ever_used |= mask;
    out.locs[iv.val.0 as usize] = Loc::Reg(PReg(base_r));
    st.reg_start[r] = iv.start;
    st.reg_end[r] = iv.end;
    st.reg_val[r] = iv.val;
    for k in 1..count as usize {
        let rk = r + k;
        st.reg_start[rk] = iv.start;
        st.reg_end[rk] = lane_end[k];
        st.reg_val[rk] = ValueId::NONE;
    }
    let mut nm = st.used_mask;
    let mut next_min = u32::MAX;
    while nm != 0 {
        let ar = nm.trailing_zeros() as usize;
        nm &= nm - 1;
        if st.reg_end[ar] < next_min {
            next_min = st.reg_end[ar];
        }
    }
    st.min_active_end = next_min;
}

fn run_linear_scan(
    func: &IrFunc,
    target: &TargetDesc,
    cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
    branch_arms: &[BranchArm],
) -> (u64, u64) {
    if !scratch.has_gp && !scratch.has_fp {
        return (0, 0);
    }
    // `compute_liveness` emits intervals in RPO `def_order`, so `start` is already sorted.
    debug_assert!(out.intervals.windows(2).all(|w| w[0].start <= w[1].start));

    // Avoid clobbering incoming ABI arg regs with `bb0` fast-exit temporaries so shrink-wrapping triggers!
    let (bb0_end, sw_gp_mask, sw_fp_mask) = if cfg.shrink_wrap
        && func.blocks.len() >= 3
        && !scratch.block_end.is_empty()
        && matches!(func.blocks[0].term, Term::BrIf { .. })
        && func.call_conv != CallConv::ExternCSretX8
    {
        let mut gp_m = 0u64;
        let mut fp_m = 0u64;
        let mut gp_i = 0usize;
        let mut fp_i = 0usize;
        let mut pos = 0usize;
        for &pv in &func.block_params[func.blocks[0].params_range()] {
            match TargetDesc::reg_class(func.val_ty(pv)) {
                Some(RegClass::Gp) => {
                    let idx = if target.abi_is_win64 { pos } else { gp_i };
                    if let Some(&r) = target.gp_args.get(idx) {
                        gp_m |= 1u64 << r;
                    }
                    gp_i += 1;
                    pos += 1;
                }
                Some(RegClass::Fp) => {
                    let idx = if target.abi_is_win64 { pos } else { fp_i };
                    if let Some(&r) = target.fp_args.get(idx) {
                        fp_m |= 1u64 << r;
                    }
                    fp_i += 1;
                    pos += 1;
                }
                None => {}
            }
        }
        (scratch.block_end[0], gp_m, fp_m)
    } else {
        (0, 0, 0)
    };

    let extra_gp = if scratch.has_sysv_call { (1u64 << 6) | (1u64 << 7) } else { 0 };
    let extra_fp = if scratch.has_sysv_call { target.fp_callee_mask } else { 0 };
    let mut states = [
        LinearScanClassState::new(target.gp_caller_mask | extra_gp, target.gp_callee_mask & !extra_gp, sw_gp_mask),
        LinearScanClassState::new(target.fp_caller_mask | extra_fp, target.fp_callee_mask & !extra_fp, sw_fp_mask),
    ];
    scratch.spill_ends.clear();
    scratch.ba_arm_stack.clear();
    scratch.ba_parked.clear();
    let mut next_arm = 0usize;
    let has_arms = !branch_arms.is_empty();
    let has_arm64_ld4 = scratch.has_arm64_ld4;

    for idx in 0..out.intervals.len() {
        let iv = out.intervals[idx];
        let ci = match iv.cls {
            RegClass::Gp => 0usize,
            RegClass::Fp => 1usize,
        };

        // Pop finished sibling arms and restore any outer registers parked on entry.
        if has_arms {
            while let Some(&(a_end, parked_base)) = scratch.ba_arm_stack.last() {
                if a_end > iv.start {
                    break;
                }
                scratch.ba_arm_stack.pop();
                for st in &mut states {
                    let mut m = st.used_mask;
                    while m != 0 {
                        let r = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if st.reg_end[r] <= a_end {
                            st.used_mask &= !(1u64 << r);
                        }
                    }
                }
                let base = parked_base as usize;
                for &p in &scratch.ba_parked[base..] {
                    let st = &mut states[p.cls as usize];
                    let r = p.r as usize;
                    st.used_mask |= 1u64 << r;
                    st.reg_start[r] = p.start;
                    st.reg_end[r] = p.end;
                    st.reg_val[r] = p.val;
                }
                scratch.ba_parked.truncate(base);
                for st in &mut states {
                    let mut nm = st.used_mask;
                    let mut next_min = u32::MAX;
                    while nm != 0 {
                        let r = nm.trailing_zeros() as usize;
                        nm &= nm - 1;
                        if st.reg_end[r] < next_min {
                            next_min = st.reg_end[r];
                        }
                    }
                    st.min_active_end = next_min;
                }
            }
        }

        // Expire active registers ending at or before `iv.start` for current class.
        {
            let st = &mut states[ci];
            if iv.start >= st.min_active_end {
                let mut m = st.used_mask;
                let mut next_min = u32::MAX;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let aend = st.reg_end[r];
                    if aend <= iv.start {
                        st.used_mask &= !(1u64 << r);
                    } else if aend < next_min {
                        next_min = aend;
                    }
                }
                st.min_active_end = next_min;
            }
        }

        // Enter any sibling arms starting at or before `iv.start` and park dead outer regs.
        if has_arms {
            while next_arm < branch_arms.len() && branch_arms[next_arm].start_pos <= iv.start {
                let arm = branch_arms[next_arm];
                next_arm += 1;
                if arm.end_pos <= iv.start {
                    continue;
                }
                // Free expired regs in both classes before deciding what to park.
                for st in &mut states {
                    if iv.start >= st.min_active_end {
                        let mut m = st.used_mask;
                        let mut next_min = u32::MAX;
                        while m != 0 {
                            let r = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let aend = st.reg_end[r];
                            if aend <= iv.start {
                                st.used_mask &= !(1u64 << r);
                            } else if aend < next_min {
                                next_min = aend;
                            }
                        }
                        st.min_active_end = next_min;
                    }
                }
                let arm_bit = 1u64 << arm.root;
                let parked_base = scratch.ba_parked.len() as u32;
                for (sci, st) in states.iter_mut().enumerate() {
                    let mut m = st.used_mask;
                    let mut any_parked = false;
                    while m != 0 {
                        let r = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let v = st.reg_val[r];
                        if v == ValueId::NONE {
                            continue;
                        }
                        if has_arm64_ld4 && sci == 1 {
                            let di = func.val_def.get(v.0 as usize).copied().unwrap_or(u32::MAX);
                            if di != u32::MAX
                                && (di as usize) < func.insts.len()
                                && matches!(func.insts[di as usize].op, Op::Arm64LdN { .. })
                            {
                                continue;
                            }
                        }
                        if st.reg_start[r] < arm.start_pos
                            && (scratch.val_needed_arms[v.0 as usize] & arm_bit) == 0
                        {
                            scratch.ba_parked.push(ParkedReg {
                                cls: sci as u8,
                                r: r as u8,
                                start: st.reg_start[r],
                                end: st.reg_end[r],
                                val: v,
                            });
                            st.used_mask &= !(1u64 << r);
                            any_parked = true;
                            #[cfg(any(debug_assertions, test))]
                            scratch.parked_ok.push((v, arm.start_pos, arm.end_pos));
                        }
                    }
                    if any_parked {
                        let mut nm = st.used_mask;
                        let mut next_min = u32::MAX;
                        while nm != 0 {
                            let r = nm.trailing_zeros() as usize;
                            nm &= nm - 1;
                            if st.reg_end[r] < next_min {
                                next_min = st.reg_end[r];
                            }
                        }
                        st.min_active_end = next_min;
                    }
                }
                scratch.ba_arm_stack.push((arm.end_pos, parked_base));
            }
        }

        // Windows x64: upper 128 bits of YMM6..YMM15 are volatile across calls.
        // AArch64 (AAPCS64): upper 64 bits of Q8..Q15 (V8..V15) are volatile across calls.
        if iv.crosses_call && iv.no_callee_save {
            let mut slot = u16::MAX;
            for (si, se) in scratch.spill_ends.iter_mut().enumerate() {
                if *se <= iv.start {
                    *se = iv.end;
                    slot = si as u16;
                    break;
                }
            }
            if slot == u16::MAX {
                slot = scratch.spill_ends.len() as u16;
                scratch.spill_ends.push(iv.end);
                out.num_spills = scratch.spill_ends.len() as u16;
            }
            out.locs[iv.val.0 as usize] = Loc::Spill(slot);
            continue;
        }

        let st = &mut states[ci];
        let peer_hint = if cfg.reg_hints {
            let pv = scratch.val_peer[iv.val.0 as usize];
            if pv != ValueId::NONE {
                match out.locs[pv.0 as usize] {
                    Loc::Reg(r) => r,
                    _ => PReg::NONE,
                }
            } else {
                PReg::NONE
            }
        } else {
            PReg::NONE
        };
        let pref_caller_mask = if st.sw_entry_arg_mask != 0
            && !iv.crosses_call
            && iv.start > 0
            && iv.start <= bb0_end
            && ((st.caller_mask & !st.sw_entry_arg_mask) & !st.used_mask) != 0
        {
            st.caller_mask & !st.sw_entry_arg_mask
        } else {
            st.caller_mask
        };

        let mut ldn_count: u8 = 0;
        let mut ldn_lane_hint = PReg::NONE;
        if ci == 1 && has_arm64_ld4 {
            let di = func.val_def.get(iv.val.0 as usize).copied().unwrap_or(u32::MAX);
            if di != u32::MAX && (di as usize) < func.insts.len() {
                match func.insts[di as usize].op {
                    Op::Arm64LdN { count, .. } if (2..=4).contains(&count) => {
                        ldn_count = count;
                    }
                    Op::Arm64LdNLane { ld, lane } => {
                        if let Loc::Reg(PReg(base)) = out.locs[ld.0 as usize] {
                            ldn_lane_hint = PReg(base + lane);
                        }
                    }
                    _ => {}
                }
            }
        }
        if ldn_count != 0 {
            alloc_arm64_ldn_group(func, cfg, scratch, out, st, idx, iv, ldn_count);
            continue;
        }
        let hint = if ldn_lane_hint != PReg::NONE {
            ldn_lane_hint
        } else if iv.hint != PReg::NONE {
            iv.hint
        } else {
            peer_hint
        };
        let chosen = pick_free_reg(
            st.used_mask,
            iv.crosses_call,
            hint,
            pref_caller_mask,
            st.callee_mask,
        );

        if let Some(reg) = chosen {
            let r = reg.0 as usize;
            let bit = 1u64 << r;
            st.used_mask |= bit;
            st.ever_used |= bit;
            out.locs[iv.val.0 as usize] = Loc::Reg(reg);
            st.reg_start[r] = iv.start;
            st.reg_end[r] = iv.end;
            st.reg_val[r] = iv.val;
            if iv.end < st.min_active_end {
                st.min_active_end = iv.end;
            }
        } else {
            // First prefer evicting any rematerializable candidate (constants/SlotAddr/DataAddr)
            // before ever spilling a real variable to the stack. Zero cost on non-spilling fns.
            let elig_mask = if iv.crosses_call {
                st.used_mask & st.callee_mask
            } else {
                st.used_mask
            };
            let iv_len = (iv.end.saturating_sub(iv.start)).max(1) as u64;
            let iv_d = (scratch.val_live[iv.val.0 as usize].weight as u64 * 1024) / iv_len;
            if cfg.reg_hints && out.remats.len() < u16::MAX as usize {
                let iv_rop = remat_op_for(func, iv.val);
                let mut remat_r = usize::MAX;
                let mut remat_op = iv_rop;
                let mut remat_d = if iv_rop.is_some() { iv_d } else { u64::MAX };
                let mut remat_end = if iv_rop.is_some() { iv.end } else { 0 };
                let mut rm = elig_mask;
                while rm != 0 {
                    let r = rm.trailing_zeros() as usize;
                    rm &= rm - 1;
                    let rv = st.reg_val[r];
                    if rv == ValueId::NONE {
                        continue;
                    }
                    if let Some(rop) = remat_op_for(func, rv) {
                        let rlen = (st.reg_end[r].saturating_sub(st.reg_start[r])).max(1) as u64;
                        let rd = (scratch.val_live[rv.0 as usize].weight as u64 * 1024) / rlen;
                        if remat_op.is_none()
                            || rd < remat_d
                            || (rd == remat_d && st.reg_end[r] > remat_end)
                        {
                            remat_r = r;
                            remat_op = Some(rop);
                            remat_d = rd;
                            remat_end = st.reg_end[r];
                        }
                    }
                }
                if let Some(rop) = remat_op {
                    let ridx = out.remats.len() as u16;
                    out.remats.push(rop);
                    if remat_r != usize::MAX {
                        let ev = st.reg_val[remat_r];
                        st.reg_start[remat_r] = iv.start;
                        st.reg_end[remat_r] = iv.end;
                        st.reg_val[remat_r] = iv.val;
                        out.locs[iv.val.0 as usize] = Loc::Reg(PReg(remat_r as u8));
                        out.locs[ev.0 as usize] = Loc::Remat(ridx);
                        if iv.end < st.min_active_end {
                            st.min_active_end = iv.end;
                        }
                    } else {
                        out.locs[iv.val.0 as usize] = Loc::Remat(ridx);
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
                let rv = st.reg_val[r];
                if rv == ValueId::NONE {
                    continue;
                }
                if has_arm64_ld4 && ci == 1 {
                    let rdi = func.val_def.get(rv.0 as usize).copied().unwrap_or(u32::MAX);
                    if rdi != u32::MAX
                        && (rdi as usize) < func.insts.len()
                        && matches!(func.insts[rdi as usize].op, Op::Arm64LdN { .. })
                    {
                        continue;
                    }
                }
                let rlen = (st.reg_end[r].saturating_sub(st.reg_start[r])).max(1) as u64;
                let rd = (scratch.val_live[rv.0 as usize].weight as u64 * 1024) / rlen;
                if rd < best_d || (rd == best_d && st.reg_end[r] > best_end) {
                    best_d = rd;
                    best_end = st.reg_end[r];
                    best_r = r;
                }
            }
            let (spill_val, sp_start, sp_end) = if best_r != usize::MAX {
                let ev = st.reg_val[best_r];
                let es = st.reg_start[best_r];
                let ee = st.reg_end[best_r];
                st.reg_start[best_r] = iv.start;
                st.reg_end[best_r] = iv.end;
                st.reg_val[best_r] = iv.val;
                out.locs[iv.val.0 as usize] = Loc::Reg(PReg(best_r as u8));
                if iv.end < st.min_active_end {
                    st.min_active_end = iv.end;
                }
                (ev, es, ee)
            } else {
                (iv.val, iv.start, iv.end)
            };
            let mut slot = u16::MAX;
            for (si, se) in scratch.spill_ends.iter_mut().enumerate() {
                if *se <= sp_start {
                    *se = sp_end;
                    slot = si as u16;
                    break;
                }
            }
            if slot == u16::MAX {
                slot = scratch.spill_ends.len() as u16;
                scratch.spill_ends.push(sp_end);
                out.num_spills = scratch.spill_ends.len() as u16;
            }
            out.locs[spill_val.0 as usize] = Loc::Spill(slot);
        }
    }
    (states[0].ever_used, states[1].ever_used)
}

// ---------------------------------------------------------------------------
// Strategy 2: Hinted Reverse-Sweep Allocator (Backward Liveness Scan)
// ---------------------------------------------------------------------------

struct ReverseSweepClassState {
    caller_mask: u64,
    callee_mask: u64,
    used_mask: u64,
    ever_used: u64,
    max_active_start: u32,
    reg_start: [u32; 32],
    reg_val: [ValueId; 32],
}

impl ReverseSweepClassState {
    fn new(caller_mask: u64, callee_mask: u64) -> Self {
        Self {
            caller_mask,
            callee_mask,
            used_mask: 0,
            ever_used: 0,
            max_active_start: 0,
            reg_start: [0u32; 32],
            reg_val: [ValueId::NONE; 32],
        }
    }
}

fn run_reverse_sweep(
    func: &IrFunc,
    target: &TargetDesc,
    cfg: &OptConfig,
    scratch: &mut RegAllocScratch,
    out: &mut RegAllocation,
) -> (u64, u64) {
    if !scratch.has_gp && !scratch.has_fp {
        return (0, 0);
    }
    // Sweep backward from highest `end` to lowest `end`.
    out.intervals
        .sort_unstable_by(|a, b| b.end.cmp(&a.end).then(b.start.cmp(&a.start)));

    let extra_gp = if scratch.has_sysv_call { (1u64 << 6) | (1u64 << 7) } else { 0 };
    let extra_fp = if scratch.has_sysv_call { target.fp_callee_mask } else { 0 };
    let mut states = [
        ReverseSweepClassState::new(target.gp_caller_mask | extra_gp, target.gp_callee_mask & !extra_gp),
        ReverseSweepClassState::new(target.fp_caller_mask | extra_fp, target.fp_callee_mask & !extra_fp),
    ];
    let has_arm64_ld4 = scratch.has_arm64_ld4;

    for idx in 0..out.intervals.len() {
        let iv = out.intervals[idx];
        let ci = match iv.cls {
            RegClass::Gp => 0usize,
            RegClass::Fp => 1usize,
        };
        let st = &mut states[ci];

        // Expire intervals whose `start >= iv.end` (defined after `iv` dies).
        if st.max_active_start >= iv.end {
            let mut m = st.used_mask;
            let mut next_max = 0u32;
            while m != 0 {
                let r = m.trailing_zeros() as usize;
                m &= m - 1;
                let astart = st.reg_start[r];
                if astart >= iv.end {
                    st.used_mask &= !(1u64 << r);
                } else if astart > next_max {
                    next_max = astart;
                }
            }
            st.max_active_start = next_max;
        }

        if iv.crosses_call && iv.no_callee_save {
            let slot = out.num_spills;
            out.num_spills += 1;
            out.locs[iv.val.0 as usize] = Loc::Spill(slot);
            continue;
        }
        if ci == 1 && has_arm64_ld4 {
            let di = func.val_def.get(iv.val.0 as usize).copied().unwrap_or(u32::MAX);
            if di != u32::MAX
                && (di as usize) < func.insts.len()
                && let Op::Arm64LdN { count, .. } = func.insts[di as usize].op
                && (2..=4).contains(&count)
            {
                let group_mask = (1u64 << count) - 1;
                let all_mask = st.caller_mask | st.callee_mask;
                let avail = all_mask & !st.used_mask;
                let hi_end = 32u8.saturating_sub(count);
                let lo_end = 16u8.saturating_sub(count);
                let mut base_r = u8::MAX;
                for r in (18u8..=hi_end).chain(0u8..=lo_end) {
                    if ((avail >> r) & group_mask) == group_mask {
                        base_r = r;
                        break;
                    }
                }
                if base_r == u8::MAX {
                    let mut best_occ = u8::MAX;
                    let mut best_start_sum = u64::MAX;
                    for r in (18u8..=hi_end).chain(0u8..=lo_end) {
                        if ((all_mask >> r) & group_mask) != group_mask {
                            continue;
                        }
                        let mut ok = true;
                        let mut occ = 0u8;
                        let mut start_sum = 0u64;
                        for k in 0..count as usize {
                            let rk = r as usize + k;
                            if (st.used_mask & (1u64 << rk)) != 0 {
                                let ev = st.reg_val[rk];
                                if ev == ValueId::NONE {
                                    ok = false;
                                    break;
                                }
                                let edi =
                                    func.val_def.get(ev.0 as usize).copied().unwrap_or(u32::MAX);
                                if edi != u32::MAX
                                    && (edi as usize) < func.insts.len()
                                    && matches!(func.insts[edi as usize].op, Op::Arm64LdN { .. })
                                {
                                    ok = false;
                                    break;
                                }
                                occ += 1;
                                start_sum += st.reg_start[rk] as u64;
                            }
                        }
                        if ok
                            && (occ < best_occ || (occ == best_occ && start_sum < best_start_sum))
                        {
                            best_occ = occ;
                            best_start_sum = start_sum;
                            base_r = r;
                        }
                    }
                    debug_assert!(base_r != u8::MAX, "no evictable Arm64LdN register window");
                    for k in 0..count as usize {
                        let rk = base_r as usize + k;
                        if (st.used_mask & (1u64 << rk)) != 0 {
                            let ev = st.reg_val[rk];
                            if cfg.reg_hints && out.remats.len() < u16::MAX as usize {
                                if let Some(rop) = remat_op_for(func, ev) {
                                    let ridx = out.remats.len() as u16;
                                    out.remats.push(rop);
                                    out.locs[ev.0 as usize] = Loc::Remat(ridx);
                                    continue;
                                }
                            }
                            let slot = out.num_spills;
                            out.num_spills += 1;
                            out.locs[ev.0 as usize] = Loc::Spill(slot);
                        }
                    }
                }
                let r = base_r as usize;
                let mask = group_mask << r;
                st.used_mask |= mask;
                st.ever_used |= mask;
                out.locs[iv.val.0 as usize] = Loc::Reg(PReg(base_r));
                st.reg_start[r] = iv.start;
                st.reg_val[r] = iv.val;
                for k in 1..count as usize {
                    let rk = r + k;
                    st.reg_start[rk] = iv.start;
                    st.reg_val[rk] = ValueId::NONE;
                }
                let mut nm = st.used_mask;
                let mut next_max = 0u32;
                while nm != 0 {
                    let ar = nm.trailing_zeros() as usize;
                    nm &= nm - 1;
                    if st.reg_start[ar] > next_max {
                        next_max = st.reg_start[ar];
                    }
                }
                st.max_active_start = next_max;
                continue;
            }
        }
        if let Some(reg) = pick_free_reg(
            st.used_mask,
            iv.crosses_call,
            iv.hint,
            st.caller_mask,
            st.callee_mask,
        ) {
            let r = reg.0 as usize;
            let bit = 1u64 << r;
            st.used_mask |= bit;
            st.ever_used |= bit;
            st.reg_start[r] = iv.start;
            st.reg_val[r] = iv.val;
            if iv.start > st.max_active_start {
                st.max_active_start = iv.start;
            }
            out.locs[iv.val.0 as usize] = Loc::Reg(reg);
        } else {
            // Spill whichever interval starts earliest (longest remaining backward span).
            let elig_mask = if iv.crosses_call {
                st.used_mask & st.callee_mask
            } else {
                st.used_mask
            };
            let mut m = elig_mask;
            let mut best_r = usize::MAX;
            let mut best_start = iv.start;
            while m != 0 {
                let r = m.trailing_zeros() as usize;
                m &= m - 1;
                let rv = st.reg_val[r];
                if rv == ValueId::NONE {
                    continue;
                }
                if has_arm64_ld4 && ci == 1 {
                    let rdi = func.val_def.get(rv.0 as usize).copied().unwrap_or(u32::MAX);
                    if rdi != u32::MAX
                        && (rdi as usize) < func.insts.len()
                        && matches!(func.insts[rdi as usize].op, Op::Arm64LdN { .. })
                    {
                        continue;
                    }
                }
                if st.reg_start[r] < best_start {
                    best_start = st.reg_start[r];
                    best_r = r;
                }
            }
            let spill_val = if best_r != usize::MAX {
                let aval = st.reg_val[best_r];
                st.reg_start[best_r] = iv.start;
                st.reg_val[best_r] = iv.val;
                if iv.start > st.max_active_start {
                    st.max_active_start = iv.start;
                }
                out.locs[iv.val.0 as usize] = Loc::Reg(PReg(best_r as u8));
                aval
            } else {
                iv.val
            };
            if cfg.reg_hints && out.remats.len() < u16::MAX as usize {
                if let Some(rop) = remat_op_for(func, spill_val) {
                    let ridx = out.remats.len() as u16;
                    out.remats.push(rop);
                    out.locs[spill_val.0 as usize] = Loc::Remat(ridx);
                    continue;
                }
            }
            let slot = out.num_spills;
            out.num_spills += 1;
            out.locs[spill_val.0 as usize] = Loc::Spill(slot);
        }
    }
    (states[0].ever_used, states[1].ever_used)
}

#[inline]
fn pick_free_reg(
    used_mask: u64,
    crosses_call: bool,
    hint: PReg,
    caller_mask: u64,
    callee_mask: u64,
) -> Option<PReg> {
    if hint != PReg::NONE {
        let bit = 1u64 << hint.0;
        let allowed_mask = if crosses_call {
            callee_mask
        } else {
            caller_mask | callee_mask
        };
        if (allowed_mask & bit) != 0 && (used_mask & bit) == 0 {
            return Some(hint);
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
    verify_regalloc_with(func, target, alloc, &[], false)
}

fn verify_regalloc_with(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    parked_ok: &[(ValueId, u32, u32)],
    has_sysv_call: bool,
) -> Result<(), String> {
    let all_fp_mask = target.fp_caller_mask | target.fp_callee_mask;
    for iv in &alloc.intervals {
        let loc = alloc.loc(iv.val);
        let ldn_count = if iv.cls == RegClass::Fp {
            let di = func.val_def.get(iv.val.0 as usize).copied().unwrap_or(u32::MAX);
            if di != u32::MAX
                && (di as usize) < func.insts.len()
                && let Op::Arm64LdN { count, .. } = func.insts[di as usize].op
                && (2..=4).contains(&count)
            {
                count
            } else {
                0
            }
        } else {
            0
        };
        match loc {
            Loc::None => return Err(format!("live value v{} has Loc::None", iv.val.0)),
            Loc::Reg(r) => {
                let sysv_clobbered = has_sysv_call
                    && match iv.cls {
                        RegClass::Gp => r.0 == 6 || r.0 == 7,
                        RegClass::Fp => true,
                    };
                if iv.crosses_call
                    && (target.is_caller_saved(iv.cls, r) || sysv_clobbered || iv.no_callee_save)
                {
                    return Err(format!(
                        "v{} crosses call but is assigned non-preserved reg {:?}",
                        iv.val.0, r
                    ));
                }
                if ldn_count != 0 {
                    let gmask = (1u64 << ldn_count) - 1;
                    if (r.0 as u32) + (ldn_count as u32) > 32
                        || ((all_fp_mask >> r.0) & gmask) != gmask
                    {
                        return Err(format!(
                            "Arm64LdN v{} reg group {:?}..+{ldn_count} outside allocatable FP regs",
                            iv.val.0, r
                        ));
                    }
                }
            }
            Loc::Spill(s) => {
                if ldn_count != 0 && !iv.crosses_call {
                    return Err(format!("Arm64LdN v{} must not be spilled", iv.val.0));
                }
                if s >= alloc.num_spills {
                    return Err(format!("v{} spill slot {s} >= num_spills", iv.val.0));
                }
            }
            Loc::Remat(idx) => {
                if ldn_count != 0 {
                    return Err(format!("Arm64LdN v{} must not be remat", iv.val.0));
                }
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

    // O(N) active-register sweep for non-overlap (sorts indices only when not already by `start`).
    let already_sorted = alloc.intervals.windows(2).all(|w| w[0].start <= w[1].start);
    let mut order: Vec<usize> = Vec::new();
    if !already_sorted {
        order.extend(0..alloc.intervals.len());
        order.sort_unstable_by_key(|&i| alloc.intervals[i].start);
    }

    if parked_ok.is_empty() {
        let mut last_end = [[0u32; 32]; 2];
        let mut last_val = [[(ValueId::NONE, 0u32); 32]; 2];
        for step in 0..alloc.intervals.len() {
            let iv = alloc.intervals[if already_sorted { step } else { order[step] }];
            let Loc::Reg(r) = alloc.loc(iv.val) else {
                continue;
            };
            let ci = match iv.cls {
                RegClass::Gp => 0usize,
                RegClass::Fp => 1usize,
            };
            let ri = r.0 as usize;
            if iv.start < last_end[ci][ri] {
                let (pv, pstart) = last_val[ci][ri];
                return Err(format!(
                    "register overlap on {:?} {:?}: v{} [{}..{}] vs v{} [{}..{}]",
                    iv.cls, r, pv.0, pstart, last_end[ci][ri], iv.val.0, iv.start, iv.end
                ));
            }
            last_end[ci][ri] = iv.end;
            last_val[ci][ri] = (iv.val, iv.start);
            if ci == 1 {
                let di = func.val_def.get(iv.val.0 as usize).copied().unwrap_or(u32::MAX);
                if di != u32::MAX
                    && (di as usize) < func.insts.len()
                    && let Op::Arm64LdN { count, .. } = func.insts[di as usize].op
                    && (2..=4).contains(&count)
                {
                    let mut lane_end = [iv.start + 1; 4];
                    for nstep in step + 1..alloc.intervals.len() {
                        let niv = alloc.intervals[if already_sorted { nstep } else { order[nstep] }];
                        if niv.start > iv.end + 1 {
                            break;
                        }
                        let ndi = func.val_def.get(niv.val.0 as usize).copied().unwrap_or(u32::MAX);
                        if ndi != u32::MAX
                            && (ndi as usize) < func.insts.len()
                            && let Op::Arm64LdNLane { ld, lane } = func.insts[ndi as usize].op
                            && ld == iv.val
                            && (lane as usize) < count as usize
                        {
                            lane_end[lane as usize] = lane_end[lane as usize].max(niv.start);
                        }
                    }
                    for k in 1..count as usize {
                        let rk = ri + k;
                        let lend = lane_end[k];
                        if iv.start < last_end[1][rk] {
                            let (pv, pstart) = last_val[1][rk];
                            return Err(format!(
                                "Arm64LdN register overlap on Fp PReg({rk}): v{} [{}..{}] vs v{} [{}..{}]",
                                pv.0, pstart, last_end[1][rk], iv.val.0, iv.start, lend
                            ));
                        }
                        last_end[1][rk] = lend;
                        last_val[1][rk] = (iv.val, iv.start);
                    }
                }
            }
        }
    } else {
        let mut active: [Vec<(ValueId, u32, u32)>; 64] = std::array::from_fn(|_| Vec::new());
        for step in 0..alloc.intervals.len() {
            let iv = alloc.intervals[if already_sorted { step } else { order[step] }];
            let Loc::Reg(r) = alloc.loc(iv.val) else {
                continue;
            };
            let ci = match iv.cls {
                RegClass::Gp => 0usize,
                RegClass::Fp => 1usize,
            };
            let slot = &mut active[ci * 32 + r.0 as usize];
            slot.retain(|&(_, _, end)| end > iv.start);
            for &(av, a_start, a_end) in slot.iter() {
                let sheltered = parked_ok.iter().any(|&(pv, s, e)| {
                    (pv == av && iv.start >= s && iv.end <= e)
                        || (pv == iv.val && a_start >= s && a_end <= e)
                });
                if !sheltered {
                    return Err(format!(
                        "register overlap on {:?} {:?}: v{} [{}..{}] vs v{} [{}..{}]",
                        iv.cls, r, av.0, a_start, a_end, iv.val.0, iv.start, iv.end
                    ));
                }
            }
            slot.push((iv.val, iv.start, iv.end));
            if ci == 1 {
                let di = func.val_def.get(iv.val.0 as usize).copied().unwrap_or(u32::MAX);
                if di != u32::MAX
                    && (di as usize) < func.insts.len()
                    && let Op::Arm64LdN { count, .. } = func.insts[di as usize].op
                    && (2..=4).contains(&count)
                {
                    let mut lane_end = [iv.start + 1; 4];
                    for nstep in step + 1..alloc.intervals.len() {
                        let niv = alloc.intervals[if already_sorted { nstep } else { order[nstep] }];
                        if niv.start > iv.end + 1 {
                            break;
                        }
                        let ndi = func.val_def.get(niv.val.0 as usize).copied().unwrap_or(u32::MAX);
                        if ndi != u32::MAX
                            && (ndi as usize) < func.insts.len()
                            && let Op::Arm64LdNLane { ld, lane } = func.insts[ndi as usize].op
                            && ld == iv.val
                            && (lane as usize) < count as usize
                        {
                            lane_end[lane as usize] = lane_end[lane as usize].max(niv.start);
                        }
                    }
                    for k in 1..count as usize {
                        let rk = r.0 as usize + k;
                        let lend = lane_end[k];
                        let lslot = &mut active[32 + rk];
                        lslot.retain(|&(_, _, end)| end > iv.start);
                        for &(av, a_start, a_end) in lslot.iter() {
                            let sheltered = parked_ok.iter().any(|&(pv, s, e)| {
                                (pv == av && iv.start >= s && lend <= e)
                                    || (pv == iv.val && a_start >= s && a_end <= e)
                            });
                            if !sheltered {
                                return Err(format!(
                                    "Arm64LdN register overlap on Fp PReg({rk}): v{} [{}..{}] vs v{} [{}..{}]",
                                    av.0, a_start, a_end, iv.val.0, iv.start, lend
                                ));
                            }
                        }
                        lslot.push((iv.val, iv.start, lend));
                    }
                }
            }
        }
    }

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
    /// Required runtime stack alignment in bytes (normally 16; > 16 when any live slot has `@align(N > 16)`).
    pub stack_align: u32,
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
    plan_frame_into(func, target, alloc, cfg, None, &mut scratch, &mut out);
    out
}

/// Zero-allocation reusable version of `plan_frame` for `WorkerScratch`.
pub fn plan_frame_into(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    cfg: &OptConfig,
    precomputed_loops: Option<&LoopForest>,
    scratch: &mut RegAllocScratch,
    out: &mut FramePlan,
) {
    let mut abi_target_storage = None;
    let target = if let Some(t) = target.for_func_abi(func.call_conv, false) {
        abi_target_storage.insert(t)
    } else {
        target
    };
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

    let is_naked = func.call_conv == CallConv::Naked;
    let is_interrupt = matches!(
        func.call_conv,
        CallConv::Interrupt | CallConv::InterruptErrorCode
    );
    out.saved_gp.clear();
    if is_naked {
        // `@naked` functions emit zero prologue/epilogue and save no registers.
    } else if is_interrupt {
        match target.arch {
            TargetArch::X86_64 => {
                // Save all 15 GPRs (excluding RSP = 4) for hardware ISR safety.
                out.saved_gp.extend_from_slice(&[
                    PReg(0), PReg(1), PReg(2), PReg(3), PReg(5), PReg(6), PReg(7),
                    PReg(8), PReg(9), PReg(10), PReg(11), PReg(12), PReg(13), PReg(14), PReg(15),
                ]);
            }
            TargetArch::AArch64 => {
                for r in 0u8..=28 {
                    out.saved_gp.push(PReg(r));
                }
            }
        }
    } else {
        out.saved_gp.extend_from_slice(&alloc.used_callee_gp);
    }
    out.saved_fp.clear();
    if !is_interrupt && !is_naked {
        out.saved_fp.extend_from_slice(&alloc.used_callee_fp);
    }
    out.remats.clear();
    if !alloc.remats.is_empty() {
        out.remats.extend_from_slice(&alloc.remats);
    }

    // 3. Space for callee-saved saves (paired on ARM64; GP pushed and FP saved on stack on x86-64).
    // Placed right after spill slots so STP/LDP (ARM64) and disp8 (x86-64) stay in range.
    let mut fp_save_base = 0u32;
    match target.arch {
        TargetArch::AArch64 => {
            if !out.saved_gp.is_empty() || !out.saved_fp.is_empty() || is_interrupt {
                off = (off + 15) & !15;
                let gp_pairs = (out.saved_gp.len() + 1) / 2;
                let fp_pairs = (out.saved_fp.len() + 1) / 2;
                let isr_elr_bytes = if is_interrupt { 16 } else { 0 };
                off += ((gp_pairs + fp_pairs) * 16 + isr_elr_bytes) as u32;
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
    let (off, max_slot_align) = layout_stack_slots(
        func,
        off,
        cfg.sroa,
        precomputed_loops,
        scratch,
        &mut out.slot_offsets,
    );

    let stack_align = max_slot_align.max(16);
    let stack_size = (off + 15) & !15;

    let force_fp = !is_naked && (target.frame_pointers || stack_align > 16);
    let is_pure_leaf = !is_interrupt
        && !alloc.has_calls
        && out.saved_gp.is_empty()
        && out.saved_fp.is_empty()
        && stack_size == 0;

    let omit_frame = is_naked || (!is_interrupt && !force_fp && cfg.leaf_pruning && is_pure_leaf);

    let shrink_wrap = if !is_naked && !is_interrupt && !force_fp && cfg.shrink_wrap && !omit_frame {
        detect_shrink_wrap(func, target, alloc)
    } else {
        None
    };

    out.omit_frame = omit_frame;
    out.shrink_wrap = shrink_wrap;
    out.stack_size = stack_size;
    out.stack_align = stack_align;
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
    precomputed_loops: Option<&LoopForest>,
    scratch: &mut RegAllocScratch,
    slot_offsets: &mut Vec<u32>,
) -> (u32, u32) {
    let nslots = func.slots.len();
    slot_offsets.clear();
    if nslots == 0 {
        return (base_off, 16);
    }
    if !enable_coloring || func.blocks.is_empty() {
        let mut off = base_off;
        let mut max_al = 16u32;
        for s in &func.slots {
            let a = s.align.max(1);
            max_al = max_al.max(a);
            off = (off + a - 1) & !(a - 1);
            slot_offsets.push(off);
            off += s.size;
        }
        return (off, max_al);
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
            let mut max_al = 16u32;
            for (si, s) in func.slots.iter().enumerate() {
                if (mask & (1u64 << si)) == 0 {
                    slot_offsets.push(0);
                } else {
                    let a = s.align.max(1);
                    max_al = max_al.max(a);
                    off = (off + a - 1) & !(a - 1);
                    slot_offsets.push(off);
                    off += s.size;
                }
            }
            return (off, max_al);
        }
    } else if nslots == 1 {
        let live = func.blocks.iter().any(|b| {
            func.insts[b.insts_range()]
                .iter()
                .any(|inst| matches!(inst.op, Op::SlotAddr(SlotId(0))))
        });
        if !live {
            slot_offsets.push(0);
            return (base_off, 16);
        }
        let s = func.slots[0];
        let a = s.align.max(1);
        let off = (base_off + a - 1) & !(a - 1);
        slot_offsets.push(off);
        return (off + s.size, a.max(16));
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
    scratch.slot_dead.clear();
    scratch.slot_dead.resize(nslots, u32::MAX);
    scratch.slot_call_escaping.clear();
    scratch.slot_call_escaping.resize(nslots, false);
    let lf: &LoopForest = if let Some(lf) =
        precomputed_loops.filter(|lf| lf.block_lpos.len() == nblocks)
    {
        lf
    } else {
        if !scratch.loop_forest_valid || scratch.loop_forest.block_lpos.len() != nblocks {
            scratch.loop_forest.analyze(func);
            scratch.loop_forest_valid = true;
        }
        &scratch.loop_forest
    };
    scratch.block_start.clear();
    scratch.block_start.resize(lf.layout.len(), 0);
    scratch.block_end.clear();
    scratch.block_end.resize(lf.layout.len(), 0);

    let val_slot = &mut scratch.slot_val;
    let slot_start = &mut scratch.slot_start;
    let slot_end = &mut scratch.slot_end;
    let slot_dead = &mut scratch.slot_dead;
    let slot_escaping = &mut scratch.slot_escaping;
    let slot_call_escaping = &mut scratch.slot_call_escaping;
    let block_start = &mut scratch.block_start;
    let block_end = &mut scratch.block_end;
    let layout = &lf.layout;

    let mut pos = 0u32;
    for li in 0..layout.len() {
        let bi = layout[li] as usize;
        let b = &func.blocks[bi];
        block_start[li] = pos;
        for &inst in &func.insts[b.insts_range()] {
            if inst.is_nop() {
                continue;
            }
            let p = pos;
            pos += 1;
            // Propagate slot provenance through known address-deriving ops.
            let mut op_escapes_uses = false;
            let mut is_default_call = false;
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
                Op::SlotDead(sid) => {
                    let s = sid.0 as usize;
                    if slot_dead[s] == u32::MAX || p > slot_dead[s] {
                        slot_dead[s] = p;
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
                    let vs = val_slot[val.0 as usize];
                    if vs != NO_SLOT {
                        slot_escaping[vs as usize] = true;
                    }
                }
                Op::Load { .. }
                | Op::LoadMeta { .. }
                | Op::VLoad { .. }
                | Op::Memcpy { .. }
                | Op::MemZero { .. }
                | Op::ICmp(..) => {}
                Op::Call {
                    call_conv: CallConv::Default,
                    ..
                } => {
                    op_escapes_uses = true;
                    is_default_call = true;
                }
                // Any call (`Call`, `CallIndirect`, `CallRuntime`) or other op
                // (`BitCast`, bitwise ops on pointers, etc.) conservatively marks
                // slot-derived uses escaping.
                _ => {
                    op_escapes_uses = true;
                }
            }
            func.for_each_inst_use(inst, |u| {
                let s = val_slot[u.0 as usize];
                if s != NO_SLOT {
                    let si = s as usize;
                    if op_escapes_uses {
                        if is_default_call {
                            if !func.slots[si].no_escape {
                                slot_call_escaping[si] = true;
                            }
                        } else {
                            slot_escaping[si] = true;
                        }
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

    // Bound call-escaping named-local slots by their lexical `Op::SlotDead` scope exit
    // (or fall back to full-function escaping if no `SlotDead` marker was emitted).
    for s in 0..nslots {
        if slot_call_escaping[s] && !slot_escaping[s] && slot_start[s] != u32::MAX {
            if slot_dead[s] != u32::MAX {
                if slot_dead[s] > slot_end[s] {
                    slot_end[s] = slot_dead[s];
                }
            } else {
                slot_escaping[s] = true;
            }
        }
    }

    // Extend slots touched across loops (innermost-to-outermost) so loop-carried slots never overlap.
    // Loop-local `no_escape` temporaries and lexical-scope locals (`slot_dead <= back_p`) strictly
    // inside `[hdr_p, back_p]` cannot be loop-carried (any terminator-carried or stored address
    // already sets `slot_escaping`), so they keep their tight range.
    if lf.loops.len() > 1 {
        for lp in lf.loops[1..].iter().rev() {
            let hdr_p = block_start[lp.begin as usize];
            let back_p = block_end[(lp.end - 1) as usize];
            for s in 0..nslots {
                if slot_start[s] == u32::MAX || slot_escaping[s] {
                    continue;
                }
                if slot_start[s] <= back_p && slot_end[s] >= hdr_p {
                    if (func.slots[s].no_escape
                        || (slot_dead[s] != u32::MAX && slot_dead[s] <= back_p))
                        && slot_start[s] >= hdr_p
                        && slot_end[s] <= back_p
                    {
                        continue;
                    }
                    if hdr_p < slot_start[s] {
                        slot_start[s] = hdr_p;
                    }
                    if back_p > slot_end[s] {
                        slot_end[s] = back_p;
                    }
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
        return (base_off, 16);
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
    let mut max_al = 16u32;

    for i in 0..scratch.slot_live.len() {
        let s = scratch.slot_live[i];
        let sz = func.slots[s].size;
        let al = func.slots[s].align.max(1);
        max_al = max_al.max(al);
        let s_lo = slot_start[s];
        let s_hi = slot_end[s];

        // Expire slots that died strictly before `s` starts while keeping `slot_active` sorted by offset.
        scratch.slot_active.retain(|&(e, _, _)| e >= s_lo);

        let mut cand = (base_off + al - 1) & !(al - 1);
        let mut ins = scratch.slot_active.len();
        for (idx, &(_, co, ce)) in scratch.slot_active.iter().enumerate() {
            if cand + sz <= co {
                ins = idx;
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
        scratch.slot_active.insert(ins, (s_hi, cand, end));
    }

    (max_off, max_al)
}

fn detect_shrink_wrap(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
) -> Option<ShrinkWrapPlan> {
    if func.blocks.len() < 3 || func.call_conv == CallConv::ExternCSretX8 {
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
    if !matches!(func.blocks[then_bb.0 as usize].term, Term::Ret(_))
        && !matches!(func.blocks[else_bb.0 as usize].term, Term::Ret(_))
    {
        return None;
    }
    // Collect entry block parameters (live in ABI arg registers before prologue!).
    let entry_params = &func.block_params[bb0.params_range()];
    let mut entry_gp_mask = 0u64;
    let mut entry_fp_mask = 0u64;
    let mut gp_i = 0usize;
    let mut fp_i = 0usize;
    let mut pos = 0usize;
    for &pv in entry_params {
        let cls = TargetDesc::reg_class(func.val_ty(pv));
        if let Loc::Reg(r) = alloc.loc(pv) {
            match cls {
                Some(RegClass::Gp) => entry_gp_mask |= 1u64 << r.0,
                Some(RegClass::Fp) => entry_fp_mask |= 1u64 << r.0,
                None => {}
            }
        }
        if target.abi_is_win64 {
            match cls {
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
            match cls {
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

    // Both `then_bb` and `else_bb` must have predecessor count == 1 (computed in a single pass).
    let mut then_preds = 0usize;
    let mut else_preds = 0usize;
    for b in &func.blocks {
        match b.term {
            Term::Br { target, .. } => {
                if target == then_bb {
                    then_preds += 1;
                } else if target == else_bb {
                    else_preds += 1;
                }
            }
            Term::BrIf {
                then_bb: tb,
                else_bb: eb,
                ..
            } => {
                if tb == then_bb {
                    then_preds += 1;
                } else if tb == else_bb {
                    else_preds += 1;
                }
                if eb == then_bb {
                    then_preds += 1;
                } else if eb == else_bb {
                    else_preds += 1;
                }
            }
            _ => {}
        }
        if then_preds > 1 || else_preds > 1 {
            return None;
        }
    }
    if then_preds != 1 || else_preds != 1 {
        return None;
    }

    let is_fast_ret = |bb: BlockId| -> bool {
        let cbi = bb.0 as usize;
        matches!(func.blocks[cbi].term, Term::Ret(_))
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
    };

    if is_fast_ret(then_bb) {
        return Some(ShrinkWrapPlan {
            fast_exit_bb: then_bb,
            slow_entry_bb: else_bb,
        });
    }
    if is_fast_ret(else_bb) {
        return Some(ShrinkWrapPlan {
            fast_exit_bb: else_bb,
            slow_entry_bb: then_bb,
        });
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
        for &inst in &func.insts[b.insts_range()] {
            func.for_each_inst_use(inst, |u| {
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
    for &inst in &func.insts[b.insts_range()] {
        if matches!(
            inst.op,
            Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. } | Op::SlotAddr(_)
        ) {
            return false;
        }
        if !ok_val(inst.dst, true) {
            return false;
        }
        let mut all_ok = true;
        func.for_each_inst_use(inst, |u| {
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
    if copies.len() == 1 {
        let (d, s, ty) = copies[0];
        if d != s && d != Loc::None && s != Loc::None {
            out.push(CopyMove { dst: d, src: s, ty });
        }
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

    let (buf, mut len): (&mut [(Loc, Loc, IrType)], usize) = if use_heap {
        let n = overflow.len();
        (&mut overflow[..], n)
    } else {
        (&mut stack_buf[..stack_len], stack_len)
    };
    if len == 0 {
        return;
    }
    if len == 1 {
        let (dst, src, ty) = buf[0];
        out.push(CopyMove { dst, src, ty });
        return;
    }
    while len > 0 {
        let mut found = None;
        for i in 0..len {
            let (d, _, dty) = buf[i];
            if !buf[..len]
                .iter()
                .any(|&(_, s, sty)| loc_conflicts(s, sty, d, dty))
            {
                found = Some(i);
                break;
            }
        }
        if let Some(idx) = found {
            let (dst, src, ty) = buf[idx];
            len -= 1;
            buf[idx] = buf[len];
            out.push(CopyMove { dst, src, ty });
        } else {
            let (_, src, ty) = buf[0];
            let scratch = match TargetDesc::reg_class(ty) {
                Some(RegClass::Fp) => Loc::Reg(scratch_fp),
                _ => Loc::Reg(scratch_gp),
            };
            out.push(CopyMove {
                dst: scratch,
                src,
                ty,
            });
            for item in &mut buf[..len] {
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
