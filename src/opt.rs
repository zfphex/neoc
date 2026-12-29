//! Independently toggleable, O(N), semantics-preserving IR optimization passes.
//!
//! Invariant: every pass takes `(&mut IrFunc, &mut OptScratch)` and preserves
//! `verify_ir`. In debug and test builds, `verify_ir` runs after every enabled pass.

use crate::config::OptConfig;
use crate::ir::*;

const CSE_TABLE_SIZE: usize = 512;
const CSE_TABLE_MASK: usize = CSE_TABLE_SIZE - 1;

#[derive(Clone, Copy, Debug)]
struct CseSlot {
    generation: u32,
    val: ValueId,
    k0: u64,
    k1: u64,
}

impl Default for CseSlot {
    fn default() -> Self {
        Self {
            generation: 0,
            val: ValueId::NONE,
            k0: 0,
            k1: 0,
        }
    }
}

const CK_NONE: u8 = 0;
const CK_INT: u8 = 1;
const CK_FLOAT: u8 = 2;
const CK_VSPLAT_INT: u8 = 3;
const CK_ZEXT_I8: u8 = 4;
const CK_ZEXT_I16: u8 = 5;
const CK_ZEXT_I32: u8 = 6;
const CK_SEXT_I8: u8 = 7;
const CK_SEXT_I16: u8 = 8;
const CK_SEXT_I32: u8 = 9;
const CK_AND_MASK: u8 = 10;
const CK_URANGE_MAX: u8 = 11;
const CK_SRANGE_POS_MAX: u8 = 12;
const CK_SRANGE_SYM: u8 = 13;
const CK_FN_ADDR: u8 = 14;

#[derive(Debug)]
pub struct OptScratch {
    const_kind: Vec<u8>,
    const_vals: Vec<u64>,
    replacements: Vec<ValueId>,
    use_counts: Vec<u32>,
    /// Generation-stamped L1-hot fixed open-addressed CSE table (12 KB).
    /// Clearing between basic blocks is a single `cse_gen += 1` (zero memset!).
    cse_table: Vec<CseSlot>,
    cse_gen: u32,
    // Reusable SROA, LICM, and inline scratch buffers (zero per-function heap allocations!)
    val_slot: Vec<u32>,
    slot_block: Vec<u32>,
    slot_eligible: Vec<bool>,
    sroa_fields: Vec<[(i32, IrType, bool); 16]>,
    sroa_nfields: Vec<u8>,
    sroa_cur_val: Vec<[ValueId; 16]>,
    dom: DomEulerScratch,
    loop_forest: LoopForest,
    /// True when `loop_forest` matches the current `IrFunc` CFG (reusable by regalloc).
    pub loop_forest_valid: bool,
    hdr_edge_head: Vec<u32>,
    hdr_edges: Vec<(u32, ArgRange, u32)>,
    licm_min_pred: Vec<u32>,
    licm_max_pred: Vec<u32>,
    licm_in_loop: Vec<u32>,
    licm_def_inst: Vec<u32>,
    licm_gen: u32,
    licm_hoisted: Vec<(Inst, crate::span::Span, crate::link::OriginTag)>,
    licm_hoist_next: Vec<u32>,
    licm_new_insts: Vec<Inst>,
    licm_new_meta: Vec<(crate::span::Span, crate::link::OriginTag)>,
    licm_pre_fconsts: Vec<(IrType, u64, ValueId)>,
    inline_blocks: Vec<Block>,
    ebb_loads: Vec<(u32, i32, u8, ValueId)>,
    ebb_known: Vec<(ValueId, u8)>,
    /// Dominating branch-taken integer comparisons in the current EBB chain: `(cond, lhs, rhs, truth)`.
    ebb_cmp_guards: Vec<(ICmpCond, ValueId, ValueId, bool)>,
}

impl Default for OptScratch {
    fn default() -> Self {
        Self {
            const_kind: Vec::new(),
            const_vals: Vec::new(),
            replacements: Vec::new(),
            use_counts: Vec::new(),
            cse_table: vec![CseSlot::default(); CSE_TABLE_SIZE],
            cse_gen: 1,
            val_slot: Vec::new(),
            slot_block: Vec::new(),
            slot_eligible: Vec::new(),
            sroa_fields: Vec::new(),
            sroa_nfields: Vec::new(),
            sroa_cur_val: Vec::new(),
            dom: DomEulerScratch::default(),
            loop_forest: LoopForest::default(),
            loop_forest_valid: false,
            hdr_edge_head: Vec::new(),
            hdr_edges: Vec::new(),
            licm_min_pred: Vec::new(),
            licm_max_pred: Vec::new(),
            licm_in_loop: Vec::new(),
            licm_def_inst: Vec::new(),
            licm_gen: 1,
            licm_hoisted: Vec::new(),
            licm_hoist_next: Vec::new(),
            licm_new_insts: Vec::new(),
            licm_new_meta: Vec::new(),
            licm_pre_fconsts: Vec::new(),
            inline_blocks: Vec::new(),
            ebb_loads: Vec::new(),
            ebb_known: Vec::new(),
            ebb_cmp_guards: Vec::new(),
        }
    }
}

impl OptScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.const_kind.clear();
        self.const_vals.clear();
        self.replacements.clear();
        self.use_counts.clear();
        self.loop_forest_valid = false;
    }

    #[inline]
    pub fn loop_forest(&self) -> Option<&LoopForest> {
        self.loop_forest_valid.then_some(&self.loop_forest)
    }

    #[inline]
    fn next_cse_gen(&mut self) -> u32 {
        self.cse_gen = self.cse_gen.wrapping_add(1);
        if self.cse_gen == 0 {
            self.cse_table.fill(CseSlot::default());
            self.cse_gen = 1;
        }
        self.cse_gen
    }
}

/// Runs all enabled IR passes according to `cfg`.
pub fn run_ir_opts(func: &mut IrFunc, cfg: &OptConfig, scratch: &mut OptScratch) {
    scratch.loop_forest_valid = false;
    let mut cfg_simplified = false;
    if cfg.sroa && !func.slots.is_empty() {
        pass_sroa(func, scratch);
        debug_verify(func, "sroa");
    }
    if cfg.const_fold && cfg.cse {
        // Single fused forward pass doing devirtualization + constant folding + algebraic simplification + local CSE!
        cfg_simplified |= pass_const_fold_impl::<true>(func, scratch);
        debug_verify(func, "const_fold+cse");
    } else {
        if cfg.const_fold {
            cfg_simplified |= pass_const_fold_impl::<false>(func, scratch);
            debug_verify(func, "const_fold");
        }
        if cfg.cse {
            pass_local_cse(func, scratch);
            debug_verify(func, "cse");
        }
    }
    if cfg.licm && func.blocks.len() >= 3 {
        scratch.loop_forest.analyze(func);
        scratch.loop_forest_valid = true;
        if scratch.loop_forest.loops.len() > 1 {
            build_header_pred_edges(func, scratch);
            let bce_changed = pass_loop_bce(func, scratch);
            if bce_changed {
                cfg_simplified = true;
                scratch.loop_forest_valid = false;
            }
            debug_verify(func, "loop_bce");
            pass_licm(func, scratch);
            debug_verify(func, "licm");
        }
    }
    let mut has_slot_addr: Option<bool> = None;
    if cfg.dce {
        let (dce_cfg_changed, dce_has_slot_addr) = pass_dce(func, scratch, cfg_simplified);
        if dce_cfg_changed {
            scratch.loop_forest_valid = false;
        }
        has_slot_addr = Some(dce_has_slot_addr);
        debug_verify(func, "dce");
    }
    if cfg.tail_call {
        pass_tail_call(func, has_slot_addr);
        debug_verify(func, "tail_call");
    }
    if cfg.peephole && func.blocks.len() > 2 {
        if pass_jump_thread(func, scratch) {
            scratch.loop_forest_valid = false;
        }
        debug_verify(func, "jump_thread");
    }
}

/// Builds a flat CSR-style list of incoming edges for every loop header (O(B), zero allocs).
fn build_header_pred_edges(func: &IrFunc, scratch: &mut OptScratch) {
    let nblocks = func.blocks.len();
    scratch.hdr_edge_head.clear();
    scratch.hdr_edge_head.resize(nblocks, u32::MAX);
    scratch.hdr_edges.clear();
    let num_reach = scratch.loop_forest.num_reachable;
    for li in 0..num_reach {
        let pi = scratch.loop_forest.layout[li];
        let term = func.blocks[pi as usize].term;
        let edges: [(BlockId, ArgRange); 2] = match term {
            Term::Br { target, args } => [(target, args), (BlockId(u32::MAX), ArgRange::EMPTY)],
            Term::BrIf {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => [(then_bb, then_args), (else_bb, else_args)],
            _ => continue,
        };
        for (target, args) in edges {
            let ti = target.0 as usize;
            if ti >= nblocks {
                continue;
            }
            let tlpos = scratch.loop_forest.block_lpos[ti] as usize;
            if tlpos >= num_reach {
                continue;
            }
            let tlp = scratch.loop_forest.layout_loop[tlpos] as usize;
            if tlp != 0 && scratch.loop_forest.loops[tlp].header == target.0 {
                let idx = scratch.hdr_edges.len() as u32;
                let prev = scratch.hdr_edge_head[ti];
                scratch.hdr_edges.push((pi, args, prev));
                scratch.hdr_edge_head[ti] = idx;
            }
        }
    }
}

/// Semantics-preserving loop induction-variable bounds-check elimination (O(N)).
/// For canonical `loop iv in c..end` (c >= 0, step +1), elides `ICmp(Ult, iv, bound)`
/// when `bound` is provably >= `end`.
fn pass_loop_bce(func: &mut IrFunc, scratch: &mut OptScratch) -> bool {
    let nblocks = func.blocks.len();
    let nvals = func.value_types.len();
    if nblocks < 3 || nvals == 0 || scratch.loop_forest.loops.len() <= 1 {
        return false;
    }
    let mut cfg_simplified = false;
    let mut val_def_built = false;

    let op_of = |v: ValueId, val_def: &[u32], insts: &[Inst]| -> Option<Op> {
        let idx = *val_def.get(v.0 as usize)?;
        if idx == u32::MAX {
            None
        } else {
            Some(insts[idx as usize].op)
        }
    };

    let nloops = scratch.loop_forest.loops.len();
    for lp_idx in 1..nloops {
        let lp = scratch.loop_forest.loops[lp_idx];
        if lp.irreducible {
            continue;
        }
        let hdr = lp.header as usize;
        if func.blocks[hdr].params_len == 0 {
            continue;
        }
        let Term::BrIf {
            cond,
            then_bb,
            else_bb,
            ..
        } = func.blocks[hdr].term
        else {
            continue;
        };
        let then_i = then_bb.0 as usize;
        let else_i = else_bb.0 as usize;
        if then_i >= nblocks || else_i >= nblocks || then_i == hdr {
            continue;
        }
        let then_lpos = scratch.loop_forest.block_lpos[then_i];
        let else_lpos = scratch.loop_forest.block_lpos[else_i];
        // `then_bb` must be the sole loop-body entry from `hdr`, and `else_bb` must exit `lp`.
        if !lp.contains_lpos(then_lpos) || lp.contains_lpos(else_lpos) {
            continue;
        }
        // Build ValueId -> instruction index lazily on the first candidate loop.
        if !val_def_built {
            scratch.val_slot.clear();
            scratch.val_slot.resize(nvals, u32::MAX);
            for (ii, inst) in func.insts.iter().enumerate() {
                if inst.dst != ValueId::NONE {
                    scratch.val_slot[inst.dst.0 as usize] = ii as u32;
                }
            }
            val_def_built = true;
        }
        let Some(Op::ICmp(cmp_cond, lhs, end_v)) = op_of(cond, &scratch.val_slot, &func.insts)
        else {
            continue;
        };
        if !matches!(cmp_cond, ICmpCond::Slt | ICmpCond::Ult) {
            continue;
        }
        // Locate `lhs` among ANY header block parameter (not just param 0, since `mut` locals
        // declared before the loop counter appear earlier in `block_params`).
        let hdr_params = &func.block_params[func.blocks[hdr].params_range()];
        let Some(iv_pidx) = hdr_params.iter().position(|&p| p == lhs) else {
            continue;
        };
        let iv = lhs;

        // Validate every reachable edge into `hdr`:
        // - entry edges (from outside `lp`) pass ConstInt(c >= 0)
        // - backedges (from inside `lp`) pass Add/SAddTrap/UAddTrap(iv, ConstInt(1))
        let mut has_entry = false;
        let mut has_backedge = false;
        let mut valid_iv = true;
        let mut ei = scratch.hdr_edge_head[hdr];
        while ei != u32::MAX {
            let (pi, args, next) = scratch.hdr_edges[ei as usize];
            ei = next;
            if (args.len as usize) <= iv_pidx {
                valid_iv = false;
                break;
            }
            let arg_iv = func.args[args.start as usize + iv_pidx];
            let p_lpos = scratch.loop_forest.block_lpos[pi as usize];
            if !lp.contains_lpos(p_lpos) {
                has_entry = true;
                match op_of(arg_iv, &scratch.val_slot, &func.insts) {
                    Some(Op::ConstInt(c)) if c >= 0 => {}
                    _ => {
                        valid_iv = false;
                        break;
                    }
                }
            } else {
                has_backedge = true;
                let ok = match op_of(arg_iv, &scratch.val_slot, &func.insts) {
                    Some(Op::Add(a, b) | Op::SAddTrap(a, b) | Op::UAddTrap(a, b)) => {
                        (a == iv
                            && matches!(
                                op_of(b, &scratch.val_slot, &func.insts),
                                Some(Op::ConstInt(1))
                            ))
                            || (b == iv
                                && matches!(
                                    op_of(a, &scratch.val_slot, &func.insts),
                                    Some(Op::ConstInt(1))
                                ))
                    }
                    _ => false,
                };
                if !ok {
                    valid_iv = false;
                    break;
                }
            }
        }
        if !valid_iv || !has_entry || !has_backedge {
            continue;
        }

        // Normalize `Load { ptr, offset }` through up to 4 nested `Add(base, ConstInt(c))` field GEPs.
        let norm_addr = |mut p: ValueId, mut off: i64, val_def: &[u32], insts: &[Inst]| -> (ValueId, i64) {
            for _ in 0..4 {
                match op_of(p, val_def, insts) {
                    Some(Op::Add(a, b)) => {
                        if let Some(Op::ConstInt(c)) = op_of(b, val_def, insts) {
                            p = a;
                            off = off.wrapping_add(c);
                        } else if let Some(Op::ConstInt(c)) = op_of(a, val_def, insts) {
                            p = b;
                            off = off.wrapping_add(c);
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            (p, off)
        };

        // Collect all values `u` provably >= `end_v` (unsigned) when `0 <= iv < end_v`:
        // looks through `Trunc(src)` and `min(x, y)` `Select`s (fixed stack arrays: 0 allocs).
        let mut upper_bounds = [ValueId::NONE; 12];
        let mut ub_len = 1usize;
        upper_bounds[0] = end_v;
        let mut ui = 0usize;
        while ui < ub_len && ub_len < upper_bounds.len() {
            let cur = upper_bounds[ui];
            ui += 1;
            match op_of(cur, &scratch.val_slot, &func.insts) {
                Some(Op::Trunc(src)) => {
                    if !upper_bounds[..ub_len].contains(&src) && ub_len < upper_bounds.len() {
                        upper_bounds[ub_len] = src;
                        ub_len += 1;
                    }
                }
                Some(Op::Select {
                    cond: scond,
                    a: then_val,
                    b: else_val,
                }) => {
                    if let Some(Op::ICmp(sc, x, y)) =
                        op_of(scond, &scratch.val_slot, &func.insts)
                    {
                        let is_min = match sc {
                            ICmpCond::Ult | ICmpCond::Ule => then_val == x && else_val == y,
                            ICmpCond::Ugt | ICmpCond::Uge => then_val == y && else_val == x,
                            ICmpCond::Slt | ICmpCond::Sle => {
                                cmp_cond == ICmpCond::Slt && then_val == x && else_val == y
                            }
                            ICmpCond::Sgt | ICmpCond::Sge => {
                                cmp_cond == ICmpCond::Slt && then_val == y && else_val == x
                            }
                            _ => false,
                        };
                        if is_min {
                            if !upper_bounds[..ub_len].contains(&x) && ub_len < upper_bounds.len() {
                                upper_bounds[ub_len] = x;
                                ub_len += 1;
                            }
                            if !upper_bounds[..ub_len].contains(&y) && ub_len < upper_bounds.len() {
                                upper_bounds[ub_len] = y;
                                ub_len += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let ubs = &upper_bounds[..ub_len];

        let mut end_const: Option<i64> = None;
        let mut raw_end_loads = [(ValueId::NONE, 0i64, IrType::Void); 8];
        let mut raw_loads_len = 0usize;
        // Collect `base` values where `hi - base` is in `ubs` (e.g. `avail = total - start; n = count.min(avail)`),
        // proving `base + iv < hi <= u64::MAX` cannot overflow unsigned inside the loop body.
        let mut sub_bases = [ValueId::NONE; 4];
        let mut sub_bases_len = 0usize;
        for &ub in ubs {
            match op_of(ub, &scratch.val_slot, &func.insts) {
                Some(Op::ConstInt(c)) if c >= 0 => {
                    end_const = Some(match end_const {
                        Some(prev) => prev.min(c),
                        None => c,
                    });
                }
                Some(Op::Load { ptr, offset }) => {
                    let (ap, ao) = norm_addr(ptr, offset as i64, &scratch.val_slot, &func.insts);
                    let key = (ap, ao, func.val_ty(ub));
                    if !raw_end_loads[..raw_loads_len].contains(&key)
                        && raw_loads_len < raw_end_loads.len()
                    {
                        raw_end_loads[raw_loads_len] = key;
                        raw_loads_len += 1;
                    }
                }
                Some(Op::USubTrap(_, base)) => {
                    if cmp_cond == ICmpCond::Ult
                        && !sub_bases[..sub_bases_len].contains(&base)
                        && sub_bases_len < sub_bases.len()
                    {
                        sub_bases[sub_bases_len] = base;
                        sub_bases_len += 1;
                    }
                }
                _ => {}
            }
        }
        let safe_add_bases = &sub_bases[..sub_bases_len];

        // Single fused scan over all blocks in `lp`:
        // - checks call/store invariance for all candidate `raw_end_loads` simultaneously via bitmask
        // - elides `SAddTrap(iv, 1)` / `UAddTrap(iv, 1)` in body blocks (since `0 <= iv < end_v`)
        let mut alive_loads: u8 = ((1u16 << raw_loads_len) - 1) as u8;
        for li in lp.begin as usize..lp.end as usize {
            let bi = scratch.loop_forest.layout[li] as usize;
            let in_body = bi != hdr;
            let range = func.blocks[bi].insts_range();
            for ii in range {
                let op = func.insts[ii].op;
                if alive_loads != 0 {
                    match op {
                        Op::Call { .. }
                        | Op::CallIndirect { .. }
                        | Op::CallRuntime { .. }
                        | Op::Memcpy { .. }
                        | Op::MemZero { .. }
                        | Op::StoreRelaxed64 { .. }
                        | Op::StoreRelease64 { .. }
                        | Op::VolatileLoad { .. }
                        | Op::VolatileStore { .. }
                        | Op::AtomicOrRelaxed64 { .. }
                        | Op::AtomicLoad { .. }
                        | Op::AtomicStore { .. }
                        | Op::AtomicRmw { .. }
                        | Op::AtomicFence(_)
                        | Op::Arm64StN { .. } => {
                            alive_loads = 0;
                        }
                        Op::AsmOp { op, .. } if !op.is_pure() => {
                            alive_loads = 0;
                        }
                        Op::Store { ptr, offset, .. }
                        | Op::VStore { ptr, offset, .. }
                        | Op::VStreamStore { ptr, offset, .. }
                        | Op::VTruncStore { ptr, offset, .. } => {
                            let (sp, so) = norm_addr(
                                ptr,
                                offset as i64,
                                &scratch.val_slot,
                                &func.insts,
                            );
                            let sp_slot = match op_of(sp, &scratch.val_slot, &func.insts) {
                                Some(Op::SlotAddr(s)) => Some(s),
                                _ => None,
                            };
                            let sp_base_load_ptr = match op_of(sp, &scratch.val_slot, &func.insts) {
                                Some(Op::Load { ptr: p, offset: 0 }) => Some(p),
                                Some(Op::Add(a, _)) => match op_of(a, &scratch.val_slot, &func.insts) {
                                    Some(Op::Load { ptr: p, offset: 0 }) => Some(p),
                                    _ => None,
                                },
                                _ => None,
                            };
                            let mut m = alive_loads;
                            while m != 0 {
                                let li = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let (lp, lo, _) = raw_end_loads[li];
                                let lp_slot = match op_of(lp, &scratch.val_slot, &func.insts) {
                                    Some(Op::SlotAddr(s)) => Some(s),
                                    _ => None,
                                };
                                let proven_disjoint = match (sp_slot, lp_slot) {
                                    (Some(a), Some(b)) if a != b => true,
                                    _ => {
                                        (sp == lp && (so - lo).abs() >= 32)
                                            || (lo == 8 && sp_base_load_ptr.is_some())
                                    }
                                };
                                if !proven_disjoint {
                                    alive_loads &= !(1u8 << li);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if in_body {
                    let can_untrap = match op {
                        Op::SAddTrap(a, b) if cmp_cond == ICmpCond::Slt => {
                            (a == iv
                                && matches!(
                                    op_of(b, &scratch.val_slot, &func.insts),
                                    Some(Op::ConstInt(1))
                                ))
                                || (b == iv
                                    && matches!(
                                        op_of(a, &scratch.val_slot, &func.insts),
                                        Some(Op::ConstInt(1))
                                    ))
                        }
                        Op::UAddTrap(a, b) if cmp_cond == ICmpCond::Ult => {
                            (a == iv
                                && (matches!(
                                    op_of(b, &scratch.val_slot, &func.insts),
                                    Some(Op::ConstInt(1))
                                ) || safe_add_bases.contains(&b)))
                                || (b == iv
                                    && (matches!(
                                        op_of(a, &scratch.val_slot, &func.insts),
                                        Some(Op::ConstInt(1))
                                    ) || safe_add_bases.contains(&a)))
                        }
                        _ => false,
                    };
                    if can_untrap {
                        if let Op::SAddTrap(a, b) | Op::UAddTrap(a, b) = op {
                            func.insts[ii].op = Op::Add(a, b);
                            if ii < func.inst_meta.len()
                                && func.inst_meta[ii].1 == crate::link::OriginTag::OverflowTrap
                            {
                                func.inst_meta[ii].1 = crate::link::OriginTag::UserWork;
                            }
                        }
                    }
                }
            }
        }
        let mut end_loads = [(ValueId::NONE, 0i64, IrType::Void); 8];
        let mut end_loads_len = 0usize;
        while alive_loads != 0 {
            let li = alive_loads.trailing_zeros() as usize;
            alive_loads &= alive_loads - 1;
            end_loads[end_loads_len] = raw_end_loads[li];
            end_loads_len += 1;
        }
        let inv_loads = &end_loads[..end_loads_len];

        let is_iv_or_ext = |v: ValueId, val_def: &[u32], insts: &[Inst]| -> bool {
            v == iv
                || matches!(
                    op_of(v, val_def, insts),
                    Some(Op::ZExt(s) | Op::SExt(s)) if s == iv
                )
        };
        let is_iv_plus_one = |v: ValueId, val_def: &[u32], insts: &[Inst]| -> bool {
            let inner = match op_of(v, val_def, insts) {
                Some(Op::ZExt(s) | Op::SExt(s)) => s,
                _ => v,
            };
            match op_of(inner, val_def, insts) {
                Some(Op::Add(a, b) | Op::SAddTrap(a, b) | Op::UAddTrap(a, b)) => {
                    (is_iv_or_ext(a, val_def, insts)
                        && matches!(op_of(b, val_def, insts), Some(Op::ConstInt(1))))
                        || (is_iv_or_ext(b, val_def, insts)
                            && matches!(op_of(a, val_def, insts), Some(Op::ConstInt(1))))
                }
                _ => false,
            }
        };
        let check_bound_ok = |bound_v: ValueId, val_def: &[u32], insts: &[Inst]| -> bool {
            if ubs.contains(&bound_v) {
                return true;
            }
            if let Some(Op::ZExt(s) | Op::SExt(s)) = op_of(bound_v, val_def, insts) {
                if ubs.contains(&s) {
                    return true;
                }
            }
            if let (Some(e), Some(Op::ConstInt(l))) = (end_const, op_of(bound_v, val_def, insts)) {
                if l >= 0 && e <= l {
                    return true;
                }
            }
            if !inv_loads.is_empty() {
                let load_addr = match op_of(bound_v, val_def, insts) {
                    Some(Op::Load { ptr, offset }) => {
                        let (ap, ao) = norm_addr(ptr, offset as i64, val_def, insts);
                        let ty = insts[val_def[bound_v.0 as usize] as usize].ty;
                        Some((ap, ao, ty))
                    }
                    Some(Op::ZExt(s) | Op::SExt(s)) => match op_of(s, val_def, insts) {
                        Some(Op::Load { ptr, offset }) => {
                            let (ap, ao) = norm_addr(ptr, offset as i64, val_def, insts);
                            let ty = insts[val_def[s.0 as usize] as usize].ty;
                            Some((ap, ao, ty))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(addr) = load_addr {
                    if inv_loads.contains(&addr) {
                        return true;
                    }
                }
            }
            false
        };

        // 2. Elide proven-in-bounds `ICmp(Ult, iv_ext, bound)` and 1-element slice
        //    `And(ICmp(Ule, iv_ext, iv_ext+1), ICmp(Ule, iv_ext+1, bound))` checks in loop body blocks.
        for li in (lp.begin as usize + 1)..lp.end as usize {
            let bi = scratch.loop_forest.layout[li] as usize;
            let Term::BrIf {
                cond: bcond,
                then_bb: bok,
                then_args,
                ..
            } = func.blocks[bi].term
            else {
                continue;
            };
            let elide = match op_of(bcond, &scratch.val_slot, &func.insts) {
                Some(Op::ICmp(ICmpCond::Ult, idx_v, bound_v)) => {
                    is_iv_or_ext(idx_v, &scratch.val_slot, &func.insts)
                        && check_bound_ok(bound_v, &scratch.val_slot, &func.insts)
                }
                Some(Op::And(c1, c2)) => {
                    let is_pair = |a: ValueId, b: ValueId| -> bool {
                        let Some(Op::ICmp(ICmpCond::Ule, lo, hi1)) =
                            op_of(a, &scratch.val_slot, &func.insts)
                        else {
                            return false;
                        };
                        let Some(Op::ICmp(ICmpCond::Ule, hi2, bound_v)) =
                            op_of(b, &scratch.val_slot, &func.insts)
                        else {
                            return false;
                        };
                        hi1 == hi2
                            && is_iv_or_ext(lo, &scratch.val_slot, &func.insts)
                            && is_iv_plus_one(hi1, &scratch.val_slot, &func.insts)
                            && check_bound_ok(bound_v, &scratch.val_slot, &func.insts)
                    };
                    is_pair(c1, c2) || is_pair(c2, c1)
                }
                _ => false,
            };
            if elide {
                func.blocks[bi].term = Term::Br {
                    target: bok,
                    args: then_args,
                };
                cfg_simplified = true;
            }
        }
    }
    cfg_simplified
}

fn resolve_jump_target(bb: BlockId, redir: &mut [u32]) -> BlockId {
    let mut cur = bb.0;
    let next = redir[cur as usize];
    if next == u32::MAX {
        return bb;
    }
    if redir[next as usize] == u32::MAX {
        return BlockId(next);
    }
    let mut root = next;
    for _ in 0..redir.len() {
        let n = redir[root as usize];
        if n == u32::MAX || n == cur {
            break;
        }
        root = n;
    }
    if redir[root as usize] == u32::MAX {
        while cur != root {
            let n = redir[cur as usize];
            if n == u32::MAX || n == root {
                break;
            }
            redir[cur as usize] = root;
            cur = n;
        }
    }
    BlockId(root)
}

fn pass_jump_thread(func: &mut IrFunc, scratch: &mut OptScratch) -> bool {
    let nblocks = func.blocks.len();
    scratch.licm_min_pred.clear();
    scratch.licm_min_pred.resize(nblocks, u32::MAX);
    let mut any = false;
    for (bi, b) in func.blocks.iter().enumerate().skip(1) {
        if b.params_len == 0
            && func.insts[b.insts_range()]
                .iter()
                .all(|inst| matches!(inst.op, Op::Nop))
        {
            if let Term::Br { target, args } = b.term {
                if args.len == 0 && target.0 as usize != bi {
                    scratch.licm_min_pred[bi] = target.0;
                    any = true;
                }
            }
        }
    }
    if !any {
        return false;
    }
    let mut changed = false;
    for b in &mut func.blocks {
        match &mut b.term {
            Term::Br { target, args } if args.len == 0 => {
                let nt = resolve_jump_target(*target, &mut scratch.licm_min_pred);
                if nt != *target {
                    *target = nt;
                    changed = true;
                }
            }
            Term::BrIf {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                if then_args.len == 0 {
                    let nt = resolve_jump_target(*then_bb, &mut scratch.licm_min_pred);
                    if nt != *then_bb {
                        *then_bb = nt;
                        changed = true;
                    }
                }
                if else_args.len == 0 {
                    let nt = resolve_jump_target(*else_bb, &mut scratch.licm_min_pred);
                    if nt != *else_bb {
                        *else_bb = nt;
                        changed = true;
                    }
                }
            }
            _ => {}
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Pass 0: Scalar Replacement of Aggregates (SROA, O(N))
// ---------------------------------------------------------------------------
// Promotes single-block, non-escaping `StackSlot`s that are only accessed via
// direct `Load`/`Store` at offset 0 of a uniform scalar `IrType` into SSA values!

fn scalar_byte_size(ty: IrType) -> Option<i32> {
    match ty {
        IrType::I8 => Some(1),
        IrType::I16 => Some(2),
        IrType::I32 | IrType::F32 => Some(4),
        IrType::I64 | IrType::F64 | IrType::Ptr => Some(8),
        _ => None,
    }
}

fn pass_sroa(func: &mut IrFunc, scratch: &mut OptScratch) {
    let nslots = func.slots.len();
    let nvals = func.value_types.len();
    if nslots == 0 {
        return;
    }

    // Track each value -> Option<SlotId> if defined by `Op::SlotAddr(s)`.
    // Multi-block read-only 16-field SROA: all `Op::Store`s to a slot must lie in a single
    // `write_bb` that dominates every `Op::Load` block (checked lazily via CHK dominators).
    scratch.val_slot.clear();
    scratch.val_slot.resize(nvals, u32::MAX);
    scratch.slot_block.clear();
    scratch.slot_block.resize(nslots, u32::MAX);
    scratch.slot_eligible.clear();
    scratch.slot_eligible.resize(nslots, true);
    // Reuse `licm_min_pred` as `slot_first_load_bb`: u32::MAX = no loads,
    // bi = all loads so far in bb `bi`, u32::MAX - 1 = loads in >1 distinct blocks.
    scratch.licm_min_pred.clear();
    scratch.licm_min_pred.resize(nslots, u32::MAX);

    // Up to 16 non-overlapping scalar fields `(offset, ty, stored)` per slot (lazy init via `sroa_nfields == 0`).
    if scratch.sroa_fields.len() < nslots {
        scratch.sroa_fields.resize(nslots, [(0, IrType::Void, false); 16]);
    }
    scratch.sroa_nfields.clear();
    scratch.sroa_nfields.resize(nslots, 0);

    for b in &func.blocks {
        for inst in &func.insts[b.insts_range()] {
            if let Op::SlotAddr(sid) = inst.op {
                if inst.dst != ValueId::NONE {
                    scratch.val_slot[inst.dst.0 as usize] = sid.0;
                }
            }
        }
    }

    let mut remaining_eligible = nslots;
    let find_or_add_field = |fields: &mut [(i32, IrType, bool); 16],
                             nfields: &mut u8,
                             off: i32,
                             ty: IrType,
                             is_store: bool|
     -> bool {
        let Some(sz) = scalar_byte_size(ty) else {
            return false;
        };
        if off < 0 {
            return false;
        }
        let n = *nfields as usize;
        for f in &mut fields[..n] {
            if f.0 == off {
                if f.1 != ty {
                    return false;
                }
                if is_store {
                    f.2 = true;
                }
                return true;
            }
            let fsz = scalar_byte_size(f.1).unwrap_or(0);
            if off < f.0 + fsz && f.0 < off + sz {
                return false;
            }
        }
        if n >= 16 {
            return false;
        }
        fields[n] = (off, ty, is_store);
        *nfields = (n + 1) as u8;
        true
    };

    // Pass A: identify the single `write_bb` per slot, track load blocks, validate non-escaping
    // Load/Store uses, and collect up to 16 non-overlapping scalar fields.
    for (bi, b) in func.blocks.iter().enumerate() {
        for inst in &func.insts[b.insts_range()] {
            match inst.op {
                Op::Load { ptr, offset } if scratch.val_slot[ptr.0 as usize] != u32::MAX => {
                    let s = scratch.val_slot[ptr.0 as usize] as usize;
                    if !scratch.slot_eligible[s] {
                        continue;
                    }
                    let lb = scratch.licm_min_pred[s];
                    if lb == u32::MAX {
                        scratch.licm_min_pred[s] = bi as u32;
                    } else if lb != bi as u32 {
                        scratch.licm_min_pred[s] = u32::MAX - 1;
                    }
                    if !find_or_add_field(
                        &mut scratch.sroa_fields[s],
                        &mut scratch.sroa_nfields[s],
                        offset,
                        inst.ty,
                        false,
                    ) {
                        scratch.slot_eligible[s] = false;
                        remaining_eligible -= 1;
                        if remaining_eligible == 0 {
                            return;
                        }
                    }
                }
                Op::Store { ptr, offset, val } if scratch.val_slot[ptr.0 as usize] != u32::MAX => {
                    let s = scratch.val_slot[ptr.0 as usize] as usize;
                    let vty = func.val_ty(val);
                    let vs = scratch.val_slot[val.0 as usize];
                    if vs != u32::MAX && scratch.slot_eligible[vs as usize] {
                        scratch.slot_eligible[vs as usize] = false;
                        remaining_eligible -= 1;
                        if remaining_eligible == 0 {
                            return;
                        }
                    }
                    if !scratch.slot_eligible[s] {
                        continue;
                    }
                    if scratch.slot_block[s] == u32::MAX {
                        scratch.slot_block[s] = bi as u32;
                    } else if scratch.slot_block[s] != bi as u32 {
                        // Stores in more than one block -> requires phi nodes; skip.
                        scratch.slot_eligible[s] = false;
                        remaining_eligible -= 1;
                        if remaining_eligible == 0 {
                            return;
                        }
                        continue;
                    }
                    if !find_or_add_field(
                        &mut scratch.sroa_fields[s],
                        &mut scratch.sroa_nfields[s],
                        offset,
                        vty,
                        true,
                    ) {
                        scratch.slot_eligible[s] = false;
                        remaining_eligible -= 1;
                        if remaining_eligible == 0 {
                            return;
                        }
                    }
                }
                other => {
                    func.for_each_op_use(other, |u| {
                        let s = scratch.val_slot[u.0 as usize];
                        if s != u32::MAX && scratch.slot_eligible[s as usize] {
                            scratch.slot_eligible[s as usize] = false;
                            remaining_eligible -= 1;
                        }
                    });
                    if remaining_eligible == 0 {
                        return;
                    }
                }
            }
        }
        func.for_each_term_use(b.term, |u| {
            let s = scratch.val_slot[u.0 as usize];
            if s != u32::MAX && scratch.slot_eligible[s as usize] {
                scratch.slot_eligible[s as usize] = false;
                remaining_eligible -= 1;
            }
        });
        if remaining_eligible == 0 {
            return;
        }
    }

    // Reject slots with no stores or with any field that was loaded but never stored,
    // and determine whether any surviving slot has a load outside its `write_bb`.
    let mut any_multiblock = false;
    for s in 0..nslots {
        if !scratch.slot_eligible[s] {
            continue;
        }
        if scratch.slot_block[s] == u32::MAX || scratch.sroa_nfields[s] == 0 {
            scratch.slot_eligible[s] = false;
            remaining_eligible -= 1;
            continue;
        }
        let n = scratch.sroa_nfields[s] as usize;
        if scratch.sroa_fields[s][..n].iter().any(|f| !f.2) {
            scratch.slot_eligible[s] = false;
            remaining_eligible -= 1;
            continue;
        }
        let lb = scratch.licm_min_pred[s];
        if lb != u32::MAX && lb != scratch.slot_block[s] {
            any_multiblock = true;
        }
    }
    if remaining_eligible == 0 {
        return;
    }

    // Verify dominance lazily if any load occurs in a different block from `write_bb`.
    if any_multiblock {
        compute_dom_euler(func, &mut scratch.dom);
        for (bi, b) in func.blocks.iter().enumerate() {
            for inst in &func.insts[b.insts_range()] {
                if let Op::Load { ptr, .. } = inst.op {
                    let s = scratch.val_slot[ptr.0 as usize];
                    if s != u32::MAX && scratch.slot_eligible[s as usize] {
                        let wb = scratch.slot_block[s as usize] as usize;
                        if wb != bi && !scratch.dom.dominates(wb, bi) {
                            scratch.slot_eligible[s as usize] = false;
                            remaining_eligible -= 1;
                        }
                    }
                }
            }
        }
        if remaining_eligible == 0 {
            return;
        }
    }

    // Verify in-block load-after-store ordering inside each slot's `write_bb` in a SINGLE
    // O(I) pass over blocks that own at least one eligible slot.
    let nblocks = func.blocks.len();
    scratch.const_kind.clear();
    scratch.const_kind.resize(nblocks, 0);
    if scratch.sroa_cur_val.len() < nslots {
        scratch.sroa_cur_val.resize(nslots, [ValueId::NONE; 16]);
    }
    for s in 0..nslots {
        if scratch.slot_eligible[s] {
            scratch.sroa_cur_val[s] = [ValueId::NONE; 16];
            scratch.const_kind[scratch.slot_block[s] as usize] = 1;
        }
    }
    for bi in 0..nblocks {
        if scratch.const_kind[bi] == 0 {
            continue;
        }
        for inst in &func.insts[func.blocks[bi].insts_range()] {
            match inst.op {
                Op::Store { ptr, offset, val } => {
                    let s = scratch.val_slot[ptr.0 as usize];
                    if s != u32::MAX && scratch.slot_eligible[s as usize] {
                        let si = s as usize;
                        let n = scratch.sroa_nfields[si] as usize;
                        for fi in 0..n {
                            if scratch.sroa_fields[si][fi].0 == offset {
                                scratch.sroa_cur_val[si][fi] = val;
                                break;
                            }
                        }
                    }
                }
                Op::Load { ptr, offset } => {
                    let s = scratch.val_slot[ptr.0 as usize];
                    if s != u32::MAX
                        && scratch.slot_eligible[s as usize]
                        && scratch.slot_block[s as usize] == bi as u32
                    {
                        let si = s as usize;
                        let n = scratch.sroa_nfields[si] as usize;
                        for fi in 0..n {
                            if scratch.sroa_fields[si][fi].0 == offset {
                                if scratch.sroa_cur_val[si][fi] == ValueId::NONE {
                                    scratch.slot_eligible[si] = false;
                                    remaining_eligible -= 1;
                                }
                                break;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if remaining_eligible == 0 {
        return;
    }

    // Pass C: substitute loads (in-block via running value; dominated blocks via final `write_bb` value)
    // and NOP out promoted stores/loads in a SINGLE O(I) pass over write blocks.
    scratch.replacements.clear();
    scratch.replacements.resize(nvals, ValueId::NONE);
    let mut any_changed = false;

    for s in 0..nslots {
        if scratch.slot_eligible[s] {
            scratch.sroa_cur_val[s] = [ValueId::NONE; 16];
        }
    }
    for bi in 0..nblocks {
        if scratch.const_kind[bi] == 0 {
            continue;
        }
        let range = func.blocks[bi].insts_range();
        for ii in range {
            let inst = func.insts[ii];
            match inst.op {
                Op::Store { ptr, offset, val } => {
                    let s = scratch.val_slot[ptr.0 as usize];
                    if s != u32::MAX && scratch.slot_eligible[s as usize] {
                        let si = s as usize;
                        let mut rval = val;
                        while scratch.replacements[rval.0 as usize] != ValueId::NONE {
                            rval = scratch.replacements[rval.0 as usize];
                        }
                        let n = scratch.sroa_nfields[si] as usize;
                        for fi in 0..n {
                            if scratch.sroa_fields[si][fi].0 == offset {
                                scratch.sroa_cur_val[si][fi] = rval;
                                func.insts[ii].op = Op::Nop;
                                any_changed = true;
                                break;
                            }
                        }
                    }
                }
                Op::Load { ptr, offset } => {
                    let s = scratch.val_slot[ptr.0 as usize];
                    if s != u32::MAX
                        && scratch.slot_eligible[s as usize]
                        && scratch.slot_block[s as usize] == bi as u32
                    {
                        let si = s as usize;
                        let n = scratch.sroa_nfields[si] as usize;
                        for fi in 0..n {
                            if scratch.sroa_fields[si][fi].0 == offset
                                && scratch.sroa_cur_val[si][fi] != ValueId::NONE
                            {
                                scratch.replacements[inst.dst.0 as usize] =
                                    scratch.sroa_cur_val[si][fi];
                                func.insts[ii].op = Op::Nop;
                                any_changed = true;
                                break;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Substitute dominated multi-block loads.
    if any_multiblock {
        for bi in 0..func.blocks.len() {
            let range = func.blocks[bi].insts_range();
            for ii in range {
                let inst = func.insts[ii];
                if let Op::Load { ptr, offset } = inst.op {
                    let s = scratch.val_slot[ptr.0 as usize];
                    if s != u32::MAX
                        && scratch.slot_eligible[s as usize]
                        && scratch.slot_block[s as usize] as usize != bi
                    {
                        let si = s as usize;
                        let n = scratch.sroa_nfields[si] as usize;
                        for fi in 0..n {
                            if scratch.sroa_fields[si][fi].0 == offset
                                && scratch.sroa_cur_val[si][fi] != ValueId::NONE
                            {
                                let mut rval = scratch.sroa_cur_val[si][fi];
                                while scratch.replacements[rval.0 as usize] != ValueId::NONE {
                                    rval = scratch.replacements[rval.0 as usize];
                                }
                                scratch.replacements[inst.dst.0 as usize] = rval;
                                func.insts[ii].op = Op::Nop;
                                any_changed = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    if any_changed {
        // Resolve transitive replacement chains before rewriting uses.
        for v in 0..nvals {
            let mut cur = scratch.replacements[v];
            if cur != ValueId::NONE {
                while scratch.replacements[cur.0 as usize] != ValueId::NONE {
                    cur = scratch.replacements[cur.0 as usize];
                }
                scratch.replacements[v] = cur;
            }
        }
        for bi in 0..func.blocks.len() {
            let range = func.blocks[bi].insts_range();
            for ii in range {
                let new_op =
                    rewrite_op_uses(func.insts[ii].op, &scratch.replacements, &mut func.args);
                func.insts[ii].op = new_op;
            }
            rewrite_term_uses(
                &mut func.blocks[bi].term,
                &scratch.replacements,
                &mut func.args,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 2.5: Loop-Invariant Constant Folding / Preheader Check (LICM, O(N))
// ---------------------------------------------------------------------------

fn pass_licm(func: &mut IrFunc, scratch: &mut OptScratch) {
    const MAX_HOISTED_SPLATS: usize = 16;
    let nblocks = func.blocks.len();
    let nvals = func.value_types.len();
    let nloops = scratch.loop_forest.loops.len();
    if nloops <= 1 {
        return;
    }

    // Per-preheader singly-linked buckets (head in `licm_min_pred`, tail in `licm_max_pred`,
    // next links in `licm_hoist_next`) give O(B + H) rebuild and O(body) outer-loop re-hoisting.
    scratch.licm_hoisted.clear();
    scratch.licm_hoist_next.clear();
    scratch.licm_min_pred.clear();
    scratch.licm_min_pred.resize(nblocks, u32::MAX);
    scratch.licm_max_pred.clear();
    scratch.licm_max_pred.resize(nblocks, u32::MAX);
    if scratch.licm_in_loop.len() < nvals {
        scratch.licm_in_loop.resize(nvals, 0);
    }
    if scratch.licm_def_inst.len() < nvals {
        scratch.licm_def_inst.resize(nvals, u32::MAX);
    }

    // Walk loops innermost-to-outermost (reverse pre-order) so invariants hoist across nested loops.
    for lp_idx in (1..nloops).rev() {
        let lp = scratch.loop_forest.loops[lp_idx];
        if lp.irreducible {
            continue;
        }
        let hdr = lp.header as usize;

        // Find unique reachable external predecessor of `hdr` (exact preheader check, no `hdr - 1` assumption).
        let mut pre = u32::MAX;
        let mut ext_preds = 0u32;
        let mut ei = scratch.hdr_edge_head[hdr];
        while ei != u32::MAX {
            let (pi, _, next) = scratch.hdr_edges[ei as usize];
            ei = next;
            let p_lpos = scratch.loop_forest.block_lpos[pi as usize];
            if !lp.contains_lpos(p_lpos) {
                ext_preds += 1;
                pre = pi;
            }
        }
        if ext_preds != 1 {
            continue;
        }
        let pre_idx = pre as usize;
        let is_preheader = matches!(
            func.blocks[pre_idx].term,
            Term::Br { target, .. } if target.0 == lp.header
        );
        if !is_preheader {
            continue;
        }

        // Hoist loop-invariant `ConstFloat` (non-zero) and `VSplat(inv)` into `pre`
        // using generation-stamped `licm_in_loop` (zero memset, zero heap allocation).
        scratch.licm_gen = scratch.licm_gen.wrapping_add(1);
        if scratch.licm_gen == 0 {
            scratch.licm_in_loop.fill(0);
            scratch.licm_gen = 1;
        }
        let epoch = scratch.licm_gen;
        let mut has_inner_hoisted = false;
        for li in lp.begin as usize..lp.end as usize {
            let lb = scratch.loop_forest.layout[li] as usize;
            for &p in &func.block_params[func.blocks[lb].params_range()] {
                scratch.licm_in_loop[p.0 as usize] = epoch;
                scratch.licm_def_inst[p.0 as usize] = u32::MAX;
            }
            for ii in func.blocks[lb].insts_range() {
                let inst = func.insts[ii];
                if inst.dst != ValueId::NONE && !matches!(inst.op, Op::Nop) {
                    scratch.licm_in_loop[inst.dst.0 as usize] = epoch;
                    scratch.licm_def_inst[inst.dst.0 as usize] = ii as u32;
                }
            }
            // Mark values already hoisted into an inner preheader inside `lp` as defined in `lp`.
            let mut hi = scratch.licm_min_pred[lb];
            if hi != u32::MAX {
                has_inner_hoisted = true;
                while hi != u32::MAX {
                    let dst = scratch.licm_hoisted[hi as usize].0.dst;
                    if dst != ValueId::NONE {
                        scratch.licm_in_loop[dst.0 as usize] = epoch;
                        scratch.licm_def_inst[dst.0 as usize] = u32::MAX;
                    }
                    hi = scratch.licm_hoist_next[hi as usize];
                }
            }
        }
        let is_pure_licm_op = |op: Op, in_loop: &[u32], hoisted_splats: usize, args: &[ValueId]| -> bool {
            let inv = |v: ValueId| in_loop[v.0 as usize] != epoch;
            match op {
                Op::ConstFloat(bits) => bits != 0,
                Op::VSplat(s) => hoisted_splats < MAX_HOISTED_SPLATS && inv(s),
                Op::FAdd(a, b)
                | Op::FSub(a, b)
                | Op::FMul(a, b)
                | Op::FDiv(a, b)
                | Op::FMin(a, b)
                | Op::FMax(a, b)
                | Op::Add(a, b)
                | Op::Sub(a, b)
                | Op::Mul(a, b)
                | Op::And(a, b)
                | Op::Or(a, b)
                | Op::Xor(a, b)
                | Op::VAdd(a, b)
                | Op::VSub(a, b)
                | Op::VMul(a, b)
                | Op::VDiv(a, b)
                | Op::VAnd(a, b)
                | Op::VOr(a, b)
                | Op::VXor(a, b)
                | Op::VMin(a, b, _)
                | Op::VMax(a, b, _)
                | Op::VUAddSat(a, b)
                | Op::VSAddSat(a, b)
                | Op::VUSubSat(a, b)
                | Op::VSSubSat(a, b) => hoisted_splats < MAX_HOISTED_SPLATS * 2 && inv(a) && inv(b),
                Op::FFma(a, b, c) | Op::VFma(a, b, c) => {
                    hoisted_splats < MAX_HOISTED_SPLATS * 2 && inv(a) && inv(b) && inv(c)
                }
                Op::FNeg(a)
                | Op::FAbs(a)
                | Op::FSqrt(a)
                | Op::FFloor(a)
                | Op::FCeil(a)
                | Op::FRound(a)
                | Op::FTrunc(a)
                | Op::Neg(a)
                | Op::Not(a)
                | Op::Ctz(a)
                | Op::Clz(a)
                | Op::Popcnt(a)
                | Op::SExt(a)
                | Op::ZExt(a)
                | Op::Trunc(a)
                | Op::IntToFloat { src: a, .. }
                | Op::FloatCast(a)
                | Op::BitCast(a)
                | Op::VNeg(a)
                | Op::VNot(a)
                | Op::VAbs(a)
                | Op::VSqrt(a)
                | Op::VShlImm(a, _)
                | Op::VLShrImm(a, _)
                | Op::VAShrImm(a, _)
                | Op::VStep(a)
                | Op::VCast { val: a, .. }
                | Op::VExtractLane { vec: a, .. } => hoisted_splats < MAX_HOISTED_SPLATS * 2 && inv(a),
                Op::VPermuteU8 { lut: a, idx: b, .. } | Op::VInsertLane { vec: a, val: b, .. } => {
                    hoisted_splats < MAX_HOISTED_SPLATS * 2 && inv(a) && inv(b)
                }
                Op::AsmOp { op, args_start, argc, .. } if op.is_pure() => {
                    let s = args_start as usize;
                    hoisted_splats < MAX_HOISTED_SPLATS * 2
                        && args[s..s + (argc as usize)].iter().all(|&v| inv(v))
                }
                _ => false,
            }
        };
        let mut hoisted_splats = 0usize;
        // Re-hoist invariant instructions that an inner loop already hoisted into a preheader inside `lp`.
        if has_inner_hoisted {
            for li in lp.begin as usize..lp.end as usize {
                let lb = scratch.loop_forest.layout[li] as usize;
                let mut cur = scratch.licm_min_pred[lb];
                if cur == u32::MAX {
                    continue;
                }
                let mut prev = u32::MAX;
                while cur != u32::MAX {
                    let nxt = scratch.licm_hoist_next[cur as usize];
                    let inst = scratch.licm_hoisted[cur as usize].0;
                    let can_rehoist = matches!(inst.op, Op::ConstInt(_) | Op::ConstFloat(0))
                        || is_pure_licm_op(inst.op, &scratch.licm_in_loop, hoisted_splats, &func.args);
                    if can_rehoist {
                        if !matches!(inst.op, Op::ConstInt(_) | Op::ConstFloat(_)) {
                            hoisted_splats += 1;
                        }
                        if inst.dst != ValueId::NONE {
                            scratch.licm_in_loop[inst.dst.0 as usize] = 0;
                        }
                        // Detach `cur` from `lb`'s bucket.
                        if prev == u32::MAX {
                            scratch.licm_min_pred[lb] = nxt;
                        } else {
                            scratch.licm_hoist_next[prev as usize] = nxt;
                        }
                        if nxt == u32::MAX {
                            scratch.licm_max_pred[lb] = prev;
                        }
                        // Append `cur` to `pre_idx`'s bucket (guaranteed `pre_idx != lb`).
                        scratch.licm_hoist_next[cur as usize] = u32::MAX;
                        if scratch.licm_min_pred[pre_idx] == u32::MAX {
                            scratch.licm_min_pred[pre_idx] = cur;
                            scratch.licm_max_pred[pre_idx] = cur;
                        } else {
                            let tail = scratch.licm_max_pred[pre_idx] as usize;
                            scratch.licm_hoist_next[tail] = cur;
                            scratch.licm_max_pred[pre_idx] = cur;
                        }
                    } else {
                        prev = cur;
                    }
                    cur = nxt;
                }
            }
        }
        for li in lp.begin as usize..lp.end as usize {
            let lb = scratch.loop_forest.layout[li] as usize;
            let range = func.blocks[lb].insts_range();
            for ii in range {
                let inst = func.insts[ii];
                if inst.dst == ValueId::NONE {
                    continue;
                }
                // If a VSplat consumes a loop-local ConstInt or ConstFloat(0), hoist that constant
                // into the preheader first so the VSplat itself becomes loop-invariant and hoists too.
                if let Op::VSplat(s) = inst.op {
                    if hoisted_splats < MAX_HOISTED_SPLATS
                        && scratch.licm_in_loop[s.0 as usize] == epoch
                    {
                        let c_ii = scratch.licm_def_inst[s.0 as usize];
                        if c_ii != u32::MAX {
                            let c_ii = c_ii as usize;
                            let c_inst = func.insts[c_ii];
                            if c_inst.dst != ValueId::NONE
                                && matches!(c_inst.op, Op::ConstInt(_) | Op::ConstFloat(0))
                            {
                                scratch.licm_in_loop[s.0 as usize] = 0;
                                let c_meta = func.inst_meta.get(c_ii).copied().unwrap_or((
                                    crate::span::Span::DUMMY,
                                    crate::link::OriginTag::UserWork,
                                ));
                                let hi = scratch.licm_hoisted.len() as u32;
                                scratch.licm_hoisted.push((c_inst, c_meta.0, c_meta.1));
                                scratch.licm_hoist_next.push(u32::MAX);
                                if scratch.licm_min_pred[pre_idx] == u32::MAX {
                                    scratch.licm_min_pred[pre_idx] = hi;
                                    scratch.licm_max_pred[pre_idx] = hi;
                                } else {
                                    let tail = scratch.licm_max_pred[pre_idx] as usize;
                                    scratch.licm_hoist_next[tail] = hi;
                                    scratch.licm_max_pred[pre_idx] = hi;
                                }
                                func.insts[c_ii].dst = ValueId::NONE;
                                func.insts[c_ii].op = Op::Nop;
                            }
                        }
                    }
                }
                let can_hoist = is_pure_licm_op(inst.op, &scratch.licm_in_loop, hoisted_splats, &func.args);
                if can_hoist {
                    if !matches!(inst.op, Op::ConstFloat(_)) {
                        hoisted_splats += 1;
                    }
                    scratch.licm_in_loop[inst.dst.0 as usize] = 0;
                    let meta = func
                        .inst_meta
                        .get(ii)
                        .copied()
                        .unwrap_or((crate::span::Span::DUMMY, crate::link::OriginTag::UserWork));
                    let hi = scratch.licm_hoisted.len() as u32;
                    scratch.licm_hoisted.push((inst, meta.0, meta.1));
                    scratch.licm_hoist_next.push(u32::MAX);
                    if scratch.licm_min_pred[pre_idx] == u32::MAX {
                        scratch.licm_min_pred[pre_idx] = hi;
                        scratch.licm_max_pred[pre_idx] = hi;
                    } else {
                        let tail = scratch.licm_max_pred[pre_idx] as usize;
                        scratch.licm_hoist_next[tail] = hi;
                        scratch.licm_max_pred[pre_idx] = hi;
                    }
                    func.insts[ii].dst = ValueId::NONE;
                    func.insts[ii].op = Op::Nop;
                }
            }
        }
    }

    if !scratch.licm_hoisted.is_empty() {
        let has_meta = !func.inst_meta.is_empty();
        scratch.licm_new_insts.clear();
        scratch
            .licm_new_insts
            .reserve(func.insts.len() + scratch.licm_hoisted.len());
        if has_meta {
            scratch.licm_new_meta.clear();
            scratch
                .licm_new_meta
                .reserve(func.inst_meta.len() + scratch.licm_hoisted.len());
        }
        let mut any_remapped = false;
        for (bidx, blk) in func.blocks.iter_mut().enumerate() {
            let start = scratch.licm_new_insts.len() as u32;
            let old_range = blk.insts_range();
            scratch
                .licm_new_insts
                .extend_from_slice(&func.insts[old_range.clone()]);
            if has_meta {
                scratch
                    .licm_new_meta
                    .extend_from_slice(&func.inst_meta[old_range]);
            }
            let mut hi = scratch.licm_min_pred[bidx];
            if hi != u32::MAX {
                scratch.licm_pre_fconsts.clear();
                while hi != u32::MAX {
                    let (inst, sp, orig) = scratch.licm_hoisted[hi as usize];
                    hi = scratch.licm_hoist_next[hi as usize];
                    if let Op::ConstFloat(bits) = inst.op {
                        let mut dup = ValueId::NONE;
                        for &(ty, b, v) in &scratch.licm_pre_fconsts {
                            if ty == inst.ty && b == bits {
                                dup = v;
                                break;
                            }
                        }
                        if dup != ValueId::NONE {
                            if !any_remapped {
                                scratch.replacements.clear();
                                scratch
                                    .replacements
                                    .resize(func.value_types.len(), ValueId::NONE);
                                any_remapped = true;
                            }
                            scratch.replacements[inst.dst.0 as usize] = dup;
                            continue;
                        }
                        scratch.licm_pre_fconsts.push((inst.ty, bits, inst.dst));
                    }
                    scratch.licm_new_insts.push(inst);
                    if has_meta {
                        scratch.licm_new_meta.push((sp, orig));
                    }
                }
            }
            blk.insts_start = start;
            blk.insts_len = (scratch.licm_new_insts.len() as u32) - start;
        }
        std::mem::swap(&mut func.insts, &mut scratch.licm_new_insts);
        if has_meta {
            std::mem::swap(&mut func.inst_meta, &mut scratch.licm_new_meta);
        }
        if any_remapped {
            for inst in &mut func.insts {
                inst.op = rewrite_op_uses(inst.op, &scratch.replacements, &mut func.args);
            }
            for blk in &mut func.blocks {
                rewrite_term_uses(&mut blk.term, &scratch.replacements, &mut func.args);
            }
        }
    }
}

/// Conservative signed `[min, max]` range for a value in `pass_const_fold_impl`.
/// Uses only L1-hot `const_kind` + `const_vals` (zero extra arrays or IR lookups).
#[inline]
fn val_signed_range(
    v: ValueId,
    ty: IrType,
    const_kind: &[u8],
    const_vals: &[u64],
) -> Option<(i128, i128)> {
    let vi = v.0 as usize;
    match const_kind[vi] {
        CK_INT => {
            let c = const_vals[vi];
            let s = match ty {
                IrType::I8 => (c as i8) as i128,
                IrType::I16 => (c as i16) as i128,
                IrType::I32 => (c as i32) as i128,
                IrType::I64 => (c as i64) as i128,
                _ => return None,
            };
            Some((s, s))
        }
        CK_ZEXT_I8 => Some((0, (1i128 << 8) - 1)),
        CK_ZEXT_I16 => Some((0, (1i128 << 16) - 1)),
        CK_ZEXT_I32 => Some((0, (1i128 << 32) - 1)),
        CK_SEXT_I8 => Some((i8::MIN as i128, i8::MAX as i128)),
        CK_SEXT_I16 => Some((i16::MIN as i128, i16::MAX as i128)),
        CK_SEXT_I32 => Some((i32::MIN as i128, i32::MAX as i128)),
        CK_AND_MASK => {
            let raw = const_vals[vi];
            let mask = match ty {
                IrType::I8 => (raw as i8) as i128,
                IrType::I16 => (raw as i16) as i128,
                IrType::I32 => (raw as i32) as i128,
                IrType::I64 => (raw as i64) as i128,
                _ => return None,
            };
            if mask >= 0 { Some((0, mask)) } else { None }
        }
        CK_URANGE_MAX => {
            let umax = const_vals[vi];
            let smax: u64 = match ty {
                IrType::I8 => i8::MAX as u64,
                IrType::I16 => i16::MAX as u64,
                IrType::I32 => i32::MAX as u64,
                IrType::I64 => i64::MAX as u64,
                _ => return None,
            };
            if umax <= smax {
                Some((0, umax as i128))
            } else {
                None
            }
        }
        CK_SRANGE_POS_MAX => Some((0, (const_vals[vi] as i64) as i128)),
        CK_SRANGE_SYM => {
            let c = (const_vals[vi] as i64) as i128;
            if c >= 0 { Some((-c, c)) } else { None }
        }
        _ => None,
    }
}

#[inline]
fn val_unsigned_range(
    v: ValueId,
    ty: IrType,
    const_kind: &[u8],
    const_vals: &[u64],
) -> Option<(u128, u128)> {
    let vi = v.0 as usize;
    let mask_ty = |raw: u64| -> Option<u128> {
        match ty {
            IrType::I8 => Some((raw as u8) as u128),
            IrType::I16 => Some((raw as u16) as u128),
            IrType::I32 => Some((raw as u32) as u128),
            IrType::I64 => Some(raw as u128),
            _ => None,
        }
    };
    match const_kind[vi] {
        CK_INT => {
            let u = mask_ty(const_vals[vi])?;
            Some((u, u))
        }
        CK_ZEXT_I8 => Some((0, u8::MAX as u128)),
        CK_ZEXT_I16 => Some((0, u16::MAX as u128)),
        CK_ZEXT_I32 => Some((0, u32::MAX as u128)),
        CK_AND_MASK => Some((0, mask_ty(const_vals[vi])?)),
        CK_URANGE_MAX | CK_SRANGE_POS_MAX => Some((0, mask_ty(const_vals[vi])?)),
        _ => None,
    }
}

#[inline]
fn unsigned_ty_max(ty: IrType) -> Option<u128> {
    match ty {
        IrType::I8 => Some(u8::MAX as u128),
        IrType::I16 => Some(u16::MAX as u128),
        IrType::I32 => Some(u32::MAX as u128),
        IrType::I64 => Some(u64::MAX as u128),
        _ => None,
    }
}

#[inline]
fn signed_ty_bounds(ty: IrType) -> Option<(i128, i128)> {
    match ty {
        IrType::I8 => Some((i8::MIN as i128, i8::MAX as i128)),
        IrType::I16 => Some((i16::MIN as i128, i16::MAX as i128)),
        IrType::I32 => Some((i32::MIN as i128, i32::MAX as i128)),
        IrType::I64 => Some((i64::MIN as i128, i64::MAX as i128)),
        _ => None,
    }
}

/// Fused single-sweep Constant Folding + Algebraic Simplification + optional Local CSE.
fn pass_const_fold_impl<const DO_CSE: bool>(func: &mut IrFunc, scratch: &mut OptScratch) -> bool {
    let nvals = func.value_types.len();
    scratch.const_kind.clear();
    scratch.const_kind.resize(nvals, CK_NONE);
    if scratch.const_vals.len() < nvals {
        scratch.const_vals.resize(nvals, 0);
    }
    scratch.replacements.clear();
    scratch.replacements.resize(nvals, ValueId::NONE);
    let mut any_replaced = false;
    let mut cfg_simplified = false;

    let nblocks = func.blocks.len();
    if DO_CSE {
        if nblocks > 1 {
            // Reuse licm_min_pred as pred_count and licm_max_pred as single_pred.
            scratch.licm_min_pred.clear();
            scratch.licm_min_pred.resize(nblocks, 0);
            scratch.licm_max_pred.clear();
            scratch.licm_max_pred.resize(nblocks, u32::MAX);
            for (pi, b) in func.blocks.iter().enumerate() {
                let p = pi as u32;
                let mut add_edge = |succ: BlockId| {
                    let s = succ.0 as usize;
                    if s < nblocks {
                        if scratch.licm_min_pred[s] == 0 {
                            scratch.licm_max_pred[s] = p;
                        }
                        scratch.licm_min_pred[s] = scratch.licm_min_pred[s].saturating_add(1);
                    }
                };
                match b.term {
                    Term::Br { target, .. } => add_edge(target),
                    Term::BrIf {
                        then_bb, else_bb, ..
                    } => {
                        add_edge(then_bb);
                        if else_bb != then_bb {
                            add_edge(else_bb);
                        }
                    }
                    _ => {}
                }
            }
        }
        scratch.ebb_loads.clear();
        scratch.ebb_known.clear();
        scratch.ebb_cmp_guards.clear();
    }

    let mut active_chain_bb = u32::MAX;
    let mut epoch = 0u32;

    for bi in 0..nblocks {
        let range = func.blocks[bi].insts_range();
        if DO_CSE {
            let continues_chain = bi > 0
                && func.blocks[bi].params_len == 0
                && scratch.licm_min_pred[bi] == 1
                && scratch.licm_max_pred[bi] == active_chain_bb;
            if continues_chain {
                if let Term::BrIf {
                    cond,
                    then_bb,
                    else_bb,
                    ..
                } = func.blocks[active_chain_bb as usize].term
                {
                    if then_bb != else_bb {
                        let truth = then_bb.0 as usize == bi;
                        if truth || else_bb.0 as usize == bi {
                            if scratch.ebb_known.len() < 64 {
                                scratch.ebb_known.push((cond, truth as u8));
                            }
                            let pr = func.blocks[active_chain_bb as usize].insts_range();
                            for pii in pr.rev().take(3) {
                                let pinst = func.insts[pii];
                                if pinst.dst == cond {
                                    if let Op::ICmp(cc, lhs, rhs) = pinst.op {
                                        if scratch.ebb_cmp_guards.len() < 16 {
                                            scratch.ebb_cmp_guards.push((cc, lhs, rhs, truth));
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            } else {
                epoch = scratch.next_cse_gen();
                scratch.ebb_loads.clear();
                scratch.ebb_known.clear();
                scratch.ebb_cmp_guards.clear();
            }
        }
        for ii in range {
            let mut op = func.insts[ii].op;
            if any_replaced {
                op = rewrite_op_uses(op, &scratch.replacements, &mut func.args);
                func.insts[ii].op = op;
            }
            // Fused devirtualization: rewrite `CallIndirect` with known `FnAddr` (including void calls).
            if let Op::CallIndirect { callee, args, call_conv } = op {
                if scratch.const_kind[callee.0 as usize] == CK_FN_ADDR {
                    op = Op::Call {
                        target_fn: scratch.const_vals[callee.0 as usize] as u32,
                        args,
                        call_conv,
                    };
                    func.insts[ii].op = op;
                }
            }
            if DO_CSE
                && matches!(
                    op,
                    Op::Store { .. }
                        | Op::StoreRelaxed64 { .. }
                        | Op::StoreRelease64 { .. }
                        | Op::VolatileLoad { .. }
                        | Op::VolatileStore { .. }
                        | Op::AtomicOrRelaxed64 { .. }
                        | Op::AtomicLoad { .. }
                        | Op::AtomicStore { .. }
                        | Op::AtomicRmw { .. }
                        | Op::AtomicFence(_)
                        | Op::Memcpy { .. }
                        | Op::MemZero { .. }
                        | Op::VStore { .. }
                        | Op::VStreamStore { .. }
                        | Op::VTruncStore { .. }
                        | Op::Arm64LdN { .. }
                        | Op::Arm64StN { .. }
                        | Op::AsmOp { .. }
                        | Op::Call { .. }
                        | Op::CallIndirect { .. }
                        | Op::CallRuntime { .. }
                        | Op::Trap
                )
            {
                scratch.ebb_loads.clear();
            }
            let dst = func.insts[ii].dst;
            if dst == ValueId::NONE {
                continue;
            }
            let ty = func.insts[ii].ty;
            let d = dst.0 as usize;
            let folded = match op {
                Op::ConstInt(c) => {
                    scratch.const_kind[d] = CK_INT;
                    scratch.const_vals[d] = c as u64;
                    None
                }
                Op::ConstFloat(bits) => {
                    scratch.const_kind[d] = CK_FLOAT;
                    scratch.const_vals[d] = bits;
                    None
                }
                Op::FnAddr(fid) => {
                    scratch.const_kind[d] = CK_FN_ADDR;
                    scratch.const_vals[d] = fid as u64;
                    None
                }
                Op::VSplat(s) => {
                    if scratch.const_kind[s.0 as usize] == CK_INT {
                        scratch.const_kind[d] = CK_VSPLAT_INT;
                        scratch.const_vals[d] = scratch.const_vals[s.0 as usize];
                    }
                    None
                }
                Op::VShl(a, b) | Op::VLShr(a, b) | Op::VAShr(a, b) => {
                    if scratch.const_kind[b.0 as usize] == CK_VSPLAT_INT
                        && matches!(
                            ty,
                            IrType::V128(V128Lane::I16x8 | V128Lane::I32x4 | V128Lane::I64x2)
                                | IrType::V256(V256Lane::I16x16 | V256Lane::I32x8)
                        )
                    {
                        let imm = scratch.const_vals[b.0 as usize].min(255) as u8;
                        Some(match op {
                            Op::VShl(..) => Op::VShlImm(a, imm),
                            Op::VLShr(..) => Op::VLShrImm(a, imm),
                            _ => Op::VAShrImm(a, imm),
                        })
                    } else {
                        None
                    }
                }
                Op::Copy(a) => {
                    let ai = a.0 as usize;
                    scratch.replacements[d] = a;
                    scratch.const_kind[d] = scratch.const_kind[ai];
                    scratch.const_vals[d] = scratch.const_vals[ai];
                    any_replaced = true;
                    Some(Op::Nop)
                }
                Op::BitCast(a) if func.val_ty(a) == ty => {
                    let ai = a.0 as usize;
                    scratch.replacements[d] = a;
                    scratch.const_kind[d] = scratch.const_kind[ai];
                    scratch.const_vals[d] = scratch.const_vals[ai];
                    any_replaced = true;
                    Some(Op::Nop)
                }
                Op::Add(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        Some(Op::ConstInt(av.wrapping_add(bv)))
                    } else if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && av == 0 {
                        scratch.replacements[d] = b;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else {
                        None
                    }
                }
                Op::Sub(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        Some(Op::ConstInt(av.wrapping_sub(bv)))
                    } else if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if a == b {
                        Some(Op::ConstInt(0))
                    } else {
                        None
                    }
                }
                Op::Mul(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        Some(Op::ConstInt(av.wrapping_mul(bv)))
                    } else if (bk == CK_INT && bv == 0) || (ak == CK_INT && av == 0) {
                        Some(Op::ConstInt(0))
                    } else if bk == CK_INT && bv == 1 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && av == 1 {
                        scratch.replacements[d] = b;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else {
                        None
                    }
                }
                Op::SAddTrap(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        match ty {
                            IrType::I8 => (av as i8).checked_add(bv as i8).map(|v| Op::ConstInt(v as i64)),
                            IrType::I16 => (av as i16).checked_add(bv as i16).map(|v| Op::ConstInt(v as i64)),
                            IrType::I32 => (av as i32).checked_add(bv as i32).map(|v| Op::ConstInt(v as i64)),
                            _ => av.checked_add(bv).map(Op::ConstInt),
                        }
                    } else if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && av == 0 {
                        scratch.replacements[d] = b;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if let (Some((lo, hi)), Some((amin, amax)), Some((bmin, bmax))) = (
                        signed_ty_bounds(ty),
                        val_signed_range(a, ty, &scratch.const_kind, &scratch.const_vals),
                        val_signed_range(b, ty, &scratch.const_kind, &scratch.const_vals),
                    ) {
                        if amin + bmin >= lo && amax + bmax <= hi {
                            Some(Op::Add(a, b))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                Op::UAddTrap(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                    if ak == CK_INT && bk == CK_INT {
                        match ty {
                            IrType::I8 => (av as u8).checked_add(bv as u8).map(|v| Op::ConstInt(v as i64)),
                            IrType::I16 => (av as u16).checked_add(bv as u16).map(|v| Op::ConstInt(v as i64)),
                            IrType::I32 => (av as u32).checked_add(bv as u32).map(|v| Op::ConstInt(v as i64)),
                            _ => av.checked_add(bv).map(|v| Op::ConstInt(v as i64)),
                        }
                    } else if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && av == 0 {
                        scratch.replacements[d] = b;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if let (Some(umax), Some((_, amax)), Some((_, bmax))) = (
                        unsigned_ty_max(ty),
                        val_unsigned_range(a, ty, &scratch.const_kind, &scratch.const_vals),
                        val_unsigned_range(b, ty, &scratch.const_kind, &scratch.const_vals),
                    ) {
                        if amax + bmax <= umax {
                            scratch.const_kind[d] = CK_URANGE_MAX;
                            scratch.const_vals[d] = (amax + bmax) as u64;
                            Some(Op::Add(a, b))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                Op::SSubTrap(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        match ty {
                            IrType::I8 => (av as i8).checked_sub(bv as i8).map(|v| Op::ConstInt(v as i64)),
                            IrType::I16 => (av as i16).checked_sub(bv as i16).map(|v| Op::ConstInt(v as i64)),
                            IrType::I32 => (av as i32).checked_sub(bv as i32).map(|v| Op::ConstInt(v as i64)),
                            _ => av.checked_sub(bv).map(Op::ConstInt),
                        }
                    } else if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if a == b {
                        Some(Op::ConstInt(0))
                    } else if let (Some((lo, hi)), Some((amin, amax)), Some((bmin, bmax))) = (
                        signed_ty_bounds(ty),
                        val_signed_range(a, ty, &scratch.const_kind, &scratch.const_vals),
                        val_signed_range(b, ty, &scratch.const_kind, &scratch.const_vals),
                    ) {
                        if amin - bmax >= lo && amax - bmin <= hi {
                            Some(Op::Sub(a, b))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                Op::USubTrap(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                    if ak == CK_INT && bk == CK_INT {
                        match ty {
                            IrType::I8 => (av as u8).checked_sub(bv as u8).map(|v| Op::ConstInt(v as i64)),
                            IrType::I16 => (av as u16).checked_sub(bv as u16).map(|v| Op::ConstInt(v as i64)),
                            IrType::I32 => (av as u32).checked_sub(bv as u32).map(|v| Op::ConstInt(v as i64)),
                            _ => av.checked_sub(bv).map(|v| Op::ConstInt(v as i64)),
                        }
                    } else if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if a == b {
                        Some(Op::ConstInt(0))
                    } else if let (Some((amin, _)), Some((_, bmax))) = (
                        val_unsigned_range(a, ty, &scratch.const_kind, &scratch.const_vals),
                        val_unsigned_range(b, ty, &scratch.const_kind, &scratch.const_vals),
                    ) && amin >= bmax
                    {
                        Some(Op::Sub(a, b))
                    } else if DO_CSE
                        && scratch.ebb_cmp_guards.iter().any(|&(cc, gl, gr, truth)| {
                            (gl == a
                                && gr == b
                                && ((truth && matches!(cc, ICmpCond::Uge | ICmpCond::Ugt))
                                    || (!truth && matches!(cc, ICmpCond::Ult))))
                                || (gl == b
                                    && gr == a
                                    && ((truth && matches!(cc, ICmpCond::Ule | ICmpCond::Ult))
                                        || (!truth && matches!(cc, ICmpCond::Ugt))))
                        })
                    {
                        Some(Op::Sub(a, b))
                    } else {
                        None
                    }
                }
                Op::SMulTrap(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        match ty {
                            IrType::I8 => (av as i8).checked_mul(bv as i8).map(|v| Op::ConstInt(v as i64)),
                            IrType::I16 => (av as i16).checked_mul(bv as i16).map(|v| Op::ConstInt(v as i64)),
                            IrType::I32 => (av as i32).checked_mul(bv as i32).map(|v| Op::ConstInt(v as i64)),
                            _ => av.checked_mul(bv).map(Op::ConstInt),
                        }
                    } else if (bk == CK_INT && bv == 0) || (ak == CK_INT && av == 0) {
                        Some(Op::ConstInt(0))
                    } else if bk == CK_INT && bv == 1 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && av == 1 {
                        scratch.replacements[d] = b;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if let (Some((lo, hi)), Some((amin, amax)), Some((bmin, bmax))) = (
                        signed_ty_bounds(ty),
                        val_signed_range(a, ty, &scratch.const_kind, &scratch.const_vals),
                        val_signed_range(b, ty, &scratch.const_kind, &scratch.const_vals),
                    ) {
                        let p0 = amin * bmin;
                        let p1 = amin * bmax;
                        let p2 = amax * bmin;
                        let p3 = amax * bmax;
                        let pmin = p0.min(p1).min(p2).min(p3);
                        let pmax = p0.max(p1).max(p2).max(p3);
                        if pmin >= lo && pmax <= hi {
                            Some(Op::Mul(a, b))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                Op::UMulTrap(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                    if ak == CK_INT && bk == CK_INT {
                        match ty {
                            IrType::I8 => (av as u8).checked_mul(bv as u8).map(|v| Op::ConstInt(v as i64)),
                            IrType::I16 => (av as u16).checked_mul(bv as u16).map(|v| Op::ConstInt(v as i64)),
                            IrType::I32 => (av as u32).checked_mul(bv as u32).map(|v| Op::ConstInt(v as i64)),
                            _ => av.checked_mul(bv).map(|v| Op::ConstInt(v as i64)),
                        }
                    } else if (bk == CK_INT && bv == 0) || (ak == CK_INT && av == 0) {
                        Some(Op::ConstInt(0))
                    } else if bk == CK_INT && bv == 1 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && av == 1 {
                        scratch.replacements[d] = b;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if let (Some(umax), Some((_, amax)), Some((_, bmax))) = (
                        unsigned_ty_max(ty),
                        val_unsigned_range(a, ty, &scratch.const_kind, &scratch.const_vals),
                        val_unsigned_range(b, ty, &scratch.const_kind, &scratch.const_vals),
                    ) {
                        if let Some(pmax) = amax.checked_mul(bmax)
                            && pmax <= umax
                        {
                            scratch.const_kind[d] = CK_URANGE_MAX;
                            scratch.const_vals[d] = pmax as u64;
                            Some(Op::Mul(a, b))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                Op::SDiv(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        match ty {
                            IrType::I8 => (av as i8).checked_div(bv as i8).map(|v| Op::ConstInt(v as i64)),
                            IrType::I16 => (av as i16).checked_div(bv as i16).map(|v| Op::ConstInt(v as i64)),
                            IrType::I32 => (av as i32).checked_div(bv as i32).map(|v| Op::ConstInt(v as i64)),
                            _ => av.checked_div(bv).map(Op::ConstInt),
                        }
                    } else if bk == CK_INT && bv == 1 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else {
                        None
                    }
                }
                Op::UDiv(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                    if ak == CK_INT && bk == CK_INT {
                        match ty {
                            IrType::I8 => (av as u8).checked_div(bv as u8).map(|v| Op::ConstInt(v as i64)),
                            IrType::I16 => (av as u16).checked_div(bv as u16).map(|v| Op::ConstInt(v as i64)),
                            IrType::I32 => (av as u32).checked_div(bv as u32).map(|v| Op::ConstInt(v as i64)),
                            _ => av.checked_div(bv).map(|v| Op::ConstInt(v as i64)),
                        }
                    } else if bk == CK_INT && bv == 1 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else {
                        None
                    }
                }
                Op::SRem(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        match ty {
                            IrType::I8 => (av as i8).checked_rem(bv as i8).map(|v| Op::ConstInt(v as i64)),
                            IrType::I16 => (av as i16).checked_rem(bv as i16).map(|v| Op::ConstInt(v as i64)),
                            IrType::I32 => (av as i32).checked_rem(bv as i32).map(|v| Op::ConstInt(v as i64)),
                            _ => av.checked_rem(bv).map(Op::ConstInt),
                        }
                    } else if bk == CK_INT && bv == 1 {
                        Some(Op::ConstInt(0))
                    } else {
                        None
                    }
                }
                Op::URem(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                    if ak == CK_INT && bk == CK_INT {
                        match ty {
                            IrType::I8 => (av as u8).checked_rem(bv as u8).map(|v| Op::ConstInt(v as i64)),
                            IrType::I16 => (av as u16).checked_rem(bv as u16).map(|v| Op::ConstInt(v as i64)),
                            IrType::I32 => (av as u32).checked_rem(bv as u32).map(|v| Op::ConstInt(v as i64)),
                            _ => av.checked_rem(bv).map(|v| Op::ConstInt(v as i64)),
                        }
                    } else if bk == CK_INT && bv == 1 {
                        Some(Op::ConstInt(0))
                    } else {
                        None
                    }
                }
                Op::And(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        Some(Op::ConstInt(av & bv))
                    } else if (bk == CK_INT && bv == 0) || (ak == CK_INT && av == 0) {
                        Some(Op::ConstInt(0))
                    } else if a == b {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else {
                        if bk == CK_INT {
                            scratch.const_kind[d] = CK_AND_MASK;
                            scratch.const_vals[d] = bv as u64;
                        } else if ak == CK_INT {
                            scratch.const_kind[d] = CK_AND_MASK;
                            scratch.const_vals[d] = av as u64;
                        }
                        None
                    }
                }
                Op::Or(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        Some(Op::ConstInt(av | bv))
                    } else if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && av == 0 {
                        scratch.replacements[d] = b;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if a == b {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else {
                        None
                    }
                }
                Op::Xor(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize] as i64);
                    if ak == CK_INT && bk == CK_INT {
                        Some(Op::ConstInt(av ^ bv))
                    } else if a == b {
                        Some(Op::ConstInt(0))
                    } else if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && av == 0 {
                        scratch.replacements[d] = b;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else {
                        None
                    }
                }
                Op::Shl(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                    let w = match ty { IrType::I8 => 8u64, IrType::I16 => 16, IrType::I32 => 32, _ => 64 };
                    if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && bk == CK_INT && bv < w {
                        let s = bv as u32;
                        let r = match ty {
                            IrType::I8 => ((av as u8) << s) as i64,
                            IrType::I16 => ((av as u16) << s) as i64,
                            IrType::I32 => ((av as u32) << s) as i64,
                            _ => (av << s) as i64,
                        };
                        Some(Op::ConstInt(r))
                    } else {
                        None
                    }
                }
                Op::LShr(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                    let w = match ty { IrType::I8 => 8u64, IrType::I16 => 16, IrType::I32 => 32, _ => 64 };
                    if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && bk == CK_INT && bv < w {
                        let s = bv as u32;
                        let r = match ty {
                            IrType::I8 => ((av as u8) >> s) as i64,
                            IrType::I16 => ((av as u16) >> s) as i64,
                            IrType::I32 => ((av as u32) >> s) as i64,
                            _ => (av >> s) as i64,
                        };
                        Some(Op::ConstInt(r))
                    } else if bk == CK_INT && bv < w {
                        if let Some(umax) = unsigned_ty_max(ty) {
                            scratch.const_kind[d] = CK_URANGE_MAX;
                            scratch.const_vals[d] = (umax >> (bv as u32)) as u64;
                        }
                        None
                    } else {
                        None
                    }
                }
                Op::AShr(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize] as i64, scratch.const_vals[b.0 as usize]);
                    let w = match ty { IrType::I8 => 8u64, IrType::I16 => 16, IrType::I32 => 32, _ => 64 };
                    if bk == CK_INT && bv == 0 {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_INT && bk == CK_INT && bv < w {
                        let s = bv as u32;
                        let r = match ty {
                            IrType::I8 => ((av as i8) >> s) as i64,
                            IrType::I16 => ((av as i16) >> s) as i64,
                            IrType::I32 => ((av as i32) >> s) as i64,
                            _ => av >> s,
                        };
                        Some(Op::ConstInt(r))
                    } else {
                        None
                    }
                }
                Op::Neg(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        Some(Op::ConstInt((scratch.const_vals[a.0 as usize] as i64).wrapping_neg()))
                    } else {
                        None
                    }
                }
                Op::Not(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        Some(Op::ConstInt(!(scratch.const_vals[a.0 as usize] as i64)))
                    } else {
                        None
                    }
                }
                Op::Ctz(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        let x = scratch.const_vals[a.0 as usize];
                        let r = if func.val_ty(a).is_64() { x.trailing_zeros() } else { (x as u32).trailing_zeros() };
                        Some(Op::ConstInt(r as i64))
                    } else {
                        scratch.const_kind[d] = CK_URANGE_MAX;
                        scratch.const_vals[d] = if func.val_ty(a).is_64() { 64 } else { 32 };
                        None
                    }
                }
                Op::Clz(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        let x = scratch.const_vals[a.0 as usize];
                        let r = if func.val_ty(a).is_64() { x.leading_zeros() } else { (x as u32).leading_zeros() };
                        Some(Op::ConstInt(r as i64))
                    } else {
                        scratch.const_kind[d] = CK_URANGE_MAX;
                        scratch.const_vals[d] = if func.val_ty(a).is_64() { 64 } else { 32 };
                        None
                    }
                }
                Op::Popcnt(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        let x = scratch.const_vals[a.0 as usize];
                        let r = if func.val_ty(a).is_64() { x.count_ones() } else { (x as u32).count_ones() };
                        Some(Op::ConstInt(r as i64))
                    } else {
                        scratch.const_kind[d] = CK_URANGE_MAX;
                        scratch.const_vals[d] = if func.val_ty(a).is_64() { 64 } else { 32 };
                        None
                    }
                }
                Op::SExt(a) => {
                    let src_ty = func.val_ty(a);
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        let x = scratch.const_vals[a.0 as usize] as i64;
                        let r = match src_ty {
                            IrType::I8 => (x as i8) as i64,
                            IrType::I16 => (x as i16) as i64,
                            IrType::I32 => (x as i32) as i64,
                            _ => x,
                        };
                        Some(Op::ConstInt(r))
                    } else if let Some((smin, smax)) =
                        val_signed_range(a, src_ty, &scratch.const_kind, &scratch.const_vals)
                        && smin >= 0
                    {
                        scratch.const_kind[d] = CK_URANGE_MAX;
                        scratch.const_vals[d] = smax as u64;
                        None
                    } else {
                        scratch.const_kind[d] = match src_ty {
                            IrType::I8 => CK_SEXT_I8,
                            IrType::I16 => CK_SEXT_I16,
                            IrType::I32 => CK_SEXT_I32,
                            _ => CK_NONE,
                        };
                        None
                    }
                }
                Op::ZExt(a) => {
                    let src_ty = func.val_ty(a);
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        let x = scratch.const_vals[a.0 as usize];
                        let r = match src_ty {
                            IrType::I8 => (x as u8) as i64,
                            IrType::I16 => (x as u16) as i64,
                            IrType::I32 => (x as u32) as i64,
                            _ => x as i64,
                        };
                        Some(Op::ConstInt(r))
                    } else if let Some((_, umax)) =
                        val_unsigned_range(a, src_ty, &scratch.const_kind, &scratch.const_vals)
                    {
                        scratch.const_kind[d] = CK_URANGE_MAX;
                        scratch.const_vals[d] = umax as u64;
                        None
                    } else {
                        scratch.const_kind[d] = match src_ty {
                            IrType::I8 => CK_ZEXT_I8,
                            IrType::I16 => CK_ZEXT_I16,
                            IrType::I32 => CK_ZEXT_I32,
                            _ => CK_NONE,
                        };
                        None
                    }
                }
                Op::Trunc(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        let x = scratch.const_vals[a.0 as usize];
                        let r = match ty {
                            IrType::I8 => (x as u8) as i64,
                            IrType::I16 => (x as u16) as i64,
                            IrType::I32 => (x as u32) as i64,
                            _ => x as i64,
                        };
                        Some(Op::ConstInt(r))
                    } else {
                        None
                    }
                }
                Op::ICmp(cond, a, b) => {
                    if a == b {
                        let r = matches!(cond, ICmpCond::Eq | ICmpCond::Sle | ICmpCond::Sge | ICmpCond::Ule | ICmpCond::Uge);
                        Some(Op::ConstInt(r as i64))
                    } else if scratch.const_kind[a.0 as usize] == CK_INT && scratch.const_kind[b.0 as usize] == CK_INT {
                        let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                        let (sx, sy, ux, uy) = match func.val_ty(a) {
                            IrType::I8 => (av as i8 as i64, bv as i8 as i64, av as u8 as u64, bv as u8 as u64),
                            IrType::I16 => (av as i16 as i64, bv as i16 as i64, av as u16 as u64, bv as u16 as u64),
                            IrType::I32 => (av as i32 as i64, bv as i32 as i64, av as u32 as u64, bv as u32 as u64),
                            _ => (av as i64, bv as i64, av, bv),
                        };
                        let r = match cond {
                            ICmpCond::Eq => ux == uy,
                            ICmpCond::Ne => ux != uy,
                            ICmpCond::Slt => sx < sy,
                            ICmpCond::Sle => sx <= sy,
                            ICmpCond::Sgt => sx > sy,
                            ICmpCond::Sge => sx >= sy,
                            ICmpCond::Ult => ux < uy,
                            ICmpCond::Ule => ux <= uy,
                            ICmpCond::Ugt => ux > uy,
                            ICmpCond::Uge => ux >= uy,
                        };
                        Some(Op::ConstInt(r as i64))
                    } else if scratch.const_kind[b.0 as usize] == CK_INT
                        && let Some((_, amax)) =
                            val_unsigned_range(a, func.val_ty(a), &scratch.const_kind, &scratch.const_vals)
                    {
                        let bv = match func.val_ty(a) {
                            IrType::I8 => (scratch.const_vals[b.0 as usize] as u8) as u128,
                            IrType::I16 => (scratch.const_vals[b.0 as usize] as u16) as u128,
                            IrType::I32 => (scratch.const_vals[b.0 as usize] as u32) as u128,
                            _ => scratch.const_vals[b.0 as usize] as u128,
                        };
                        match cond {
                            ICmpCond::Uge if amax < bv => Some(Op::ConstInt(0)),
                            ICmpCond::Ult if amax < bv => Some(Op::ConstInt(1)),
                            ICmpCond::Ugt if amax <= bv => Some(Op::ConstInt(0)),
                            ICmpCond::Ule if amax <= bv => Some(Op::ConstInt(1)),
                            _ => None,
                        }
                    } else {
                        None
                    }
                }
                Op::FAdd(a, b) => {
                    if scratch.const_kind[a.0 as usize] == CK_FLOAT && scratch.const_kind[b.0 as usize] == CK_FLOAT {
                        let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                        let bits = if ty == IrType::F32 {
                            (f32::from_bits(av as u32) + f32::from_bits(bv as u32)).to_bits() as u64
                        } else {
                            (f64::from_bits(av) + f64::from_bits(bv)).to_bits()
                        };
                        Some(Op::ConstFloat(bits))
                    } else {
                        None
                    }
                }
                Op::FSub(a, b) => {
                    if scratch.const_kind[a.0 as usize] == CK_FLOAT && scratch.const_kind[b.0 as usize] == CK_FLOAT {
                        let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                        let bits = if ty == IrType::F32 {
                            (f32::from_bits(av as u32) - f32::from_bits(bv as u32)).to_bits() as u64
                        } else {
                            (f64::from_bits(av) - f64::from_bits(bv)).to_bits()
                        };
                        Some(Op::ConstFloat(bits))
                    } else {
                        None
                    }
                }
                Op::FMul(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                    let one_bits = if ty == IrType::F32 { 1.0f32.to_bits() as u64 } else { 1.0f64.to_bits() };
                    if ak == CK_FLOAT && bk == CK_FLOAT {
                        let bits = if ty == IrType::F32 {
                            (f32::from_bits(av as u32) * f32::from_bits(bv as u32)).to_bits() as u64
                        } else {
                            (f64::from_bits(av) * f64::from_bits(bv)).to_bits()
                        };
                        Some(Op::ConstFloat(bits))
                    } else if bk == CK_FLOAT && bv == one_bits {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ak == CK_FLOAT && av == one_bits {
                        scratch.replacements[d] = b;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else {
                        None
                    }
                }
                Op::FDiv(a, b) => {
                    let (ak, bk) = (scratch.const_kind[a.0 as usize], scratch.const_kind[b.0 as usize]);
                    let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                    let one_bits = if ty == IrType::F32 { 1.0f32.to_bits() as u64 } else { 1.0f64.to_bits() };
                    if ak == CK_FLOAT && bk == CK_FLOAT {
                        let bits = if ty == IrType::F32 {
                            (f32::from_bits(av as u32) / f32::from_bits(bv as u32)).to_bits() as u64
                        } else {
                            (f64::from_bits(av) / f64::from_bits(bv)).to_bits()
                        };
                        Some(Op::ConstFloat(bits))
                    } else if bk == CK_FLOAT && bv == one_bits {
                        scratch.replacements[d] = a;
                        any_replaced = true;
                        Some(Op::Nop)
                    } else {
                        None
                    }
                }
                Op::FNeg(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_FLOAT {
                        let av = scratch.const_vals[a.0 as usize];
                        let bits = if ty == IrType::F32 {
                            (-f32::from_bits(av as u32)).to_bits() as u64
                        } else {
                            (-f64::from_bits(av)).to_bits()
                        };
                        Some(Op::ConstFloat(bits))
                    } else {
                        None
                    }
                }
                Op::FAbs(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_FLOAT {
                        let av = scratch.const_vals[a.0 as usize];
                        let bits = if ty == IrType::F32 {
                            f32::from_bits(av as u32).abs().to_bits() as u64
                        } else {
                            f64::from_bits(av).abs().to_bits()
                        };
                        Some(Op::ConstFloat(bits))
                    } else {
                        None
                    }
                }
                Op::FMin(a, b) | Op::FMax(a, b) => {
                    if scratch.const_kind[a.0 as usize] == CK_FLOAT
                        && scratch.const_kind[b.0 as usize] == CK_FLOAT
                    {
                        let av = scratch.const_vals[a.0 as usize];
                        let bv = scratch.const_vals[b.0 as usize];
                        let is_min = matches!(op, Op::FMin(..));
                        let bits = if ty == IrType::F32 {
                            let (x, y) = (f32::from_bits(av as u32), f32::from_bits(bv as u32));
                            (if is_min { x.min(y) } else { x.max(y) }).to_bits() as u64
                        } else {
                            let (x, y) = (f64::from_bits(av), f64::from_bits(bv));
                            (if is_min { x.min(y) } else { x.max(y) }).to_bits()
                        };
                        Some(Op::ConstFloat(bits))
                    } else {
                        None
                    }
                }
                Op::FSqrt(a) | Op::FFloor(a) | Op::FCeil(a) | Op::FRound(a) | Op::FTrunc(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_FLOAT {
                        let av = scratch.const_vals[a.0 as usize];
                        let bits = if ty == IrType::F32 {
                            let x = f32::from_bits(av as u32);
                            let y = match op {
                                Op::FSqrt(_) => x.sqrt(),
                                Op::FFloor(_) => x.floor(),
                                Op::FCeil(_) => x.ceil(),
                                Op::FRound(_) => x.round(),
                                Op::FTrunc(_) => x.trunc(),
                                _ => unreachable!(),
                            };
                            y.to_bits() as u64
                        } else {
                            let x = f64::from_bits(av);
                            let y = match op {
                                Op::FSqrt(_) => x.sqrt(),
                                Op::FFloor(_) => x.floor(),
                                Op::FCeil(_) => x.ceil(),
                                Op::FRound(_) => x.round(),
                                Op::FTrunc(_) => x.trunc(),
                                _ => unreachable!(),
                            };
                            y.to_bits()
                        };
                        Some(Op::ConstFloat(bits))
                    } else {
                        None
                    }
                }
                Op::FFma(a, b, c) => {
                    if scratch.const_kind[a.0 as usize] == CK_FLOAT
                        && scratch.const_kind[b.0 as usize] == CK_FLOAT
                        && scratch.const_kind[c.0 as usize] == CK_FLOAT
                    {
                        let (av, bv, cv) = (
                            scratch.const_vals[a.0 as usize],
                            scratch.const_vals[b.0 as usize],
                            scratch.const_vals[c.0 as usize],
                        );
                        let bits = if ty == IrType::F32 {
                            f32::from_bits(av as u32)
                                .mul_add(f32::from_bits(bv as u32), f32::from_bits(cv as u32))
                                .to_bits() as u64
                        } else {
                            f64::from_bits(av)
                                .mul_add(f64::from_bits(bv), f64::from_bits(cv))
                                .to_bits()
                        };
                        Some(Op::ConstFloat(bits))
                    } else {
                        None
                    }
                }
                Op::FCmp(cond, a, b) => {
                    if scratch.const_kind[a.0 as usize] == CK_FLOAT && scratch.const_kind[b.0 as usize] == CK_FLOAT {
                        let (av, bv) = (scratch.const_vals[a.0 as usize], scratch.const_vals[b.0 as usize]);
                        let r = if func.val_ty(a) == IrType::F32 {
                            let (x, y) = (f32::from_bits(av as u32), f32::from_bits(bv as u32));
                            match cond {
                                FCmpCond::Eq => x == y,
                                FCmpCond::Ne => x != y,
                                FCmpCond::Lt => x < y,
                                FCmpCond::Le => x <= y,
                                FCmpCond::Gt => x > y,
                                FCmpCond::Ge => x >= y,
                            }
                        } else {
                            let (x, y) = (f64::from_bits(av), f64::from_bits(bv));
                            match cond {
                                FCmpCond::Eq => x == y,
                                FCmpCond::Ne => x != y,
                                FCmpCond::Lt => x < y,
                                FCmpCond::Le => x <= y,
                                FCmpCond::Gt => x > y,
                                FCmpCond::Ge => x >= y,
                            }
                        };
                        Some(Op::ConstInt(r as i64))
                    } else {
                        None
                    }
                }
                Op::IntToFloat { src, signed } => {
                    if scratch.const_kind[src.0 as usize] == CK_INT {
                        let av = scratch.const_vals[src.0 as usize];
                        let src_ty = func.val_ty(src);
                        let bits = if signed {
                            let s = match src_ty {
                                IrType::I8 => (av as i8) as i64,
                                IrType::I16 => (av as i16) as i64,
                                IrType::I32 => (av as i32) as i64,
                                _ => av as i64,
                            };
                            if ty == IrType::F32 { (s as f32).to_bits() as u64 } else { (s as f64).to_bits() }
                        } else {
                            let u = match src_ty {
                                IrType::I8 => (av as u8) as u64,
                                IrType::I16 => (av as u16) as u64,
                                IrType::I32 => (av as u32) as u64,
                                _ => av,
                            };
                            if ty == IrType::F32 { (u as f32).to_bits() as u64 } else { (u as f64).to_bits() }
                        };
                        Some(Op::ConstFloat(bits))
                    } else {
                        None
                    }
                }
                Op::Select { cond, a, b } => {
                    if scratch.const_kind[cond.0 as usize] == CK_INT {
                        let chosen = if scratch.const_vals[cond.0 as usize] != 0 {
                            a
                        } else {
                            b
                        };
                        scratch.replacements[d] = chosen;
                        scratch.const_kind[d] = scratch.const_kind[chosen.0 as usize];
                        scratch.const_vals[d] = scratch.const_vals[chosen.0 as usize];
                        any_replaced = true;
                        Some(Op::Nop)
                    } else if ty.is_int() && ii > func.blocks[bi].insts_start as usize {
                        // Track tight ranges produced by `min`/`max`/`clamp` (`ICmp` + `Select`).
                        let prev = func.insts[ii - 1];
                        if prev.dst == cond
                            && let Op::ICmp(cc, lhs, rhs) = prev.op
                        {
                            // Unsigned min(x, C): result in `[0, C]`.
                            let u_min_c = match cc {
                                ICmpCond::Ult | ICmpCond::Ule if a == lhs && b == rhs => {
                                    if scratch.const_kind[rhs.0 as usize] == CK_INT {
                                        Some(scratch.const_vals[rhs.0 as usize])
                                    } else if scratch.const_kind[lhs.0 as usize] == CK_INT {
                                        Some(scratch.const_vals[lhs.0 as usize])
                                    } else {
                                        None
                                    }
                                }
                                ICmpCond::Ugt | ICmpCond::Uge if a == rhs && b == lhs => {
                                    if scratch.const_kind[rhs.0 as usize] == CK_INT {
                                        Some(scratch.const_vals[rhs.0 as usize])
                                    } else if scratch.const_kind[lhs.0 as usize] == CK_INT {
                                        Some(scratch.const_vals[lhs.0 as usize])
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some(c) = u_min_c {
                                scratch.const_kind[d] = CK_URANGE_MAX;
                                scratch.const_vals[d] = c;
                            } else {
                                // Signed max(x, 0) / max(x, -C) and min(x, C) (`.clamp(lo, hi)`).
                                let is_smax = (matches!(cc, ICmpCond::Sgt | ICmpCond::Sge)
                                    && a == lhs
                                    && b == rhs)
                                    || (matches!(cc, ICmpCond::Slt | ICmpCond::Sle)
                                        && a == rhs
                                        && b == lhs);
                                let is_smin = (matches!(cc, ICmpCond::Slt | ICmpCond::Sle)
                                    && a == lhs
                                    && b == rhs)
                                    || (matches!(cc, ICmpCond::Sgt | ICmpCond::Sge)
                                        && a == rhs
                                        && b == lhs);
                                let c_opt = if scratch.const_kind[rhs.0 as usize] == CK_INT {
                                    Some((lhs, scratch.const_vals[rhs.0 as usize] as i64))
                                } else if scratch.const_kind[lhs.0 as usize] == CK_INT {
                                    Some((rhs, scratch.const_vals[lhs.0 as usize] as i64))
                                } else {
                                    None
                                };
                                if let Some((other, c)) = c_opt {
                                    if is_smax && c >= 0 {
                                        if let Some((_, tmax)) = signed_ty_bounds(ty) {
                                            scratch.const_kind[d] = CK_SRANGE_POS_MAX;
                                            scratch.const_vals[d] = tmax as u64;
                                        }
                                    } else if is_smin && c >= 0 {
                                        if let Some((omin, _)) = val_signed_range(
                                            other,
                                            ty,
                                            &scratch.const_kind,
                                            &scratch.const_vals,
                                        ) {
                                            if omin >= 0 {
                                                scratch.const_kind[d] = CK_SRANGE_POS_MAX;
                                                scratch.const_vals[d] = c as u64;
                                            } else if omin >= -(c as i128) {
                                                scratch.const_kind[d] = CK_SRANGE_SYM;
                                                scratch.const_vals[d] = c as u64;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        None
                    } else {
                        None
                    }
                }
                Op::FloatToInt { src, signed } => {
                    if scratch.const_kind[src.0 as usize] == CK_FLOAT {
                        let av = scratch.const_vals[src.0 as usize];
                        let f = if func.val_ty(src) == IrType::F32 {
                            f32::from_bits(av as u32) as f64
                        } else {
                            f64::from_bits(av)
                        };
                        if f.is_finite() {
                            let r = if signed { f as i64 } else { (f as u64) as i64 };
                            Some(Op::ConstInt(r))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(fop) = folded {
                match fop {
                    Op::ConstInt(c) => {
                        scratch.const_kind[d] = CK_INT;
                        scratch.const_vals[d] = c as u64;
                    }
                    Op::ConstFloat(bits) => {
                        scratch.const_kind[d] = CK_FLOAT;
                        scratch.const_vals[d] = bits;
                    }
                    _ => {}
                }
                func.insts[ii].op = fop;
                if ii < func.inst_meta.len()
                    && func.inst_meta[ii].1 == crate::link::OriginTag::OverflowTrap
                    && !matches!(
                        fop,
                        Op::SAddTrap(..)
                            | Op::UAddTrap(..)
                            | Op::SSubTrap(..)
                            | Op::USubTrap(..)
                            | Op::SMulTrap(..)
                            | Op::UMulTrap(..)
                    )
                {
                    func.inst_meta[ii].1 = crate::link::OriginTag::UserWork;
                }
                if matches!(fop, Op::Nop) {
                    continue;
                }
            }
            if DO_CSE {
                let inst = func.insts[ii];
                if let Op::Load { ptr, offset } = inst.op {
                    let tb = cse_ty_bits(inst.ty) as u8;
                    let mut hit = ValueId::NONE;
                    for &(lp, lo, lt, lv) in &scratch.ebb_loads {
                        if lp == ptr.0 && lo == offset && lt == tb {
                            hit = lv;
                            break;
                        }
                    }
                    if hit != ValueId::NONE {
                        scratch.replacements[d] = hit;
                        func.insts[ii].op = Op::Nop;
                        any_replaced = true;
                        continue;
                    }
                    if scratch.ebb_loads.len() < 64 {
                        scratch.ebb_loads.push((ptr.0, offset, tb, dst));
                    }
                } else if let Some((k0, k1)) = cse_key(&inst) {
                    let h = k0
                        .wrapping_mul(0x517cc1b727220a95)
                        .wrapping_add(k1.wrapping_mul(0x9e3779b97f4a7c15));
                    let mut slot = ((h >> 32) as usize) & CSE_TABLE_MASK;
                    for _ in 0..8 {
                        let entry = &mut scratch.cse_table[slot];
                        if entry.generation != epoch {
                            *entry = CseSlot {
                                generation: epoch,
                                val: dst,
                                k0,
                                k1,
                            };
                            break;
                        }
                        if entry.k0 == k0 && entry.k1 == k1 {
                            scratch.replacements[d] = entry.val;
                            func.insts[ii].op = Op::Nop;
                            any_replaced = true;
                            break;
                        }
                        slot = (slot + 1) & CSE_TABLE_MASK;
                    }
                }
            }
        }
        if any_replaced {
            rewrite_term_uses(
                &mut func.blocks[bi].term,
                &scratch.replacements,
                &mut func.args,
            );
        }
        if let Term::BrIf {
            cond,
            then_bb,
            then_args,
            else_bb,
            else_args,
        } = func.blocks[bi].term
        {
            let known_val = if scratch.const_kind[cond.0 as usize] == CK_INT {
                Some(scratch.const_vals[cond.0 as usize] != 0)
            } else if DO_CSE {
                let mut kv = None;
                for &(kc, kval) in &scratch.ebb_known {
                    if kc == cond {
                        kv = Some(kval != 0);
                        break;
                    }
                }
                kv
            } else {
                None
            };
            if let Some(is_true) = known_val {
                let (target, args) = if is_true {
                    (then_bb, then_args)
                } else {
                    (else_bb, else_args)
                };
                func.blocks[bi].term = Term::Br { target, args };
                cfg_simplified = true;
            }
        }
        active_chain_bb = bi as u32;
    }
    cfg_simplified
}

#[inline]
fn debug_verify(func: &IrFunc, pass_name: &str) {
    #[cfg(any(debug_assertions, test))]
    if let Err(e) = verify_ir(func) {
        panic!(
            "IR verifier failed after pass `{pass_name}`: {e}\n{}",
            func.dump()
        );
    }
    #[cfg(not(any(debug_assertions, test)))]
    let _ = (func, pass_name);
}

// ---------------------------------------------------------------------------
// Pass 2: Local Common Subexpression Elimination (CSE, O(N))
// ---------------------------------------------------------------------------

#[inline]
fn cse_ty_bits(ty: IrType) -> u64 {
    match ty {
        IrType::Void => 0,
        IrType::I8 => 1,
        IrType::I16 => 2,
        IrType::I32 => 3,
        IrType::I64 => 4,
        IrType::F32 => 5,
        IrType::F64 => 6,
        IrType::Ptr => 7,
        IrType::V128(V128Lane::F32x4) => 8,
        IrType::V128(V128Lane::I32x4) => 9,
        IrType::V128(V128Lane::F64x2) => 10,
        IrType::V128(V128Lane::I64x2) => 11,
        IrType::V128(V128Lane::I8x16) => 12,
        IrType::V128(V128Lane::I16x8) => 13,
        IrType::V256(V256Lane::F32x8) => 14,
        IrType::V256(V256Lane::I32x8) => 15,
        IrType::V256(V256Lane::I16x16) => 16,
        IrType::V256(V256Lane::I8x32) => 17,
        IrType::V256(V256Lane::I64x4) => 18,
        IrType::V256(V256Lane::F64x4) => 19,
    }
}

#[inline]
fn cse_key(inst: &Inst) -> Option<(u64, u64)> {
    let ty_bits = cse_ty_bits(inst.ty);
    let comm = |tag: u64, a: ValueId, b: ValueId| {
        let (x, y) = if a.0 <= b.0 {
            (a.0 as u64, b.0 as u64)
        } else {
            (b.0 as u64, a.0 as u64)
        };
        Some((tag | (ty_bits << 8) | (y << 16), x))
    };
    let ord = |tag: u64, a: ValueId, b: ValueId| {
        Some((tag | (ty_bits << 8) | ((b.0 as u64) << 16), a.0 as u64))
    };
    match inst.op {
        Op::ConstInt(c) => Some((1 | (ty_bits << 8), c as u64)),
        Op::Add(a, b) => comm(2, a, b),
        Op::Sub(a, b) => ord(3, a, b),
        Op::Mul(a, b) => comm(4, a, b),
        Op::And(a, b) => comm(5, a, b),
        Op::Or(a, b) => comm(6, a, b),
        Op::Xor(a, b) => comm(7, a, b),
        Op::Shl(a, b) => ord(8, a, b),
        Op::LShr(a, b) => ord(9, a, b),
        Op::AShr(a, b) => ord(10, a, b),
        Op::FAdd(a, b) => comm(11, a, b),
        Op::FSub(a, b) => ord(12, a, b),
        Op::FMul(a, b) => comm(13, a, b),
        Op::ConstFloat(bits) => Some((14 | (ty_bits << 8), bits)),
        Op::VSplat(a) => Some((15 | (ty_bits << 8), a.0 as u64)),
        Op::Ctz(a) => Some((16 | (ty_bits << 8), a.0 as u64)),
        Op::Clz(a) => Some((17 | (ty_bits << 8), a.0 as u64)),
        Op::Popcnt(a) => Some((18 | (ty_bits << 8), a.0 as u64)),
        Op::ZExt(a) => Some((19 | (ty_bits << 8), a.0 as u64)),
        Op::ICmp(c, a, b) => ord(20 + (c as u64), a, b),
        Op::SExt(a) => Some((40 | (ty_bits << 8), a.0 as u64)),
        Op::Trunc(a) => Some((41 | (ty_bits << 8), a.0 as u64)),
        _ => None,
    }
}

fn pass_local_cse(func: &mut IrFunc, scratch: &mut OptScratch) {
    let nvals = func.value_types.len();
    scratch.replacements.clear();
    scratch.replacements.resize(nvals, ValueId::NONE);
    let mut any_replaced = false;

    for bi in 0..func.blocks.len() {
        let range = func.blocks[bi].insts_range();
        if range.len() < 2 && !any_replaced {
            continue;
        }
        let epoch = scratch.next_cse_gen();
        for ii in range {
            if any_replaced {
                let new_op =
                    rewrite_op_uses(func.insts[ii].op, &scratch.replacements, &mut func.args);
                func.insts[ii].op = new_op;
            }
            let inst = func.insts[ii];
            if inst.dst == ValueId::NONE {
                continue;
            }
            if let Some((k0, k1)) = cse_key(&inst) {
                let h = k0
                    .wrapping_mul(0x517cc1b727220a95)
                    .wrapping_add(k1.wrapping_mul(0x9e3779b97f4a7c15));
                let mut slot = ((h >> 32) as usize) & CSE_TABLE_MASK;
                // Bounded linear probe (max 8 probes keeps worst-case O(1)!).
                for _ in 0..8 {
                    let entry = &mut scratch.cse_table[slot];
                    if entry.generation != epoch {
                        *entry = CseSlot {
                            generation: epoch,
                            val: inst.dst,
                            k0,
                            k1,
                        };
                        break;
                    }
                    if entry.k0 == k0 && entry.k1 == k1 {
                        scratch.replacements[inst.dst.0 as usize] = entry.val;
                        func.insts[ii].op = Op::Nop;
                        any_replaced = true;
                        break;
                    }
                    slot = (slot + 1) & CSE_TABLE_MASK;
                }
            }
        }
        if any_replaced {
            rewrite_term_uses(
                &mut func.blocks[bi].term,
                &scratch.replacements,
                &mut func.args,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 3: Tail-Call Optimization (`call f(args)` immediately followed by `ret v`)
// ---------------------------------------------------------------------------

fn pass_tail_call(func: &mut IrFunc, known_has_slot_addr: Option<bool>) {
    // Only safe when no live stack-slot address can escape to the callee.
    match known_has_slot_addr {
        Some(true) => return,
        Some(false) => {}
        None => {
            if !func.slots.is_empty()
                && func.blocks.iter().any(|b| {
                    func.insts[b.insts_range()]
                        .iter()
                        .any(|i| matches!(i.op, Op::SlotAddr(_)))
                })
            {
                return;
            }
        }
    }
    for bi in 0..func.blocks.len() {
        let Term::Ret(ret_args) = func.blocks[bi].term else {
            continue;
        };
        let range = func.blocks[bi].insts_range();
        let mut last_idx = None;
        for ii in range.rev() {
            if !matches!(func.insts[ii].op, Op::Nop) {
                last_idx = Some(ii);
                break;
            }
        }
        let Some(ii) = last_idx else { continue };
        let inst = func.insts[ii];
        if let Op::Call {
            target_fn,
            args,
            call_conv,
        } = inst.op
        {
            let rvals = &func.args[ret_args.as_usize()];
            let matches_ret = match rvals.len() {
                0 => inst.dst == ValueId::NONE,
                1 => inst.dst == rvals[0],
                _ => false,
            };
            let max_tco_args = if cfg!(windows) { 4 } else { 6 };
            if matches_ret && call_conv == func.call_conv && args.len <= max_tco_args {
                func.insts[ii].op = Op::Nop;
                func.blocks[bi].term = Term::TailCall {
                    target_fn,
                    args,
                    call_conv,
                };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 4: Dead Code Elimination (DCE, O(N) backward sweep)
// ---------------------------------------------------------------------------

fn compact_dce_edge_args(
    blocks: &[Block],
    block_params: &[ValueId],
    args_pool: &mut [ValueId],
    has_dead_param: &[u8],
    use_counts: &[u32],
    dropped: &mut Vec<ValueId>,
    target: BlockId,
    args: &mut ArgRange,
    mult: u32,
) -> bool {
    let ti = target.0 as usize;
    if ti == 0 || ti >= blocks.len() || has_dead_param[ti] == 0 || args.len == 0 {
        return false;
    }
    let pstart = blocks[ti].params_start as usize;
    let astart = args.start as usize;
    let alen = args.len as usize;
    let mut w = 0usize;
    for k in 0..alen {
        let pv = block_params[pstart + k];
        let av = args_pool[astart + k];
        if use_counts[pv.0 as usize] > 0 {
            args_pool[astart + w] = av;
            w += 1;
        } else {
            for _ in 0..mult {
                dropped.push(av);
            }
        }
    }
    args.len = w as u16;
    true
}

fn pass_dce(func: &mut IrFunc, scratch: &mut OptScratch, prune_unreachable: bool) -> (bool, bool) {
    // 1. Remove unreachable blocks (e.g. trap blocks orphaned by bounds-check elimination),
    //    only when an earlier pass actually folded a branch.
    let mut cfg_changed = false;
    let nblocks = func.blocks.len();
    if prune_unreachable && nblocks > 1 {
        scratch.licm_min_pred.clear();
        scratch.licm_min_pred.resize(nblocks, u32::MAX);
        scratch.licm_max_pred.clear();
        scratch.licm_min_pred[0] = 0;
        scratch.licm_max_pred.push(0);
        let mut wi = 0usize;
        while wi < scratch.licm_max_pred.len() {
            let bi = scratch.licm_max_pred[wi] as usize;
            wi += 1;
            let mut visit = |t: BlockId| {
                let ti = t.0 as usize;
                if ti < nblocks && scratch.licm_min_pred[ti] == u32::MAX {
                    scratch.licm_min_pred[ti] = 0;
                    scratch.licm_max_pred.push(ti as u32);
                }
            };
            match func.blocks[bi].term {
                Term::Br { target, .. } => visit(target),
                Term::BrIf {
                    then_bb, else_bb, ..
                } => {
                    visit(then_bb);
                    visit(else_bb);
                }
                _ => {}
            }
        }
        if scratch.licm_max_pred.len() < nblocks {
            cfg_changed = true;
            let mut new_idx = 0u32;
            for bi in 0..nblocks {
                if scratch.licm_min_pred[bi] != u32::MAX {
                    scratch.licm_min_pred[bi] = new_idx;
                    new_idx += 1;
                } else {
                    for ii in func.blocks[bi].insts_range() {
                        func.insts[ii].op = Op::Nop;
                        func.insts[ii].dst = ValueId::NONE;
                    }
                }
            }
            let mut write = 0usize;
            for bi in 0..nblocks {
                if scratch.licm_min_pred[bi] != u32::MAX {
                    let mut blk = func.blocks[bi];
                    match &mut blk.term {
                        Term::Br { target, .. } => {
                            *target = BlockId(scratch.licm_min_pred[target.0 as usize]);
                        }
                        Term::BrIf {
                            then_bb, else_bb, ..
                        } => {
                            *then_bb = BlockId(scratch.licm_min_pred[then_bb.0 as usize]);
                            *else_bb = BlockId(scratch.licm_min_pred[else_bb.0 as usize]);
                        }
                        _ => {}
                    }
                    func.blocks[write] = blk;
                    write += 1;
                }
            }
            func.blocks.truncate(write);
        }
    }

    let nvals = func.value_types.len();
    scratch.use_counts.clear();
    scratch.use_counts.resize(nvals, 0);

    for b in &func.blocks {
        for inst in &func.insts[b.insts_range()] {
            if !matches!(inst.op, Op::Nop) {
                func.for_each_op_use(inst.op, |u| scratch.use_counts[u.0 as usize] += 1);
            }
        }
        func.for_each_term_use(b.term, |u| scratch.use_counts[u.0 as usize] += 1);
    }

    // 2. Strip unused non-entry block parameters and their incoming edge args (O(B + E),
    //    zero heap allocs). Fast-path exits immediately when all block params are used.
    let nb = func.blocks.len();
    if nb > 1 {
        for _ in 0..8 {
            let mut any_dead_param = false;
            for bi in 1..nb {
                let pr = func.blocks[bi].params_range();
                if pr.is_empty() {
                    continue;
                }
                for &p in &func.block_params[pr] {
                    if scratch.use_counts[p.0 as usize] == 0 {
                        any_dead_param = true;
                        break;
                    }
                }
                if any_dead_param {
                    break;
                }
            }
            if !any_dead_param {
                break;
            }
            scratch.const_kind.clear();
            scratch.const_kind.resize(nb, 0);
            for bi in 1..nb {
                let pr = func.blocks[bi].params_range();
                if !pr.is_empty()
                    && func.block_params[pr]
                        .iter()
                        .any(|&p| scratch.use_counts[p.0 as usize] == 0)
                {
                    scratch.const_kind[bi] = 1;
                }
            }
            scratch.replacements.clear();
            for bi in 0..nb {
                let mut term = func.blocks[bi].term;
                let mut changed_term = false;
                match &mut term {
                    Term::Br { target, args } => {
                        changed_term = compact_dce_edge_args(
                            &func.blocks,
                            &func.block_params,
                            &mut func.args,
                            &scratch.const_kind,
                            &scratch.use_counts,
                            &mut scratch.replacements,
                            *target,
                            args,
                            1,
                        );
                    }
                    Term::BrIf {
                        then_bb,
                        then_args,
                        else_bb,
                        else_args,
                        ..
                    } => {
                        let shared = then_bb == else_bb
                            && then_args.start == else_args.start
                            && then_args.len > 0;
                        if compact_dce_edge_args(
                            &func.blocks,
                            &func.block_params,
                            &mut func.args,
                            &scratch.const_kind,
                            &scratch.use_counts,
                            &mut scratch.replacements,
                            *then_bb,
                            then_args,
                            if shared { 2 } else { 1 },
                        ) {
                            if shared {
                                else_args.len = then_args.len;
                            }
                            changed_term = true;
                        }
                        if !shared
                            && compact_dce_edge_args(
                                &func.blocks,
                                &func.block_params,
                                &mut func.args,
                                &scratch.const_kind,
                                &scratch.use_counts,
                                &mut scratch.replacements,
                                *else_bb,
                                else_args,
                                1,
                            )
                        {
                            changed_term = true;
                        }
                    }
                    _ => {}
                }
                if changed_term {
                    func.blocks[bi].term = term;
                }
            }
            // Compact `block_params` slices in-place for blocks with dead params.
            for bi in 1..nb {
                if scratch.const_kind[bi] == 0 {
                    continue;
                }
                let pstart = func.blocks[bi].params_start as usize;
                let plen = func.blocks[bi].params_len as usize;
                let mut w = 0usize;
                for k in 0..plen {
                    let pv = func.block_params[pstart + k];
                    if scratch.use_counts[pv.0 as usize] > 0 {
                        func.block_params[pstart + w] = pv;
                        w += 1;
                    }
                }
                func.blocks[bi].params_len = w as u16;
            }
            for &av in &scratch.replacements {
                scratch.use_counts[av.0 as usize] =
                    scratch.use_counts[av.0 as usize].saturating_sub(1);
            }
        }
    }

    let mut has_slot_addr = false;
    for bi in (0..func.blocks.len()).rev() {
        let range = func.blocks[bi].insts_range();
        for ii in range.rev() {
            let inst = func.insts[ii];
            if inst.dst == ValueId::NONE || matches!(inst.op, Op::Nop) {
                continue;
            }
            let has_side_effects = matches!(
                inst.op,
                Op::Call { .. }
                    | Op::CallIndirect { .. }
                    | Op::CallRuntime { .. }
                    | Op::CallRet(_)
                    | Op::Store { .. }
                    | Op::LoadRelaxed64 { .. }
                    | Op::StoreRelaxed64 { .. }
                    | Op::StoreRelease64 { .. }
                    | Op::VolatileLoad { .. }
                    | Op::VolatileStore { .. }
                    | Op::AtomicOrRelaxed64 { .. }
                    | Op::AtomicLoad { .. }
                    | Op::AtomicStore { .. }
                    | Op::AtomicRmw { .. }
                    | Op::AtomicFence(_)
                    | Op::VStore { .. }
                    | Op::VStreamStore { .. }
                    | Op::StoreFence
                    | Op::CpuRelax
                    | Op::VTruncStore { .. }
                    | Op::Arm64LdN { .. }
                    | Op::Arm64StN { .. }
                    | Op::Memcpy { .. }
                    | Op::MemZero { .. }
                    | Op::Trap
                    | Op::SAddTrap(..)
                    | Op::UAddTrap(..)
                    | Op::SSubTrap(..)
                    | Op::USubTrap(..)
                    | Op::SMulTrap(..)
                    | Op::UMulTrap(..)
                    | Op::SDiv(..)
                    | Op::UDiv(..)
                    | Op::SRem(..)
                    | Op::URem(..)
            ) || matches!(inst.op, Op::AsmOp { op, .. } if !op.is_pure());
            if matches!(inst.op, Op::AtomicRmw { .. })
                && scratch.use_counts[inst.dst.0 as usize] == 0
            {
                // Discard unused RMW return value so backends emit zero-return forms
                // (AArch64 `stset`/`stclr`/`stadd`, x86-64 1-insn `lock or`/`lock and`).
                func.insts[ii].dst = ValueId::NONE;
                continue;
            }
            if !has_side_effects && scratch.use_counts[inst.dst.0 as usize] == 0 {
                let op = inst.op;
                func.for_each_op_use(op, |u| {
                    scratch.use_counts[u.0 as usize] =
                        scratch.use_counts[u.0 as usize].saturating_sub(1);
                });
                func.insts[ii].op = Op::Nop;
            } else if matches!(inst.op, Op::SlotAddr(_)) {
                has_slot_addr = true;
            }
        }
    }
    (cfg_changed, has_slot_addr)
}

// ---------------------------------------------------------------------------
// Replacement Helpers
// ---------------------------------------------------------------------------

#[inline(always)]
fn resolve_val(mut v: ValueId, repl: &[ValueId]) -> ValueId {
    if v == ValueId::NONE {
        return v;
    }
    let next = repl[v.0 as usize];
    if next != ValueId::NONE {
        v = next;
        while repl[v.0 as usize] != ValueId::NONE {
            v = repl[v.0 as usize];
        }
    }
    v
}

#[inline]
fn rewrite_op_uses(mut op: Op, repl: &[ValueId], args_pool: &mut [ValueId]) -> Op {
    op.visit_uses_mut(args_pool, |v| *v = resolve_val(*v, repl));
    op
}

fn rewrite_term_uses(term: &mut Term, repl: &[ValueId], args_pool: &mut [ValueId]) {
    let r = |v: ValueId| resolve_val(v, repl);
    match term {
        Term::None | Term::Unreachable => {}
        Term::Br { args, .. } | Term::TailCall { args, .. } | Term::Ret(args) => {
            for a in &mut args_pool[args.as_usize()] {
                *a = r(*a);
            }
        }
        Term::BrIf {
            cond,
            then_args,
            else_args,
            ..
        } => {
            *cond = r(*cond);
            for a in &mut args_pool[then_args.as_usize()] {
                *a = r(*a);
            }
            for a in &mut args_pool[else_args.as_usize()] {
                *a = r(*a);
            }
        }
    }
}

/// Clones a callee `Op` into `dst_func`, remapping `ValueId`s via `val_map`,
/// `SlotId`s by `slot_off`, and copying `ArgRange` slices into `dst_func.args`.
fn clone_callee_op(
    mut op: Op,
    callee_args: &[ValueId],
    val_map: &[ValueId],
    slot_off: u32,
    dst_args: &mut Vec<ValueId>,
) -> Op {
    let copy_args = |range: ArgRange, dst_args: &mut Vec<ValueId>| -> ArgRange {
        if range.len == 0 {
            return ArgRange::EMPTY;
        }
        let start = dst_args.len() as u32;
        for &a in &callee_args[range.as_usize()] {
            dst_args.push(val_map[a.0 as usize]);
        }
        ArgRange {
            start,
            len: range.len,
        }
    };
    match op {
        Op::SlotAddr(s) => Op::SlotAddr(SlotId(s.0 + slot_off)),
        Op::Arm64StN {
            ptr,
            offset,
            vals_start,
            count,
        } => {
            let start = dst_args.len() as u32;
            let s = vals_start as usize;
            for &a in &callee_args[s..s + (count as usize)] {
                dst_args.push(val_map[a.0 as usize]);
            }
            Op::Arm64StN {
                ptr: val_map[ptr.0 as usize],
                offset,
                vals_start: start,
                count,
            }
        }
        Op::AsmOp {
            op,
            args_start,
            argc,
            imm,
        } => {
            let start = dst_args.len() as u32;
            let s = args_start as usize;
            for &a in &callee_args[s..s + (argc as usize)] {
                dst_args.push(val_map[a.0 as usize]);
            }
            Op::AsmOp {
                op,
                args_start: start,
                argc,
                imm,
            }
        }
        Op::Call {
            target_fn,
            args,
            call_conv,
        } => Op::Call {
            target_fn,
            args: copy_args(args, dst_args),
            call_conv,
        },
        Op::CallIndirect { callee, args, call_conv } => Op::CallIndirect {
            callee: val_map[callee.0 as usize],
            args: copy_args(args, dst_args),
            call_conv,
        },
        Op::CallRuntime { func, args } => Op::CallRuntime {
            func,
            args: copy_args(args, dst_args),
        },
        _ => {
            op.visit_uses_mut(&mut [], |v| *v = val_map[v.0 as usize]);
            op
        }
    }
}

/// Rewrites `CallIndirect` whose callee is a statically known `FnAddr(fid)`
/// (propagated through `Copy`) into a direct `Op::Call`, enabling inlining and
/// eliminating indirect-call overhead.
pub fn pass_devirtualize(func: &mut IrFunc) -> bool {
    let mut fn_addr = Vec::new();
    pass_devirtualize_with(func, &mut fn_addr)
}

fn pass_devirtualize_with(func: &mut IrFunc, fn_addr: &mut Vec<u32>) -> bool {
    if !func
        .insts
        .iter()
        .any(|i| matches!(i.op, Op::CallIndirect { .. }))
    {
        return false;
    }
    fn_addr.clear();
    fn_addr.resize(func.value_types.len(), u32::MAX);
    for b in &func.blocks {
        for ii in b.insts_range() {
            let inst = func.insts[ii];
            if inst.dst == ValueId::NONE {
                continue;
            }
            let di = inst.dst.0 as usize;
            if di >= fn_addr.len() {
                continue;
            }
            match inst.op {
                Op::FnAddr(fid) => fn_addr[di] = fid,
                Op::Copy(src) => {
                    let si = src.0 as usize;
                    if si < fn_addr.len() {
                        fn_addr[di] = fn_addr[si];
                    }
                }
                _ => {}
            }
        }
    }
    let mut changed = false;
    for b in &func.blocks {
        for ii in b.insts_range() {
            if let Op::CallIndirect { callee, args, call_conv } = func.insts[ii].op {
                let ci = callee.0 as usize;
                if ci < fn_addr.len() && fn_addr[ci] != u32::MAX {
                    func.insts[ii].op = Op::Call {
                        target_fn: fn_addr[ci],
                        args,
                        call_conv,
                    };
                    changed = true;
                }
            }
        }
    }
    changed
}

/// Inline `@inline` calls, treating a call and its `CallRet` projections as a unit.
pub fn pass_inline(func: &mut IrFunc, inline_irs: &[Option<IrFunc>]) {
    if inline_irs.is_empty() {
        return;
    }
    let mut scratch = OptScratch::default();
    pass_inline_with(func, inline_irs, &mut scratch);
}

/// Zero-allocation (once warmed) `@inline` inliner reusing `OptScratch` buffers.
pub fn pass_inline_with(
    func: &mut IrFunc,
    inline_irs: &[Option<IrFunc>],
    scratch: &mut OptScratch,
) {
    if inline_irs.is_empty() {
        return;
    }
    if func
        .insts
        .iter()
        .any(|i| matches!(i.op, Op::CallIndirect { .. }))
    {
        pass_devirtualize_with(func, &mut scratch.val_slot);
    }
    const MAX_INLINES: usize = 4096;
    let mut inlined = 0usize;
    let mut any_multiblock = false;
    let mut need_devirt = false;
    let has_meta = !func.inst_meta.is_empty();

    let mut bi = 0usize;
    loop {
        while bi < func.blocks.len() && inlined < MAX_INLINES {
            let bi_range = func.blocks[bi].insts_range();
            // Fast pre-scan: skip blocks without eligible inlineable calls (zero copying).
            let mut first_call = usize::MAX;
            for ii in bi_range.clone() {
                if let Op::Call {
                    target_fn, args, ..
                } = func.insts[ii].op
                {
                    if target_fn != func.fn_id {
                        if let Some(callee) =
                            inline_irs.get(target_fn as usize).and_then(|o| o.as_ref())
                        {
                            if !callee.blocks.is_empty() && callee.blocks[0].params_len == args.len {
                                first_call = ii;
                                break;
                            }
                        }
                    }
                }
            }
            if first_call == usize::MAX {
                bi += 1;
                continue;
            }

            // Stream block `bi` once: inline all single-block `Ret` callees in O(I_block),
            // stopping only on a multi-block (or non-Ret) callee to split `bi`.
            scratch.licm_new_insts.clear();
            scratch
                .licm_new_insts
                .extend_from_slice(&func.insts[bi_range.start..first_call]);
            if has_meta {
                scratch.licm_new_meta.clear();
                scratch
                    .licm_new_meta
                    .extend_from_slice(&func.inst_meta[bi_range.start..first_call]);
            }
            let mut idx = first_call;
            let mut did_single = false;
            let mut did_split = false;
            let mut single_had_call = false;

        while idx < bi_range.end {
            let mut eligible_callee: Option<(&IrFunc, ArgRange)> = None;
            if inlined < MAX_INLINES {
                if let Op::Call {
                    target_fn, args, ..
                } = func.insts[idx].op
                {
                    if target_fn != func.fn_id {
                        if let Some(callee) =
                            inline_irs.get(target_fn as usize).and_then(|o| o.as_ref())
                        {
                            if !callee.blocks.is_empty() && callee.blocks[0].params_len == args.len
                            {
                                eligible_callee = Some((callee, args));
                            }
                        }
                    }
                }
            }

            let Some((callee, call_args)) = eligible_callee else {
                scratch.licm_new_insts.push(func.insts[idx]);
                if has_meta {
                    scratch.licm_new_meta.push(func.inst_meta[idx]);
                }
                idx += 1;
                continue;
            };

            if !need_devirt
                && callee
                    .insts
                    .iter()
                    .any(|i| matches!(i.op, Op::CallIndirect { .. } | Op::FnAddr(_)))
            {
                need_devirt = true;
            }
            let call_inst = func.insts[idx];
            let mut tail = idx + 1;
            while tail < bi_range.end && matches!(func.insts[tail].op, Op::CallRet(_)) {
                tail += 1;
            }
            let results = if call_inst.dst == ValueId::NONE {
                0
            } else {
                tail - idx
            };

            let slot_off = func.slots.len() as u32;
            func.slots.extend_from_slice(&callee.slots);

            scratch.replacements.clear();
            scratch
                .replacements
                .resize(callee.value_types.len(), ValueId::NONE);
            for (pi, &cp) in callee.block_params[callee.blocks[0].params_range()]
                .iter()
                .enumerate()
            {
                scratch.replacements[cp.0 as usize] = func.args[call_args.start as usize + pi];
            }
            for (vi, &ty) in callee.value_types.iter().enumerate() {
                if scratch.replacements[vi] == ValueId::NONE {
                    let nv = ValueId(func.value_types.len() as u32);
                    func.value_types.push(ty);
                    scratch.replacements[vi] = nv;
                }
            }
            let call_meta = if has_meta {
                func.inst_meta
                    .get(idx)
                    .copied()
                    .unwrap_or((crate::span::Span::DUMMY, crate::link::OriginTag::UserWork))
            } else {
                (crate::span::Span::DUMMY, crate::link::OriginTag::UserWork)
            };

            // Fast path: single-block callee ending in `Term::Ret` streams inline into `licm_new_insts`.
            if callee.blocks.len() == 1 {
                if let Term::Ret(ret_args) = callee.blocks[0].term {
                    for (ci_idx, &ci) in callee.insts[callee.blocks[0].insts_range()]
                        .iter()
                        .enumerate()
                    {
                        if matches!(ci.op, Op::Nop) {
                            continue;
                        }
                        let new_dst = if ci.dst == ValueId::NONE {
                            ValueId::NONE
                        } else {
                            scratch.replacements[ci.dst.0 as usize]
                        };
                        let new_op = clone_callee_op(
                            ci.op,
                            &callee.args,
                            &scratch.replacements,
                            slot_off,
                            &mut func.args,
                        );
                        if matches!(new_op, Op::Call { .. } | Op::CallIndirect { .. }) {
                            single_had_call = true;
                        }
                        scratch.licm_new_insts.push(Inst {
                            dst: new_dst,
                            ty: ci.ty,
                            op: new_op,
                        });
                        if has_meta {
                            let abs_ci = callee.blocks[0].insts_start as usize + ci_idx;
                            let m = callee.inst_meta.get(abs_ci).copied().unwrap_or(call_meta);
                            scratch.licm_new_meta.push((call_meta.0, m.1));
                        }
                    }
                    for j in 0..results.min(ret_args.len as usize) {
                        let result = func.insts[idx + j];
                        let rv = scratch.replacements
                            [callee.args[ret_args.start as usize + j].0 as usize];
                        scratch.licm_new_insts.push(Inst {
                            dst: result.dst,
                            ty: result.ty,
                            op: Op::Copy(rv),
                        });
                        if has_meta {
                            scratch.licm_new_meta.push(call_meta);
                        }
                    }
                    idx = tail;
                    inlined += 1;
                    did_single = true;
                    continue;
                }
            }

            // General multi-block path: append callee's `k` blocks + `cont_bb` at the end of
            // `func.blocks` (O(k), zero `splice`, zero CFG target shifts; single O(B) RPO reorder at end).
            let k = callee.blocks.len();
            let callee_base = func.blocks.len() as u32;
            let cont_id = BlockId(callee_base + k as u32);
            let orig_term = func.blocks[bi].term;
            let orig_cold = func.blocks[bi].is_cold;
            let tail_start = tail as u32;
            let tail_len = bi_range.end as u32 - tail_start;

            if did_single {
                let prefix_start = func.insts.len() as u32;
                func.insts.extend_from_slice(&scratch.licm_new_insts);
                if has_meta {
                    func.inst_meta.extend_from_slice(&scratch.licm_new_meta);
                }
                func.blocks[bi].insts_start = prefix_start;
                func.blocks[bi].insts_len = scratch.licm_new_insts.len() as u32;
            } else {
                func.blocks[bi].insts_len = (idx - bi_range.start) as u32;
            }
            func.blocks[bi].term = Term::Br {
                target: BlockId(callee_base),
                args: ArgRange::EMPTY,
            };

            func.blocks.reserve(k + 1);
            for (cbi, cblk) in callee.blocks.iter().enumerate() {
                let params_start = func.block_params.len() as u32;
                let params_len = if cbi == 0 {
                    0
                } else {
                    for &p in &callee.block_params[cblk.params_range()] {
                        func.block_params.push(scratch.replacements[p.0 as usize]);
                    }
                    cblk.params_len
                };
                let insts_start = func.insts.len() as u32;
                for (ci_idx, &ci) in callee.insts[cblk.insts_range()].iter().enumerate() {
                    if matches!(ci.op, Op::Nop) {
                        continue;
                    }
                    let new_dst = if ci.dst == ValueId::NONE {
                        ValueId::NONE
                    } else {
                        scratch.replacements[ci.dst.0 as usize]
                    };
                    let new_op = clone_callee_op(
                        ci.op,
                        &callee.args,
                        &scratch.replacements,
                        slot_off,
                        &mut func.args,
                    );
                    func.insts.push(Inst {
                        dst: new_dst,
                        ty: ci.ty,
                        op: new_op,
                    });
                    if has_meta {
                        let abs_ci = cblk.insts_start as usize + ci_idx;
                        let m = callee.inst_meta.get(abs_ci).copied().unwrap_or(call_meta);
                        func.inst_meta.push((call_meta.0, m.1));
                    }
                }
                let insts_len = func.insts.len() as u32 - insts_start;
                let copy_args = |range: ArgRange, dst_args: &mut Vec<ValueId>| -> ArgRange {
                    if range.len == 0 {
                        return ArgRange::EMPTY;
                    }
                    let start = dst_args.len() as u32;
                    for &a in &callee.args[range.as_usize()] {
                        dst_args.push(scratch.replacements[a.0 as usize]);
                    }
                    ArgRange {
                        start,
                        len: range.len,
                    }
                };
                let term = match cblk.term {
                    Term::None => Term::None,
                    Term::Unreachable => Term::Unreachable,
                    Term::Br { target, args } => Term::Br {
                        target: BlockId(callee_base + target.0),
                        args: copy_args(args, &mut func.args),
                    },
                    Term::BrIf {
                        cond,
                        then_bb,
                        then_args,
                        else_bb,
                        else_args,
                    } => Term::BrIf {
                        cond: scratch.replacements[cond.0 as usize],
                        then_bb: BlockId(callee_base + then_bb.0),
                        then_args: copy_args(then_args, &mut func.args),
                        else_bb: BlockId(callee_base + else_bb.0),
                        else_args: copy_args(else_args, &mut func.args),
                    },
                    Term::Ret(ret_args) => {
                        let bargs = copy_args(
                            ArgRange {
                                start: ret_args.start,
                                len: ret_args.len.min(results as u16),
                            },
                            &mut func.args,
                        );
                        Term::Br {
                            target: cont_id,
                            args: bargs,
                        }
                    }
                    Term::TailCall {
                        target_fn,
                        args,
                        call_conv,
                    } => Term::TailCall {
                        target_fn,
                        args: copy_args(args, &mut func.args),
                        call_conv,
                    },
                };
                func.blocks.push(Block {
                    params_start,
                    params_len,
                    insts_start,
                    insts_len,
                    term,
                    is_cold: cblk.is_cold || orig_cold,
                });
            }

            let cont_params_start = func.block_params.len() as u32;
            for result in &func.insts[idx..idx + results] {
                func.block_params.push(result.dst);
            }
            func.blocks.push(Block {
                params_start: cont_params_start,
                params_len: results as u16,
                insts_start: tail_start,
                insts_len: tail_len,
                term: orig_term,
                is_cold: orig_cold,
            });

            any_multiblock = true;
            inlined += 1;
            did_split = true;
            break;
        }

        if !did_split && did_single {
            let new_start = func.insts.len() as u32;
            func.insts.extend_from_slice(&scratch.licm_new_insts);
            if has_meta {
                func.inst_meta.extend_from_slice(&scratch.licm_new_meta);
            }
            func.blocks[bi].insts_start = new_start;
            func.blocks[bi].insts_len = scratch.licm_new_insts.len() as u32;
        }

        if !did_single || did_split || !single_had_call {
            bi += 1;
        }
        }

        // Reorder blocks into RPO once (O(B)) if any multi-block split appended blocks out of order.
        if any_multiblock {
            any_multiblock = false;
            scratch.loop_forest_valid = false;
            let nblocks = func.blocks.len();
            let dom = &mut scratch.dom;
            dom.rpo_idx.clear();
            dom.rpo_idx.resize(nblocks, u32::MAX);
            dom.rpo.clear();
            dom.dfs_stack.clear();
            dom.dfs_stack.push((0, 0));
            dom.rpo_idx[0] = 0;
            while let Some((b, state)) = dom.dfs_stack.pop() {
                if state == 1 {
                    dom.rpo.push(b);
                    continue;
                }
                dom.dfs_stack.push((b, 1));
                match func.blocks[b as usize].term {
                    Term::Br { target, .. } => {
                        let t = target.0 as usize;
                        if t < nblocks && dom.rpo_idx[t] == u32::MAX {
                            dom.rpo_idx[t] = 0;
                            dom.dfs_stack.push((target.0, 0));
                        }
                    }
                    Term::BrIf {
                        then_bb, else_bb, ..
                    } => {
                        for target in [else_bb, then_bb] {
                            let t = target.0 as usize;
                            if t < nblocks && dom.rpo_idx[t] == u32::MAX {
                                dom.rpo_idx[t] = 0;
                                dom.dfs_stack.push((target.0, 0));
                            }
                        }
                    }
                    _ => {}
                }
            }
            dom.rpo.reverse();
            for b in 0..nblocks {
                if dom.rpo_idx[b] == u32::MAX {
                    dom.rpo.push(b as u32);
                }
            }
            for (new_i, &old_b) in dom.rpo.iter().enumerate() {
                dom.rpo_idx[old_b as usize] = new_i as u32;
            }
            scratch.inline_blocks.clear();
            scratch.inline_blocks.reserve(nblocks);
            for &old_b in &dom.rpo {
                let mut blk = func.blocks[old_b as usize];
                match &mut blk.term {
                    Term::Br { target, .. } => {
                        *target = BlockId(dom.rpo_idx[target.0 as usize]);
                    }
                    Term::BrIf {
                        then_bb, else_bb, ..
                    } => {
                        *then_bb = BlockId(dom.rpo_idx[then_bb.0 as usize]);
                        *else_bb = BlockId(dom.rpo_idx[else_bb.0 as usize]);
                    }
                    _ => {}
                }
                scratch.inline_blocks.push(blk);
            }
            std::mem::swap(&mut func.blocks, &mut scratch.inline_blocks);
        }

        if need_devirt && inlined < MAX_INLINES {
            need_devirt = false;
            if pass_devirtualize_with(func, &mut scratch.val_slot) {
                bi = 0;
                continue;
            }
        }
        break;
    }

    // Compact `func.insts` in block order into reusable scratch buffers.
    if inlined > 0 {
        scratch.licm_new_insts.clear();
        scratch.licm_new_insts.reserve(func.insts.len());
        if has_meta {
            scratch.licm_new_meta.clear();
            scratch.licm_new_meta.reserve(func.inst_meta.len());
        }
        for b in &mut func.blocks {
            let start = scratch.licm_new_insts.len() as u32;
            let range = b.insts_range();
            scratch
                .licm_new_insts
                .extend_from_slice(&func.insts[range.clone()]);
            if has_meta {
                scratch
                    .licm_new_meta
                    .extend_from_slice(&func.inst_meta[range]);
            }
            b.insts_start = start;
            b.insts_len = scratch.licm_new_insts.len() as u32 - start;
        }
        std::mem::swap(&mut func.insts, &mut scratch.licm_new_insts);
        if has_meta {
            std::mem::swap(&mut func.inst_meta, &mut scratch.licm_new_meta);
        }
    }
}
