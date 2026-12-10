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
    // Reusable SROA & LICM scratch buffers (zero per-function heap allocations!)
    val_slot: Vec<u32>,
    slot_block: Vec<u32>,
    slot_ty: Vec<IrType>,
    slot_eligible: Vec<bool>,
    cur_slot_val: Vec<ValueId>,
    licm_min_pred: Vec<u32>,
    licm_max_pred: Vec<u32>,
    licm_in_loop: Vec<u32>,
    licm_gen: u32,
    licm_hoisted: Vec<(u32, Inst, crate::span::Span, crate::link::OriginTag)>,
    licm_pre_has_hoist: Vec<bool>,
    licm_new_insts: Vec<Inst>,
    licm_new_meta: Vec<(crate::span::Span, crate::link::OriginTag)>,
    ebb_loads: Vec<(u32, i32, u8, ValueId)>,
    ebb_known: Vec<(ValueId, u8)>,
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
            slot_ty: Vec::new(),
            slot_eligible: Vec::new(),
            cur_slot_val: Vec::new(),
            licm_min_pred: Vec::new(),
            licm_max_pred: Vec::new(),
            licm_in_loop: Vec::new(),
            licm_gen: 1,
            licm_hoisted: Vec::new(),
            licm_pre_has_hoist: Vec::new(),
            licm_new_insts: Vec::new(),
            licm_new_meta: Vec::new(),
            ebb_loads: Vec::new(),
            ebb_known: Vec::new(),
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
    if cfg.sroa && !func.slots.is_empty() {
        pass_sroa(func, scratch);
        debug_verify(func, "sroa");
    }
    if cfg.const_fold && cfg.cse {
        // Single fused forward pass doing both constant folding + algebraic simplification + local CSE!
        pass_const_fold_impl::<true>(func, scratch);
        debug_verify(func, "const_fold+cse");
    } else {
        if cfg.const_fold {
            pass_const_fold_impl::<false>(func, scratch);
            debug_verify(func, "const_fold");
        }
        if cfg.cse {
            pass_local_cse(func, scratch);
            debug_verify(func, "cse");
        }
    }
    if cfg.licm && func.blocks.len() >= 3 {
        pass_loop_bce(func, scratch);
        debug_verify(func, "loop_bce");
        pass_licm(func, scratch);
        debug_verify(func, "licm");
    }
    if cfg.tail_call {
        pass_tail_call(func);
        debug_verify(func, "tail_call");
    }
    if cfg.dce {
        pass_dce(func, scratch);
        debug_verify(func, "dce");
    }
    if cfg.peephole && func.blocks.len() > 2 {
        pass_jump_thread(func, scratch);
        debug_verify(func, "jump_thread");
    }
}

/// Semantics-preserving loop induction-variable bounds-check elimination (O(N)).
/// For canonical `loop iv in c..end` (c >= 0, step +1), elides `ICmp(Ult, iv, bound)`
/// when `bound` is provably >= `end`.
fn pass_loop_bce(func: &mut IrFunc, scratch: &mut OptScratch) {
    let nblocks = func.blocks.len();
    let nvals = func.value_types.len();
    if nblocks < 3 || nvals == 0 {
        return;
    }

    // Map each ValueId -> instruction index in func.insts (u32::MAX if block param).
    scratch.val_slot.clear();
    scratch.val_slot.resize(nvals, u32::MAX);
    for (ii, inst) in func.insts.iter().enumerate() {
        if inst.dst != ValueId::NONE {
            scratch.val_slot[inst.dst.0 as usize] = ii as u32;
        }
    }

    // Compute min/max predecessor block index per block (for single-entry loop check).
    scratch.licm_min_pred.clear();
    scratch.licm_min_pred.resize(nblocks, u32::MAX);
    scratch.licm_max_pred.clear();
    scratch.licm_max_pred.resize(nblocks, 0);
    for (pi, b) in func.blocks.iter().enumerate() {
        let p = pi as u32;
        let mut mark = |succ: BlockId| {
            let s = succ.0 as usize;
            if s < nblocks {
                if p < scratch.licm_min_pred[s] {
                    scratch.licm_min_pred[s] = p;
                }
                if p > scratch.licm_max_pred[s] {
                    scratch.licm_max_pred[s] = p;
                }
            }
        };
        match b.term {
            Term::Br { target, .. } => mark(target),
            Term::BrIf {
                then_bb, else_bb, ..
            } => {
                mark(then_bb);
                mark(else_bb);
            }
            _ => {}
        }
    }

    let op_of = |v: ValueId, val_def: &[u32], insts: &[Inst]| -> Option<Op> {
        let idx = *val_def.get(v.0 as usize)?;
        if idx == u32::MAX {
            None
        } else {
            Some(insts[idx as usize].op)
        }
    };

    for hdr in 1..nblocks {
        if func.blocks[hdr].params_len == 0 {
            continue;
        }
        let iv = func.block_param(BlockId(hdr as u32), 0);
        let Term::BrIf {
            cond, then_bb, ..
        } = func.blocks[hdr].term
        else {
            continue;
        };
        let body_start = then_bb.0 as usize;
        if body_start <= hdr || body_start >= nblocks {
            continue;
        }
        let Some(Op::ICmp(cmp_cond, lhs, end_v)) = op_of(cond, &scratch.val_slot, &func.insts)
        else {
            continue;
        };
        if lhs != iv || !matches!(cmp_cond, ICmpCond::Slt | ICmpCond::Ult) {
            continue;
        }

        let min_p = scratch.licm_min_pred[hdr];
        let max_p = scratch.licm_max_pred[hdr] as usize;
        if min_p == u32::MAX || (min_p as usize) >= hdr || max_p < body_start {
            continue;
        }
        // Validate every edge into `hdr` (all predecessors lie in min_p..=max_p):
        // - entry edges (p < hdr) pass ConstInt(c >= 0)
        // - backedges (p >= hdr) pass Add/SAddTrap/UAddTrap(iv, ConstInt(1))
        let mut has_entry = false;
        let mut max_back = 0usize;
        let mut valid_iv = true;
        for pi in (min_p as usize)..=max_p {
            let b = &func.blocks[pi];
            let mut check_edge = |target: BlockId, args: ArgRange| {
                if target.0 as usize != hdr || !valid_iv {
                    return;
                }
                if args.len == 0 {
                    valid_iv = false;
                    return;
                }
                let arg0 = func.args[args.start as usize];
                if pi < hdr {
                    has_entry = true;
                    match op_of(arg0, &scratch.val_slot, &func.insts) {
                        Some(Op::ConstInt(c)) if c >= 0 => {}
                        _ => valid_iv = false,
                    }
                } else {
                    if pi > max_back {
                        max_back = pi;
                    }
                    let ok = match op_of(arg0, &scratch.val_slot, &func.insts) {
                        Some(
                            Op::Add(a, b) | Op::SAddTrap(a, b) | Op::UAddTrap(a, b),
                        ) => {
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
                    }
                }
            };
            match b.term {
                Term::Br { target, args } => check_edge(target, args),
                Term::BrIf {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                } => {
                    check_edge(then_bb, then_args);
                    check_edge(else_bb, else_args);
                }
                _ => {}
            }
            if !valid_iv {
                break;
            }
        }
        if !valid_iv || !has_entry || max_back < body_start {
            continue;
        }

        // Single-entry loop region check: every block in body_start..=max_back must only be entered from hdr..=max_back.
        let mut single_entry = true;
        for bi in body_start..=max_back {
            if scratch.licm_min_pred[bi] != u32::MAX
                && ((scratch.licm_min_pred[bi] as usize) < hdr
                    || (scratch.licm_max_pred[bi] as usize) > max_back)
            {
                single_entry = false;
                break;
            }
        }
        if !single_entry {
            continue;
        }

        let end_const = match op_of(end_v, &scratch.val_slot, &func.insts) {
            Some(Op::ConstInt(c)) if c >= 0 => Some(c),
            _ => None,
        };
        let end_trunc_src = match op_of(end_v, &scratch.val_slot, &func.insts) {
            Some(Op::Trunc(src)) => Some(src),
            _ => None,
        };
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
        let raw_end_load = match op_of(end_v, &scratch.val_slot, &func.insts) {
            Some(Op::Load { ptr, offset }) => Some(norm_addr(ptr, offset as i64, &scratch.val_slot, &func.insts)),
            Some(Op::Trunc(src)) => match op_of(src, &scratch.val_slot, &func.insts) {
                Some(Op::Load { ptr, offset }) => Some(norm_addr(ptr, offset as i64, &scratch.val_slot, &func.insts)),
                _ => None,
            },
            _ => None,
        };
        let end_load = if let Some((lp, lo)) = raw_end_load {
            let mut safe = true;
            for bi in hdr..=max_back {
                for inst in &func.insts[func.blocks[bi].insts_range()] {
                    match inst.op {
                        Op::Call { .. }
                        | Op::CallIndirect { .. }
                        | Op::CallRuntime { .. }
                        | Op::Memcpy { .. }
                        | Op::MemZero { .. } => {
                            safe = false;
                            break;
                        }
                        Op::Store { ptr, offset, .. }
                        | Op::VStore { ptr, offset, .. }
                        | Op::VStreamStore { ptr, offset, .. }
                        | Op::VTruncStore { ptr, offset, .. } => {
                            let (sp, so) = norm_addr(ptr, offset as i64, &scratch.val_slot, &func.insts);
                            if sp == lp && (so - lo).abs() < 16 {
                                safe = false;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                if !safe {
                    break;
                }
            }
            if safe { Some((lp, lo)) } else { None }
        } else {
            None
        };

        // Elide proven-in-bounds `ICmp(Ult, iv_ext, bound)` checks in `body_start..=max_back`.
        for bi in body_start..=max_back {
            let Term::BrIf {
                cond: bcond,
                then_bb: bok,
                then_args,
                ..
            } = func.blocks[bi].term
            else {
                continue;
            };
            let Some(Op::ICmp(ICmpCond::Ult, idx_v, bound_v)) =
                op_of(bcond, &scratch.val_slot, &func.insts)
            else {
                continue;
            };
            let idx_matches = idx_v == iv
                || matches!(
                    op_of(idx_v, &scratch.val_slot, &func.insts),
                    Some(Op::ZExt(s) | Op::SExt(s)) if s == iv
                );
            if !idx_matches {
                continue;
            }
            let bound_ok = bound_v == end_v
                || end_trunc_src == Some(bound_v)
                || matches!(
                    op_of(bound_v, &scratch.val_slot, &func.insts),
                    Some(Op::ZExt(s) | Op::SExt(s)) if s == end_v
                )
                || matches!(
                    (end_const, op_of(bound_v, &scratch.val_slot, &func.insts)),
                    (Some(e), Some(Op::ConstInt(l))) if l >= 0 && e <= l
                )
                || if let Some((lp, lo)) = end_load {
                    match op_of(bound_v, &scratch.val_slot, &func.insts) {
                        Some(Op::Load { ptr, offset }) => {
                            norm_addr(ptr, offset as i64, &scratch.val_slot, &func.insts) == (lp, lo)
                        }
                        Some(Op::ZExt(s) | Op::SExt(s)) => match op_of(s, &scratch.val_slot, &func.insts) {
                            Some(Op::Load { ptr, offset }) => {
                                norm_addr(ptr, offset as i64, &scratch.val_slot, &func.insts) == (lp, lo)
                            }
                            _ => false,
                        },
                        _ => false,
                    }
                } else {
                    false
                };
            if bound_ok {
                func.blocks[bi].term = Term::Br {
                    target: bok,
                    args: then_args,
                };
            }
        }
    }
}

fn pass_jump_thread(func: &mut IrFunc, scratch: &mut OptScratch) {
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
        return;
    }
    let resolve = |mut bb: BlockId, redir: &[u32]| -> BlockId {
        for _ in 0..redir.len() {
            let next = redir[bb.0 as usize];
            if next == u32::MAX {
                break;
            }
            bb = BlockId(next);
        }
        bb
    };
    for b in &mut func.blocks {
        match &mut b.term {
            Term::Br { target, args } if args.len == 0 => {
                *target = resolve(*target, &scratch.licm_min_pred);
            }
            Term::BrIf {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                if then_args.len == 0 {
                    *then_bb = resolve(*then_bb, &scratch.licm_min_pred);
                }
                if else_args.len == 0 {
                    *else_bb = resolve(*else_bb, &scratch.licm_min_pred);
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 0: Scalar Replacement of Aggregates (SROA, O(N))
// ---------------------------------------------------------------------------
// Promotes single-block, non-escaping `StackSlot`s that are only accessed via
// direct `Load`/`Store` at offset 0 of a uniform scalar `IrType` into SSA values!

fn pass_sroa(func: &mut IrFunc, scratch: &mut OptScratch) {
    let nslots = func.slots.len();
    let nvals = func.value_types.len();
    if nslots == 0 {
        return;
    }

    // Track each value -> Option<SlotId> if defined by `Op::SlotAddr(s)`.
    scratch.val_slot.clear();
    scratch.val_slot.resize(nvals, u32::MAX);
    scratch.slot_block.clear();
    scratch.slot_block.resize(nslots, u32::MAX);
    scratch.slot_ty.clear();
    scratch.slot_ty.resize(nslots, IrType::Void);
    scratch.slot_eligible.clear();
    scratch.slot_eligible.resize(nslots, true);

    for (bi, b) in func.blocks.iter().enumerate() {
        for inst in &func.insts[b.insts_range()] {
            if let Op::SlotAddr(sid) = inst.op {
                let s = sid.0 as usize;
                if inst.dst != ValueId::NONE {
                    scratch.val_slot[inst.dst.0 as usize] = sid.0;
                }
                if scratch.slot_block[s] == u32::MAX {
                    scratch.slot_block[s] = bi as u32;
                } else if scratch.slot_block[s] != bi as u32 {
                    scratch.slot_eligible[s] = false;
                }
            }
        }
    }

    let mut remaining_eligible = nslots;
    // Check every use of every SlotAddr value: only Load/Store at offset 0 of uniform scalar type in same block!
    for (bi, b) in func.blocks.iter().enumerate() {
        for inst in &func.insts[b.insts_range()] {
            match inst.op {
                Op::Load { ptr, offset } if scratch.val_slot[ptr.0 as usize] != u32::MAX => {
                    let s = scratch.val_slot[ptr.0 as usize] as usize;
                    if !scratch.slot_eligible[s] {
                        continue;
                    }
                    if offset != 0
                        || scratch.slot_block[s] != bi as u32
                        || matches!(inst.ty, IrType::Void | IrType::V128(_) | IrType::V256(_))
                    {
                        scratch.slot_eligible[s] = false;
                        remaining_eligible -= 1;
                        if remaining_eligible == 0 {
                            return;
                        }
                    } else if scratch.slot_ty[s] == IrType::Void {
                        scratch.slot_ty[s] = inst.ty;
                    } else if scratch.slot_ty[s] != inst.ty {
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
                    if offset != 0
                        || scratch.slot_block[s] != bi as u32
                        || matches!(vty, IrType::Void | IrType::V128(_) | IrType::V256(_))
                    {
                        scratch.slot_eligible[s] = false;
                        remaining_eligible -= 1;
                        if remaining_eligible == 0 {
                            return;
                        }
                    } else if scratch.slot_ty[s] == IrType::Void {
                        scratch.slot_ty[s] = vty;
                    } else if scratch.slot_ty[s] != vty {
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

    if !scratch.slot_eligible.iter().any(|&ok| ok) {
        return;
    }

    scratch.replacements.clear();
    scratch.replacements.resize(nvals, ValueId::NONE);
    scratch.cur_slot_val.clear();
    scratch.cur_slot_val.resize(nslots, ValueId::NONE);
    let mut any_changed = false;

    for bi in 0..func.blocks.len() {
        let range = func.blocks[bi].insts_range();
        for ii in range {
            if any_changed {
                let new_op =
                    rewrite_op_uses(func.insts[ii].op, &scratch.replacements, &mut func.args);
                func.insts[ii].op = new_op;
            }
            let inst = func.insts[ii];
            match inst.op {
                Op::Store {
                    ptr,
                    offset: 0,
                    val,
                } => {
                    let s = scratch.val_slot[ptr.0 as usize];
                    if s != u32::MAX && scratch.slot_eligible[s as usize] {
                        scratch.cur_slot_val[s as usize] = val;
                        func.insts[ii].op = Op::Nop;
                        any_changed = true;
                    }
                }
                Op::Load { ptr, offset: 0 } => {
                    let s = scratch.val_slot[ptr.0 as usize];
                    if s != u32::MAX
                        && scratch.slot_eligible[s as usize]
                        && scratch.cur_slot_val[s as usize] != ValueId::NONE
                    {
                        scratch.replacements[inst.dst.0 as usize] =
                            scratch.cur_slot_val[s as usize];
                        func.insts[ii].op = Op::Nop;
                        any_changed = true;
                    }
                }
                _ => {}
            }
        }
        if any_changed {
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

    // Precompute per-block [min_pred, max_pred] in a single O(B) pass (zero allocations).
    scratch.licm_min_pred.clear();
    scratch.licm_min_pred.resize(nblocks, u32::MAX);
    scratch.licm_max_pred.clear();
    scratch.licm_max_pred.resize(nblocks, 0);
    for (pbi, pb) in func.blocks.iter().enumerate() {
        let p = pbi as u32;
        let targets: [Option<usize>; 2] = match pb.term {
            Term::Br { target: t, .. } => [Some(t.0 as usize), None],
            Term::BrIf {
                then_bb, else_bb, ..
            } => [Some(then_bb.0 as usize), Some(else_bb.0 as usize)],
            _ => [None, None],
        };
        for t in targets.into_iter().flatten() {
            if p < scratch.licm_min_pred[t] {
                scratch.licm_min_pred[t] = p;
            }
            if p > scratch.licm_max_pred[t] {
                scratch.licm_max_pred[t] = p;
            }
        }
    }

    scratch.licm_hoisted.clear();
    scratch.licm_pre_has_hoist.clear();
    scratch.licm_pre_has_hoist.resize(nblocks, false);
    if scratch.licm_in_loop.len() < nvals {
        scratch.licm_in_loop.resize(nvals, 0);
    }

    for bi in 1..nblocks {
        let Term::Br { target, .. } = func.blocks[bi].term else {
            continue;
        };
        let hdr = target.0 as usize;
        if hdr == 0 || hdr >= bi {
            continue;
        }
        let pre = hdr - 1;
        let is_preheader =
            matches!(func.blocks[pre].term, Term::Br { target: t, .. } if t == target);
        if !is_preheader {
            continue;
        }
        // O(loop_size) exact dominance check via precomputed [min_pred, max_pred]:
        // 1. Every predecessor of `hdr` outside `hdr..=bi` must be `pre` (`hdr - 1`).
        // 2. No block outside `hdr..=bi` may jump into `(hdr + 1)..=bi` (no side entries).
        if scratch.licm_min_pred[hdr] != pre as u32 || scratch.licm_max_pred[hdr] > bi as u32 {
            continue;
        }
        let mut dom_ok = true;
        for lb in (hdr + 1)..=bi {
            let mn = scratch.licm_min_pred[lb];
            if mn != u32::MAX && (mn < hdr as u32 || scratch.licm_max_pred[lb] > bi as u32) {
                dom_ok = false;
                break;
            }
        }
        if !dom_ok {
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
        for lb in hdr..=bi {
            for &p in &func.block_params[func.blocks[lb].params_range()] {
                scratch.licm_in_loop[p.0 as usize] = epoch;
            }
            for inst in &func.insts[func.blocks[lb].insts_range()] {
                if inst.dst != ValueId::NONE && !matches!(inst.op, Op::Nop) {
                    scratch.licm_in_loop[inst.dst.0 as usize] = epoch;
                }
            }
        }
        let mut hoisted_splats = 0usize;
        // Re-hoist invariant instructions that an inner loop already hoisted into a preheader inside `hdr..=bi`.
        for entry in &mut scratch.licm_hoisted {
            let p = entry.0 as usize;
            if p >= hdr && p <= bi {
                let can_rehoist = match entry.1.op {
                    Op::ConstFloat(bits) if bits != 0 => true,
                    Op::VSplat(s) => {
                        hoisted_splats < MAX_HOISTED_SPLATS
                            && scratch.licm_in_loop[s.0 as usize] != epoch
                    }
                    _ => false,
                };
                if can_rehoist {
                    if matches!(entry.1.op, Op::VSplat(_)) {
                        hoisted_splats += 1;
                    }
                    if entry.1.dst != ValueId::NONE {
                        scratch.licm_in_loop[entry.1.dst.0 as usize] = 0;
                    }
                    entry.0 = pre as u32;
                    scratch.licm_pre_has_hoist[pre] = true;
                }
            }
        }
        for lb in hdr..=bi {
            let range = func.blocks[lb].insts_range();
            for ii in range {
                let inst = func.insts[ii];
                if inst.dst == ValueId::NONE {
                    continue;
                }
                let can_hoist = match inst.op {
                    Op::ConstFloat(bits) if bits != 0 => true,
                    Op::VSplat(s) => {
                        hoisted_splats < MAX_HOISTED_SPLATS
                            && scratch.licm_in_loop[s.0 as usize] != epoch
                    }
                    _ => false,
                };
                if can_hoist {
                    if matches!(inst.op, Op::VSplat(_)) {
                        hoisted_splats += 1;
                    }
                    scratch.licm_in_loop[inst.dst.0 as usize] = 0;
                    let meta = func
                        .inst_meta
                        .get(ii)
                        .copied()
                        .unwrap_or((crate::span::Span::DUMMY, crate::link::OriginTag::UserWork));
                    scratch.licm_hoisted.push((pre as u32, inst, meta.0, meta.1));
                    scratch.licm_pre_has_hoist[pre] = true;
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
            if scratch.licm_pre_has_hoist[bidx] {
                let target_pre = bidx as u32;
                for &(p, inst, sp, orig) in &scratch.licm_hoisted {
                    if p == target_pre {
                        scratch.licm_new_insts.push(inst);
                        if has_meta {
                            scratch.licm_new_meta.push((sp, orig));
                        }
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
    }
}

/// Fused single-sweep Constant Folding + Algebraic Simplification + optional Local CSE.
fn pass_const_fold_impl<const DO_CSE: bool>(func: &mut IrFunc, scratch: &mut OptScratch) {
    let nvals = func.value_types.len();
    scratch.const_kind.clear();
    scratch.const_kind.resize(nvals, CK_NONE);
    if scratch.const_vals.len() < nvals {
        scratch.const_vals.resize(nvals, 0);
    }
    scratch.replacements.clear();
    scratch.replacements.resize(nvals, ValueId::NONE);
    let mut any_replaced = false;

    let nblocks = func.blocks.len();
    if DO_CSE {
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
        scratch.ebb_loads.clear();
        scratch.ebb_known.clear();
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
                        if then_bb.0 as usize == bi {
                            scratch.ebb_known.push((cond, 1));
                        } else if else_bb.0 as usize == bi {
                            scratch.ebb_known.push((cond, 0));
                        }
                    }
                }
            } else {
                epoch = scratch.next_cse_gen();
                scratch.ebb_loads.clear();
                scratch.ebb_known.clear();
            }
        }
        for ii in range {
            let mut op = func.insts[ii].op;
            if any_replaced {
                op = rewrite_op_uses(op, &scratch.replacements, &mut func.args);
                func.insts[ii].op = op;
            }
            if DO_CSE
                && matches!(
                    op,
                    Op::Store { .. }
                        | Op::Memcpy { .. }
                        | Op::MemZero { .. }
                        | Op::VStore { .. }
                        | Op::VStreamStore { .. }
                        | Op::VTruncStore { .. }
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
                                | IrType::V256(V256Lane::I32x8)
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
                        None
                    }
                }
                Op::Clz(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        let x = scratch.const_vals[a.0 as usize];
                        let r = if func.val_ty(a).is_64() { x.leading_zeros() } else { (x as u32).leading_zeros() };
                        Some(Op::ConstInt(r as i64))
                    } else {
                        None
                    }
                }
                Op::Popcnt(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        let x = scratch.const_vals[a.0 as usize];
                        let r = if func.val_ty(a).is_64() { x.count_ones() } else { (x as u32).count_ones() };
                        Some(Op::ConstInt(r as i64))
                    } else {
                        None
                    }
                }
                Op::SExt(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        let x = scratch.const_vals[a.0 as usize] as i64;
                        let r = match func.val_ty(a) {
                            IrType::I8 => (x as i8) as i64,
                            IrType::I16 => (x as i16) as i64,
                            IrType::I32 => (x as i32) as i64,
                            _ => x,
                        };
                        Some(Op::ConstInt(r))
                    } else {
                        None
                    }
                }
                Op::ZExt(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_INT {
                        let x = scratch.const_vals[a.0 as usize];
                        let r = match func.val_ty(a) {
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
                Op::FSqrt(a) => {
                    if scratch.const_kind[a.0 as usize] == CK_FLOAT {
                        let av = scratch.const_vals[a.0 as usize];
                        let bits = if ty == IrType::F32 {
                            f32::from_bits(av as u32).sqrt().to_bits() as u64
                        } else {
                            f64::from_bits(av).sqrt().to_bits()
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
            }
        }
        active_chain_bb = bi as u32;
    }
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

fn pass_tail_call(func: &mut IrFunc) {
    // Only safe when the function has no address-taken stack slots that could be passed down.
    if !func.slots.is_empty() {
        return;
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
        if let Op::Call { target_fn, args } = inst.op {
            let rvals = &func.args[ret_args.as_usize()];
            let matches_ret = match rvals.len() {
                0 => inst.dst == ValueId::NONE,
                1 => inst.dst == rvals[0],
                _ => false,
            };
            let max_tco_args = if cfg!(windows) { 4 } else { 6 };
            if matches_ret && args.len <= max_tco_args {
                func.insts[ii].op = Op::Nop;
                func.blocks[bi].term = Term::TailCall { target_fn, args };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 4: Dead Code Elimination (DCE, O(N) backward sweep)
// ---------------------------------------------------------------------------

fn pass_dce(func: &mut IrFunc, scratch: &mut OptScratch) {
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
                    | Op::VStore { .. }
                    | Op::VStreamStore { .. }
                    | Op::StoreFence
        | Op::VZeroUpper
                    | Op::VTruncStore { .. }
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
            );
            if !has_side_effects && scratch.use_counts[inst.dst.0 as usize] == 0 {
                let op = inst.op;
                func.for_each_op_use(op, |u| {
                    scratch.use_counts[u.0 as usize] =
                        scratch.use_counts[u.0 as usize].saturating_sub(1);
                });
                func.insts[ii].op = Op::Nop;
            }
        }
    }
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

fn rewrite_op_uses(op: Op, repl: &[ValueId], args_pool: &mut [ValueId]) -> Op {
    let r = |v: ValueId| resolve_val(v, repl);
    match op {
        Op::Nop
        | Op::ConstInt(_)
        | Op::ConstFloat(_)
        | Op::SlotAddr(_)
        | Op::DataAddr(_)
        | Op::FnAddr(_)
        | Op::CallRet(_)
        | Op::StoreFence
        | Op::VZeroUpper
        | Op::Trap => op,
        Op::Copy(a) => Op::Copy(r(a)),
        Op::Add(a, b) => Op::Add(r(a), r(b)),
        Op::Sub(a, b) => Op::Sub(r(a), r(b)),
        Op::Mul(a, b) => Op::Mul(r(a), r(b)),
        Op::SAddTrap(a, b) => Op::SAddTrap(r(a), r(b)),
        Op::UAddTrap(a, b) => Op::UAddTrap(r(a), r(b)),
        Op::SSubTrap(a, b) => Op::SSubTrap(r(a), r(b)),
        Op::USubTrap(a, b) => Op::USubTrap(r(a), r(b)),
        Op::SMulTrap(a, b) => Op::SMulTrap(r(a), r(b)),
        Op::UMulTrap(a, b) => Op::UMulTrap(r(a), r(b)),
        Op::SDiv(a, b) => Op::SDiv(r(a), r(b)),
        Op::UDiv(a, b) => Op::UDiv(r(a), r(b)),
        Op::SRem(a, b) => Op::SRem(r(a), r(b)),
        Op::URem(a, b) => Op::URem(r(a), r(b)),
        Op::And(a, b) => Op::And(r(a), r(b)),
        Op::Or(a, b) => Op::Or(r(a), r(b)),
        Op::Xor(a, b) => Op::Xor(r(a), r(b)),
        Op::Shl(a, b) => Op::Shl(r(a), r(b)),
        Op::LShr(a, b) => Op::LShr(r(a), r(b)),
        Op::AShr(a, b) => Op::AShr(r(a), r(b)),
        Op::Neg(a) => Op::Neg(r(a)),
        Op::Not(a) => Op::Not(r(a)),
        Op::Ctz(a) => Op::Ctz(r(a)),
        Op::Clz(a) => Op::Clz(r(a)),
        Op::Popcnt(a) => Op::Popcnt(r(a)),
        Op::FAdd(a, b) => Op::FAdd(r(a), r(b)),
        Op::FSub(a, b) => Op::FSub(r(a), r(b)),
        Op::FMul(a, b) => Op::FMul(r(a), r(b)),
        Op::FDiv(a, b) => Op::FDiv(r(a), r(b)),
        Op::FNeg(a) => Op::FNeg(r(a)),
        Op::FSqrt(a) => Op::FSqrt(r(a)),
        Op::FFma(a, b, c) => Op::FFma(r(a), r(b), r(c)),
        Op::ICmp(c, a, b) => Op::ICmp(c, r(a), r(b)),
        Op::FCmp(c, a, b) => Op::FCmp(c, r(a), r(b)),
        Op::SExt(a) => Op::SExt(r(a)),
        Op::ZExt(a) => Op::ZExt(r(a)),
        Op::Trunc(a) => Op::Trunc(r(a)),
        Op::IntToFloat { src, signed } => Op::IntToFloat {
            src: r(src),
            signed,
        },
        Op::FloatToInt { src, signed } => Op::FloatToInt {
            src: r(src),
            signed,
        },
        Op::FloatCast(a) => Op::FloatCast(r(a)),
        Op::Load { ptr, offset } => Op::Load {
            ptr: r(ptr),
            offset,
        },
        Op::Store { ptr, offset, val } => Op::Store {
            ptr: r(ptr),
            offset,
            val: r(val),
        },
        Op::Memcpy { dst, src, size } => Op::Memcpy {
            dst: r(dst),
            src: r(src),
            size,
        },
        Op::MemZero { dst, size } => Op::MemZero { dst: r(dst), size },
        Op::VLoad { ptr, offset } => Op::VLoad {
            ptr: r(ptr),
            offset,
        },
        Op::VStore { ptr, offset, val } => Op::VStore {
            ptr: r(ptr),
            offset,
            val: r(val),
        },
        Op::VStreamStore {
            ptr,
            offset,
            val,
            aligned,
        } => Op::VStreamStore {
            ptr: r(ptr),
            offset,
            val: r(val),
            aligned,
        },
        Op::VMoveMask(a) => Op::VMoveMask(r(a)),
        Op::VPermuteU8 { lut, idx, bounded } => Op::VPermuteU8 {
            lut: r(lut),
            idx: r(idx),
            bounded,
        },
        Op::VSplat(a) => Op::VSplat(r(a)),
        Op::VAdd(a, b) => Op::VAdd(r(a), r(b)),
        Op::VSub(a, b) => Op::VSub(r(a), r(b)),
        Op::VMul(a, b) => Op::VMul(r(a), r(b)),
        Op::VDiv(a, b) => Op::VDiv(r(a), r(b)),
        Op::VUAddSat(a, b) => Op::VUAddSat(r(a), r(b)),
        Op::VSAddSat(a, b) => Op::VSAddSat(r(a), r(b)),
        Op::VUSubSat(a, b) => Op::VUSubSat(r(a), r(b)),
        Op::VSSubSat(a, b) => Op::VSSubSat(r(a), r(b)),
        Op::VEq(a, b) => Op::VEq(r(a), r(b)),
        Op::VCmp(c, a, b) => Op::VCmp(c, r(a), r(b)),
        Op::Select { cond, a, b } => Op::Select {
            cond: r(cond),
            a: r(a),
            b: r(b),
        },
        Op::VSelect { mask, a, b } => Op::VSelect {
            mask: r(mask),
            a: r(a),
            b: r(b),
        },
        Op::VReduceAdd(a) => Op::VReduceAdd(r(a)),
        Op::VNeg(a) => Op::VNeg(r(a)),
        Op::VAnd(a, b) => Op::VAnd(r(a), r(b)),
        Op::VOr(a, b) => Op::VOr(r(a), r(b)),
        Op::VXor(a, b) => Op::VXor(r(a), r(b)),
        Op::VNot(a) => Op::VNot(r(a)),
        Op::VShl(a, b) => Op::VShl(r(a), r(b)),
        Op::VLShr(a, b) => Op::VLShr(r(a), r(b)),
        Op::VAShr(a, b) => Op::VAShr(r(a), r(b)),
        Op::VShlImm(a, imm) => Op::VShlImm(r(a), imm),
        Op::VLShrImm(a, imm) => Op::VLShrImm(r(a), imm),
        Op::VAShrImm(a, imm) => Op::VAShrImm(r(a), imm),
        Op::VFma(a, b, c) => Op::VFma(r(a), r(b), r(c)),
        Op::VSqrt(a) => Op::VSqrt(r(a)),
        Op::VAbs(a) => Op::VAbs(r(a)),
        Op::VMin(a, b, u) => Op::VMin(r(a), r(b), u),
        Op::VMax(a, b, u) => Op::VMax(r(a), r(b), u),
        Op::VStep(a) => Op::VStep(r(a)),
        Op::VLoadExtend {
            ptr,
            offset,
            src_bytes,
            signed,
        } => Op::VLoadExtend {
            ptr: r(ptr),
            offset,
            src_bytes,
            signed,
        },
        Op::VTruncStore {
            ptr,
            offset,
            val,
            dst_bytes,
        } => Op::VTruncStore {
            ptr: r(ptr),
            offset,
            val: r(val),
            dst_bytes,
        },
        Op::VCast { val, signed } => Op::VCast {
            val: r(val),
            signed,
        },
        Op::VReduce { op, val, unsigned } => Op::VReduce {
            op,
            val: r(val),
            unsigned,
        },
        Op::Call { target_fn, args } => {
            for a in &mut args_pool[args.as_usize()] {
                *a = r(*a);
            }
            Op::Call { target_fn, args }
        }
        Op::CallIndirect { callee, args } => {
            for a in &mut args_pool[args.as_usize()] {
                *a = r(*a);
            }
            Op::CallIndirect {
                callee: r(callee),
                args,
            }
        }
        Op::CallRuntime { func, args } => {
            for a in &mut args_pool[args.as_usize()] {
                *a = r(*a);
            }
            Op::CallRuntime { func, args }
        }
    }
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
    op: Op,
    callee_args: &[ValueId],
    val_map: &[ValueId],
    slot_off: u32,
    dst_args: &mut Vec<ValueId>,
) -> Op {
    let m = |v: ValueId| val_map[v.0 as usize];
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
        Op::Nop
        | Op::ConstInt(_)
        | Op::ConstFloat(_)
        | Op::DataAddr(_)
        | Op::FnAddr(_)
        | Op::CallRet(_)
        | Op::StoreFence
        | Op::VZeroUpper
        | Op::Trap => op,
        Op::SlotAddr(s) => Op::SlotAddr(SlotId(s.0 + slot_off)),
        Op::Copy(a) => Op::Copy(m(a)),
        Op::Add(a, b) => Op::Add(m(a), m(b)),
        Op::Sub(a, b) => Op::Sub(m(a), m(b)),
        Op::Mul(a, b) => Op::Mul(m(a), m(b)),
        Op::SAddTrap(a, b) => Op::SAddTrap(m(a), m(b)),
        Op::UAddTrap(a, b) => Op::UAddTrap(m(a), m(b)),
        Op::SSubTrap(a, b) => Op::SSubTrap(m(a), m(b)),
        Op::USubTrap(a, b) => Op::USubTrap(m(a), m(b)),
        Op::SMulTrap(a, b) => Op::SMulTrap(m(a), m(b)),
        Op::UMulTrap(a, b) => Op::UMulTrap(m(a), m(b)),
        Op::SDiv(a, b) => Op::SDiv(m(a), m(b)),
        Op::UDiv(a, b) => Op::UDiv(m(a), m(b)),
        Op::SRem(a, b) => Op::SRem(m(a), m(b)),
        Op::URem(a, b) => Op::URem(m(a), m(b)),
        Op::And(a, b) => Op::And(m(a), m(b)),
        Op::Or(a, b) => Op::Or(m(a), m(b)),
        Op::Xor(a, b) => Op::Xor(m(a), m(b)),
        Op::Shl(a, b) => Op::Shl(m(a), m(b)),
        Op::LShr(a, b) => Op::LShr(m(a), m(b)),
        Op::AShr(a, b) => Op::AShr(m(a), m(b)),
        Op::Neg(a) => Op::Neg(m(a)),
        Op::Not(a) => Op::Not(m(a)),
        Op::Ctz(a) => Op::Ctz(m(a)),
        Op::Clz(a) => Op::Clz(m(a)),
        Op::Popcnt(a) => Op::Popcnt(m(a)),
        Op::FAdd(a, b) => Op::FAdd(m(a), m(b)),
        Op::FSub(a, b) => Op::FSub(m(a), m(b)),
        Op::FMul(a, b) => Op::FMul(m(a), m(b)),
        Op::FDiv(a, b) => Op::FDiv(m(a), m(b)),
        Op::FNeg(a) => Op::FNeg(m(a)),
        Op::FSqrt(a) => Op::FSqrt(m(a)),
        Op::FFma(a, b, c) => Op::FFma(m(a), m(b), m(c)),
        Op::ICmp(c, a, b) => Op::ICmp(c, m(a), m(b)),
        Op::FCmp(c, a, b) => Op::FCmp(c, m(a), m(b)),
        Op::SExt(a) => Op::SExt(m(a)),
        Op::ZExt(a) => Op::ZExt(m(a)),
        Op::Trunc(a) => Op::Trunc(m(a)),
        Op::IntToFloat { src, signed } => Op::IntToFloat {
            src: m(src),
            signed,
        },
        Op::FloatToInt { src, signed } => Op::FloatToInt {
            src: m(src),
            signed,
        },
        Op::FloatCast(a) => Op::FloatCast(m(a)),
        Op::Load { ptr, offset } => Op::Load {
            ptr: m(ptr),
            offset,
        },
        Op::Store { ptr, offset, val } => Op::Store {
            ptr: m(ptr),
            offset,
            val: m(val),
        },
        Op::Memcpy { dst, src, size } => Op::Memcpy {
            dst: m(dst),
            src: m(src),
            size,
        },
        Op::MemZero { dst, size } => Op::MemZero { dst: m(dst), size },
        Op::VLoad { ptr, offset } => Op::VLoad {
            ptr: m(ptr),
            offset,
        },
        Op::VStore { ptr, offset, val } => Op::VStore {
            ptr: m(ptr),
            offset,
            val: m(val),
        },
        Op::VStreamStore {
            ptr,
            offset,
            val,
            aligned,
        } => Op::VStreamStore {
            ptr: m(ptr),
            offset,
            val: m(val),
            aligned,
        },
        Op::VMoveMask(a) => Op::VMoveMask(m(a)),
        Op::VPermuteU8 { lut, idx, bounded } => Op::VPermuteU8 {
            lut: m(lut),
            idx: m(idx),
            bounded,
        },
        Op::VSplat(a) => Op::VSplat(m(a)),
        Op::VAdd(a, b) => Op::VAdd(m(a), m(b)),
        Op::VSub(a, b) => Op::VSub(m(a), m(b)),
        Op::VMul(a, b) => Op::VMul(m(a), m(b)),
        Op::VDiv(a, b) => Op::VDiv(m(a), m(b)),
        Op::VUAddSat(a, b) => Op::VUAddSat(m(a), m(b)),
        Op::VSAddSat(a, b) => Op::VSAddSat(m(a), m(b)),
        Op::VUSubSat(a, b) => Op::VUSubSat(m(a), m(b)),
        Op::VSSubSat(a, b) => Op::VSSubSat(m(a), m(b)),
        Op::VEq(a, b) => Op::VEq(m(a), m(b)),
        Op::Select { cond, a, b } => Op::Select {
            cond: m(cond),
            a: m(a),
            b: m(b),
        },
        Op::VSelect { mask, a, b } => Op::VSelect {
            mask: m(mask),
            a: m(a),
            b: m(b),
        },
        Op::VCmp(c, a, b) => Op::VCmp(c, m(a), m(b)),
        Op::VReduceAdd(a) => Op::VReduceAdd(m(a)),
        Op::VNeg(a) => Op::VNeg(m(a)),
        Op::VAnd(a, b) => Op::VAnd(m(a), m(b)),
        Op::VOr(a, b) => Op::VOr(m(a), m(b)),
        Op::VXor(a, b) => Op::VXor(m(a), m(b)),
        Op::VNot(a) => Op::VNot(m(a)),
        Op::VShl(a, b) => Op::VShl(m(a), m(b)),
        Op::VLShr(a, b) => Op::VLShr(m(a), m(b)),
        Op::VAShr(a, b) => Op::VAShr(m(a), m(b)),
        Op::VShlImm(a, s) => Op::VShlImm(m(a), s),
        Op::VLShrImm(a, s) => Op::VLShrImm(m(a), s),
        Op::VAShrImm(a, s) => Op::VAShrImm(m(a), s),
        Op::VFma(a, b, c) => Op::VFma(m(a), m(b), m(c)),
        Op::VSqrt(a) => Op::VSqrt(m(a)),
        Op::VAbs(a) => Op::VAbs(m(a)),
        Op::VMin(a, b, u) => Op::VMin(m(a), m(b), u),
        Op::VMax(a, b, u) => Op::VMax(m(a), m(b), u),
        Op::VStep(a) => Op::VStep(m(a)),
        Op::VLoadExtend {
            ptr,
            offset,
            src_bytes,
            signed,
        } => Op::VLoadExtend {
            ptr: m(ptr),
            offset,
            src_bytes,
            signed,
        },
        Op::VTruncStore {
            ptr,
            offset,
            val,
            dst_bytes,
        } => Op::VTruncStore {
            ptr: m(ptr),
            offset,
            val: m(val),
            dst_bytes,
        },
        Op::VCast { val, signed } => Op::VCast {
            val: m(val),
            signed,
        },
        Op::VReduce { op, val, unsigned } => Op::VReduce {
            op,
            val: m(val),
            unsigned,
        },
        Op::Call { target_fn, args } => Op::Call {
            target_fn,
            args: copy_args(args, dst_args),
        },
        Op::CallIndirect { callee, args } => Op::CallIndirect {
            callee: m(callee),
            args: copy_args(args, dst_args),
        },
        Op::CallRuntime { func, args } => Op::CallRuntime {
            func,
            args: copy_args(args, dst_args),
        },
    }
}

/// Inlines scalar `Op::Call` sites targeting `@inline` functions using their precompiled IR.
pub fn pass_inline(func: &mut IrFunc, inline_irs: &[Option<IrFunc>]) {
    if inline_irs.is_empty() {
        return;
    }
    const MAX_INLINES: usize = 128;
    let mut inlined = 0usize;
    let mut val_map: Vec<ValueId> = Vec::new();

    'outer: while inlined < MAX_INLINES {
        let mut found: Option<(usize, usize, u32, ArgRange)> = None;
        'scan: for bi in 0..func.blocks.len() {
            let range = func.blocks[bi].insts_range();
            for ii in range.clone() {
                if let Op::Call { target_fn, args } = func.insts[ii].op {
                    if target_fn == func.fn_id {
                        continue;
                    }
                    let Some(callee) = inline_irs.get(target_fn as usize).and_then(|o| o.as_ref())
                    else {
                        continue;
                    };
                    if callee.blocks.is_empty() || callee.blocks[0].params_len != args.len {
                        continue;
                    }
                    // Skip multi-return calls that are followed by `Op::CallRet`.
                    if ii + 1 < range.end && matches!(func.insts[ii + 1].op, Op::CallRet(_)) {
                        continue;
                    }
                    found = Some((bi, ii, target_fn, args));
                    break 'scan;
                }
            }
        }
        let Some((bi, ii, target_fn, call_args)) = found else {
            break 'outer;
        };
        let callee = inline_irs[target_fn as usize].as_ref().unwrap();
        let call_inst = func.insts[ii];

        let slot_off = func.slots.len() as u32;
        func.slots.extend_from_slice(&callee.slots);

        val_map.clear();
        val_map.resize(callee.value_types.len(), ValueId::NONE);
        for (pi, &cp) in callee.block_params[callee.blocks[0].params_range()]
            .iter()
            .enumerate()
        {
            val_map[cp.0 as usize] = func.args[call_args.start as usize + pi];
        }
        for (vi, &ty) in callee.value_types.iter().enumerate() {
            if val_map[vi] == ValueId::NONE {
                let nv = ValueId(func.value_types.len() as u32);
                func.value_types.push(ty);
                val_map[vi] = nv;
            }
        }

        // Fast path: single-block callee ending in `Term::Ret` splices directly into `bi`.
        let call_meta = if !func.inst_meta.is_empty() {
            func.inst_meta.get(ii).copied().unwrap_or((crate::span::Span::DUMMY, crate::link::OriginTag::UserWork))
        } else {
            (crate::span::Span::DUMMY, crate::link::OriginTag::UserWork)
        };
        let has_meta = !func.inst_meta.is_empty();

        if callee.blocks.len() == 1 {
            if let Term::Ret(ret_args) = callee.blocks[0].term {
                let bi_range = func.blocks[bi].insts_range();
                let new_start = func.insts.len() as u32;
                // Copy caller instructions before the call.
                for idx in bi_range.start..ii {
                    let ci = func.insts[idx];
                    func.insts.push(ci);
                    if has_meta {
                        let m = func.inst_meta[idx];
                        func.inst_meta.push(m);
                    }
                }
                // Append cloned callee instructions.
                for (ci_idx, &ci) in callee.insts[callee.blocks[0].insts_range()].iter().enumerate() {
                    if matches!(ci.op, Op::Nop) {
                        continue;
                    }
                    let new_dst = if ci.dst == ValueId::NONE {
                        ValueId::NONE
                    } else {
                        val_map[ci.dst.0 as usize]
                    };
                    let new_op =
                        clone_callee_op(ci.op, &callee.args, &val_map, slot_off, &mut func.args);
                    func.insts.push(Inst {
                        dst: new_dst,
                        ty: ci.ty,
                        op: new_op,
                    });
                    if has_meta {
                        let abs_ci = callee.blocks[0].insts_start as usize + ci_idx;
                        let m = callee.inst_meta.get(abs_ci).copied().unwrap_or(call_meta);
                        func.inst_meta.push((call_meta.0, m.1));
                    }
                }
                if call_inst.dst != ValueId::NONE && ret_args.len > 0 {
                    let rv = val_map[callee.args[ret_args.start as usize].0 as usize];
                    func.insts.push(Inst {
                        dst: call_inst.dst,
                        ty: call_inst.ty,
                        op: Op::Copy(rv),
                    });
                    if has_meta {
                        func.inst_meta.push(call_meta);
                    }
                }
                // Copy caller instructions after the call.
                for idx in (ii + 1)..bi_range.end {
                    let ci = func.insts[idx];
                    func.insts.push(ci);
                    if has_meta {
                        let m = func.inst_meta[idx];
                        func.inst_meta.push(m);
                    }
                }
                func.blocks[bi].insts_start = new_start;
                func.blocks[bi].insts_len = func.insts.len() as u32 - new_start;
                inlined += 1;
                continue;
            }
        }

        // General multi-block path: insert callee's `k` blocks + `cont_bb` right after `bi`.
        let k = callee.blocks.len();
        let shift = (k + 1) as u32;
        let callee_base = (bi + 1) as u32;
        let cont_id = BlockId(callee_base + k as u32);

        // Shift existing block targets > `bi` by `k + 1`.
        for b in &mut func.blocks {
            match &mut b.term {
                Term::Br { target, .. } => {
                    if target.0 > bi as u32 {
                        target.0 += shift;
                    }
                }
                Term::BrIf {
                    then_bb, else_bb, ..
                } => {
                    if then_bb.0 > bi as u32 {
                        then_bb.0 += shift;
                    }
                    if else_bb.0 > bi as u32 {
                        else_bb.0 += shift;
                    }
                }
                _ => {}
            }
        }

        let bi_range = func.blocks[bi].insts_range();
        let orig_term = func.blocks[bi].term;
        let tail_start = (ii + 1) as u32;
        let tail_len = bi_range.end as u32 - tail_start;

        // Truncate `bi` before the call and branch to `callee_base`.
        func.blocks[bi].insts_len = (ii - bi_range.start) as u32;
        func.blocks[bi].term = Term::Br {
            target: BlockId(callee_base),
            args: ArgRange::EMPTY,
        };

        // Build cloned callee blocks.
        let mut new_blocks: Vec<Block> = Vec::with_capacity(k + 1);
        for (cbi, cblk) in callee.blocks.iter().enumerate() {
            let params_start = func.block_params.len() as u32;
            let params_len = if cbi == 0 {
                0
            } else {
                for &p in &callee.block_params[cblk.params_range()] {
                    func.block_params.push(val_map[p.0 as usize]);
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
                    val_map[ci.dst.0 as usize]
                };
                let new_op =
                    clone_callee_op(ci.op, &callee.args, &val_map, slot_off, &mut func.args);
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
                    dst_args.push(val_map[a.0 as usize]);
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
                    cond: val_map[cond.0 as usize],
                    then_bb: BlockId(callee_base + then_bb.0),
                    then_args: copy_args(then_args, &mut func.args),
                    else_bb: BlockId(callee_base + else_bb.0),
                    else_args: copy_args(else_args, &mut func.args),
                },
                Term::Ret(ret_args) => {
                    let bargs = if call_inst.dst != ValueId::NONE && ret_args.len > 0 {
                        let start = func.args.len() as u32;
                        func.args
                            .push(val_map[callee.args[ret_args.start as usize].0 as usize]);
                        ArgRange { start, len: 1 }
                    } else {
                        ArgRange::EMPTY
                    };
                    Term::Br {
                        target: cont_id,
                        args: bargs,
                    }
                }
                Term::TailCall { target_fn, args } => Term::TailCall {
                    target_fn,
                    args: copy_args(args, &mut func.args),
                },
            };
            new_blocks.push(Block {
                params_start,
                params_len,
                insts_start,
                insts_len,
                term,
            });
        }

        // Build continuation block `cont_bb` with `call_inst.dst` as its block param (if non-void).
        let cont_params_start = func.block_params.len() as u32;
        let cont_params_len = if call_inst.dst != ValueId::NONE {
            func.block_params.push(call_inst.dst);
            1
        } else {
            0
        };
        new_blocks.push(Block {
            params_start: cont_params_start,
            params_len: cont_params_len,
            insts_start: tail_start,
            insts_len: tail_len,
            term: orig_term,
        });

        func.blocks.splice((bi + 1)..(bi + 1), new_blocks);
        inlined += 1;
    }

    // Compact `func.insts` in block order if we spliced multi-block callees.
    if inlined > 0 {
        let has_meta = !func.inst_meta.is_empty();
        let mut compacted = Vec::with_capacity(func.insts.len());
        let mut compacted_meta = if has_meta {
            Vec::with_capacity(func.inst_meta.len())
        } else {
            Vec::new()
        };
        for b in &mut func.blocks {
            let start = compacted.len() as u32;
            let range = b.insts_range();
            compacted.extend_from_slice(&func.insts[range.clone()]);
            if has_meta {
                compacted_meta.extend_from_slice(&func.inst_meta[range]);
            }
            b.insts_start = start;
            b.insts_len = compacted.len() as u32 - start;
        }
        func.insts = compacted;
        if has_meta {
            func.inst_meta = compacted_meta;
        }
    }
}
