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
    pre_consts: Vec<(IrType, i64, ValueId)>,
    licm_min_pred: Vec<u32>,
    licm_max_pred: Vec<u32>,
    licm_in_loop: Vec<u32>,
    licm_gen: u32,
    licm_hoisted: Vec<(u32, Inst)>,
    licm_pre_has_hoist: Vec<bool>,
    licm_new_insts: Vec<Inst>,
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
            pre_consts: Vec::new(),
            licm_min_pred: Vec::new(),
            licm_max_pred: Vec::new(),
            licm_in_loop: Vec::new(),
            licm_gen: 1,
            licm_hoisted: Vec::new(),
            licm_pre_has_hoist: Vec::new(),
            licm_new_insts: Vec::new(),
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
                        || matches!(inst.ty, IrType::Void | IrType::V128(_))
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
                        || matches!(vty, IrType::Void | IrType::V128(_))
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
    const MAX_HOISTED_SPLATS: usize = 8;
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

        // First: deduplicate loop ConstInts that already exist in `pre` (fast path).
        scratch.pre_consts.clear();
        for inst in &func.insts[func.blocks[pre].insts_range()] {
            if let Op::ConstInt(c) = inst.op {
                if inst.dst != ValueId::NONE {
                    scratch.pre_consts.push((inst.ty, c, inst.dst));
                }
            }
        }
        if !scratch.pre_consts.is_empty() {
            let mut changed = false;
            for lb in hdr..=bi {
                let range = func.blocks[lb].insts_range();
                for ii in range {
                    if changed {
                        let nop = rewrite_op_uses(
                            func.insts[ii].op,
                            &scratch.replacements,
                            &mut func.args,
                        );
                        func.insts[ii].op = nop;
                    }
                    let inst = func.insts[ii];
                    if let Op::ConstInt(c) = inst.op {
                        if let Some(&(_, _, pv)) = scratch
                            .pre_consts
                            .iter()
                            .find(|&&(t, cv, _)| t == inst.ty && cv == c)
                        {
                            if !changed {
                                scratch.replacements.clear();
                                scratch.replacements.resize(nvals, ValueId::NONE);
                                changed = true;
                            }
                            scratch.replacements[inst.dst.0 as usize] = pv;
                            func.insts[ii].op = Op::Nop;
                        }
                    }
                }
                if changed {
                    rewrite_term_uses(
                        &mut func.blocks[lb].term,
                        &scratch.replacements,
                        &mut func.args,
                    );
                }
            }
        }

        // Second: hoist loop-invariant `ConstInt`, `ConstFloat`, and `VSplat(inv)` into `pre`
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
                    Op::ConstInt(_) | Op::ConstFloat(_) => true,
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
                    Op::ConstInt(_) | Op::ConstFloat(_) => true,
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
                    scratch.licm_hoisted.push((pre as u32, inst));
                    scratch.licm_pre_has_hoist[pre] = true;
                    func.insts[ii].dst = ValueId::NONE;
                    func.insts[ii].op = Op::Nop;
                }
            }
        }
    }

    // Single batched O(N) splice across all loops in the function (reusing `licm_new_insts`).
    if !scratch.licm_hoisted.is_empty() {
        scratch.licm_new_insts.clear();
        scratch
            .licm_new_insts
            .reserve(func.insts.len() + scratch.licm_hoisted.len());
        for (bidx, blk) in func.blocks.iter_mut().enumerate() {
            let start = scratch.licm_new_insts.len() as u32;
            let old_range = blk.insts_range();
            scratch
                .licm_new_insts
                .extend_from_slice(&func.insts[old_range]);
            if scratch.licm_pre_has_hoist[bidx] {
                let target_pre = bidx as u32;
                for &(p, inst) in &scratch.licm_hoisted {
                    if p == target_pre {
                        scratch.licm_new_insts.push(inst);
                    }
                }
            }
            blk.insts_start = start;
            blk.insts_len = (scratch.licm_new_insts.len() as u32) - start;
        }
        std::mem::swap(&mut func.insts, &mut scratch.licm_new_insts);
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

    for bi in 0..func.blocks.len() {
        let range = func.blocks[bi].insts_range();
        let epoch = if DO_CSE { scratch.next_cse_gen() } else { 0 };
        for ii in range {
            let mut op = func.insts[ii].op;
            if any_replaced {
                op = rewrite_op_uses(op, &scratch.replacements, &mut func.args);
                func.insts[ii].op = op;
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
                if let Some((k0, k1)) = cse_key(&inst) {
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
            if scratch.const_kind[cond.0 as usize] == CK_INT {
                let (target, args) = if scratch.const_vals[cond.0 as usize] != 0 {
                    (then_bb, then_args)
                } else {
                    (else_bb, else_args)
                };
                func.blocks[bi].term = Term::Br { target, args };
            }
        }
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
fn cse_key(inst: &Inst) -> Option<(u64, u64)> {
    let ty_bits = match inst.ty {
        IrType::Void => 0u64,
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
    };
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
        Op::ICmp(c, a, b) => ord(20 + (c as u64), a, b),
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
                    | Op::CallRuntime { .. }
                    | Op::CallRet(_)
                    | Op::Store { .. }
                    | Op::VStore { .. }
                    | Op::VStreamStore { .. }
                    | Op::StoreFence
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
