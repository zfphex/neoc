//! Minimal two-stage, O(N), semantics-preserving IR optimizer.
//!
//! Stage 1: Single in-place dominator-tree preorder DFS fusing devirtualization,
//! constant folding, algebraic simplification, inline range tags + sparse `ValFact`
//! provenance tracking, call-aware 4 KB tag-checked dominator GVN, 16-slot bitmask
//! memory table (GEP offset folding, Load CSE, Store-to-Load forwarding,
//! non-escaping slot SROA), SCCP-lite + BCE, pressure/call-aware LICM, and use counting.
//!
//! Stage 2: Reverse RPO backward sweep (dead block params, cascading DCE, dead
//! non-escaping slot stores, zero-return `AtomicRmw`, jump threading) + single
//! in-place dense compaction + tail-call conversion.

use crate::config::OptConfig;
use crate::ir::*;
use crate::link::OriginTag;
use crate::span::Span;

const GVN_SIZE: usize = 512;
const GVN_MASK: usize = GVN_SIZE - 1;
const HOIST_DEF_BIT: u32 = 1 << 31;

const SLOT_NON_ESCAPING: u8 = 1 << 0;
const SLOT_SINGLE_WRITE: u8 = 1 << 1;
const SLOT_HAS_LIVE_LOAD: u8 = 1 << 2;

const VK_NONE: u8 = 0;
const VK_INT: u8 = 1;
const VK_FLOAT: u8 = 2;
const VK_FN_ADDR: u8 = 3;
const VK_SLOT_ADDR: u8 = 4;
const VK_VSPLAT_INT: u8 = 5;
const VK_FACT: u8 = 6;

const PROV_STRICT: u8 = 1 << 0;
const PROV_LT_ANY_U: u8 = 1 << 1;
const PROV_LT_ANY_S: u8 = 1 << 2;

/// Sparse per-SSA-value range, known-zero bitmask (`tnum`), and 2-slot provenance.
/// Stored in `OptScratch::fact_pool` and indexed via `val_kind[v] == VK_FACT` + `val_data[v]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ValFact {
    u_lo: u64,
    u_hi: u64,
    s_lo: i64,
    s_hi: i64,
    known_zeros: u64,
    bound_len: ValueId,
    bound_len2: ValueId,
    slack: u16,
    slack2: u16,
    flags: u8,
    flags2: u8,
}

impl ValFact {
    const TOP: Self = Self {
        u_lo: 0,
        u_hi: u64::MAX,
        s_lo: i64::MIN,
        s_hi: i64::MAX,
        known_zeros: 0,
        bound_len: ValueId::NONE,
        bound_len2: ValueId::NONE,
        slack: 0,
        slack2: 0,
        flags: 0,
        flags2: 0,
    };

    #[inline(always)]
    const fn for_type(ty: IrType) -> Self {
        match ty {
            IrType::I8 => Self {
                u_lo: 0,
                u_hi: 0xFF,
                s_lo: i8::MIN as i64,
                s_hi: i8::MAX as i64,
                known_zeros: !0xFFu64,
                bound_len: ValueId::NONE,
                bound_len2: ValueId::NONE,
                slack: 0,
                slack2: 0,
                flags: 0,
                flags2: 0,
            },
            IrType::I16 => Self {
                u_lo: 0,
                u_hi: 0xFFFF,
                s_lo: i16::MIN as i64,
                s_hi: i16::MAX as i64,
                known_zeros: !0xFFFFu64,
                bound_len: ValueId::NONE,
                bound_len2: ValueId::NONE,
                slack: 0,
                slack2: 0,
                flags: 0,
                flags2: 0,
            },
            IrType::I32 => Self {
                u_lo: 0,
                u_hi: 0xFFFF_FFFF,
                s_lo: i32::MIN as i64,
                s_hi: i32::MAX as i64,
                known_zeros: !0xFFFF_FFFFu64,
                bound_len: ValueId::NONE,
                bound_len2: ValueId::NONE,
                slack: 0,
                slack2: 0,
                flags: 0,
                flags2: 0,
            },
            _ => Self::TOP,
        }
    }

    #[inline(always)]
    const fn from_const(c: u64, ty: IrType) -> Self {
        let u = c & ty_mask(ty);
        let s = match ty {
            IrType::I8 => (c as i8) as i64,
            IrType::I16 => (c as i16) as i64,
            IrType::I32 => (c as i32) as i64,
            _ => c as i64,
        };
        Self {
            u_lo: u,
            u_hi: u,
            s_lo: s,
            s_hi: s,
            known_zeros: !u,
            bound_len: ValueId::NONE,
            bound_len2: ValueId::NONE,
            slack: 0,
            slack2: 0,
            flags: 0,
            flags2: 0,
        }
    }
}

/// 8-byte tag-checked GVN slot (512 * 8 = 4 KB; 8 slots per 64B cache line).
#[derive(Clone, Copy, Debug)]
struct GvnSlot {
    tag: u16,
    slot_gen: u16,
    val: ValueId,
}

impl Default for GvnSlot {
    fn default() -> Self {
        Self { tag: 0, slot_gen: 0, val: ValueId::NONE }
    }
}

#[derive(Clone, Copy, Debug)]
struct MemEntry {
    base: ValueId,
    offset: i32,
    slot: u32, // SlotId if base is non-escaping SlotAddr, else u32::MAX
    ty: IrType,
    size: u8,
    val: ValueId,
}

impl MemEntry {
    const EMPTY: Self = Self {
        base: ValueId::NONE,
        offset: 0,
        slot: u32::MAX,
        ty: IrType::Void,
        size: 0,
        val: ValueId::NONE,
    };
}

#[derive(Debug)]
pub struct OptScratch {
    val_kind: Vec<u8>,
    val_data: Vec<u64>,
    fact_pool: Vec<ValFact>,
    repl: Vec<ValueId>,
    use_counts: Vec<u32>,
    pub use_counts_valid: bool,

    gvn_table: Vec<GvnSlot>,
    gvn_gen: u16,
    gvn_undo: Vec<(u16, GvnSlot)>,
    mem_undo: Vec<(u8, MemEntry)>,
    fact_undo: Vec<(ValueId, u8, u64)>,
    cond_guards: Vec<(ValueId, u8)>,
    repl_undo: Vec<(ValueId, ValueId)>,

    dom: DomEulerScratch,
    loop_forest: LoopForest,
    pub loop_forest_valid: bool,
    pub is_acyclic: bool,

    dom_dfs: Vec<(u32, u8)>,
    scope_marks: Vec<(u32, u32, u32, u32, u32, u32, u32, u32, u32, u16)>,
    block_state: Vec<u8>,

    hoist_insts: Vec<Inst>,
    hoist_meta: Vec<(Span, OriginTag)>,
    hoist_next: Vec<u32>,
    hoist_head: Vec<u32>,
    hoist_tail: Vec<u32>,

    loop_preheader: Vec<u32>,
    loop_has_call: Vec<u8>,
    loop_mem_effects: Vec<u64>,
    loop_hoist_count: Vec<u8>,
    loop_nonneg_iv: Vec<ValueId>,
    loop_iv_align: Vec<[(ValueId, u64); 2]>,
    loop_mono_bound: Vec<(ValueId, ValueId)>,
    val_def_lpos: Vec<u32>,
    hdr_edge_head: Vec<u32>,
    hdr_edges: Vec<(u32, ArgRange, u32)>,

    slot_write_bb: Vec<u32>,
    slot_state: Vec<u8>,
    redir: Vec<u32>,
    block_keep: Vec<u32>,
    rpo_work: Vec<u32>,
    dead_param_flag: Vec<u8>,
    dropped_args: Vec<ValueId>,
    compact_insts: Vec<Inst>,
    compact_meta: Vec<(Span, OriginTag)>,
    inline_blocks: Vec<Block>,
    devirt_fn: Vec<u32>,
}

impl Default for OptScratch {
    fn default() -> Self {
        Self {
            val_kind: Vec::new(),
            val_data: Vec::new(),
            fact_pool: Vec::new(),
            repl: Vec::new(),
            use_counts: Vec::new(),
            use_counts_valid: false,
            gvn_table: vec![GvnSlot::default(); GVN_SIZE],
            gvn_gen: 1,
            gvn_undo: Vec::new(),
            mem_undo: Vec::new(),
            fact_undo: Vec::new(),
            cond_guards: Vec::new(),
            repl_undo: Vec::new(),
            dom: DomEulerScratch::default(),
            loop_forest: LoopForest::default(),
            loop_forest_valid: false,
            is_acyclic: false,
            dom_dfs: Vec::new(),
            scope_marks: Vec::new(),
            block_state: Vec::new(),
            hoist_insts: Vec::new(),
            hoist_meta: Vec::new(),
            hoist_next: Vec::new(),
            hoist_head: Vec::new(),
            hoist_tail: Vec::new(),
            loop_preheader: Vec::new(),
            loop_has_call: Vec::new(),
            loop_mem_effects: Vec::new(),
            loop_hoist_count: Vec::new(),
            loop_nonneg_iv: Vec::new(),
            loop_iv_align: Vec::new(),
            loop_mono_bound: Vec::new(),
            val_def_lpos: Vec::new(),
            hdr_edge_head: Vec::new(),
            hdr_edges: Vec::new(),
            slot_write_bb: Vec::new(),
            slot_state: Vec::new(),
            redir: Vec::new(),
            block_keep: Vec::new(),
            rpo_work: Vec::new(),
            dead_param_flag: Vec::new(),
            dropped_args: Vec::new(),
            compact_insts: Vec::new(),
            compact_meta: Vec::new(),
            inline_blocks: Vec::new(),
            devirt_fn: Vec::new(),
        }
    }
}

impl OptScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.val_kind.clear();
        self.val_data.clear();
        self.fact_pool.clear();
        self.repl.clear();
        self.use_counts.clear();
        self.use_counts_valid = false;
        self.loop_forest_valid = false;
        self.is_acyclic = false;
    }

    #[inline]
    pub fn loop_forest(&self) -> Option<&LoopForest> {
        self.loop_forest_valid.then_some(&self.loop_forest)
    }

    #[inline]
    pub fn use_counts(&self) -> Option<&[u32]> {
        self.use_counts_valid.then_some(self.use_counts.as_slice())
    }

    #[inline]
    pub fn acyclic_rpo(&self) -> Option<&[u32]> {
        (self.is_acyclic && !self.dom.rpo.is_empty()).then_some(self.dom.rpo.as_slice())
    }

    #[inline]
    fn next_gvn_gen(&mut self) -> u16 {
        self.gvn_gen = self.gvn_gen.wrapping_add(1);
        if self.gvn_gen == 0 {
            self.gvn_table.fill(GvnSlot::default());
            self.gvn_gen = 1;
        }
        self.gvn_gen
    }
}

/// Runs all enabled IR passes according to `cfg`.
pub fn run_ir_opts(func: &mut IrFunc, cfg: &OptConfig, scratch: &mut OptScratch) {
    scratch.loop_forest_valid = false;
    scratch.use_counts_valid = false;
    scratch.is_acyclic = false;
    if func.blocks.is_empty()
        || !(cfg.const_fold
            || cfg.sroa
            || cfg.cse
            || cfg.licm
            || cfg.dce
            || cfg.tail_call
            || cfg.peephole)
    {
        return;
    }
    run_two_stage(func, cfg, scratch);
    #[cfg(any(debug_assertions, test))]
    if let Err(e) = verify_ir(func) {
        panic!("IR verifier failed after run_ir_opts: {e}\n{}", func.dump());
    }
}

#[inline(always)]
const fn ty_mask(ty: IrType) -> u64 {
    match ty {
        IrType::I8 => 0xFF,
        IrType::I16 => 0xFFFF,
        IrType::I32 => 0xFFFF_FFFF,
        _ => u64::MAX,
    }
}

#[inline(always)]
const fn ty_bits(ty: IrType) -> u64 {
    match ty {
        IrType::I8 => 8,
        IrType::I16 => 16,
        IrType::I32 => 32,
        _ => 64,
    }
}

#[inline(always)]
const fn scalar_mem_bytes(ty: IrType) -> u8 {
    match ty {
        IrType::I8 => 1,
        IrType::I16 => 2,
        IrType::I32 | IrType::F32 => 4,
        IrType::I64 | IrType::F64 | IrType::Ptr => 8,
        IrType::V128(_) => 16,
        IrType::V256(_) => 32,
        IrType::Void => 0,
    }
}

#[inline(always)]
fn signed_ty_bounds(ty: IrType) -> Option<(i128, i128)> {
    match ty {
        IrType::I8 => Some((i8::MIN as i128, i8::MAX as i128)),
        IrType::I16 => Some((i16::MIN as i128, i16::MAX as i128)),
        IrType::I32 => Some((i32::MIN as i128, i32::MAX as i128)),
        IrType::I64 => Some((i64::MIN as i128, i64::MAX as i128)),
        _ => None,
    }
}

#[inline(always)]
const fn signed_ty_max_u(ty: IrType) -> u64 {
    match ty {
        IrType::I8 => i8::MAX as u64,
        IrType::I16 => i16::MAX as u64,
        IrType::I32 => i32::MAX as u64,
        _ => i64::MAX as u64,
    }
}

#[inline(always)]
fn fact_sync_nonneg(f: &mut ValFact, ty: IrType) {
    let smax = signed_ty_max_u(ty);
    if f.s_lo >= 0 {
        f.u_lo = f.u_lo.max(f.s_lo as u64);
        if f.s_hi >= 0 {
            f.u_hi = f.u_hi.min(f.s_hi as u64);
        }
    }
    if f.u_hi <= smax {
        f.s_lo = f.s_lo.max(f.u_lo as i64);
        f.s_hi = f.s_hi.min(f.u_hi as i64);
    }
}

#[inline(never)]
fn fold_icmp_fact(
    cond: ICmpCond,
    a: ValueId,
    b: ValueId,
    func: &IrFunc,
    scratch: &OptScratch,
) -> Option<bool> {
    match cond {
        ICmpCond::Ult if proves_ult(a, b, false, func, scratch) => return Some(true),
        ICmpCond::Uge if proves_ult(a, b, false, func, scratch) => return Some(false),
        ICmpCond::Ule if proves_ult(a, b, true, func, scratch) => return Some(true),
        ICmpCond::Ugt if proves_ult(a, b, true, func, scratch) => return Some(false),
        _ => {}
    }
    let fa = get_fact(a, func.val_ty(a), scratch);
    let fb = get_fact(b, func.val_ty(b), scratch);
    match cond {
        ICmpCond::Ult => (fa.u_lo >= fb.u_hi).then_some(false),
        ICmpCond::Uge => (fa.u_lo >= fb.u_hi).then_some(true),
        ICmpCond::Ule => (fa.u_lo > fb.u_hi).then_some(false),
        ICmpCond::Ugt => (fa.u_lo > fb.u_hi).then_some(true),
        ICmpCond::Slt => {
            if fa.s_hi < fb.s_lo { Some(true) } else if fa.s_lo >= fb.s_hi { Some(false) } else { None }
        }
        ICmpCond::Sge => {
            if fa.s_lo >= fb.s_hi { Some(true) } else if fa.s_hi < fb.s_lo { Some(false) } else { None }
        }
        ICmpCond::Sle => {
            if fa.s_hi <= fb.s_lo { Some(true) } else if fa.s_lo > fb.s_hi { Some(false) } else { None }
        }
        ICmpCond::Sgt => {
            if fa.s_lo > fb.s_hi { Some(true) } else if fa.s_hi <= fb.s_lo { Some(false) } else { None }
        }
        ICmpCond::Eq => (fa.u_hi < fb.u_lo || fa.u_lo > fb.u_hi).then_some(false),
        ICmpCond::Ne => (fa.u_hi < fb.u_lo || fa.u_lo > fb.u_hi).then_some(true),
    }
}

#[inline(never)]
fn transfer_select_fact(
    d: usize,
    ty: IrType,
    sa: ValueId,
    sb: ValueId,
    mm_kind: u8,
    scratch: &mut OptScratch,
) {
    let fa = get_fact(sa, ty, scratch);
    let fb = get_fact(sb, ty, scratch);
    let mut fd = ValFact::for_type(ty);
    fd.u_lo = fa.u_lo.min(fb.u_lo);
    fd.u_hi = fa.u_hi.max(fb.u_hi);
    fd.s_lo = fa.s_lo.min(fb.s_lo);
    fd.s_hi = fa.s_hi.max(fb.s_hi);
    fd.known_zeros = fa.known_zeros & fb.known_zeros;
    if mm_kind == 1 {
        fd.u_hi = fa.u_hi.min(fb.u_hi);
        set_provenance(&mut fd, sa, 0, false);
        set_provenance(&mut fd, sb, 0, false);
    } else {
        if mm_kind == 2 {
            fd.s_hi = fa.s_hi.min(fb.s_hi);
        } else if mm_kind == 3 {
            fd.s_lo = fa.s_lo.max(fb.s_lo);
        }
        if fa.bound_len != ValueId::NONE && fa.bound_len == fb.bound_len {
            fd.bound_len = fa.bound_len;
            fd.slack = fa.slack.min(fb.slack);
            fd.flags = fa.flags & fb.flags;
        } else if fa.bound_len != ValueId::NONE && fb.u_hi == 0 {
            set_provenance(&mut fd, fa.bound_len, fa.slack as u32, false);
        } else if fb.bound_len != ValueId::NONE && fa.u_hi == 0 {
            set_provenance(&mut fd, fb.bound_len, fb.slack as u32, false);
        }
    }
    fact_sync_nonneg(&mut fd, ty);
    set_def_fact(d, ty, &fd, scratch);
}

#[inline(always)]
fn get_fact(v: ValueId, ty: IrType, scratch: &OptScratch) -> ValFact {
    let i = v.0 as usize;
    match scratch.val_kind[i] {
        VK_FACT => scratch.fact_pool[scratch.val_data[i] as usize],
        VK_INT => ValFact::from_const(scratch.val_data[i], ty),
        _ => ValFact::for_type(ty),
    }
}

#[inline(always)]
fn fact_is_nontrivial(f: &ValFact, ty: IrType) -> bool {
    *f != ValFact::for_type(ty)
}

#[inline(never)]
fn set_def_fact(d: usize, ty: IrType, f: &ValFact, scratch: &mut OptScratch) {
    if fact_is_nontrivial(f, ty) {
        let idx = scratch.fact_pool.len() as u64;
        scratch.fact_pool.push(*f);
        scratch.val_kind[d] = VK_FACT;
        scratch.val_data[d] = idx;
    }
}

#[inline(never)]
fn refine_fact(
    v: ValueId,
    old: &ValFact,
    new_f: &ValFact,
    track_scope: bool,
    scratch: &mut OptScratch,
) {
    let i = v.0 as usize;
    let old_k = scratch.val_kind[i];
    if old_k != VK_NONE && old_k != VK_FACT {
        return;
    }
    if *old != *new_f {
        if track_scope {
            scratch.fact_undo.push((v, old_k, scratch.val_data[i]));
        }
        let idx = scratch.fact_pool.len() as u64;
        scratch.fact_pool.push(*new_f);
        scratch.val_kind[i] = VK_FACT;
        scratch.val_data[i] = idx;
    }
}

#[inline(never)]
fn transfer_binop_fact(
    inst: &mut Inst,
    ii: usize,
    has_meta: bool,
    func: &mut IrFunc,
    scratch: &mut OptScratch,
) {
    let (a, b) = match inst.op {
        Op::Add(x, y)
        | Op::Sub(x, y)
        | Op::Mul(x, y)
        | Op::And(x, y)
        | Op::Or(x, y)
        | Op::Shl(x, y)
        | Op::LShr(x, y)
        | Op::URem(x, y)
        | Op::SAddTrap(x, y)
        | Op::UAddTrap(x, y)
        | Op::SSubTrap(x, y)
        | Op::USubTrap(x, y)
        | Op::SMulTrap(x, y)
        | Op::UMulTrap(x, y) => (x, y),
        _ => return,
    };
    let d = inst.dst.0 as usize;
    let ty = inst.ty;
    let (ak, bk) = (scratch.val_kind[a.0 as usize], scratch.val_kind[b.0 as usize]);
    let (av, bv) = (scratch.val_data[a.0 as usize], scratch.val_data[b.0 as usize]);
    let fa = get_fact(a, func.val_ty(a), scratch);
    let fb = get_fact(b, func.val_ty(b), scratch);
    let m = ty_mask(ty);
    let untrapped = match inst.op {
        Op::SAddTrap(..) => {
            let ok = (bk == VK_INT && bv == 1 && (fa.flags & PROV_LT_ANY_S) != 0)
                || (ak == VK_INT && av == 1 && (fb.flags & PROV_LT_ANY_S) != 0)
                || signed_ty_bounds(ty).is_some_and(|(lo, hi)| {
                    (fa.s_lo as i128) + (fb.s_lo as i128) >= lo
                        && (fa.s_hi as i128) + (fb.s_hi as i128) <= hi
                });
            ok.then_some(Op::Add(a, b))
        }
        Op::UAddTrap(..) => {
            let ok = (bk == VK_INT && bv == 1 && (fa.flags & PROV_LT_ANY_U) != 0)
                || (ak == VK_INT && av == 1 && (fb.flags & PROV_LT_ANY_U) != 0)
                || (ak == VK_FACT && bound_proves_uadd_safe(a, b, func, scratch))
                || (bk == VK_FACT && bound_proves_uadd_safe(b, a, func, scratch))
                || (fa.u_hi as u128) + (fb.u_hi as u128) <= m as u128;
            ok.then_some(Op::Add(a, b))
        }
        Op::SSubTrap(..) => signed_ty_bounds(ty)
            .is_some_and(|(lo, hi)| {
                (fa.s_lo as i128) - (fb.s_hi as i128) >= lo
                    && (fa.s_hi as i128) - (fb.s_lo as i128) <= hi
            })
            .then_some(Op::Sub(a, b)),
        Op::USubTrap(..) => {
            (fa.u_lo >= fb.u_hi || proves_ult(b, a, true, func, scratch))
                .then_some(Op::Sub(a, b))
        }
        Op::SMulTrap(..) => signed_ty_bounds(ty)
            .is_some_and(|(lo, hi)| {
                let (a0, a1) = (fa.s_lo as i128, fa.s_hi as i128);
                let (b0, b1) = (fb.s_lo as i128, fb.s_hi as i128);
                let (p0, p1, p2, p3) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
                p0.min(p1).min(p2).min(p3) >= lo && p0.max(p1).max(p2).max(p3) <= hi
            })
            .then_some(Op::Mul(a, b)),
        Op::UMulTrap(..) => (fa.u_hi as u128)
            .checked_mul(fb.u_hi as u128)
            .is_some_and(|pmax| pmax <= m as u128)
            .then_some(Op::Mul(a, b)),
        _ => None,
    };
    let was_usub_trap = matches!(inst.op, Op::USubTrap(..));
    if let Some(new_op) = untrapped {
        inst.op = new_op;
        if has_meta && func.inst_meta[ii].1 == OriginTag::OverflowTrap {
            func.inst_meta[ii].1 = OriginTag::UserWork;
        }
    }
    let mut fd = ValFact::for_type(ty);
    match inst.op {
        Op::Add(..) | Op::UAddTrap(..) | Op::SAddTrap(..) => {
            if (fa.u_hi as u128) + (fb.u_hi as u128) <= m as u128 {
                fd.u_lo = fa.u_lo + fb.u_lo;
                fd.u_hi = fa.u_hi + fb.u_hi;
            }
            if let Some((lo, hi)) = signed_ty_bounds(ty)
                && (fa.s_lo as i128) + (fb.s_lo as i128) >= lo
                && (fa.s_hi as i128) + (fb.s_hi as i128) <= hi
            {
                fd.s_lo = fa.s_lo + fb.s_lo;
                fd.s_hi = fa.s_hi + fb.s_hi;
            }
            let tz = (!fa.known_zeros).trailing_zeros().min((!fb.known_zeros).trailing_zeros());
            if tz > 0 {
                fd.known_zeros |= if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
            }
            if bk == VK_INT {
                if fa.bound_len != ValueId::NONE && bv <= fa.slack as u64 {
                    set_provenance(
                        &mut fd,
                        fa.bound_len,
                        (fa.slack as u32) - bv as u32,
                        (fa.flags & PROV_STRICT) != 0,
                    );
                }
                if fa.bound_len2 != ValueId::NONE && bv <= fa.slack2 as u64 {
                    set_provenance(
                        &mut fd,
                        fa.bound_len2,
                        (fa.slack2 as u32) - bv as u32,
                        (fa.flags2 & PROV_STRICT) != 0,
                    );
                }
            }
            if ak != VK_INT
                && bk != VK_INT
                && (ak == VK_FACT || bk == VK_FACT)
                && let Some((lo_v, hi_v)) = match_midpoint(inst.op, func, scratch)
                && proves_ult(lo_v, hi_v, false, func, scratch)
            {
                let fl = get_fact(lo_v, func.val_ty(lo_v), scratch);
                let fh = get_fact(hi_v, func.val_ty(hi_v), scratch);
                fd.u_lo = fd.u_lo.max(fl.u_lo);
                fd.u_hi = fd.u_hi.min(fh.u_hi.saturating_sub(1));
                set_provenance(&mut fd, hi_v, 0, true);
            }
        }
        Op::Sub(..) | Op::USubTrap(..) | Op::SSubTrap(..) => {
            if fa.u_lo >= fb.u_hi {
                fd.u_lo = fa.u_lo - fb.u_hi;
                fd.u_hi = fa.u_hi - fb.u_lo;
            }
            if let Some((lo, hi)) = signed_ty_bounds(ty)
                && (fa.s_lo as i128) - (fb.s_hi as i128) >= lo
                && (fa.s_hi as i128) - (fb.s_lo as i128) <= hi
            {
                fd.s_lo = fa.s_lo - fb.s_hi;
                fd.s_hi = fa.s_hi - fb.s_lo;
            }
            if bk == VK_INT {
                let bv_m = bv & m;
                if bv_m <= u32::MAX as u64 && (was_usub_trap || fa.u_lo >= bv_m) {
                    set_provenance(&mut fd, a, bv_m as u32, false);
                }
            }
        }
        Op::Mul(..) | Op::UMulTrap(..) | Op::SMulTrap(..) => {
            if let Some(pmax) = (fa.u_hi as u128).checked_mul(fb.u_hi as u128)
                && pmax <= m as u128
            {
                fd.u_lo = fa.u_lo.saturating_mul(fb.u_lo);
                fd.u_hi = pmax as u64;
            }
            let tz = (!fa.known_zeros)
                .trailing_zeros()
                .saturating_add((!fb.known_zeros).trailing_zeros());
            if tz > 0 {
                fd.known_zeros |= if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
            }
        }
        Op::And(..) => {
            let kz = fa.known_zeros | fb.known_zeros;
            fd.u_hi = fa.u_hi.min(fb.u_hi).min(!kz & m);
            fd.known_zeros = kz;
        }
        Op::Or(..) => {
            let kz = fa.known_zeros & fb.known_zeros;
            fd.known_zeros = kz;
            fd.u_hi = (!kz) & m;
        }
        Op::LShr(..) if bk == VK_INT && bv < ty_bits(ty) => {
            let sh = bv as u32;
            fd.u_lo = fa.u_lo >> sh;
            fd.u_hi = (fa.u_hi & m) >> sh;
            fd.known_zeros = (fa.known_zeros >> sh) | !(m >> sh);
        }
        Op::Shl(..) if bk == VK_INT && bv < ty_bits(ty) => {
            let sh = bv as u32;
            let low_z = if sh == 0 { 0 } else { (1u64 << sh) - 1 };
            fd.known_zeros = ((fa.known_zeros << sh) | low_z) | !m;
            if ((fa.u_hi as u128) << sh) <= m as u128 {
                fd.u_lo = fa.u_lo << sh;
                fd.u_hi = fa.u_hi << sh;
            }
        }
        Op::URem(..) if bk == VK_INT && (bv & m) > 0 => {
            fd.u_hi = fa.u_hi.min((bv & m) - 1);
        }
        _ => {}
    }
    fact_sync_nonneg(&mut fd, ty);
    set_def_fact(d, ty, &fd, scratch);
}

#[inline(always)]
fn set_provenance(f: &mut ValFact, len: ValueId, slack: u32, strict: bool) {
    let slack16 = slack.min(u16::MAX as u32) as u16;
    let new_flag = if strict { PROV_STRICT } else { 0 };
    let new_str = (slack16 as u32) + u32::from(strict);
    if f.bound_len == ValueId::NONE {
        f.bound_len = len;
        f.slack = slack16;
        f.flags = (f.flags & !PROV_STRICT) | new_flag;
    } else if f.bound_len == len {
        let old_str = (f.slack as u32) + u32::from((f.flags & PROV_STRICT) != 0);
        if new_str > old_str {
            f.slack = slack16;
            f.flags = (f.flags & !PROV_STRICT) | new_flag;
        }
    } else if f.bound_len2 == ValueId::NONE {
        f.bound_len2 = len;
        f.slack2 = slack16;
        f.flags2 = new_flag;
    } else if f.bound_len2 == len {
        let old_str = (f.slack2 as u32) + u32::from((f.flags2 & PROV_STRICT) != 0);
        if new_str > old_str {
            f.slack2 = slack16;
            f.flags2 = new_flag;
        }
    } else {
        // Keep slot 0 (outer/contract bound) intact; replace slot 1 with newer local bound.
        f.bound_len2 = len;
        f.slack2 = slack16;
        f.flags2 = new_flag;
    }
    if strict {
        f.flags |= PROV_LT_ANY_U;
    }
}

/// Recognizes `lo + ((hi - lo) >> 1)` (or `+%` / `-%` variants) and returns `(lo, hi)`.
#[inline]
fn match_midpoint(op: Op, func: &IrFunc, scratch: &OptScratch) -> Option<(ValueId, ValueId)> {
    let (a, b) = match op {
        Op::Add(x, y) | Op::UAddTrap(x, y) => (x, y),
        _ => return None,
    };
    for (lo, half) in [(a, b), (b, a)] {
        let Some(hinst) = get_def_inst(half, &func.val_def, &func.insts, &scratch.hoist_insts)
        else {
            continue;
        };
        let Op::LShr(diff, sh) = hinst.op else {
            continue;
        };
        let is_one = if scratch.val_kind[sh.0 as usize] == VK_INT {
            scratch.val_data[sh.0 as usize] == 1
        } else {
            matches!(
                get_def_inst(sh, &func.val_def, &func.insts, &scratch.hoist_insts),
                Some(si) if matches!(si.op, Op::ConstInt(1))
            )
        };
        if !is_one {
            continue;
        }
        let Some(dinst) = get_def_inst(diff, &func.val_def, &func.insts, &scratch.hoist_insts)
        else {
            continue;
        };
        if let Op::Sub(hi, lo2) | Op::USubTrap(hi, lo2) = dinst.op
            && lo2 == lo
        {
            return Some((lo, hi));
        }
    }
    None
}

#[inline(never)]
fn proves_ult_slow(
    a: ValueId,
    b: ValueId,
    allow_eq: bool,
    func: &IrFunc,
    scratch: &OptScratch,
) -> bool {
    let bk = scratch.val_kind[b.0 as usize];
    let b_lo = if bk == VK_INT {
        scratch.val_data[b.0 as usize] & ty_mask(func.value_types[b.0 as usize])
    } else if bk == VK_FACT {
        scratch.fact_pool[scratch.val_data[b.0 as usize] as usize].u_lo
    } else {
        0
    };
    let mut stack = [(a, false); 8];
    let mut slen = 1usize;
    let mut steps = 0usize;
    while slen > 0 && steps < 12 {
        slen -= 1;
        steps += 1;
        let (cur, strict) = stack[slen];
        if cur == b {
            if allow_eq || strict {
                return true;
            }
            continue;
        }
        let ck = scratch.val_kind[cur.0 as usize];
        if ck == VK_FACT {
            let fc = &scratch.fact_pool[scratch.val_data[cur.0 as usize] as usize];
            if allow_eq || strict {
                if fc.u_hi <= b_lo {
                    return true;
                }
            } else if fc.u_hi < b_lo {
                return true;
            }
            if fc.bound_len != ValueId::NONE && slen < stack.len() {
                let next_strict = strict || (fc.flags & PROV_STRICT) != 0 || fc.slack > 0;
                stack[slen] = (fc.bound_len, next_strict);
                slen += 1;
            }
            if fc.bound_len2 != ValueId::NONE && slen < stack.len() {
                let next_strict = strict || (fc.flags2 & PROV_STRICT) != 0 || fc.slack2 > 0;
                stack[slen] = (fc.bound_len2, next_strict);
                slen += 1;
            }
        } else {
            let m = ty_mask(func.value_types[cur.0 as usize]);
            let c_hi = if ck == VK_INT { scratch.val_data[cur.0 as usize] & m } else { m };
            if allow_eq || strict {
                if c_hi <= b_lo {
                    return true;
                }
            } else if c_hi < b_lo {
                return true;
            }
        }
        // Peel `Op::Trunc(src)` on demand (`Trunc(src) <= src`) without pooling every `Trunc`.
        if slen < stack.len()
            && let Some(di) = get_def_inst(cur, &func.val_def, &func.insts, &scratch.hoist_insts)
            && let Op::Trunc(src) = di.op
        {
            stack[slen] = (src, strict);
            slen += 1;
        }
    }
    false
}

#[inline(always)]
fn proves_ult(
    a: ValueId,
    b: ValueId,
    allow_eq: bool,
    func: &IrFunc,
    scratch: &OptScratch,
) -> bool {
    if a == b {
        return allow_eq;
    }
    let ak = scratch.val_kind[a.0 as usize];
    let bk = scratch.val_kind[b.0 as usize];
    if (ak | bk) == 0 {
        return false;
    }
    if ak == VK_FACT {
        return proves_ult_slow(a, b, allow_eq, func, scratch);
    }
    let m_a = ty_mask(func.value_types[a.0 as usize]);
    let a_hi = if ak == VK_INT { scratch.val_data[a.0 as usize] & m_a } else { m_a };
    let b_lo = if bk == VK_INT {
        scratch.val_data[b.0 as usize] & ty_mask(func.value_types[b.0 as usize])
    } else if bk == VK_FACT {
        scratch.fact_pool[scratch.val_data[b.0 as usize] as usize].u_lo
    } else {
        0
    };
    if if allow_eq { a_hi <= b_lo } else { a_hi < b_lo } {
        return true;
    }
    if !func.value_types[a.0 as usize].is_64()
        && let Some(di) = get_def_inst(a, &func.val_def, &func.insts, &scratch.hoist_insts)
        && let Op::Trunc(src) = di.op
    {
        return proves_ult_slow(src, b, allow_eq, func, scratch);
    }
    false
}

#[inline(never)]
fn proves_ule_plus_one(
    idx: ValueId,
    len: ValueId,
    func: &IrFunc,
    scratch: &OptScratch,
) -> bool {
    if let Some(di) = get_def_inst(idx, &func.val_def, &func.insts, &scratch.hoist_insts) {
        let (inner, ext_kind) = match di.op {
            Op::SExt(s) => (
                get_def_inst(s, &func.val_def, &func.insts, &scratch.hoist_insts),
                1u8,
            ),
            Op::ZExt(s) => (
                get_def_inst(s, &func.val_def, &func.insts, &scratch.hoist_insts),
                2u8,
            ),
            _ => (Some(di), 0u8),
        };
        if let Some(add_i) = inner
            && let Op::Add(aa, ab) | Op::SAddTrap(aa, ab) | Op::UAddTrap(aa, ab) = add_i.op
        {
            let base = if scratch.val_kind[ab.0 as usize] == VK_INT
                && scratch.val_data[ab.0 as usize] == 1
            {
                aa
            } else if scratch.val_kind[aa.0 as usize] == VK_INT
                && scratch.val_data[aa.0 as usize] == 1
            {
                ab
            } else {
                ValueId::NONE
            };
            if base != ValueId::NONE {
                let no_wrap = match ext_kind {
                    0 => true,
                    1 => {
                        matches!(add_i.op, Op::SAddTrap(..))
                            && get_fact(base, func.val_ty(base), scratch).s_lo >= 0
                    }
                    _ => matches!(add_i.op, Op::UAddTrap(..)),
                };
                if no_wrap && proves_ult(base, len, false, func, scratch) {
                    return true;
                }
            }
        }
    }
    if let Some(ldi) = get_def_inst(len, &func.val_def, &func.insts, &scratch.hoist_insts) {
        let (inner, len_ext) = match ldi.op {
            Op::SExt(s) => (
                get_def_inst(s, &func.val_def, &func.insts, &scratch.hoist_insts),
                1u8,
            ),
            Op::ZExt(s) => (
                get_def_inst(s, &func.val_def, &func.insts, &scratch.hoist_insts),
                2u8,
            ),
            _ => (Some(ldi), 0u8),
        };
        if let Some(ai) = inner
            && let Op::Add(aa, ab) | Op::SAddTrap(aa, ab) | Op::UAddTrap(aa, ab) = ai.op
        {
            let base = if scratch.val_kind[ab.0 as usize] == VK_INT
                && scratch.val_data[ab.0 as usize] == 1
            {
                aa
            } else if scratch.val_kind[aa.0 as usize] == VK_INT
                && scratch.val_data[aa.0 as usize] == 1
            {
                ab
            } else {
                ValueId::NONE
            };
            if base != ValueId::NONE && scratch.val_kind[base.0 as usize] == VK_FACT {
                let fb = &scratch.fact_pool[scratch.val_data[base.0 as usize] as usize];
                let idx_matches = match len_ext {
                    0 => idx == base && (fb.flags & PROV_LT_ANY_U) != 0,
                    1 => {
                        fb.s_lo >= 0
                            && (fb.flags & PROV_LT_ANY_S) != 0
                            && matches!(
                                get_def_inst(idx, &func.val_def, &func.insts, &scratch.hoist_insts),
                                Some(di) if matches!(di.op, Op::SExt(s) if s == base)
                            )
                    }
                    _ => {
                        (fb.flags & PROV_LT_ANY_U) != 0
                            && matches!(
                                get_def_inst(idx, &func.val_def, &func.insts, &scratch.hoist_insts),
                                Some(di) if matches!(di.op, Op::ZExt(s) if s == base)
                            )
                    }
                };
                if idx_matches {
                    return true;
                }
            }
        }
    }
    false
}

#[inline(never)]
fn bound_proves_uadd_safe(
    iv_v: ValueId,
    base_v: ValueId,
    func: &IrFunc,
    scratch: &OptScratch,
) -> bool {
    if scratch.val_kind[iv_v.0 as usize] != VK_FACT {
        return false;
    }
    let fi = &scratch.fact_pool[scratch.val_data[iv_v.0 as usize] as usize];
    let mut stack = [ValueId::NONE; 8];
    let mut slen = 0usize;
    if fi.bound_len != ValueId::NONE {
        stack[slen] = fi.bound_len;
        slen += 1;
    }
    if fi.bound_len2 != ValueId::NONE {
        stack[slen] = fi.bound_len2;
        slen += 1;
    }
    let mut steps = 0usize;
    while slen > 0 && steps < 12 {
        slen -= 1;
        steps += 1;
        let cur = stack[slen];
        if let Some(di) = get_def_inst(cur, &func.val_def, &func.insts, &scratch.hoist_insts) {
            match di.op {
                Op::USubTrap(_, sb) if sb == base_v => return true,
                Op::Sub(tot, sb)
                    if sb == base_v && proves_ult(sb, tot, true, func, scratch) =>
                {
                    return true;
                }
                _ => {}
            }
        }
        if scratch.val_kind[cur.0 as usize] == VK_FACT {
            let fc = &scratch.fact_pool[scratch.val_data[cur.0 as usize] as usize];
            if fc.bound_len != ValueId::NONE && slen < stack.len() {
                stack[slen] = fc.bound_len;
                slen += 1;
            }
            if fc.bound_len2 != ValueId::NONE && slen < stack.len() {
                stack[slen] = fc.bound_len2;
                slen += 1;
            }
        }
    }
    false
}

#[inline(never)]
fn narrow_value_ult(
    v: ValueId,
    len: ValueId,
    slack: u32,
    strict: bool,
    from_bounds: bool,
    track_scope: bool,
    func: &IrFunc,
    scratch: &mut OptScratch,
) {
    let vk = scratch.val_kind[v.0 as usize];
    if vk != VK_NONE && vk != VK_FACT {
        return;
    }
    let ty_v = func.val_ty(v);
    let ty_len = func.val_ty(len);
    let lk = scratch.val_kind[len.0 as usize];
    let (fl_u_hi, fl_bound, fl_slack, fl_flags) = if lk == VK_FACT {
        let f = &scratch.fact_pool[scratch.val_data[len.0 as usize] as usize];
        (f.u_hi, f.bound_len, f.slack, f.flags)
    } else if lk == VK_INT {
        (scratch.val_data[len.0 as usize] & ty_mask(ty_len), ValueId::NONE, 0u16, 0u8)
    } else {
        (ty_mask(ty_len), ValueId::NONE, 0u16, 0u8)
    };
    let max_u = if strict {
        fl_u_hi.saturating_sub(1 + slack as u64)
    } else {
        fl_u_hi.saturating_sub(slack as u64)
    };
    let old = get_fact(v, ty_v, scratch);
    let mut f = old;
    f.u_hi = f.u_hi.min(max_u);
    set_provenance(&mut f, len, slack, strict);
    if fl_bound != ValueId::NONE && fl_slack > 0 {
        let chained_strict = strict || (fl_flags & PROV_STRICT) != 0;
        set_provenance(&mut f, fl_bound, slack.saturating_add(fl_slack as u32), chained_strict);
    }
    fact_sync_nonneg(&mut f, ty_v);
    refine_fact(v, &old, &f, track_scope, scratch);

    if let Some(di) = get_def_inst(v, &func.val_def, &func.insts, &scratch.hoist_insts) {
        match di.op {
            Op::SExt(src) if func.val_ty(src).is_int() => {
                // In bounds checks (`from_bounds`), `len` is always `<= isize::MAX`, so
                // `SExt(src) <u len` implies `src >= 0`. Outside bounds checks, require
                // `max_u <= signed_ty_max_u(ty_v)`.
                if from_bounds || max_u <= signed_ty_max_u(ty_v) {
                    let ty_s = func.val_ty(src);
                    let old_s = get_fact(src, ty_s, scratch);
                    let mut fs = old_s;
                    let prev_lt_u = fs.flags & PROV_LT_ANY_U;
                    fs.s_lo = fs.s_lo.max(0);
                    fs.u_hi = fs.u_hi.min(max_u.min(ty_mask(ty_s)));
                    set_provenance(&mut fs, len, slack, strict);
                    // Only allow `PROV_LT_ANY_U` on narrower `ty_s` if `len` cannot exceed `ty_mask(ty_s)`.
                    if fl_u_hi > ty_mask(ty_s) && max_u >= ty_mask(ty_s) {
                        fs.flags = (fs.flags & !PROV_LT_ANY_U) | prev_lt_u;
                    }
                    fact_sync_nonneg(&mut fs, ty_s);
                    refine_fact(src, &old_s, &fs, track_scope, scratch);
                }
            }
            Op::ZExt(src) if func.val_ty(src).is_int() => {
                let ty_s = func.val_ty(src);
                let old_s = get_fact(src, ty_s, scratch);
                let mut fs = old_s;
                let prev_lt_u = fs.flags & PROV_LT_ANY_U;
                fs.u_hi = fs.u_hi.min(max_u.min(ty_mask(ty_s)));
                set_provenance(&mut fs, len, slack, strict);
                if fl_u_hi > ty_mask(ty_s) && max_u >= ty_mask(ty_s) {
                    fs.flags = (fs.flags & !PROV_LT_ANY_U) | prev_lt_u;
                }
                fact_sync_nonneg(&mut fs, ty_s);
                refine_fact(src, &old_s, &fs, track_scope, scratch);
            }
            Op::UAddTrap(aa, ab) | Op::SAddTrap(aa, ab) | Op::Add(aa, ab) => {
                let is_signed_add = matches!(di.op, Op::SAddTrap(..));
                let is_plain_add = matches!(di.op, Op::Add(..));
                for (base, k_val) in [(aa, ab), (ab, aa)] {
                    if scratch.val_kind[k_val.0 as usize] == VK_INT {
                        let kv = scratch.val_data[k_val.0 as usize] & ty_mask(func.val_ty(k_val));
                        if kv <= u32::MAX as u64 {
                            let ty_b = func.val_ty(base);
                            let old_b = get_fact(base, ty_b, scratch);
                            let mut fb = old_b;
                            if is_signed_add && (fb.s_lo < 0 || kv > signed_ty_max_u(ty_v)) {
                                break;
                            }
                            if is_plain_add
                                && !((kv == 1 && (fb.flags & PROV_LT_ANY_U) != 0)
                                    || (fb.u_hi as u128) + (kv as u128) <= ty_mask(ty_v) as u128)
                            {
                                break;
                            }
                            let k = kv as u32;
                            let total_slack = slack.saturating_add(k);
                            let bmax = if strict {
                                fl_u_hi.saturating_sub(1 + total_slack as u64)
                            } else {
                                fl_u_hi.saturating_sub(total_slack as u64)
                            };
                            fb.u_hi = fb.u_hi.min(bmax);
                            set_provenance(&mut fb, len, total_slack, strict);
                            fact_sync_nonneg(&mut fb, ty_b);
                            refine_fact(base, &old_b, &fb, track_scope, scratch);
                            break;
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

#[inline(never)]
fn narrow_cmp_edge(
    cc: ICmpCond,
    lhs: ValueId,
    rhs: ValueId,
    from_bounds: bool,
    track_scope: bool,
    func: &IrFunc,
    scratch: &mut OptScratch,
) {
    let (cc, a, b) = match cc {
        ICmpCond::Ugt => (ICmpCond::Ult, rhs, lhs),
        ICmpCond::Uge => (ICmpCond::Ule, rhs, lhs),
        ICmpCond::Sgt => (ICmpCond::Slt, rhs, lhs),
        ICmpCond::Sge => (ICmpCond::Sle, rhs, lhs),
        _ => (cc, lhs, rhs),
    };
    let (ty_a, ty_b) = (func.val_ty(a), func.val_ty(b));
    if !ty_a.is_int() || !ty_b.is_int() {
        return;
    }
    match cc {
        ICmpCond::Ult | ICmpCond::Ule => {
            let strict = cc == ICmpCond::Ult;
            narrow_value_ult(a, b, 0, strict, from_bounds, track_scope, func, scratch);
            let bk = scratch.val_kind[b.0 as usize];
            if bk == VK_NONE || bk == VK_FACT {
                let ak = scratch.val_kind[a.0 as usize];
                let a_lo = if ak == VK_INT {
                    scratch.val_data[a.0 as usize] & ty_mask(ty_a)
                } else if ak == VK_FACT {
                    scratch.fact_pool[scratch.val_data[a.0 as usize] as usize].u_lo
                } else {
                    0
                };
                let b_min_lo = if strict { a_lo.saturating_add(1) } else { a_lo };
                if b_min_lo > 0
                    && (bk != VK_FACT
                        || b_min_lo > scratch.fact_pool[scratch.val_data[b.0 as usize] as usize].u_lo)
                {
                    let old_b = get_fact(b, ty_b, scratch);
                    if b_min_lo > old_b.u_lo {
                        let mut fb = old_b;
                        fb.u_lo = b_min_lo;
                        fact_sync_nonneg(&mut fb, ty_b);
                        refine_fact(b, &old_b, &fb, track_scope, scratch);
                    }
                }
            }
        }
        ICmpCond::Slt => {
            let ak = scratch.val_kind[a.0 as usize];
            let bk = scratch.val_kind[b.0 as usize];
            let old_a = get_fact(a, ty_a, scratch);
            let fb_old = get_fact(b, ty_b, scratch);
            let mut a_s_lo = old_a.s_lo;
            if ak == VK_NONE || ak == VK_FACT {
                let mut fa = old_a;
                fa.s_hi = fa.s_hi.min(fb_old.s_hi.saturating_sub(1));
                fa.flags |= PROV_LT_ANY_S;
                if fa.s_lo >= 0 {
                    let max_u = if fb_old.s_hi >= 0 {
                        (fb_old.s_hi as u64).saturating_sub(1)
                    } else {
                        0
                    };
                    fa.u_hi = fa.u_hi.min(max_u);
                    set_provenance(&mut fa, b, 0, true);
                }
                fact_sync_nonneg(&mut fa, ty_a);
                a_s_lo = fa.s_lo;
                refine_fact(a, &old_a, &fa, track_scope, scratch);
            }
            if bk == VK_NONE || bk == VK_FACT {
                let new_b_lo = a_s_lo.saturating_add(1);
                if new_b_lo > fb_old.s_lo {
                    let mut fb = fb_old;
                    fb.s_lo = new_b_lo;
                    fact_sync_nonneg(&mut fb, ty_b);
                    refine_fact(b, &fb_old, &fb, track_scope, scratch);
                }
            }
        }
        ICmpCond::Sle => {
            let ak = scratch.val_kind[a.0 as usize];
            let bk = scratch.val_kind[b.0 as usize];
            let old_a = get_fact(a, ty_a, scratch);
            let fb_old = get_fact(b, ty_b, scratch);
            let mut a_s_lo = old_a.s_lo;
            if ak == VK_NONE || ak == VK_FACT {
                let mut fa = old_a;
                fa.s_hi = fa.s_hi.min(fb_old.s_hi);
                if fa.s_lo >= 0 && fb_old.s_hi >= 0 {
                    fa.u_hi = fa.u_hi.min(fb_old.s_hi as u64);
                    set_provenance(&mut fa, b, 0, false);
                }
                fact_sync_nonneg(&mut fa, ty_a);
                a_s_lo = fa.s_lo;
                refine_fact(a, &old_a, &fa, track_scope, scratch);
            }
            if (bk == VK_NONE || bk == VK_FACT) && a_s_lo > fb_old.s_lo {
                let mut fb = fb_old;
                fb.s_lo = a_s_lo;
                fact_sync_nonneg(&mut fb, ty_b);
                refine_fact(b, &fb_old, &fb, track_scope, scratch);
            }
        }
        ICmpCond::Eq => {
            let (ak, bk) = (scratch.val_kind[a.0 as usize], scratch.val_kind[b.0 as usize]);
            if ak == VK_NONE && bk == VK_NONE {
                return;
            }
            let old_a = get_fact(a, ty_a, scratch);
            let old_b = get_fact(b, ty_b, scratch);
            let mut fa = old_a;
            let mut fb = old_b;
            let u_lo = fa.u_lo.max(fb.u_lo);
            let u_hi = fa.u_hi.min(fb.u_hi);
            let s_lo = fa.s_lo.max(fb.s_lo);
            let s_hi = fa.s_hi.min(fb.s_hi);
            let kz = fa.known_zeros | fb.known_zeros;
            fa.u_lo = u_lo; fa.u_hi = u_hi; fa.s_lo = s_lo; fa.s_hi = s_hi; fa.known_zeros = kz;
            fb.u_lo = u_lo; fb.u_hi = u_hi; fb.s_lo = s_lo; fb.s_hi = s_hi; fb.known_zeros = kz;
            if fa.bound_len == ValueId::NONE && fb.bound_len != ValueId::NONE {
                fa.bound_len = fb.bound_len; fa.slack = fb.slack; fa.flags |= fb.flags;
            } else if fb.bound_len == ValueId::NONE && fa.bound_len != ValueId::NONE {
                fb.bound_len = fa.bound_len; fb.slack = fa.slack; fb.flags |= fa.flags;
            }
            fact_sync_nonneg(&mut fa, ty_a);
            fact_sync_nonneg(&mut fb, ty_b);
            refine_fact(a, &old_a, &fa, track_scope, scratch);
            refine_fact(b, &old_b, &fb, track_scope, scratch);
        }
        ICmpCond::Ne => {
            if scratch.val_kind[b.0 as usize] == VK_INT
                && (scratch.val_data[b.0 as usize] & ty_mask(ty_b)) == 0
            {
                let old_a = get_fact(a, ty_a, scratch);
                let mut na = old_a;
                na.u_lo = na.u_lo.max(1);
                if na.s_lo == 0 {
                    na.s_lo = 1;
                }
                refine_fact(a, &old_a, &na, track_scope, scratch);
            } else if scratch.val_kind[a.0 as usize] == VK_INT
                && (scratch.val_data[a.0 as usize] & ty_mask(ty_a)) == 0
            {
                let old_b = get_fact(b, ty_b, scratch);
                let mut nb = old_b;
                nb.u_lo = nb.u_lo.max(1);
                if nb.s_lo == 0 {
                    nb.s_lo = 1;
                }
                refine_fact(b, &old_b, &nb, track_scope, scratch);
            }
        }
        _ => {}
    }
}

#[inline(always)]
fn get_def_inst(v: ValueId, val_def: &[u32], insts: &[Inst], hoist: &[Inst]) -> Option<Inst> {
    let idx = val_def[v.0 as usize];
    if idx == u32::MAX {
        None
    } else if (idx & HOIST_DEF_BIT) != 0 {
        Some(hoist[(idx & !HOIST_DEF_BIT) as usize])
    } else {
        Some(insts[idx as usize])
    }
}

#[inline]
fn fold_const_int_bin(op: Op, ty: IrType, av: u64, bv: u64) -> Option<u64> {
    let m = ty_mask(ty);
    let (av, bv) = (av & m, bv & m);
    let (sa, sb) = (av as i64, bv as i64);
    let res = match op {
        Op::Add(..) => Some(av.wrapping_add(bv)),
        Op::Sub(..) => Some(av.wrapping_sub(bv)),
        Op::Mul(..) => Some(av.wrapping_mul(bv)),
        Op::And(..) => Some(av & bv),
        Op::Or(..) => Some(av | bv),
        Op::Xor(..) => Some(av ^ bv),
        Op::Shl(..) if bv < ty_bits(ty) => {
            let s = bv as u32;
            Some(match ty {
                IrType::I8 => ((av as u8) << s) as u64,
                IrType::I16 => ((av as u16) << s) as u64,
                IrType::I32 => ((av as u32) << s) as u64,
                _ => av << s,
            })
        }
        Op::LShr(..) if bv < ty_bits(ty) => {
            let s = bv as u32;
            Some(match ty {
                IrType::I8 => ((av as u8) >> s) as u64,
                IrType::I16 => ((av as u16) >> s) as u64,
                IrType::I32 => ((av as u32) >> s) as u64,
                _ => av >> s,
            })
        }
        Op::AShr(..) if bv < ty_bits(ty) => {
            let s = bv as u32;
            Some(match ty {
                IrType::I8 => ((sa as i8) >> s) as i64 as u64,
                IrType::I16 => ((sa as i16) >> s) as i64 as u64,
                IrType::I32 => ((sa as i32) >> s) as i64 as u64,
                _ => (sa >> s) as u64,
            })
        }
        Op::SAddTrap(..) => match ty {
            IrType::I8 => (sa as i8).checked_add(sb as i8).map(|v| v as i64 as u64),
            IrType::I16 => (sa as i16).checked_add(sb as i16).map(|v| v as i64 as u64),
            IrType::I32 => (sa as i32).checked_add(sb as i32).map(|v| v as i64 as u64),
            _ => sa.checked_add(sb).map(|v| v as u64),
        },
        Op::UAddTrap(..) => match ty {
            IrType::I8 => (av as u8).checked_add(bv as u8).map(|v| v as u64),
            IrType::I16 => (av as u16).checked_add(bv as u16).map(|v| v as u64),
            IrType::I32 => (av as u32).checked_add(bv as u32).map(|v| v as u64),
            _ => av.checked_add(bv),
        },
        Op::SSubTrap(..) => match ty {
            IrType::I8 => (sa as i8).checked_sub(sb as i8).map(|v| v as i64 as u64),
            IrType::I16 => (sa as i16).checked_sub(sb as i16).map(|v| v as i64 as u64),
            IrType::I32 => (sa as i32).checked_sub(sb as i32).map(|v| v as i64 as u64),
            _ => sa.checked_sub(sb).map(|v| v as u64),
        },
        Op::USubTrap(..) => match ty {
            IrType::I8 => (av as u8).checked_sub(bv as u8).map(|v| v as u64),
            IrType::I16 => (av as u16).checked_sub(bv as u16).map(|v| v as u64),
            IrType::I32 => (av as u32).checked_sub(bv as u32).map(|v| v as u64),
            _ => av.checked_sub(bv),
        },
        Op::SMulTrap(..) => match ty {
            IrType::I8 => (sa as i8).checked_mul(sb as i8).map(|v| v as i64 as u64),
            IrType::I16 => (sa as i16).checked_mul(sb as i16).map(|v| v as i64 as u64),
            IrType::I32 => (sa as i32).checked_mul(sb as i32).map(|v| v as i64 as u64),
            _ => sa.checked_mul(sb).map(|v| v as u64),
        },
        Op::UMulTrap(..) => match ty {
            IrType::I8 => (av as u8).checked_mul(bv as u8).map(|v| v as u64),
            IrType::I16 => (av as u16).checked_mul(bv as u16).map(|v| v as u64),
            IrType::I32 => (av as u32).checked_mul(bv as u32).map(|v| v as u64),
            _ => av.checked_mul(bv),
        },
        Op::SDiv(..) => match ty {
            IrType::I8 => (sa as i8).checked_div(sb as i8).map(|v| v as i64 as u64),
            IrType::I16 => (sa as i16).checked_div(sb as i16).map(|v| v as i64 as u64),
            IrType::I32 => (sa as i32).checked_div(sb as i32).map(|v| v as i64 as u64),
            _ => sa.checked_div(sb).map(|v| v as u64),
        },
        Op::UDiv(..) => match ty {
            IrType::I8 => (av as u8).checked_div(bv as u8).map(|v| v as u64),
            IrType::I16 => (av as u16).checked_div(bv as u16).map(|v| v as u64),
            IrType::I32 => (av as u32).checked_div(bv as u32).map(|v| v as u64),
            _ => av.checked_div(bv),
        },
        Op::SRem(..) => match ty {
            IrType::I8 => (sa as i8).checked_rem(sb as i8).map(|v| v as i64 as u64),
            IrType::I16 => (sa as i16).checked_rem(sb as i16).map(|v| v as i64 as u64),
            IrType::I32 => (sa as i32).checked_rem(sb as i32).map(|v| v as i64 as u64),
            _ => sa.checked_rem(sb).map(|v| v as u64),
        },
        Op::URem(..) => match ty {
            IrType::I8 => (av as u8).checked_rem(bv as u8).map(|v| v as u64),
            IrType::I16 => (av as u16).checked_rem(bv as u16).map(|v| v as u64),
            IrType::I32 => (av as u32).checked_rem(bv as u32).map(|v| v as u64),
            _ => av.checked_rem(bv),
        },
        _ => None,
    }?;
    Some(res & m)
}

#[inline(always)]
fn add_inst_uses(func: &IrFunc, inst: Inst, uc: &mut [u32]) {
    func.for_each_inst_use(inst, |u| uc[u.0 as usize] += 1);
}

#[inline(always)]
fn sub_inst_uses(func: &IrFunc, inst: Inst, uc: &mut [u32]) {
    func.for_each_inst_use(inst, |u| uc[u.0 as usize] = uc[u.0 as usize].saturating_sub(1));
}

#[inline(always)]
fn update_term_uses(term: Term, args: &[ValueId], uc: &mut [u32], inc: bool) {
    let mut touch = |v: ValueId| {
        let i = v.0 as usize;
        uc[i] = if inc { uc[i] + 1 } else { uc[i].saturating_sub(1) };
    };
    match term {
        Term::None | Term::Unreachable => {}
        Term::Br { args: r, .. } | Term::TailCall { args: r, .. } | Term::Ret(r) => {
            for &a in &args[r.as_usize()] {
                touch(a);
            }
        }
        Term::BrIf { cond, then_args, else_args, .. } => {
            touch(cond);
            for &a in &args[then_args.as_usize()] {
                touch(a);
            }
            for &a in &args[else_args.as_usize()] {
                touch(a);
            }
        }
    }
}

#[inline(always)]
fn rewrite_term_uses_id(term: &mut Term, repl: &[ValueId], args_pool: &mut [ValueId]) {
    match term {
        Term::None | Term::Unreachable => {}
        Term::Br { args, .. } | Term::TailCall { args, .. } | Term::Ret(args) => {
            for a in &mut args_pool[args.as_usize()] {
                *a = repl[a.0 as usize];
            }
        }
        Term::BrIf { cond, then_args, else_args, .. } => {
            *cond = repl[cond.0 as usize];
            for a in &mut args_pool[then_args.as_usize()] {
                *a = repl[a.0 as usize];
            }
            for a in &mut args_pool[else_args.as_usize()] {
                *a = repl[a.0 as usize];
            }
        }
    }
}

/// Canonical 128-bit key for pure GVN-eligible ops (excludes cheap-to-remat constants/addrs).
#[inline(always)]
fn gvn_key(inst: Inst) -> Option<(u64, u64)> {
    let ty = inst.ty.to_u8() as u64;
    let ord = |a: ValueId, b: ValueId| -> (u64, u64) {
        if a.0 <= b.0 { (a.0 as u64, b.0 as u64) } else { (b.0 as u64, a.0 as u64) }
    };
    let (tag, a, b) = match inst.op {
        Op::Add(x, y) => { let (p, q) = ord(x, y); (1u64, p, q) }
        Op::Sub(x, y) => (2, x.0 as u64, y.0 as u64),
        Op::Mul(x, y) => { let (p, q) = ord(x, y); (3, p, q) }
        Op::And(x, y) => { let (p, q) = ord(x, y); (4, p, q) }
        Op::Or(x, y) => { let (p, q) = ord(x, y); (5, p, q) }
        Op::Xor(x, y) => { let (p, q) = ord(x, y); (6, p, q) }
        Op::Shl(x, y) => (7, x.0 as u64, y.0 as u64),
        Op::LShr(x, y) => (8, x.0 as u64, y.0 as u64),
        Op::AShr(x, y) => (9, x.0 as u64, y.0 as u64),
        Op::Neg(x) => (10, x.0 as u64, 0),
        Op::Not(x) => (11, x.0 as u64, 0),
        Op::Ctz(x) => (12, x.0 as u64, 0),
        Op::Clz(x) => (13, x.0 as u64, 0),
        Op::Popcnt(x) => (14, x.0 as u64, 0),
        Op::FAdd(x, y) => { let (p, q) = ord(x, y); (15, p, q) }
        Op::FSub(x, y) => (16, x.0 as u64, y.0 as u64),
        Op::FMul(x, y) => { let (p, q) = ord(x, y); (17, p, q) }
        Op::FDiv(x, y) => (18, x.0 as u64, y.0 as u64),
        Op::FNeg(x) => (19, x.0 as u64, 0),
        Op::FAbs(x) => (20, x.0 as u64, 0),
        Op::FMin(x, y) => { let (p, q) = ord(x, y); (21, p, q) }
        Op::FMax(x, y) => { let (p, q) = ord(x, y); (22, p, q) }
        Op::FSqrt(x) => (23, x.0 as u64, 0),
        Op::FFloor(x) => (24, x.0 as u64, 0),
        Op::FCeil(x) => (25, x.0 as u64, 0),
        Op::FRound(x) => (26, x.0 as u64, 0),
        Op::FTrunc(x) => (27, x.0 as u64, 0),
        Op::ICmp(c, x, y) => (28 | ((c as u64) << 8), x.0 as u64, y.0 as u64),
        Op::FCmp(c, x, y) => (29 | ((c as u64) << 8), x.0 as u64, y.0 as u64),
        Op::SExt(x) => (30, x.0 as u64, 0),
        Op::ZExt(x) => (31, x.0 as u64, 0),
        Op::Trunc(x) => (32, x.0 as u64, 0),
        Op::IntToFloat { src, signed } => (33 | ((signed as u64) << 8), src.0 as u64, 0),
        Op::FloatToInt { src, signed } => (34 | ((signed as u64) << 8), src.0 as u64, 0),
        Op::FloatCast(x) => (35, x.0 as u64, 0),
        Op::BitCast(x) => (36, x.0 as u64, 0),
        Op::VSplat(x) => (37, x.0 as u64, 0),
        Op::VAdd(x, y) => { let (p, q) = ord(x, y); (38, p, q) }
        Op::VSub(x, y) => (39, x.0 as u64, y.0 as u64),
        Op::VMul(x, y) => { let (p, q) = ord(x, y); (40, p, q) }
        Op::VDiv(x, y) => (41, x.0 as u64, y.0 as u64),
        Op::VAnd(x, y) => { let (p, q) = ord(x, y); (42, p, q) }
        Op::VOr(x, y) => { let (p, q) = ord(x, y); (43, p, q) }
        Op::VXor(x, y) => { let (p, q) = ord(x, y); (44, p, q) }
        Op::VNot(x) => (45, x.0 as u64, 0),
        Op::VNeg(x) => (46, x.0 as u64, 0),
        Op::VShlImm(x, imm) => (47 | ((imm as u64) << 8), x.0 as u64, 0),
        Op::VLShrImm(x, imm) => (48 | ((imm as u64) << 8), x.0 as u64, 0),
        Op::VAShrImm(x, imm) => (49 | ((imm as u64) << 8), x.0 as u64, 0),
        Op::VSqrt(x) => (50, x.0 as u64, 0),
        Op::VAbs(x) => (51, x.0 as u64, 0),
        Op::VExtractLane { vec, lane } => (52 | ((lane as u64) << 8), vec.0 as u64, 0),
        Op::VCast { val, signed } => (53 | ((signed as u64) << 8), val.0 as u64, 0),
        _ => return None,
    };
    Some((tag | (ty << 24), a | (b << 32)))
}

#[inline(always)]
fn gvn_hash(k0: u64, k1: u64) -> (u16, usize) {
    let h = k0
        .wrapping_mul(0x517cc1b727220a95)
        .wrapping_add(k1.wrapping_mul(0x9e3779b97f4a7c15));
    ((h >> 48) as u16, ((h >> 32) as usize) & GVN_MASK)
}

#[inline(always)]
fn try_convert_tail_call(
    blk: &mut Block,
    last_inst: Inst,
    args_pool: &[ValueId],
    fn_cc: CallConv,
    max_tco_args: u16,
    val_def: &mut [u32],
) -> bool {
    if matches!(
        fn_cc,
        CallConv::Interrupt
            | CallConv::InterruptErrorCode
            | CallConv::Naked
            | CallConv::ExternCSretX8
    ) {
        return false;
    }
    let Op::Call { target_fn, args, call_conv } = last_inst.op else {
        return false;
    };
    let Term::Ret(ret_args) = blk.term else {
        return false;
    };
    let rvals = &args_pool[ret_args.as_usize()];
    let matches_ret = match rvals.len() {
        0 => last_inst.dst == ValueId::NONE,
        1 => last_inst.dst == rvals[0],
        _ => false,
    };
    if matches_ret && call_conv == fn_cc && args.len <= max_tco_args {
        if last_inst.dst != ValueId::NONE {
            val_def[last_inst.dst.0 as usize] = u32::MAX;
        }
        blk.term = Term::TailCall { target_fn, args, call_conv };
        return true;
    }
    false
}

/// Core two-stage optimizer (single non-monomorphized body for L1i cache locality).
fn run_two_stage(func: &mut IrFunc, cfg: &OptConfig, scratch: &mut OptScratch) {
    let do_fold = cfg.const_fold;
    let do_sroa = cfg.sroa;
    let do_cse = cfg.cse;
    let do_licm = cfg.licm;
    let do_dce = cfg.dce;
    let do_tail = cfg.tail_call;
    let do_peep = cfg.peephole;
    let has_meta = !func.inst_meta.is_empty();
    let track_align = (func.ir_flags & IR_FLAG_HAS_ALIGN_QUERY) != 0;

    let nblocks = func.blocks.len();
    let nvals = func.value_types.len();
    let nslots = func.slots.len();

    // 1. Structural setup (fast-path 1-block and 2-block functions).
    let mut has_loops = false;
    if nblocks == 1 {
        scratch.is_acyclic = true;
        scratch.dom.rpo.clear();
        scratch.dom.rpo.push(0);
        scratch.dom.rpo_idx.clear();
        scratch.dom.rpo_idx.push(0);
        scratch.dom.pred_counts.clear();
        scratch.dom.pred_counts.push(0);
    } else {
        compute_dom_tree(func, &mut scratch.dom);
        scratch.is_acyclic = !scratch.dom.has_backedge;
        if do_licm && scratch.dom.has_backedge && nblocks >= 3 {
            scratch.loop_forest.analyze(func);
            scratch.loop_forest_valid = true;
            has_loops = scratch.loop_forest.loops.len() > 1;
        }
    }

    // 2. Initialize compact per-value knowledge (9 B/val, sparse `ValFact` pool).
    let need_val_info = do_fold || do_cse || do_sroa || has_loops;
    if need_val_info {
        scratch.val_kind.clear();
        scratch.val_kind.resize(nvals, VK_NONE);
        if scratch.val_data.len() < nvals {
            scratch.val_data.resize(nvals, 0);
        }
        scratch.fact_pool.clear();
        scratch.repl.clear();
        scratch.repl.reserve(nvals);
        for i in 0..nvals {
            scratch.repl.push(ValueId(i as u32));
        }
    }
    let mut entry_param_mask: u64 = 0;
    let mut entry_params_all_low = true;
    for &pv in &func.block_params[func.blocks[0].params_range()] {
        if pv.0 < 64 {
            entry_param_mask |= 1u64 << pv.0;
        } else {
            entry_params_all_low = false;
        }
    }
    if func.val_def.len() < nvals {
        func.val_def.resize(nvals, u32::MAX);
    }

    // 3. Single-pass slot escape pre-scan (reuses `val_kind`/`val_data`).
    let has_slots = (do_sroa || do_cse || has_loops)
        && nslots > 0
        && (func.ir_flags & IR_FLAG_HAS_SLOTS) != 0;
    let mut any_non_escaping_slot = false;

    if has_slots {
        scratch.slot_state.clear();
        scratch.slot_state.resize(nslots, SLOT_NON_ESCAPING);
        scratch.slot_write_bb.clear();
        scratch.slot_write_bb.resize(nslots, u32::MAX);
        let vk = &mut scratch.val_kind;
        let vd = &mut scratch.val_data;
        let mut any_sa = false;

        for &bi_u32 in &scratch.dom.rpo {
            let b = &func.blocks[bi_u32 as usize];
            for &inst in &func.insts[b.insts_range()] {
                match inst.op {
                    Op::SlotAddr(s) if inst.dst != ValueId::NONE => {
                        let di = inst.dst.0 as usize;
                        vk[di] = VK_SLOT_ADDR;
                        vd[di] = s.0 as u64;
                        any_sa = true;
                    }
                    Op::Nop | Op::ConstInt(_) | Op::ConstFloat(_) | Op::Load { .. } | Op::LoadMeta { .. } => {}
                    Op::Store { ptr, val, .. } if any_sa => {
                        if vk[val.0 as usize] == VK_SLOT_ADDR {
                            scratch.slot_state[vd[val.0 as usize] as usize] = 0;
                        }
                        if vk[ptr.0 as usize] == VK_SLOT_ADDR {
                            let ps = vd[ptr.0 as usize] as usize;
                            if (scratch.slot_state[ps] & SLOT_NON_ESCAPING) != 0 {
                                let wbb = &mut scratch.slot_write_bb[ps];
                                if *wbb == u32::MAX {
                                    *wbb = bi_u32;
                                } else if *wbb != bi_u32 {
                                    *wbb = u32::MAX - 1;
                                }
                            }
                        }
                    }
                    _ if any_sa => {
                        func.for_each_inst_use(inst, |u| {
                            if vk[u.0 as usize] == VK_SLOT_ADDR {
                                scratch.slot_state[vd[u.0 as usize] as usize] = 0;
                            }
                        });
                    }
                    _ => {}
                }
            }
            if any_sa {
                func.for_each_term_use(b.term, |u| {
                    if vk[u.0 as usize] == VK_SLOT_ADDR {
                        scratch.slot_state[vd[u.0 as usize] as usize] = 0;
                    }
                });
            }
        }
        if any_sa {
            for s in 0..nslots {
                if (scratch.slot_state[s] & SLOT_NON_ESCAPING) != 0 {
                    any_non_escaping_slot = true;
                    if scratch.slot_write_bb[s] < nblocks as u32 {
                        scratch.slot_state[s] |= SLOT_SINGLE_WRITE;
                    }
                }
            }
        } else {
            scratch.slot_state.fill(0);
        }
    }

    // 4. Loop pre-scan (ONLY on cyclic functions with `do_licm`).
    if has_loops {
        let nloops = scratch.loop_forest.loops.len();
        scratch.loop_preheader.clear();
        scratch.loop_preheader.resize(nloops, u32::MAX);
        scratch.loop_has_call.clear();
        scratch.loop_has_call.resize(nloops, 0);
        scratch.loop_mem_effects.clear();
        scratch.loop_mem_effects.resize(nloops, 0);
        scratch.loop_hoist_count.clear();
        scratch.loop_hoist_count.resize(nloops, 0);
        scratch.loop_nonneg_iv.clear();
        scratch.loop_nonneg_iv.resize(nloops, ValueId::NONE);
        scratch.loop_iv_align.clear();
        scratch.loop_iv_align.resize(nloops, [(ValueId::NONE, 0); 2]);
        scratch.loop_mono_bound.clear();
        scratch.loop_mono_bound.resize(nloops, (ValueId::NONE, ValueId::NONE));

        scratch.hdr_edge_head.clear();
        scratch.hdr_edge_head.resize(nblocks, u32::MAX);
        scratch.hdr_edges.clear();
        let num_reach = scratch.loop_forest.num_reachable;
        for li in 0..num_reach {
            let bi = scratch.loop_forest.layout[li] as usize;
            let lp = scratch.loop_forest.layout_loop[li] as usize;
            let b = &func.blocks[bi];
            if lp != 0 {
                let mut calls = false;
                let mut mem: u64 = 0;
                let mut non_elem_store = false;
                for &inst in &func.insts[b.insts_range()] {
                    match inst.op {
                        Op::Call { .. } | Op::CallIndirect { .. } => {
                            calls = true;
                            mem |= 1u64 << 63;
                            non_elem_store = true;
                        }
                        Op::CallRuntime { func: rf, .. } => {
                            let is_trap = matches!(
                                rf,
                                crate::runtime::RuntimeFn::TrapBounds
                                    | crate::runtime::RuntimeFn::TrapBoundsAt
                                    | crate::runtime::RuntimeFn::TrapBoundsLoc
                                    | crate::runtime::RuntimeFn::TrapContractLoc
                                    | crate::runtime::RuntimeFn::TrapDivZero
                                    | crate::runtime::RuntimeFn::TrapOverflow
                                    | crate::runtime::RuntimeFn::TrapUtf8
                                    | crate::runtime::RuntimeFn::TrapUtf8Loc
                            );
                            if !is_trap {
                                calls = true;
                                mem |= 1u64 << 63;
                                non_elem_store = true;
                            }
                        }
                        _ if inst.clobbers_mem() => {
                            if has_slots
                                && let Op::Store { ptr, .. } = inst.op
                                && scratch.val_kind[ptr.0 as usize] == VK_SLOT_ADDR
                            {
                                let ps = scratch.val_data[ptr.0 as usize] as usize;
                                if ps < nslots
                                    && (scratch.slot_state[ps] & SLOT_NON_ESCAPING) != 0
                                {
                                    mem |= 1u64 << (ps % 62);
                                    continue;
                                }
                            }
                            mem |= 1u64 << 63;
                            let store_ptr = match inst.op {
                                Op::Store { ptr, .. }
                                | Op::VStore { ptr, .. }
                                | Op::VStreamStore { ptr, .. }
                                | Op::VTruncStore { ptr, .. }
                                | Op::Memcpy { dst: ptr, .. } => Some(ptr),
                                _ => None,
                            };
                            if let Some(mut p) = store_ptr {
                                let mut from_data_load = false;
                                for _ in 0..4 {
                                    let d = func.val_def.get(p.0 as usize).copied().unwrap_or(u32::MAX);
                                    if d == u32::MAX || (d as usize) >= func.insts.len() {
                                        break;
                                    }
                                    let di = func.insts[d as usize];
                                    match di.op {
                                        Op::LoadMeta { ptr: ep, .. }
                                            if di.ty == IrType::Ptr =>
                                        {
                                            from_data_load = if ep.0 < 64 {
                                                (entry_param_mask & (1u64 << ep.0)) != 0
                                            } else if !entry_params_all_low {
                                                func.blocks[0]
                                                    .params_range()
                                                    .any(|pi| func.block_params[pi] == ep)
                                            } else {
                                                false
                                            };
                                            break;
                                        }
                                        Op::Copy(x) => p = x,
                                        Op::Add(a, b) => {
                                            if func.val_ty(a) == IrType::Ptr {
                                                p = a;
                                            } else if func.val_ty(b) == IrType::Ptr {
                                                p = b;
                                            } else {
                                                break;
                                            }
                                        }
                                        _ => break,
                                    }
                                }
                                if !from_data_load {
                                    non_elem_store = true;
                                }
                            } else {
                                non_elem_store = true;
                            }
                        }
                        _ => {}
                    }
                }
                if calls || mem != 0 || non_elem_store {
                    let mut cur = lp;
                    while cur != 0 {
                        if calls {
                            scratch.loop_has_call[cur] = 1;
                        }
                        if non_elem_store {
                            scratch.loop_mem_effects[cur] |= 1u64 << 62;
                        }
                        scratch.loop_mem_effects[cur] |= mem;
                        cur = scratch.loop_forest.loops[cur].parent as usize;
                    }
                }
            }
            let edges: [(BlockId, ArgRange); 2] = match b.term {
                Term::Br { target, args } => [(target, args), (BlockId(u32::MAX), ArgRange::EMPTY)],
                Term::BrIf { then_bb, then_args, else_bb, else_args, .. } => {
                    [(then_bb, then_args), (else_bb, else_args)]
                }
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
                    scratch.hdr_edges.push((bi as u32, args, prev));
                    scratch.hdr_edge_head[ti] = idx;
                }
            }
        }

        for lp_idx in 1..nloops {
            let lp = scratch.loop_forest.loops[lp_idx];
            if lp.irreducible {
                continue;
            }
            let hdr = lp.header as usize;
            let mut preheader = u32::MAX;
            let mut multi_ext = false;
            let mut ei = scratch.hdr_edge_head[hdr];
            while ei != u32::MAX {
                let (pi, _, next) = scratch.hdr_edges[ei as usize];
                ei = next;
                if !lp.contains_lpos(scratch.loop_forest.block_lpos[pi as usize]) {
                    if preheader == u32::MAX {
                        preheader = pi;
                    } else if preheader != pi {
                        multi_ext = true;
                    }
                }
            }
            if !multi_ext && preheader != u32::MAX {
                match func.blocks[preheader as usize].term {
                    Term::Br { target, .. } if target.0 == lp.header => {
                        scratch.loop_preheader[lp_idx] = preheader;
                    }
                    Term::BrIf { then_bb, else_bb, .. }
                        if then_bb.0 == lp.header || else_bb.0 == lp.header =>
                    {
                        scratch.loop_preheader[lp_idx] = preheader | 0x8000_0000;
                    }
                    _ => {}
                }
            }

            if func.blocks[hdr].params_len == 0 {
                continue;
            }
            let hdr_params = &func.block_params[func.blocks[hdr].params_range()];
            // Detect power-of-two stepped induction variable (e.g. SIMD loop `vi += 4`)
            // for alignment propagation (`VStreamStore { aligned }`), independent of exit cmp.
            if track_align {
                let mut align_slot = 0usize;
                for (pidx, &p) in hdr_params.iter().enumerate() {
                    if !func.val_ty(p).is_int() {
                        continue;
                    }
                    let (mut has_entry, mut has_back, mut ok) = (false, false, true);
                    let mut entry_zero_bits = u64::MAX;
                    let mut step_zero_bits = u64::MAX;
                    let mut ei = scratch.hdr_edge_head[hdr];
                    while ei != u32::MAX {
                        let (pi, args, next) = scratch.hdr_edges[ei as usize];
                        ei = next;
                        if (args.len as usize) <= pidx {
                            ok = false;
                            break;
                        }
                        let arg = func.args[args.start as usize + pidx];
                        let adef = func.val_def[arg.0 as usize];
                        if adef == u32::MAX || (adef as usize) >= func.insts.len() {
                            ok = false;
                            break;
                        }
                        let aop = func.insts[adef as usize].op;
                        if !lp.contains_lpos(scratch.loop_forest.block_lpos[pi as usize]) {
                            has_entry = true;
                            if let Op::ConstInt(c) = aop
                                && c >= 0
                            {
                                let tz = (c as u64).trailing_zeros();
                                entry_zero_bits &=
                                    if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            has_back = true;
                            let step_v = match aop {
                                Op::Add(a, b) | Op::SAddTrap(a, b) | Op::UAddTrap(a, b)
                                    if a == p =>
                                {
                                    Some(b)
                                }
                                Op::Add(a, b) | Op::SAddTrap(a, b) | Op::UAddTrap(a, b)
                                    if b == p =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            let mut step_c = 0i64;
                            if let Some(sv) = step_v {
                                let sd = func.val_def[sv.0 as usize];
                                if sd != u32::MAX
                                    && (sd as usize) < func.insts.len()
                                    && let Op::ConstInt(sc) = func.insts[sd as usize].op
                                {
                                    step_c = sc;
                                }
                            }
                            if step_c >= 2 && (step_c as u64).is_power_of_two() {
                                step_zero_bits &= (step_c as u64) - 1;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && has_entry && has_back {
                        let amask = entry_zero_bits & step_zero_bits;
                        if amask != 0 {
                            scratch.loop_iv_align[lp_idx][align_slot] = (p, amask);
                            align_slot += 1;
                            if align_slot == 2 {
                                break;
                            }
                        }
                    }
                }
            }

            let Term::BrIf { cond, then_bb, else_bb, .. } = func.blocks[hdr].term else {
                continue;
            };
            let (then_i, else_i) = (then_bb.0 as usize, else_bb.0 as usize);
            if then_i >= nblocks
                || else_i >= nblocks
                || then_i == hdr
                || !lp.contains_lpos(scratch.loop_forest.block_lpos[then_i])
                || lp.contains_lpos(scratch.loop_forest.block_lpos[else_i])
            {
                continue;
            }
            let cdef = func.val_def[cond.0 as usize];
            if cdef == u32::MAX || (cdef as usize) >= func.insts.len() {
                continue;
            }
            let Op::ICmp(cmp_cond, iv, end_v) = func.insts[cdef as usize].op else {
                continue;
            };
            if !matches!(cmp_cond, ICmpCond::Slt | ICmpCond::Ult) {
                continue;
            }
            // Only signed-`<` loops with start in `0..=signed_ty_max` keep `iv >= 0` without
            // clamping unsigned loop bounds (e.g. `u8 < 200`) to `signed_ty_max`.
            if cmp_cond == ICmpCond::Slt
                && let Some(iv_pidx) = hdr_params.iter().position(|&p| p == iv)
            {
                let iv_smax = signed_ty_max_u(func.val_ty(iv));
                let (mut has_entry, mut has_back, mut valid_iv) = (false, false, true);
                let mut ei = scratch.hdr_edge_head[hdr];
                while ei != u32::MAX {
                    let (pi, args, next) = scratch.hdr_edges[ei as usize];
                    ei = next;
                    if (args.len as usize) <= iv_pidx {
                        valid_iv = false;
                        break;
                    }
                    let arg_iv = func.args[args.start as usize + iv_pidx];
                    let adef = func.val_def[arg_iv.0 as usize];
                    if adef == u32::MAX || (adef as usize) >= func.insts.len() {
                        valid_iv = false;
                        break;
                    }
                    let aop = func.insts[adef as usize].op;
                    if !lp.contains_lpos(scratch.loop_forest.block_lpos[pi as usize]) {
                        has_entry = true;
                        if !matches!(aop, Op::ConstInt(c) if c >= 0 && (c as u64) <= iv_smax) {
                            valid_iv = false;
                            break;
                        }
                    } else {
                        has_back = true;
                        let step_v = match aop {
                            Op::Add(a, b) | Op::SAddTrap(a, b) | Op::UAddTrap(a, b) if a == iv => {
                                Some(b)
                            }
                            Op::Add(a, b) | Op::SAddTrap(a, b) | Op::UAddTrap(a, b) if b == iv => {
                                Some(a)
                            }
                            _ => None,
                        };
                        let mut step_is_one = false;
                        if let Some(sv) = step_v {
                            let sd = func.val_def[sv.0 as usize];
                            if sd != u32::MAX
                                && (sd as usize) < func.insts.len()
                                && matches!(func.insts[sd as usize].op, Op::ConstInt(1))
                            {
                                step_is_one = true;
                            }
                        }
                        if !step_is_one {
                            valid_iv = false;
                            break;
                        }
                    }
                }
                if valid_iv && has_entry && has_back {
                    scratch.loop_nonneg_iv[lp_idx] = iv;
                }
            }

            // Monotonically non-increasing upper bound param (e.g., binary search `hi`).
            if cmp_cond == ICmpCond::Ult
                && let Some(hi_pidx) = hdr_params.iter().position(|&p| p == end_v)
            {
                let mut init_hi = ValueId::NONE;
                let mut ok = true;
                let mut has_back = false;
                let mut ei = scratch.hdr_edge_head[hdr];
                while ei != u32::MAX {
                    let (pi, args, next) = scratch.hdr_edges[ei as usize];
                    ei = next;
                    if (args.len as usize) <= hi_pidx {
                        ok = false;
                        break;
                    }
                    let arg_hi = func.args[args.start as usize + hi_pidx];
                    if !lp.contains_lpos(scratch.loop_forest.block_lpos[pi as usize]) {
                        if init_hi == ValueId::NONE {
                            init_hi = arg_hi;
                        } else if init_hi != arg_hi {
                            ok = false;
                            break;
                        }
                    } else {
                        has_back = true;
                        let mut cands = [arg_hi, ValueId::NONE];
                        let mut ncands = 1usize;
                        let ad = func.val_def[arg_hi.0 as usize];
                        if ad != u32::MAX
                            && (ad as usize) < func.insts.len()
                            && let Op::Select { a, b, .. } = func.insts[ad as usize].op
                        {
                            cands = [a, b];
                            ncands = 2;
                        }
                        for &cand in &cands[..ncands] {
                            if cand == end_v {
                                continue;
                            }
                            let cd = func.val_def[cand.0 as usize];
                            let is_mid = cd != u32::MAX
                                && (cd as usize) < func.insts.len()
                                && match_midpoint(func.insts[cd as usize].op, func, scratch)
                                    == Some((iv, end_v));
                            if !is_mid {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                }
                if ok && has_back && init_hi != ValueId::NONE {
                    scratch.loop_mono_bound[lp_idx] = (end_v, init_hi);
                }
            }
        }
    }

    // 5. Stage 1 state initialization.
    scratch.use_counts.clear();
    scratch.use_counts.resize(nvals, 0);
    scratch.hoist_insts.clear();
    if has_meta {
        scratch.hoist_meta.clear();
    }
    scratch.hoist_next.clear();
    scratch.hoist_head.clear();
    scratch.hoist_tail.clear();
    if has_loops {
        scratch.hoist_head.resize(nblocks, u32::MAX);
        scratch.hoist_tail.resize(nblocks, u32::MAX);
        scratch.val_def_lpos.clear();
        scratch.val_def_lpos.resize(nvals, 0);
    }

    if do_cse && scratch.gvn_gen > 60_000 {
        scratch.gvn_table.fill(GvnSlot::default());
        scratch.gvn_gen = 1;
    }
    let mut gvn_epoch = if do_cse { scratch.next_gvn_gen() } else { 0 };
    let func_base_gen = gvn_epoch;

    scratch.gvn_undo.clear();
    scratch.mem_undo.clear();
    scratch.fact_undo.clear();
    scratch.cond_guards.clear();
    scratch.repl_undo.clear();
    scratch.scope_marks.clear();
    scratch.block_state.clear();
    if nblocks > 1 {
        scratch.block_state.resize(nblocks, 0);
    }

    let mut mem_entries = [MemEntry::EMPTY; 32];
    let mut mem_live: u32 = 0;
    let mut mem_slot_mask: u32 = 0;
    let mut mem_meta_mask: u32 = 0;

    let mut any_replaced = false;
    let mut cfg_simplified = false;
    let mut any_nop = false;

    scratch.dom_dfs.clear();
    scratch.dom_dfs.push((0, 0));

    let mut local_consts: [(u64, IrType, ValueId); 16] = [(0, IrType::Void, ValueId::NONE); 16];
    let mut local_consts_len: usize;

    // 6. Stage 1: Single In-Place Dominator-Tree Preorder DFS.
    while let Some((bi_u32, state)) = scratch.dom_dfs.pop() {
        let bi = bi_u32 as usize;
        if state == 1 {
            let (gu, mu, fu, fp, cl, ru, saved_live, saved_smask, saved_mmask, saved_epoch) =
                scratch.scope_marks.pop().unwrap();
            while scratch.gvn_undo.len() > gu as usize {
                let (slot, prev) = scratch.gvn_undo.pop().unwrap();
                scratch.gvn_table[slot as usize] = prev;
            }
            while scratch.mem_undo.len() > mu as usize {
                let (idx, prev) = scratch.mem_undo.pop().unwrap();
                mem_entries[idx as usize] = prev;
            }
            mem_live = saved_live;
            mem_slot_mask = saved_smask;
            mem_meta_mask = saved_mmask;
            while scratch.fact_undo.len() > fu as usize {
                let (v, prev_k, prev_d) = scratch.fact_undo.pop().unwrap();
                scratch.val_kind[v.0 as usize] = prev_k;
                scratch.val_data[v.0 as usize] = prev_d;
            }
            scratch.fact_pool.truncate(fp as usize);
            scratch.cond_guards.truncate(cl as usize);
            while scratch.repl_undo.len() > ru as usize {
                let (v, prev) = scratch.repl_undo.pop().unwrap();
                scratch.repl[v.0 as usize] = prev;
            }
            gvn_epoch = saved_epoch;
            continue;
        }
        if nblocks > 1 {
            if scratch.block_state[bi] == 2 {
                continue;
            }
            scratch.block_state[bi] = 1;
        }

        let track_scope = bi > 0;
        let is_dom_leaf = nblocks == 1 || scratch.dom.dom_first_child[bi] == u32::MAX;
        let saved_gu = scratch.gvn_undo.len() as u32;
        let saved_mu = scratch.mem_undo.len() as u32;
        let saved_fu = scratch.fact_undo.len() as u32;
        let saved_fp = scratch.fact_pool.len() as u32;
        let saved_cl = scratch.cond_guards.len() as u32;
        let saved_ru = scratch.repl_undo.len() as u32;
        let saved_live = mem_live;
        let saved_smask = mem_slot_mask;
        let saved_mmask = mem_meta_mask;
        let saved_epoch = gvn_epoch;
        if track_scope && !is_dom_leaf {
            scratch.scope_marks.push((
                saved_gu, saved_mu, saved_fu, saved_fp, saved_cl, saved_ru, saved_live,
                saved_smask, saved_mmask, saved_epoch,
            ));
            scratch.dom_dfs.push((bi_u32, 1));
        }

        let cur_lpos = if has_loops { scratch.loop_forest.block_lpos[bi] } else { 0 };
        let cur_loop = if has_loops && (cur_lpos as usize) < scratch.loop_forest.num_reachable {
            scratch.loop_forest.layout_loop[cur_lpos as usize] as usize
        } else {
            0
        };

        if bi > 0 {
            if scratch.dom.pred_counts[bi] == 1 {
                let pred = scratch.dom.idom[bi] as usize;
                if do_fold
                    && let Term::BrIf { cond, then_bb, else_bb, .. } = func.blocks[pred].term
                    && then_bb != else_bb
                {
                    let is_then = then_bb.0 == bi_u32;
                    if is_then || else_bb.0 == bi_u32 {
                        if scratch.cond_guards.len() < 16 {
                            scratch.cond_guards.push((cond, is_then as u8));
                        }
                        if let Some(cinst) =
                            get_def_inst(cond, &func.val_def, &func.insts, &scratch.hoist_insts)
                            && let Op::ICmp(mut cc, lhs, rhs) = cinst.op
                        {
                            if !is_then {
                                cc = cc.invert();
                            }
                            let lhs = scratch.repl[lhs.0 as usize];
                            let rhs = scratch.repl[rhs.0 as usize];
                            let (lk, rk) = (
                                scratch.val_kind[lhs.0 as usize],
                                scratch.val_kind[rhs.0 as usize],
                            );
                            let skip_narrow = (cc == ICmpCond::Eq
                                && lk == VK_NONE
                                && rk == VK_NONE)
                                || (cc == ICmpCond::Ne && lk != VK_INT && rk != VK_INT);
                            if !skip_narrow {
                                narrow_cmp_edge(cc, lhs, rhs, false, track_scope, func, scratch);
                            }
                            if cc == ICmpCond::Eq && func.val_ty(lhs) == func.val_ty(rhs) {
                                if rk == VK_INT && lk != VK_INT {
                                    let prev = scratch.repl[lhs.0 as usize];
                                    scratch.repl_undo.push((lhs, prev));
                                    scratch.repl[lhs.0 as usize] = rhs;
                                    any_replaced = true;
                                } else if lk == VK_INT && rk != VK_INT {
                                    let prev = scratch.repl[rhs.0 as usize];
                                    scratch.repl_undo.push((rhs, prev));
                                    scratch.repl[rhs.0 as usize] = lhs;
                                    any_replaced = true;
                                }
                            }
                        }
                    }
                }
            } else if mem_live != 0 {
                let mut single_entry_hdr = false;
                if cur_loop != 0 && scratch.loop_forest.loops[cur_loop].header == bi_u32 {
                    let lp = scratch.loop_forest.loops[cur_loop];
                    if !lp.irreducible {
                        let mut ext_pred = u32::MAX;
                        let mut ok = true;
                        let mut ei = scratch.hdr_edge_head[bi];
                        while ei != u32::MAX {
                            let (pi, _, next) = scratch.hdr_edges[ei as usize];
                            ei = next;
                            if !lp.contains_lpos(scratch.loop_forest.block_lpos[pi as usize]) {
                                if ext_pred == u32::MAX {
                                    ext_pred = pi;
                                } else if ext_pred != pi {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        single_entry_hdr = ok && ext_pred != u32::MAX && ext_pred == scratch.dom.idom[bi];
                    }
                }
                let keep_non_slot = if single_entry_hdr {
                    if (scratch.loop_mem_effects[cur_loop] & (1u64 << 63)) == 0 {
                        mem_live & !mem_slot_mask
                    } else if (scratch.loop_mem_effects[cur_loop] & (1u64 << 62)) == 0 {
                        mem_meta_mask
                    } else {
                        0
                    }
                } else {
                    0
                };
                let mut keep_slots = if do_sroa { mem_slot_mask } else { 0 };
                let mut m = mem_live & keep_slots;
                while m != 0 {
                    let mi = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let s = mem_entries[mi].slot as usize;
                    if (scratch.slot_state[s] & SLOT_SINGLE_WRITE) == 0
                        || scratch.slot_write_bb[s] == bi_u32
                    {
                        keep_slots &= !(1u32 << mi);
                    }
                }
                mem_live &= keep_slots | keep_non_slot;
            }
        }

        if has_loops {
            for &pv in &func.block_params[func.blocks[bi].params_range()] {
                scratch.val_def_lpos[pv.0 as usize] = cur_lpos;
            }
            if do_fold && cur_loop != 0 && scratch.loop_forest.loops[cur_loop].header == bi_u32 {
                let iv = scratch.loop_nonneg_iv[cur_loop];
                if iv != ValueId::NONE {
                    let ty_iv = func.val_ty(iv);
                    let old_iv = get_fact(iv, ty_iv, scratch);
                    let mut fi = old_iv;
                    fi.s_lo = fi.s_lo.max(0);
                    fact_sync_nonneg(&mut fi, ty_iv);
                    refine_fact(iv, &old_iv, &fi, track_scope, scratch);
                }
                let align_ivs = scratch.loop_iv_align[cur_loop];
                for (align_iv, align_mask) in align_ivs {
                    if align_iv != ValueId::NONE && align_mask != 0 {
                        let ty_a = func.val_ty(align_iv);
                        let old_a = get_fact(align_iv, ty_a, scratch);
                        let mut fa = old_a;
                        fa.known_zeros |= align_mask;
                        refine_fact(align_iv, &old_a, &fa, track_scope, scratch);
                    }
                }
                let (hi_p, init_hi) = scratch.loop_mono_bound[cur_loop];
                if hi_p != ValueId::NONE {
                    let init_hi = scratch.repl[init_hi.0 as usize];
                    let ty_h = func.val_ty(hi_p);
                    let old_h = get_fact(hi_p, ty_h, scratch);
                    let mut fh = old_h;
                    let fi = get_fact(init_hi, func.val_ty(init_hi), scratch);
                    fh.u_hi = fh.u_hi.min(fi.u_hi);
                    set_provenance(&mut fh, init_hi, 0, false);
                    fact_sync_nonneg(&mut fh, ty_h);
                    refine_fact(hi_p, &old_h, &fh, track_scope, scratch);
                }
            }
        }

        local_consts_len = 0;
        let in_range = func.blocks[bi].insts_range();

        for ii in in_range {
            let mut inst = func.insts[ii];
            if inst.is_nop() {
                any_nop = true;
                continue;
            }
            if any_replaced {
                inst.rewrite_uses_id(&scratch.repl, &mut func.args);
            }

            if do_fold
                && let Op::CallIndirect { callee, args, call_conv } = inst.op
                && scratch.val_kind[callee.0 as usize] == VK_FN_ADDR
            {
                inst.op = Op::Call {
                    target_fn: scratch.val_data[callee.0 as usize] as u32,
                    args,
                    call_conv,
                };
            }

            // GEP offset folding for Load/Store (skip SlotAddr pointers via 1-byte L1 check).
            if do_cse {
                match &mut inst.op {
                    Op::Load { ptr, offset }
                    | Op::LoadMeta { ptr, offset }
                    | Op::VLoad { ptr, offset }
                    | Op::VLoadExtend { ptr, offset, .. }
                    | Op::LoadRelaxed64 { ptr, offset }
                    | Op::VolatileLoad { ptr, offset }
                    | Op::Store { ptr, offset, .. }
                    | Op::VStore { ptr, offset, .. }
                    | Op::VStreamStore { ptr, offset, .. }
                    | Op::VolatileStore { ptr, offset, .. }
                    | Op::StoreRelaxed64 { ptr, offset, .. }
                    | Op::StoreRelease64 { ptr, offset, .. }
                        if scratch.val_kind[ptr.0 as usize] != VK_SLOT_ADDR =>
                    {
                        if let Some(pinst) = get_def_inst(
                            *ptr,
                            &func.val_def,
                            &func.insts,
                            &scratch.hoist_insts,
                        ) && let Op::Add(pa, pb) = pinst.op
                        {
                            let (base, coff) = if scratch.val_kind[pb.0 as usize] == VK_INT {
                                (pa, Some(scratch.val_data[pb.0 as usize] as i64))
                            } else if scratch.val_kind[pa.0 as usize] == VK_INT {
                                (pb, Some(scratch.val_data[pa.0 as usize] as i64))
                            } else {
                                (ValueId::NONE, None)
                            };
                            if let Some(c) = coff
                                && func.val_ty(base) == IrType::Ptr
                                && let Some(no) = (*offset as i64).checked_add(c)
                                && let Ok(no32) = i32::try_from(no)
                            {
                                *ptr = base;
                                *offset = no32;
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Promote `Op::VStreamStore` to statically aligned when `known_zeros` proves alignment.
            if do_fold
                && track_align
                && let Op::VStreamStore {
                    ptr,
                    offset,
                    val,
                    aligned,
                } = &mut inst.op
                && !*aligned
            {
                let req: u64 = if matches!(func.val_ty(*val), IrType::V256(_)) { 31 } else { 15 };
                if (*offset as u64 & req) == 0 {
                    let pk = scratch.val_kind[ptr.0 as usize];
                    let kz = match pk {
                        VK_FACT => scratch.fact_pool[scratch.val_data[ptr.0 as usize] as usize].known_zeros,
                        VK_SLOT_ADDR => {
                            let s = scratch.val_data[ptr.0 as usize] as usize;
                            if s < func.slots.len() {
                                func.slots[s].align.saturating_sub(1) as u64
                            } else {
                                0
                            }
                        }
                        VK_INT => !scratch.val_data[ptr.0 as usize],
                        _ => 0,
                    };
                    if (kz & req) == req {
                        *aligned = true;
                    }
                }
            }

            // Consume compile-time `Op::Assume` fact seeds into `ValFact` and delete.
            if let Op::Assume { a, b, kind } = inst.op {
                if do_fold {
                    if kind == ASSUME_ZMASK {
                        if scratch.val_kind[b.0 as usize] == VK_INT {
                            let mask = scratch.val_data[b.0 as usize];
                            let ty_a = func.val_ty(a);
                            let old_a = get_fact(a, ty_a, scratch);
                            let mut fa = old_a;
                            fa.known_zeros |= mask;
                            refine_fact(a, &old_a, &fa, track_scope, scratch);
                        }
                    } else {
                        let cc = match kind {
                            ASSUME_ULE => Some(ICmpCond::Ule),
                            ASSUME_ULT => Some(ICmpCond::Ult),
                            ASSUME_SLE => Some(ICmpCond::Sle),
                            ASSUME_SLT => Some(ICmpCond::Slt),
                            ASSUME_EQ => Some(ICmpCond::Eq),
                            ASSUME_NE => Some(ICmpCond::Ne),
                            _ => None,
                        };
                        if let Some(cc) = cc {
                            narrow_cmp_edge(cc, a, b, true, track_scope, func, scratch);
                            if kind == ASSUME_EQ && func.val_ty(a) == func.val_ty(b) && a != b {
                                let (ak, bk) = (
                                    scratch.val_kind[a.0 as usize],
                                    scratch.val_kind[b.0 as usize],
                                );
                                if bk == VK_INT && ak != VK_INT {
                                    let prev = scratch.repl[a.0 as usize];
                                    if track_scope {
                                        scratch.repl_undo.push((a, prev));
                                    }
                                    scratch.repl[a.0 as usize] = b;
                                    any_replaced = true;
                                } else if bk != VK_INT {
                                    let prev = scratch.repl[b.0 as usize];
                                    if track_scope {
                                        scratch.repl_undo.push((b, prev));
                                    }
                                    scratch.repl[b.0 as usize] = a;
                                    any_replaced = true;
                                }
                            }
                        }
                    }
                }
                func.insts[ii].op = Op::Nop;
                any_nop = true;
                continue;
            }

            // Inline TrapBounds elision via inline tags + `ValFact`.
            if do_fold && let Op::TrapBounds { idx, len, loc_id } = inst.op {
                let is_ule = (loc_id & TRAP_BOUNDS_ULE) != 0;
                let proven_ok = proves_ult(idx, len, is_ule, func, scratch)
                    || (is_ule && proves_ule_plus_one(idx, len, func, scratch));
                if proven_ok {
                    func.insts[ii].op = Op::Nop;
                    any_nop = true;
                    continue;
                }
                // Refine dominated `ValFact` from surviving check (including `SExt`/`ZExt` source).
                narrow_cmp_edge(
                    if is_ule { ICmpCond::Ule } else { ICmpCond::Ult },
                    idx,
                    len,
                    true,
                    track_scope,
                    func,
                    scratch,
                );
                func.insts[ii] = inst;
                add_inst_uses(func, inst, &mut scratch.use_counts);
                continue;
            }

            // Store: O(popcount) selective invalidation + Store-to-Load forwarding insert.
            if let Op::Store { ptr: base, offset: off, val } = inst.op {
                if do_cse || do_sroa {
                    let vty = func.val_ty(val);
                    let sz = scalar_mem_bytes(vty);
                    let slot = if any_non_escaping_slot
                        && scratch.val_kind[base.0 as usize] == VK_SLOT_ADDR
                    {
                        let s = scratch.val_data[base.0 as usize] as usize;
                        if (scratch.slot_state[s] & SLOT_NON_ESCAPING) != 0 {
                            s as u32
                        } else {
                            u32::MAX
                        }
                    } else {
                        u32::MAX
                    };
                    let mut store_from_ep_meta = false;
                    if slot == u32::MAX && (mem_live & mem_meta_mask) != 0 {
                        let mut p = base;
                        for _ in 0..4 {
                            let Some(pi) = get_def_inst(
                                p,
                                &func.val_def,
                                &func.insts,
                                &scratch.hoist_insts,
                            ) else {
                                break;
                            };
                            match pi.op {
                                Op::LoadMeta { ptr: hdr, .. } if pi.ty == IrType::Ptr => {
                                    let ep = scratch.repl[hdr.0 as usize];
                                    store_from_ep_meta = if ep.0 < 64 {
                                        (entry_param_mask & (1u64 << ep.0)) != 0
                                    } else if !entry_params_all_low {
                                        func.blocks[0]
                                            .params_range()
                                            .any(|pi| func.block_params[pi] == ep)
                                    } else {
                                        false
                                    };
                                    break;
                                }
                                Op::Copy(x) => p = x,
                                Op::Add(a, b) => {
                                    if func.val_ty(a) == IrType::Ptr {
                                        p = a;
                                    } else if func.val_ty(b) == IrType::Ptr {
                                        p = b;
                                    } else {
                                        break;
                                    }
                                }
                                _ => break,
                            }
                        }
                    }
                    let mut m = mem_live;
                    while m != 0 {
                        let mi = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let e = mem_entries[mi];
                        let alias = if slot != u32::MAX && e.slot != u32::MAX {
                            slot == e.slot
                                && (off as i64) < (e.offset as i64 + e.size as i64)
                                && (e.offset as i64) < (off as i64 + sz as i64)
                        } else if base == e.base {
                            (off as i64) < (e.offset as i64 + e.size as i64)
                                && (e.offset as i64) < (off as i64 + sz as i64)
                        } else if (mem_meta_mask & (1u32 << mi)) != 0 {
                            slot == u32::MAX && !store_from_ep_meta
                        } else {
                            e.slot == u32::MAX && slot == u32::MAX
                        };
                        if alias {
                            mem_live &= !(1u32 << mi);
                        }
                    }
                    if sz > 0 && (do_cse || slot != u32::MAX) && mem_live != u32::MAX {
                        let mi = (!mem_live).trailing_zeros() as usize;
                        if track_scope {
                            scratch.mem_undo.push((mi as u8, mem_entries[mi]));
                        }
                        mem_entries[mi] = MemEntry {
                            base,
                            offset: off,
                            slot,
                            ty: vty,
                            size: sz,
                            val,
                        };
                        mem_live |= 1u32 << mi;
                        if slot != u32::MAX {
                            mem_slot_mask |= 1u32 << mi;
                        } else {
                            mem_slot_mask &= !(1u32 << mi);
                        }
                        mem_meta_mask &= !(1u32 << mi);
                    }
                }
                func.insts[ii] = inst;
                add_inst_uses(func, inst, &mut scratch.use_counts);
                continue;
            }

            if inst.clobbers_mem() {
                if matches!(
                    inst.op,
                    Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. }
                ) {
                    local_consts_len = 0;
                    if do_cse {
                        gvn_epoch = scratch.next_gvn_gen();
                    }
                    mem_live &= mem_slot_mask;
                } else if let Op::VStore { ptr, .. }
                    | Op::VStreamStore { ptr, .. }
                    | Op::VTruncStore { ptr, .. }
                    | Op::Memcpy { dst: ptr, .. } = inst.op
                {
                    let mut keep_meta = 0u32;
                    if (mem_live & mem_meta_mask) != 0 {
                        let is_non_esc_slot = any_non_escaping_slot
                            && scratch.val_kind[ptr.0 as usize] == VK_SLOT_ADDR
                            && (scratch.slot_state[scratch.val_data[ptr.0 as usize] as usize]
                                & SLOT_NON_ESCAPING)
                                != 0;
                        if is_non_esc_slot {
                            keep_meta = mem_meta_mask;
                        } else {
                            let mut vstore_from_ep = false;
                            let mut p = ptr;
                            for _ in 0..4 {
                                let Some(pi) = get_def_inst(
                                    p,
                                    &func.val_def,
                                    &func.insts,
                                    &scratch.hoist_insts,
                                ) else {
                                    break;
                                };
                                match pi.op {
                                    Op::LoadMeta { ptr: hdr, .. }
                                        if pi.ty == IrType::Ptr =>
                                    {
                                        let ep = scratch.repl[hdr.0 as usize];
                                        vstore_from_ep = if ep.0 < 64 {
                                            (entry_param_mask & (1u64 << ep.0)) != 0
                                        } else if !entry_params_all_low {
                                            func.blocks[0]
                                                .params_range()
                                                .any(|pi| func.block_params[pi] == ep)
                                        } else {
                                            false
                                        };
                                        break;
                                    }
                                    Op::Copy(x) => p = x,
                                    Op::Add(a, b) => {
                                        if func.val_ty(a) == IrType::Ptr {
                                            p = a;
                                        } else if func.val_ty(b) == IrType::Ptr {
                                            p = b;
                                        } else {
                                            break;
                                        }
                                    }
                                    _ => break,
                                }
                            }
                            if vstore_from_ep {
                                keep_meta = mem_meta_mask;
                            }
                        }
                    }
                    mem_live &= mem_slot_mask | keep_meta;
                } else {
                    mem_live &= mem_slot_mask;
                }
            }

            let dst = inst.dst;
            if dst == ValueId::NONE {
                func.insts[ii] = inst;
                add_inst_uses(func, inst, &mut scratch.use_counts);
                continue;
            }

            let d = dst.0 as usize;
            let ty = inst.ty;

            // Load / LoadMeta CSE & Store-to-Load forwarding.
            if let Op::Load { ptr: base, offset: off } | Op::LoadMeta { ptr: base, offset: off } =
                inst.op
                && (do_cse || do_sroa)
            {
                let is_meta_load = matches!(inst.op, Op::LoadMeta { .. });
                let slot = if any_non_escaping_slot
                    && scratch.val_kind[base.0 as usize] == VK_SLOT_ADDR
                {
                    let s = scratch.val_data[base.0 as usize] as usize;
                    if (scratch.slot_state[s] & SLOT_NON_ESCAPING) != 0 {
                        s as u32
                    } else {
                        u32::MAX
                    }
                } else {
                    u32::MAX
                };
                let mut hit = ValueId::NONE;
                if mem_live != 0 && (do_cse || slot != u32::MAX) {
                    let mut m = if do_cse { mem_live } else { mem_live & mem_slot_mask };
                    while m != 0 {
                        let mi = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let e = mem_entries[mi];
                        if e.offset == off
                            && e.ty == ty
                            && (e.base == base || (slot != u32::MAX && e.slot == slot))
                        {
                            hit = e.val;
                            break;
                        }
                    }
                }
                if hit != ValueId::NONE {
                    let hit = scratch.repl[hit.0 as usize];
                    scratch.repl[d] = hit;
                    scratch.val_kind[d] = scratch.val_kind[hit.0 as usize];
                    scratch.val_data[d] = scratch.val_data[hit.0 as usize];
                    func.insts[ii].op = Op::Nop;
                    any_replaced = true;
                    any_nop = true;
                    continue;
                }
                if slot != u32::MAX {
                    scratch.slot_state[slot as usize] |= SLOT_HAS_LIVE_LOAD;
                }
                if do_cse && mem_live != u32::MAX {
                    let sz = scalar_mem_bytes(ty);
                    if sz > 0 {
                        let mi = (!mem_live).trailing_zeros() as usize;
                        if track_scope {
                            scratch.mem_undo.push((mi as u8, mem_entries[mi]));
                        }
                        mem_entries[mi] = MemEntry {
                            base,
                            offset: off,
                            slot,
                            ty,
                            size: sz,
                            val: dst,
                        };
                        mem_live |= 1u32 << mi;
                        if slot != u32::MAX {
                            mem_slot_mask |= 1u32 << mi;
                            mem_meta_mask &= !(1u32 << mi);
                        } else {
                            mem_slot_mask &= !(1u32 << mi);
                            // Structural `LoadMeta` from an entry parameter header only.
                            let base_is_ep = if base.0 < 64 {
                                (entry_param_mask & (1u64 << base.0)) != 0
                            } else if !entry_params_all_low {
                                func.blocks[0]
                                    .params_range()
                                    .any(|pi| func.block_params[pi] == base)
                            } else {
                                false
                            };
                            if is_meta_load && base_is_ep {
                                mem_meta_mask |= 1u32 << mi;
                            } else {
                                mem_meta_mask &= !(1u32 << mi);
                            }
                        }
                    }
                }
                // Hoist loop-invariant `LoadMeta` from an entry parameter header when the loop
                // has no calls and no non-element stores (e.g. `re.ptr`/`re.len`/`im.ptr`/`im.len`).
                if is_meta_load && slot == u32::MAX && has_loops && cur_loop != 0 {
                    let base_is_ep = if base.0 < 64 {
                        (entry_param_mask & (1u64 << base.0)) != 0
                    } else if !entry_params_all_low {
                        func.blocks[0]
                            .params_range()
                            .any(|pi| func.block_params[pi] == base)
                    } else {
                        false
                    };
                    if base_is_ep {
                        let mut target_lp = 0usize;
                        let mut lp_i = cur_loop;
                        while lp_i != 0 {
                            let pre = scratch.loop_preheader[lp_i];
                            if pre == u32::MAX
                                || (pre & 0x8000_0000) != 0
                                || scratch.loop_has_call[lp_i] != 0
                                || (scratch.loop_mem_effects[lp_i] & (1u64 << 62)) != 0
                                || scratch.loop_hoist_count[lp_i] >= 6
                            {
                                break;
                            }
                            target_lp = lp_i;
                            lp_i = scratch.loop_forest.loops[lp_i].parent as usize;
                        }
                        if target_lp != 0 {
                            let pre = scratch.loop_preheader[target_lp] as usize;
                            scratch.loop_hoist_count[target_lp] += 1;
                            let h_idx = scratch.hoist_insts.len() as u32;
                            scratch.hoist_insts.push(inst);
                            if has_meta {
                                scratch.hoist_meta.push(func.inst_meta[ii]);
                            }
                            scratch.hoist_next.push(u32::MAX);
                            if scratch.hoist_head[pre] == u32::MAX {
                                scratch.hoist_head[pre] = h_idx;
                            } else {
                                scratch.hoist_next[scratch.hoist_tail[pre] as usize] = h_idx;
                            }
                            scratch.hoist_tail[pre] = h_idx;
                            func.insts[ii].op = Op::Nop;
                            func.insts[ii].dst = ValueId::NONE;
                            func.val_def[d] = h_idx | HOIST_DEF_BIT;
                            scratch.val_def_lpos[d] = scratch.loop_forest.block_lpos[pre];
                            any_nop = true;
                            add_inst_uses(func, inst, &mut scratch.use_counts);
                            continue;
                        }
                    }
                }
                func.insts[ii] = inst;
                if has_loops {
                    scratch.val_def_lpos[d] = cur_lpos;
                }
                add_inst_uses(func, inst, &mut scratch.use_counts);
                continue;
            }

            // Direct Op Constant Folding, Algebraic Simplification & Range Tracking.
            let mut replaced_with = ValueId::NONE;
            if do_fold || do_sroa {
                match inst.op {
                    Op::SlotAddr(s) => {
                        scratch.val_kind[d] = VK_SLOT_ADDR;
                        scratch.val_data[d] = s.0 as u64;
                    }
                    Op::ConstInt(c) => {
                        scratch.val_kind[d] = VK_INT;
                        scratch.val_data[d] = (c as u64) & ty_mask(ty);
                    }
                    Op::ConstFloat(bits) => {
                        scratch.val_kind[d] = VK_FLOAT;
                        scratch.val_data[d] = bits;
                    }
                    Op::FnAddr(f) => {
                        scratch.val_kind[d] = VK_FN_ADDR;
                        scratch.val_data[d] = f as u64;
                    }
                    Op::Copy(a) if do_fold => replaced_with = a,
                    Op::BitCast(a) if do_fold => {
                        let ak = scratch.val_kind[a.0 as usize];
                        if func.val_ty(a) == ty {
                            replaced_with = a;
                        } else if track_align && ty.is_int() {
                            let kz = match ak {
                                VK_FACT => scratch.fact_pool[scratch.val_data[a.0 as usize] as usize].known_zeros,
                                VK_SLOT_ADDR => {
                                    let s = scratch.val_data[a.0 as usize] as usize;
                                    if s < func.slots.len() {
                                        func.slots[s].align.saturating_sub(1) as u64
                                    } else {
                                        0
                                    }
                                }
                                VK_INT => !scratch.val_data[a.0 as usize],
                                _ => 0,
                            } | !ty_mask(ty);
                            if kz != !ty_mask(ty) {
                                let mut fd = ValFact::for_type(ty);
                                fd.known_zeros = kz;
                                set_def_fact(d, ty, &fd, scratch);
                            }
                        }
                    }
                    _ if !do_fold => {}
                    Op::VSplat(a) => {
                        if scratch.val_kind[a.0 as usize] == VK_INT {
                            scratch.val_kind[d] = VK_VSPLAT_INT;
                            scratch.val_data[d] = scratch.val_data[a.0 as usize];
                        }
                    }
                    Op::VShl(a, b) | Op::VLShr(a, b) | Op::VAShr(a, b) => {
                        if scratch.val_kind[b.0 as usize] == VK_VSPLAT_INT {
                            let lane_bits: u8 = match ty {
                                IrType::V128(
                                    lane @ (V128Lane::I16x8 | V128Lane::I32x4 | V128Lane::I64x2),
                                ) => (lane.elem_bytes() * 8) as u8,
                                IrType::V256(lane @ (V256Lane::I16x16 | V256Lane::I32x8)) => {
                                    (lane.elem_bytes() * 8) as u8
                                }
                                _ => 0,
                            };
                            if lane_bits != 0 {
                                let imm = (scratch.val_data[b.0 as usize] as u8) & (lane_bits - 1);
                                inst.op = match inst.op {
                                    Op::VShl(..) => Op::VShlImm(a, imm),
                                    Op::VLShr(..) => Op::VLShrImm(a, imm),
                                    _ => Op::VAShrImm(a, imm),
                                };
                            }
                        }
                    }
                    Op::Add(mut a, mut b)
                    | Op::Sub(mut a, mut b)
                    | Op::Mul(mut a, mut b)
                    | Op::And(mut a, mut b)
                    | Op::Or(mut a, mut b)
                    | Op::Xor(mut a, mut b)
                    | Op::Shl(mut a, mut b)
                    | Op::LShr(mut a, mut b)
                    | Op::AShr(mut a, mut b)
                    | Op::SDiv(mut a, mut b)
                    | Op::UDiv(mut a, mut b)
                    | Op::SRem(mut a, mut b)
                    | Op::URem(mut a, mut b)
                    | Op::SAddTrap(mut a, mut b)
                    | Op::UAddTrap(mut a, mut b)
                    | Op::SSubTrap(mut a, mut b)
                    | Op::USubTrap(mut a, mut b)
                    | Op::SMulTrap(mut a, mut b)
                    | Op::UMulTrap(mut a, mut b) => {
                        let (mut ak, mut bk) = (
                            scratch.val_kind[a.0 as usize],
                            scratch.val_kind[b.0 as usize],
                        );
                        if (ak | bk) == 0 {
                            if a == b {
                                match inst.op {
                                    Op::Sub(..)
                                    | Op::SSubTrap(..)
                                    | Op::USubTrap(..)
                                    | Op::Xor(..) => {
                                        inst.op = Op::ConstInt(0);
                                    }
                                    Op::And(..) | Op::Or(..) => replaced_with = a,
                                    _ => {}
                                }
                            }
                        } else {
                            if ak == VK_INT
                                && bk != VK_INT
                                && matches!(
                                    inst.op,
                                    Op::Add(..)
                                        | Op::Mul(..)
                                        | Op::And(..)
                                        | Op::Or(..)
                                        | Op::Xor(..)
                                        | Op::SAddTrap(..)
                                        | Op::UAddTrap(..)
                                        | Op::SMulTrap(..)
                                        | Op::UMulTrap(..)
                                )
                                && func.val_ty(a) == func.val_ty(b)
                            {
                                std::mem::swap(&mut a, &mut b);
                                std::mem::swap(&mut ak, &mut bk);
                                inst.op = match inst.op {
                                    Op::Add(..) => Op::Add(a, b),
                                    Op::Mul(..) => Op::Mul(a, b),
                                    Op::And(..) => Op::And(a, b),
                                    Op::Or(..) => Op::Or(a, b),
                                    Op::Xor(..) => Op::Xor(a, b),
                                    Op::SAddTrap(..) => Op::SAddTrap(a, b),
                                    Op::UAddTrap(..) => Op::UAddTrap(a, b),
                                    Op::SMulTrap(..) => Op::SMulTrap(a, b),
                                    _ => Op::UMulTrap(a, b),
                                };
                            }
                            let (av, bv) = (
                                scratch.val_data[a.0 as usize],
                                scratch.val_data[b.0 as usize],
                            );
                            if ak == VK_INT && bk == VK_INT {
                                if let Some(r) = fold_const_int_bin(inst.op, ty, av, bv) {
                                    inst.op = Op::ConstInt(r as i64);
                                }
                            } else if bk == VK_INT {
                                let m = ty_mask(ty);
                                match inst.op {
                                    Op::Add(..) | Op::SAddTrap(..) | Op::UAddTrap(..) if bv == 0 => {
                                        replaced_with = a;
                                    }
                                    Op::Sub(..)
                                    | Op::SSubTrap(..)
                                    | Op::USubTrap(..)
                                    | Op::Or(..)
                                    | Op::Xor(..)
                                    | Op::Shl(..)
                                    | Op::LShr(..)
                                    | Op::AShr(..)
                                        if (bv & m) == 0 =>
                                    {
                                        replaced_with = a;
                                    }
                                    Op::Mul(..)
                                    | Op::SMulTrap(..)
                                    | Op::UMulTrap(..)
                                    | Op::SDiv(..)
                                    | Op::UDiv(..)
                                        if bv == 1 =>
                                    {
                                        replaced_with = a;
                                    }
                                    Op::Mul(..) | Op::SMulTrap(..) | Op::UMulTrap(..) if bv == 0 => {
                                        inst.op = Op::ConstInt(0);
                                    }
                                    Op::And(..) if (bv & m) == 0 => inst.op = Op::ConstInt(0),
                                    Op::SRem(..) | Op::URem(..) if bv == 1 => {
                                        inst.op = Op::ConstInt(0);
                                    }
                                    Op::Add(..) => {
                                        if let Some(ai) = get_def_inst(
                                            a,
                                            &func.val_def,
                                            &func.insts,
                                            &scratch.hoist_insts,
                                        ) {
                                            match ai.op {
                                                Op::Add(x, y)
                                                    if func.val_ty(x) == ty
                                                        && scratch.val_kind[y.0 as usize] == VK_INT
                                                        && (scratch.val_data[y.0 as usize] as i64)
                                                            .wrapping_add(bv as i64)
                                                            == 0 =>
                                                {
                                                    replaced_with = x;
                                                }
                                                Op::Sub(x, y)
                                                    if func.val_ty(x) == ty
                                                        && scratch.val_kind[y.0 as usize] == VK_INT
                                                        && (scratch.val_data[y.0 as usize] as i64)
                                                            == bv as i64 =>
                                                {
                                                    replaced_with = x;
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            } else if ak == VK_INT {
                                match inst.op {
                                    Op::Add(..) | Op::SAddTrap(..) | Op::UAddTrap(..)
                                        if av == 0 && ty != IrType::Ptr =>
                                    {
                                        replaced_with = b;
                                    }
                                    Op::Mul(..) | Op::SMulTrap(..) | Op::UMulTrap(..) if av == 0 => {
                                        inst.op = Op::ConstInt(0);
                                    }
                                    Op::Mul(..) | Op::SMulTrap(..) | Op::UMulTrap(..) if av == 1 => {
                                        replaced_with = b;
                                    }
                                    _ => {}
                                }
                            } else if a == b {
                                match inst.op {
                                    Op::Sub(..)
                                    | Op::SSubTrap(..)
                                    | Op::USubTrap(..)
                                    | Op::Xor(..) => {
                                        inst.op = Op::ConstInt(0);
                                    }
                                    Op::And(..) | Op::Or(..) => replaced_with = a,
                                    _ => {}
                                }
                            }

                            // Sparse `ValFact` transfer for surviving binops.
                            if replaced_with == ValueId::NONE && !matches!(inst.op, Op::ConstInt(_)) {
                                if ty == IrType::Ptr {
                                    if track_align && matches!(inst.op, Op::Add(..)) {
                                        let za = match ak {
                                            VK_FACT => scratch.fact_pool[av as usize].known_zeros,
                                            VK_SLOT_ADDR => {
                                                let s = av as usize;
                                                if s < func.slots.len() {
                                                    func.slots[s].align.saturating_sub(1) as u64
                                                } else {
                                                    0
                                                }
                                            }
                                            VK_INT => !av,
                                            _ => 0,
                                        };
                                        let zb = match bk {
                                            VK_FACT => scratch.fact_pool[bv as usize].known_zeros,
                                            VK_SLOT_ADDR => {
                                                let s = bv as usize;
                                                if s < func.slots.len() {
                                                    func.slots[s].align.saturating_sub(1) as u64
                                                } else {
                                                    0
                                                }
                                            }
                                            VK_INT => !bv,
                                            _ => 0,
                                        };
                                        let tz = (!za).trailing_zeros().min((!zb).trailing_zeros());
                                        if tz > 0 {
                                            let mut fd = ValFact::TOP;
                                            fd.known_zeros = if tz >= 64 {
                                                u64::MAX
                                            } else {
                                                (1u64 << tz) - 1
                                            };
                                            set_def_fact(d, ty, &fd, scratch);
                                        }
                                    }
                                } else if ty.is_int() {
                                    let m = ty_mask(ty);
                                    if ak == VK_FACT || bk == VK_FACT {
                                        if !matches!(
                                            inst.op,
                                            Op::Xor(..)
                                                | Op::SDiv(..)
                                                | Op::UDiv(..)
                                                | Op::SRem(..)
                                                | Op::AShr(..)
                                        ) {
                                            transfer_binop_fact(
                                                &mut inst, ii, has_meta, func, scratch,
                                            );
                                        }
                                    } else if bk == VK_INT {
                                        let bv_m = bv & m;
                                        match inst.op {
                                            Op::And(..) => {
                                                let mut fd = ValFact::for_type(ty);
                                                fd.u_hi = bv_m;
                                                fd.known_zeros = !bv_m;
                                                fact_sync_nonneg(&mut fd, ty);
                                                set_def_fact(d, ty, &fd, scratch);
                                            }
                                            Op::LShr(..) if bv_m < ty_bits(ty) => {
                                                let sh = bv_m as u32;
                                                let mut fd = ValFact::for_type(ty);
                                                fd.u_hi = m >> sh;
                                                fd.known_zeros = !(m >> sh);
                                                fact_sync_nonneg(&mut fd, ty);
                                                set_def_fact(d, ty, &fd, scratch);
                                            }
                                            Op::URem(..) if bv_m > 0 => {
                                                let mut fd = ValFact::for_type(ty);
                                                fd.u_hi = (bv_m - 1).min(m);
                                                fact_sync_nonneg(&mut fd, ty);
                                                set_def_fact(d, ty, &fd, scratch);
                                            }
                                            Op::Shl(..) if track_align && bv_m > 0 && bv_m < ty_bits(ty) => {
                                                let mut fd = ValFact::for_type(ty);
                                                fd.known_zeros = ((1u64 << (bv_m as u32)) - 1) | !m;
                                                set_def_fact(d, ty, &fd, scratch);
                                            }
                                            Op::Mul(..) if track_align && bv_m.trailing_zeros() > 0 => {
                                                let tz = bv_m.trailing_zeros();
                                                let mut fd = ValFact::for_type(ty);
                                                fd.known_zeros =
                                                    (if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 }) | !m;
                                                set_def_fact(d, ty, &fd, scratch);
                                            }
                                            Op::USubTrap(..) if bv_m <= u32::MAX as u64 => {
                                                let mut fd = ValFact::for_type(ty);
                                                set_provenance(&mut fd, a, bv_m as u32, false);
                                                set_def_fact(d, ty, &fd, scratch);
                                            }
                                            _ => {}
                                        }
                                    } else if ak == VK_INT
                                        && matches!(inst.op, Op::USubTrap(..))
                                        && (av & m) == m
                                    {
                                        inst.op = Op::Sub(a, b);
                                        if has_meta
                                            && func.inst_meta[ii].1 == OriginTag::OverflowTrap
                                        {
                                            func.inst_meta[ii].1 = OriginTag::UserWork;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Op::Neg(a) | Op::Not(a) => {
                        if scratch.val_kind[a.0 as usize] == VK_INT {
                            let av = scratch.val_data[a.0 as usize];
                            let v = if matches!(inst.op, Op::Neg(..)) {
                                ((av as i64).wrapping_neg() as u64) & ty_mask(ty)
                            } else {
                                (!av) & ty_mask(ty)
                            };
                            inst.op = Op::ConstInt(v as i64);
                        }
                    }
                    Op::Ctz(a) | Op::Clz(a) | Op::Popcnt(a) => {
                        let is64 = func.val_ty(a).is_64();
                        if scratch.val_kind[a.0 as usize] == VK_INT {
                            let x = scratch.val_data[a.0 as usize];
                            let r = match inst.op {
                                Op::Ctz(..) => if is64 { x.trailing_zeros() } else { (x as u32).trailing_zeros() },
                                Op::Clz(..) => if is64 { x.leading_zeros() } else { (x as u32).leading_zeros() },
                                _ => if is64 { x.count_ones() } else { (x as u32).count_ones() },
                            } as i64;
                            inst.op = Op::ConstInt(r);
                        } else {
                            let mut fd = ValFact::for_type(ty);
                            fd.u_hi = if is64 { 64 } else { 32 };
                            fact_sync_nonneg(&mut fd, ty);
                            set_def_fact(d, ty, &fd, scratch);
                        }
                    }
                    Op::SExt(a) => {
                        let st = func.val_ty(a);
                        let ak = scratch.val_kind[a.0 as usize];
                        if ak == VK_INT {
                            let x = scratch.val_data[a.0 as usize] as i64;
                            let r = match st {
                                IrType::I8 => (x as i8) as i64,
                                IrType::I16 => (x as i16) as i64,
                                IrType::I32 => (x as i32) as i64,
                                _ => x,
                            };
                            inst.op = Op::ConstInt(((r as u64) & ty_mask(ty)) as i64);
                        } else {
                            let fa = get_fact(a, st, scratch);
                            let mut fd = ValFact::for_type(ty);
                            fd.s_lo = fa.s_lo;
                            fd.s_hi = fa.s_hi;
                            if fa.s_lo >= 0 {
                                fd.u_lo = fa.s_lo as u64;
                                fd.u_hi = fa.s_hi as u64;
                                fd.known_zeros = fa.known_zeros | !ty_mask(st);
                                fd.bound_len = fa.bound_len;
                                fd.bound_len2 = fa.bound_len2;
                                fd.slack = fa.slack;
                                fd.slack2 = fa.slack2;
                                fd.flags = fa.flags;
                                fd.flags2 = fa.flags2;
                            }
                            fact_sync_nonneg(&mut fd, ty);
                            set_def_fact(d, ty, &fd, scratch);
                        }
                    }
                    Op::ZExt(a) => {
                        let st = func.val_ty(a);
                        let ak = scratch.val_kind[a.0 as usize];
                        if ak == VK_INT {
                            let v = scratch.val_data[a.0 as usize] & ty_mask(st);
                            inst.op = Op::ConstInt(v as i64);
                        } else {
                            let fa = get_fact(a, st, scratch);
                            let mut fd = ValFact::for_type(ty);
                            fd.u_lo = fa.u_lo & ty_mask(st);
                            fd.u_hi = fa.u_hi.min(ty_mask(st));
                            fd.known_zeros = fa.known_zeros | !ty_mask(st);
                            fd.bound_len = fa.bound_len;
                            fd.bound_len2 = fa.bound_len2;
                            fd.slack = fa.slack;
                            fd.slack2 = fa.slack2;
                            fd.flags = fa.flags;
                            fd.flags2 = fa.flags2;
                            fact_sync_nonneg(&mut fd, ty);
                            set_def_fact(d, ty, &fd, scratch);
                        }
                    }
                    Op::Trunc(a) => {
                        let ak = scratch.val_kind[a.0 as usize];
                        if ak == VK_INT {
                            let v = scratch.val_data[a.0 as usize] & ty_mask(ty);
                            inst.op = Op::ConstInt(v as i64);
                        } else if ak == VK_FACT {
                            let m = ty_mask(ty);
                            let fa = scratch.fact_pool[scratch.val_data[a.0 as usize] as usize];
                            let mut fd = ValFact::for_type(ty);
                            fd.known_zeros = fa.known_zeros | !m;
                            if fa.u_hi <= m {
                                fd.u_lo = fa.u_lo;
                                fd.u_hi = fa.u_hi;
                                fd.bound_len = fa.bound_len;
                                fd.bound_len2 = fa.bound_len2;
                                fd.slack = fa.slack;
                                fd.slack2 = fa.slack2;
                                fd.flags = fa.flags & !(PROV_LT_ANY_U | PROV_LT_ANY_S);
                                fd.flags2 = fa.flags2;
                                if fd.u_hi < m {
                                    fd.flags |= PROV_LT_ANY_U;
                                }
                            }
                            fact_sync_nonneg(&mut fd, ty);
                            set_def_fact(d, ty, &fd, scratch);
                        }
                    }
                    Op::ICmp(cond, a, b) => {
                        let (ak, bk) = (
                            scratch.val_kind[a.0 as usize],
                            scratch.val_kind[b.0 as usize],
                        );
                        let res = if a == b {
                            Some(matches!(
                                cond,
                                ICmpCond::Eq | ICmpCond::Sle | ICmpCond::Sge | ICmpCond::Ule | ICmpCond::Uge
                            ))
                        } else if (ak | bk) == 0 {
                            None
                        } else if ak == VK_INT && bk == VK_INT {
                            let (av, bv) = (
                                scratch.val_data[a.0 as usize],
                                scratch.val_data[b.0 as usize],
                            );
                            let (sx, sy, ux, uy) = match func.val_ty(a) {
                                IrType::I8 => (av as i8 as i64, bv as i8 as i64, av as u8 as u64, bv as u8 as u64),
                                IrType::I16 => (av as i16 as i64, bv as i16 as i64, av as u16 as u64, bv as u16 as u64),
                                IrType::I32 => (av as i32 as i64, bv as i32 as i64, av as u32 as u64, bv as u32 as u64),
                                _ => (av as i64, bv as i64, av, bv),
                            };
                            Some(match cond {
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
                            })
                        } else if ak == VK_FACT || bk == VK_FACT {
                            fold_icmp_fact(cond, a, b, func, scratch)
                        } else if bk == VK_INT
                            && (scratch.val_data[b.0 as usize] & ty_mask(func.val_ty(a))) == 0
                        {
                            match cond {
                                ICmpCond::Ult => Some(false),
                                ICmpCond::Uge => Some(true),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some(r) = res {
                            inst.op = Op::ConstInt(r as i64);
                        }
                    }
                    Op::FAdd(a, b)
                    | Op::FSub(a, b)
                    | Op::FMul(a, b)
                    | Op::FDiv(a, b)
                    | Op::FMin(a, b)
                    | Op::FMax(a, b) => {
                        let (ak, bk) = (scratch.val_kind[a.0 as usize], scratch.val_kind[b.0 as usize]);
                        let (av, bv) = (scratch.val_data[a.0 as usize], scratch.val_data[b.0 as usize]);
                        let one = if ty == IrType::F32 { 1.0f32.to_bits() as u64 } else { 1.0f64.to_bits() };
                        if ak == VK_FLOAT && bk == VK_FLOAT {
                            let bits = if ty == IrType::F32 {
                                let (x, y) = (f32::from_bits(av as u32), f32::from_bits(bv as u32));
                                match inst.op {
                                    Op::FAdd(..) => x + y, Op::FSub(..) => x - y, Op::FMul(..) => x * y,
                                    Op::FDiv(..) => x / y, Op::FMin(..) => x.min(y), _ => x.max(y),
                                }.to_bits() as u64
                            } else {
                                let (x, y) = (f64::from_bits(av), f64::from_bits(bv));
                                match inst.op {
                                    Op::FAdd(..) => x + y, Op::FSub(..) => x - y, Op::FMul(..) => x * y,
                                    Op::FDiv(..) => x / y, Op::FMin(..) => x.min(y), _ => x.max(y),
                                }.to_bits()
                            };
                            inst.op = Op::ConstFloat(bits);
                        } else if matches!(inst.op, Op::FMul(..) | Op::FDiv(..)) && bk == VK_FLOAT && bv == one {
                            replaced_with = a;
                        } else if matches!(inst.op, Op::FMul(..)) && ak == VK_FLOAT && av == one {
                            replaced_with = b;
                        }
                    }
                    Op::FNeg(a)
                    | Op::FAbs(a)
                    | Op::FSqrt(a)
                    | Op::FFloor(a)
                    | Op::FCeil(a)
                    | Op::FRound(a)
                    | Op::FTrunc(a) => {
                        if scratch.val_kind[a.0 as usize] == VK_FLOAT {
                            let av = scratch.val_data[a.0 as usize];
                            let bits = if ty == IrType::F32 {
                                let x = f32::from_bits(av as u32);
                                match inst.op {
                                    Op::FNeg(..) => -x, Op::FAbs(..) => x.abs(), Op::FSqrt(..) => x.sqrt(),
                                    Op::FFloor(..) => x.floor(), Op::FCeil(..) => x.ceil(), Op::FRound(..) => x.round(), _ => x.trunc(),
                                }.to_bits() as u64
                            } else {
                                let x = f64::from_bits(av);
                                match inst.op {
                                    Op::FNeg(..) => -x, Op::FAbs(..) => x.abs(), Op::FSqrt(..) => x.sqrt(),
                                    Op::FFloor(..) => x.floor(), Op::FCeil(..) => x.ceil(), Op::FRound(..) => x.round(), _ => x.trunc(),
                                }.to_bits()
                            };
                            inst.op = Op::ConstFloat(bits);
                        }
                    }
                    Op::FFma(a, b, c) => {
                        if scratch.val_kind[a.0 as usize] == VK_FLOAT
                            && scratch.val_kind[b.0 as usize] == VK_FLOAT
                            && scratch.val_kind[c.0 as usize] == VK_FLOAT
                        {
                            let (av, bv, cv) = (
                                scratch.val_data[a.0 as usize],
                                scratch.val_data[b.0 as usize],
                                scratch.val_data[c.0 as usize],
                            );
                            let bits = if ty == IrType::F32 {
                                f32::from_bits(av as u32).mul_add(f32::from_bits(bv as u32), f32::from_bits(cv as u32)).to_bits() as u64
                            } else {
                                f64::from_bits(av).mul_add(f64::from_bits(bv), f64::from_bits(cv)).to_bits()
                            };
                            inst.op = Op::ConstFloat(bits);
                        }
                    }
                    Op::FCmp(cond, a, b) => {
                        if scratch.val_kind[a.0 as usize] == VK_FLOAT
                            && scratch.val_kind[b.0 as usize] == VK_FLOAT
                        {
                            let (av, bv) = (scratch.val_data[a.0 as usize], scratch.val_data[b.0 as usize]);
                            let r = if func.val_ty(a) == IrType::F32 {
                                let (x, y) = (f32::from_bits(av as u32), f32::from_bits(bv as u32));
                                match cond { FCmpCond::Eq => x == y, FCmpCond::Ne => x != y, FCmpCond::Lt => x < y, FCmpCond::Le => x <= y, FCmpCond::Gt => x > y, FCmpCond::Ge => x >= y }
                            } else {
                                let (x, y) = (f64::from_bits(av), f64::from_bits(bv));
                                match cond { FCmpCond::Eq => x == y, FCmpCond::Ne => x != y, FCmpCond::Lt => x < y, FCmpCond::Le => x <= y, FCmpCond::Gt => x > y, FCmpCond::Ge => x >= y }
                            };
                            inst.op = Op::ConstInt(r as i64);
                        }
                    }
                    Op::IntToFloat { src, signed } if scratch.val_kind[src.0 as usize] == VK_INT => {
                        let av = scratch.val_data[src.0 as usize];
                        let st = func.val_ty(src);
                        let bits = if signed {
                            let s = match st { IrType::I8 => (av as i8) as i64, IrType::I16 => (av as i16) as i64, IrType::I32 => (av as i32) as i64, _ => av as i64 };
                            if ty == IrType::F32 { (s as f32).to_bits() as u64 } else { (s as f64).to_bits() }
                        } else {
                            let u = av & ty_mask(st);
                            if ty == IrType::F32 { (u as f32).to_bits() as u64 } else { (u as f64).to_bits() }
                        };
                        inst.op = Op::ConstFloat(bits);
                    }
                    Op::FloatToInt { src, signed } if scratch.val_kind[src.0 as usize] == VK_FLOAT => {
                        let av = scratch.val_data[src.0 as usize];
                        let f = if func.val_ty(src) == IrType::F32 { f32::from_bits(av as u32) as f64 } else { f64::from_bits(av) };
                        if f.is_finite() {
                            let v = if signed { f as i64 as u64 } else { f as u64 };
                            inst.op = Op::ConstInt((v & ty_mask(ty)) as i64);
                        }
                    }
                    Op::Select { cond, a: sa, b: sb } => {
                        if sa == sb {
                            replaced_with = sa;
                        } else if scratch.val_kind[cond.0 as usize] == VK_INT {
                            replaced_with = if (scratch.val_data[cond.0 as usize]
                                & ty_mask(func.val_ty(cond)))
                                != 0
                            {
                                sa
                            } else {
                                sb
                            };
                        } else if ty.is_int() {
                            let (sak, sbk) = (
                                scratch.val_kind[sa.0 as usize],
                                scratch.val_kind[sb.0 as usize],
                            );
                            let mut mm_kind = 0u8; // 1=u_min, 2=s_min, 3=s_max
                            if let Some(cinst) =
                                get_def_inst(cond, &func.val_def, &func.insts, &scratch.hoist_insts)
                                && let Op::ICmp(cc, lhs, rhs) = cinst.op
                            {
                                if (matches!(cc, ICmpCond::Ult | ICmpCond::Ule) && sa == lhs && sb == rhs)
                                    || (matches!(cc, ICmpCond::Ugt | ICmpCond::Uge) && sa == rhs && sb == lhs)
                                {
                                    mm_kind = 1;
                                } else if (matches!(cc, ICmpCond::Slt | ICmpCond::Sle) && sa == lhs && sb == rhs)
                                    || (matches!(cc, ICmpCond::Sgt | ICmpCond::Sge) && sa == rhs && sb == lhs)
                                {
                                    mm_kind = 2;
                                } else if (matches!(cc, ICmpCond::Sgt | ICmpCond::Sge) && sa == lhs && sb == rhs)
                                    || (matches!(cc, ICmpCond::Slt | ICmpCond::Sle) && sa == rhs && sb == lhs)
                                {
                                    mm_kind = 3;
                                }
                            }
                            if mm_kind != 0
                                || (matches!(sak, VK_FACT | VK_INT)
                                    && matches!(sbk, VK_FACT | VK_INT))
                            {
                                transfer_select_fact(d, ty, sa, sb, mm_kind, scratch);
                            }
                        }
                    }
                    _ => {}
                }

                if replaced_with != ValueId::NONE {
                    scratch.repl[d] = replaced_with;
                    scratch.val_kind[d] = scratch.val_kind[replaced_with.0 as usize];
                    scratch.val_data[d] = scratch.val_data[replaced_with.0 as usize];
                    func.insts[ii].op = Op::Nop;
                    any_replaced = true;
                    any_nop = true;
                    continue;
                }
                if let Op::ConstInt(c) = inst.op {
                    scratch.val_kind[d] = VK_INT;
                    scratch.val_data[d] = (c as u64) & ty_mask(ty);
                    if has_meta && func.inst_meta[ii].1 == OriginTag::OverflowTrap {
                        func.inst_meta[ii].1 = OriginTag::UserWork;
                    }
                } else if let Op::ConstFloat(bits) = inst.op {
                    scratch.val_kind[d] = VK_FLOAT;
                    scratch.val_data[d] = bits;
                }
            }

            // Pressure- and call-aware single-pass transitive LICM (capped at 6 hoists/loop).
            if has_loops && cur_loop != 0 {
                let hoist_ops = match inst.op {
                    Op::ConstFloat(bits) if bits != 0 => Some((ValueId::NONE, ValueId::NONE)),
                    Op::VSplat(a)
                    | Op::VShlImm(a, _)
                    | Op::VLShrImm(a, _)
                    | Op::VAShrImm(a, _)
                    | Op::FSqrt(a)
                    | Op::VSqrt(a)
                    | Op::VStep(a) => Some((a, ValueId::NONE)),
                    Op::FDiv(a, b) | Op::VDiv(a, b) | Op::VPermuteU8 { lut: a, idx: b, .. } => {
                        Some((a, b))
                    }
                    Op::Add(a, b)
                        if ty == IrType::Ptr
                            && (scratch.val_kind[a.0 as usize] == VK_INT
                                || scratch.val_kind[b.0 as usize] == VK_INT) =>
                    {
                        Some((a, b))
                    }
                    _ => None,
                };
                if let Some((ha, hb)) = hoist_ops {
                    let mut target_lp = 0usize;
                    let mut hoist_splat_const = ValueId::NONE;
                    let mut lp_i = cur_loop;
                    while lp_i != 0 {
                        let pre = scratch.loop_preheader[lp_i];
                        if pre == u32::MAX
                            || scratch.loop_has_call[lp_i] != 0
                            || scratch.loop_hoist_count[lp_i] >= 6
                            || ((pre & 0x8000_0000) != 0
                                && !matches!(inst.op, Op::VSplat(_) | Op::ConstFloat(_)))
                        {
                            break;
                        }
                        let lp = scratch.loop_forest.loops[lp_i];
                        let inv = if ha == ValueId::NONE {
                            true
                        } else if hb == ValueId::NONE {
                            if !lp.contains_lpos(scratch.val_def_lpos[ha.0 as usize]) {
                                true
                            } else if matches!(inst.op, Op::VSplat(_))
                                && let Some(ci) = get_def_inst(
                                    ha,
                                    &func.val_def,
                                    &func.insts,
                                    &scratch.hoist_insts,
                                )
                                && matches!(ci.op, Op::ConstInt(_) | Op::ConstFloat(0))
                            {
                                hoist_splat_const = ha;
                                true
                            } else {
                                false
                            }
                        } else {
                            let a_inv = !lp.contains_lpos(scratch.val_def_lpos[ha.0 as usize]);
                            let b_inv = !lp.contains_lpos(scratch.val_def_lpos[hb.0 as usize]);
                            if a_inv && b_inv {
                                true
                            } else if matches!(inst.op, Op::Add(..)) && a_inv && !b_inv
                                && scratch.val_kind[hb.0 as usize] == VK_INT
                            {
                                hoist_splat_const = hb;
                                true
                            } else if matches!(inst.op, Op::Add(..)) && b_inv && !a_inv
                                && scratch.val_kind[ha.0 as usize] == VK_INT
                            {
                                hoist_splat_const = ha;
                                true
                            } else {
                                false
                            }
                        };
                        if !inv {
                            break;
                        }
                        target_lp = lp_i;
                        lp_i = lp.parent as usize;
                    }
                    if target_lp != 0 {
                        let pre = (scratch.loop_preheader[target_lp] & 0x7FFF_FFFF) as usize;
                        if let Op::ConstFloat(bits) = inst.op {
                            let mut hi = scratch.hoist_head[pre];
                            let mut dup = ValueId::NONE;
                            while hi != u32::MAX {
                                let h = scratch.hoist_insts[hi as usize];
                                if h.ty == ty && matches!(h.op, Op::ConstFloat(b) if b == bits) {
                                    dup = h.dst;
                                    break;
                                }
                                hi = scratch.hoist_next[hi as usize];
                            }
                            if dup != ValueId::NONE {
                                scratch.repl[d] = dup;
                                func.insts[ii].op = Op::Nop;
                                any_replaced = true;
                                any_nop = true;
                                continue;
                            }
                        }
                        if hoist_splat_const != ValueId::NONE {
                            let c_def = func.val_def[hoist_splat_const.0 as usize];
                            if c_def != u32::MAX && (c_def & HOIST_DEF_BIT) == 0 {
                                let c_inst = func.insts[c_def as usize];
                                func.insts[c_def as usize].op = Op::Nop;
                                func.insts[c_def as usize].dst = ValueId::NONE;
                                let chi = scratch.hoist_insts.len() as u32;
                                scratch.hoist_insts.push(c_inst);
                                if has_meta {
                                    scratch.hoist_meta.push(func.inst_meta[c_def as usize]);
                                }
                                scratch.hoist_next.push(u32::MAX);
                                if scratch.hoist_head[pre] == u32::MAX {
                                    scratch.hoist_head[pre] = chi;
                                } else {
                                    scratch.hoist_next[scratch.hoist_tail[pre] as usize] = chi;
                                }
                                scratch.hoist_tail[pre] = chi;
                                func.val_def[hoist_splat_const.0 as usize] = chi | HOIST_DEF_BIT;
                                scratch.val_def_lpos[hoist_splat_const.0 as usize] =
                                    scratch.loop_forest.block_lpos[pre];
                            }
                        }
                        scratch.loop_hoist_count[target_lp] += 1;
                        let h_idx = scratch.hoist_insts.len() as u32;
                        scratch.hoist_insts.push(inst);
                        if has_meta {
                            scratch.hoist_meta.push(func.inst_meta[ii]);
                        }
                        scratch.hoist_next.push(u32::MAX);
                        if scratch.hoist_head[pre] == u32::MAX {
                            scratch.hoist_head[pre] = h_idx;
                        } else {
                            scratch.hoist_next[scratch.hoist_tail[pre] as usize] = h_idx;
                        }
                        scratch.hoist_tail[pre] = h_idx;
                        func.insts[ii].op = Op::Nop;
                        func.insts[ii].dst = ValueId::NONE;
                        any_nop = true;
                        func.val_def[d] = h_idx | HOIST_DEF_BIT;
                        scratch.val_def_lpos[d] = scratch.loop_forest.block_lpos[pre];
                        add_inst_uses(func, inst, &mut scratch.use_counts);
                        continue;
                    }
                }
            }

            // Call-aware 4 KB Dominator GVN + local ConstInt cache.
            if do_cse {
                if let Op::ConstInt(c) = inst.op {
                    let key_u = c as u64;
                    let mut hit = ValueId::NONE;
                    for &(ku, tr, v) in &local_consts[..local_consts_len] {
                        if ku == key_u && tr == ty {
                            hit = v;
                            break;
                        }
                    }
                    if hit != ValueId::NONE {
                        scratch.repl[d] = hit;
                        func.insts[ii].op = Op::Nop;
                        any_replaced = true;
                        any_nop = true;
                        continue;
                    }
                    if local_consts_len < 16 {
                        local_consts[local_consts_len] = (key_u, ty, dst);
                        local_consts_len += 1;
                    }
                } else if let Some((k0, k1)) = gvn_key(inst) {
                    let (tag, mut slot) = gvn_hash(k0, k1);
                    let mut hit = ValueId::NONE;
                    for _ in 0..2 {
                        let entry = scratch.gvn_table[slot];
                        if entry.slot_gen != gvn_epoch {
                            if track_scope
                                && (gvn_epoch == saved_epoch
                                    || (entry.slot_gen >= func_base_gen
                                        && entry.slot_gen <= saved_epoch))
                            {
                                scratch.gvn_undo.push((slot as u16, entry));
                            }
                            scratch.gvn_table[slot] = GvnSlot { tag, slot_gen: gvn_epoch, val: dst };
                            break;
                        }
                        if entry.tag == tag
                            && let Some(prev_inst) = get_def_inst(
                                entry.val,
                                &func.val_def,
                                &func.insts,
                                &scratch.hoist_insts,
                            )
                            && gvn_key(prev_inst) == Some((k0, k1))
                        {
                            hit = entry.val;
                            break;
                        }
                        slot = (slot + 1) & GVN_MASK;
                    }
                    if hit != ValueId::NONE {
                        scratch.repl[d] = hit;
                        func.insts[ii].op = Op::Nop;
                        any_replaced = true;
                        any_nop = true;
                        continue;
                    }
                }
            }

            func.insts[ii] = inst;
            if has_loops {
                scratch.val_def_lpos[d] = cur_lpos;
            }
            add_inst_uses(func, inst, &mut scratch.use_counts);
        }

        // Rewrite & fold block terminator.
        let mut term = func.blocks[bi].term;
        if any_replaced {
            rewrite_term_uses_id(&mut term, &scratch.repl, &mut func.args);
        }
        if do_fold
            && let Term::BrIf { cond, then_bb, then_args, else_bb, else_args } = term
        {
            let known = if scratch.val_kind[cond.0 as usize] == VK_INT {
                Some((scratch.val_data[cond.0 as usize] & ty_mask(func.val_ty(cond))) != 0)
            } else {
                scratch.cond_guards.iter().find_map(|&(kc, kv)| (kc == cond).then_some(kv != 0))
            };
            if let Some(is_true) = known {
                let (target, args, dead_bb) = if is_true {
                    (then_bb, then_args, else_bb)
                } else {
                    (else_bb, else_args, then_bb)
                };
                term = Term::Br { target, args };
                cfg_simplified = true;
                if nblocks > 1
                    && dead_bb != target
                    && (dead_bb.0 as usize) < nblocks
                    && scratch.dom.pred_counts[dead_bb.0 as usize] == 1
                {
                    scratch.block_state[dead_bb.0 as usize] = 2;
                }
            }
        }
        func.blocks[bi].term = term;
        update_term_uses(term, &func.args, &mut scratch.use_counts, true);

        if is_dom_leaf {
            if track_scope {
                while scratch.gvn_undo.len() > saved_gu as usize {
                    let (slot, prev) = scratch.gvn_undo.pop().unwrap();
                    scratch.gvn_table[slot as usize] = prev;
                }
                while scratch.mem_undo.len() > saved_mu as usize {
                    let (idx, prev) = scratch.mem_undo.pop().unwrap();
                    mem_entries[idx as usize] = prev;
                }
                mem_live = saved_live;
                mem_slot_mask = saved_smask;
                mem_meta_mask = saved_mmask;
                while scratch.fact_undo.len() > saved_fu as usize {
                    let (v, prev_k, prev_d) = scratch.fact_undo.pop().unwrap();
                    scratch.val_kind[v.0 as usize] = prev_k;
                    scratch.val_data[v.0 as usize] = prev_d;
                }
                scratch.fact_pool.truncate(saved_fp as usize);
                scratch.cond_guards.truncate(saved_cl as usize);
                while scratch.repl_undo.len() > saved_ru as usize {
                    let (v, prev) = scratch.repl_undo.pop().unwrap();
                    scratch.repl[v.0 as usize] = prev;
                }
                gvn_epoch = saved_epoch;
            }
        } else {
            let mut child = scratch.dom.dom_first_child[bi];
            while child != u32::MAX {
                if scratch.block_state[child as usize] != 2 {
                    scratch.dom_dfs.push((child, 0));
                }
                child = scratch.dom.dom_next_sib[child as usize];
            }
        }
    }

    // =========================================================================
    // STAGE 2: Reachability + Dead Params + Reverse RPO Backward Sweep + Compaction
    // =========================================================================
    let mut cfg_changed = false;
    scratch.block_keep.clear();
    scratch.block_keep.resize(nblocks, u32::MAX);
    scratch.rpo_work.clear();

    if !cfg_simplified && nblocks == scratch.dom.rpo.len() {
        for bi in 0..nblocks {
            scratch.block_keep[bi] = bi as u32;
        }
        scratch.rpo_work.extend_from_slice(&scratch.dom.rpo);
    } else {
        scratch.dom_dfs.clear();
        scratch.dom_dfs.push((0, 0));
        scratch.block_keep[0] = 0;
        while let Some((b, st)) = scratch.dom_dfs.pop() {
            if st == 1 {
                scratch.rpo_work.push(b);
                continue;
            }
            scratch.dom_dfs.push((b, 1));
            match func.blocks[b as usize].term {
                Term::Br { target, .. } => {
                    let t = target.0 as usize;
                    if t < nblocks && scratch.block_keep[t] == u32::MAX {
                        scratch.block_keep[t] = 0;
                        scratch.dom_dfs.push((target.0, 0));
                    }
                }
                Term::BrIf { then_bb, else_bb, .. } => {
                    for target in [else_bb, then_bb] {
                        let t = target.0 as usize;
                        if t < nblocks && scratch.block_keep[t] == u32::MAX {
                            scratch.block_keep[t] = 0;
                            scratch.dom_dfs.push((target.0, 0));
                        }
                    }
                }
                _ => {}
            }
        }
        scratch.rpo_work.reverse();
        if scratch.rpo_work.len() < nblocks {
            cfg_changed = true;
            for bi in 0..nblocks {
                if scratch.block_keep[bi] == u32::MAX && (nblocks == 1 || scratch.block_state[bi] == 1)
                {
                    for ii in func.blocks[bi].insts_range() {
                        let inst = func.insts[ii];
                        if !inst.is_nop() {
                            sub_inst_uses(func, inst, &mut scratch.use_counts);
                        }
                    }
                    if bi < scratch.hoist_head.len() {
                        let mut hi = scratch.hoist_head[bi];
                        while hi != u32::MAX {
                            let inst = scratch.hoist_insts[hi as usize];
                            if !inst.is_nop() {
                                sub_inst_uses(func, inst, &mut scratch.use_counts);
                            }
                            hi = scratch.hoist_next[hi as usize];
                        }
                    }
                    update_term_uses(func.blocks[bi].term, &func.args, &mut scratch.use_counts, false);
                }
            }
        }
    }

    // Strip unused non-entry block parameters.
    if do_dce && nblocks > 1 {
        for _ in 0..8 {
            let mut any_dead_param = false;
            for &bi_u32 in &scratch.rpo_work {
                if bi_u32 != 0
                    && func.block_params[func.blocks[bi_u32 as usize].params_range()]
                        .iter()
                        .any(|&p| scratch.use_counts[p.0 as usize] == 0)
                {
                    any_dead_param = true;
                    break;
                }
            }
            if !any_dead_param {
                break;
            }
            scratch.dead_param_flag.clear();
            scratch.dead_param_flag.resize(nblocks, 0);
            for &bi_u32 in &scratch.rpo_work {
                let bi = bi_u32 as usize;
                if bi != 0
                    && func.block_params[func.blocks[bi].params_range()]
                        .iter()
                        .any(|&p| scratch.use_counts[p.0 as usize] == 0)
                {
                    scratch.dead_param_flag[bi] = 1;
                }
            }
            scratch.dropped_args.clear();
            for &bi_u32 in &scratch.rpo_work {
                let bi = bi_u32 as usize;
                let mut term = func.blocks[bi].term;
                let changed = match &mut term {
                    Term::Br { target, args } => compact_dce_edge_args(
                        &func.blocks, &func.block_params, &mut func.args,
                        &scratch.dead_param_flag, &scratch.use_counts, &mut scratch.dropped_args,
                        *target, args, 1,
                    ),
                    Term::BrIf { then_bb, then_args, else_bb, else_args, .. } => {
                        let shared = then_bb == else_bb && then_args.start == else_args.start && then_args.len > 0;
                        let c1 = compact_dce_edge_args(
                            &func.blocks, &func.block_params, &mut func.args,
                            &scratch.dead_param_flag, &scratch.use_counts, &mut scratch.dropped_args,
                            *then_bb, then_args, if shared { 2 } else { 1 },
                        );
                        if c1 && shared {
                            else_args.len = then_args.len;
                        }
                        let c2 = !shared && compact_dce_edge_args(
                            &func.blocks, &func.block_params, &mut func.args,
                            &scratch.dead_param_flag, &scratch.use_counts, &mut scratch.dropped_args,
                            *else_bb, else_args, 1,
                        );
                        c1 || c2
                    }
                    _ => false,
                };
                if changed {
                    func.blocks[bi].term = term;
                }
            }
            for &bi_u32 in &scratch.rpo_work {
                let bi = bi_u32 as usize;
                if bi == 0 || scratch.dead_param_flag[bi] == 0 {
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
            for &av in &scratch.dropped_args {
                scratch.use_counts[av.0 as usize] = scratch.use_counts[av.0 as usize].saturating_sub(1);
            }
        }
    }

    // Reverse RPO backward sweep: cascading DCE + dead-slot stores + jump threading.
    scratch.redir.clear();
    if do_peep && nblocks > 2 {
        scratch.redir.resize(nblocks, u32::MAX);
    }
    let mut has_live_slot_addr = false;
    let mut any_threaded = false;
    let mut any_redir = false;

    for ridx in (0..scratch.rpo_work.len()).rev() {
        let bi_u32 = scratch.rpo_work[ridx];
        let bi = bi_u32 as usize;
        if scratch.block_keep[bi] == u32::MAX {
            continue;
        }
        if any_redir {
            match &mut func.blocks[bi].term {
                Term::Br { target, args } if args.len == 0 => {
                    let nt = resolve_redir(*target, &mut scratch.redir);
                    if nt != *target {
                        *target = nt;
                        any_threaded = true;
                    }
                }
                Term::BrIf { then_bb, then_args, else_bb, else_args, .. } => {
                    if then_args.len == 0 {
                        let nt = resolve_redir(*then_bb, &mut scratch.redir);
                        if nt != *then_bb {
                            *then_bb = nt;
                            any_threaded = true;
                        }
                    }
                    if else_args.len == 0 {
                        let nt = resolve_redir(*else_bb, &mut scratch.redir);
                        if nt != *else_bb {
                            *else_bb = nt;
                            any_threaded = true;
                        }
                    }
                }
                _ => {}
            }
        }

        let mut live_count = 0u32;
        if bi < scratch.hoist_head.len() && scratch.hoist_head[bi] != u32::MAX {
            let mut hstack = [0u32; 32];
            let mut hlen = 0usize;
            let mut hi = scratch.hoist_head[bi];
            while hi != u32::MAX {
                if hlen < 32 {
                    hstack[hlen] = hi;
                    hlen += 1;
                } else {
                    live_count += 1;
                }
                hi = scratch.hoist_next[hi as usize];
            }
            for k in (0..hlen).rev() {
                let idx = hstack[k] as usize;
                let inst = scratch.hoist_insts[idx];
                if inst.is_nop() {
                    continue;
                }
                if do_dce
                    && inst.dst != ValueId::NONE
                    && !inst.has_side_effects()
                    && scratch.use_counts[inst.dst.0 as usize] == 0
                {
                    sub_inst_uses(func, inst, &mut scratch.use_counts);
                    scratch.hoist_insts[idx].op = Op::Nop;
                } else {
                    if matches!(inst.op, Op::SlotAddr(_)) {
                        has_live_slot_addr = true;
                    }
                    live_count += 1;
                }
            }
        }

        for ii in func.blocks[bi].insts_range().rev() {
            let inst = func.insts[ii];
            if inst.is_nop() {
                continue;
            }
            if do_sroa
                && any_non_escaping_slot
                && let Op::Store { ptr, .. } = inst.op
                && scratch.val_kind[ptr.0 as usize] == VK_SLOT_ADDR
            {
                let s = scratch.val_data[ptr.0 as usize] as usize;
                if (scratch.slot_state[s] & (SLOT_NON_ESCAPING | SLOT_HAS_LIVE_LOAD))
                    == SLOT_NON_ESCAPING
                {
                    sub_inst_uses(func, inst, &mut scratch.use_counts);
                    func.insts[ii].op = Op::Nop;
                    any_nop = true;
                    continue;
                }
            }
            if do_dce && inst.dst != ValueId::NONE {
                if matches!(inst.op, Op::AtomicRmw { .. })
                    && scratch.use_counts[inst.dst.0 as usize] == 0
                {
                    func.insts[ii].dst = ValueId::NONE;
                    live_count += 1;
                    continue;
                }
                if !inst.has_side_effects() && scratch.use_counts[inst.dst.0 as usize] == 0 {
                    sub_inst_uses(func, inst, &mut scratch.use_counts);
                    func.insts[ii].op = Op::Nop;
                    any_nop = true;
                    continue;
                }
            }
            if matches!(inst.op, Op::SlotAddr(_)) {
                has_live_slot_addr = true;
            }
            live_count += 1;
        }

        if do_peep
            && nblocks > 2
            && bi != 0
            && live_count == 0
            && func.blocks[bi].params_len == 0
            && let Term::Br { target, args } = func.blocks[bi].term
            && args.len == 0
            && target.0 != bi_u32
        {
            scratch.redir[bi] = target.0;
            any_redir = true;
        }
    }

    if any_redir {
        for &bi_u32 in &scratch.rpo_work {
            let bi = bi_u32 as usize;
            if scratch.block_keep[bi] == u32::MAX {
                continue;
            }
            match &mut func.blocks[bi].term {
                Term::Br { target, args } if args.len == 0 => {
                    let nt = resolve_redir(*target, &mut scratch.redir);
                    if nt != *target {
                        *target = nt;
                        any_threaded = true;
                    }
                }
                Term::BrIf { then_bb, then_args, else_bb, else_args, .. } => {
                    if then_args.len == 0 {
                        let nt = resolve_redir(*then_bb, &mut scratch.redir);
                        if nt != *then_bb {
                            *then_bb = nt;
                            any_threaded = true;
                        }
                    }
                    if else_args.len == 0 {
                        let nt = resolve_redir(*else_bb, &mut scratch.redir);
                        if nt != *else_bb {
                            *else_bb = nt;
                            any_threaded = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut new_nblocks = 0u32;
    let mut any_block_dropped = false;
    for bi in 0..nblocks {
        if scratch.block_keep[bi] != u32::MAX {
            scratch.block_keep[bi] = new_nblocks;
            new_nblocks += 1;
        } else {
            any_block_dropped = true;
        }
    }
    if any_threaded || cfg_changed || any_block_dropped {
        scratch.loop_forest_valid = false;
    }

    let fn_is_win64 = matches!(func.call_conv, CallConv::ExternWin64)
        || (!matches!(func.call_conv, CallConv::ExternSysV) && func.target_is_win64);
    let max_tco_args: u16 = if fn_is_win64 { 4 } else { 6 };
    let has_hoists = !scratch.hoist_insts.is_empty();

    if !has_hoists && !any_nop && !any_block_dropped {
        if do_tail && !has_live_slot_addr {
            for blk in &mut func.blocks {
                if blk.insts_len > 0 && matches!(blk.term, Term::Ret(_)) {
                    let last = func.insts[(blk.insts_start + blk.insts_len - 1) as usize];
                    if try_convert_tail_call(
                        blk, last, &func.args, func.call_conv, max_tco_args, &mut func.val_def,
                    ) {
                        blk.insts_len -= 1;
                    }
                }
            }
        }
    } else {
        let mut is_monotonic = !has_hoists;
        if is_monotonic {
            let mut prev_end = 0u32;
            for bi in 0..nblocks {
                if scratch.block_keep[bi] == u32::MAX {
                    continue;
                }
                let blk = func.blocks[bi];
                if blk.insts_len > 0 {
                    if blk.insts_start < prev_end {
                        is_monotonic = false;
                        break;
                    }
                    prev_end = blk.insts_start + blk.insts_len;
                }
            }
        }
        if any_block_dropped {
            for bi in 0..nblocks {
                if scratch.block_keep[bi] == u32::MAX {
                    for ii in func.blocks[bi].insts_range() {
                        let dst = func.insts[ii].dst;
                        if dst != ValueId::NONE {
                            func.val_def[dst.0 as usize] = u32::MAX;
                        }
                    }
                }
            }
        }
        if is_monotonic {
            let mut write_i = 0usize;
            let mut write_bi = 0usize;
            for bi in 0..nblocks {
                if scratch.block_keep[bi] == u32::MAX {
                    continue;
                }
                let mut blk = func.blocks[bi];
                if any_block_dropped {
                    match &mut blk.term {
                        Term::Br { target, .. } => *target = BlockId(scratch.block_keep[target.0 as usize]),
                        Term::BrIf { then_bb, else_bb, .. } => {
                            *then_bb = BlockId(scratch.block_keep[then_bb.0 as usize]);
                            *else_bb = BlockId(scratch.block_keep[else_bb.0 as usize]);
                        }
                        _ => {}
                    }
                }
                let start = write_i as u32;
                for ii in blk.insts_range() {
                    let inst = func.insts[ii];
                    if inst.is_nop() {
                        if inst.dst != ValueId::NONE {
                            func.val_def[inst.dst.0 as usize] = u32::MAX;
                        }
                        continue;
                    }
                    if write_i != ii {
                        func.insts[write_i] = inst;
                        if has_meta {
                            func.inst_meta[write_i] = func.inst_meta[ii];
                        }
                    }
                    if inst.dst != ValueId::NONE {
                        func.val_def[inst.dst.0 as usize] = write_i as u32;
                    }
                    write_i += 1;
                }
                if do_tail && !has_live_slot_addr && write_i as u32 > start
                    && try_convert_tail_call(
                        &mut blk, func.insts[write_i - 1], &func.args, func.call_conv, max_tco_args, &mut func.val_def,
                    )
                {
                    write_i -= 1;
                }
                blk.insts_start = start;
                blk.insts_len = write_i as u32 - start;
                func.blocks[write_bi] = blk;
                write_bi += 1;
            }
            func.insts.truncate(write_i);
            if has_meta {
                func.inst_meta.truncate(write_i);
            }
            func.blocks.truncate(write_bi);
        } else {
            scratch.compact_insts.clear();
            scratch.compact_insts.reserve(func.insts.len() + scratch.hoist_insts.len());
            if has_meta {
                scratch.compact_meta.clear();
                scratch.compact_meta.reserve(func.inst_meta.len() + scratch.hoist_meta.len());
            }
            let mut write_bi = 0usize;
            for bi in 0..nblocks {
                if scratch.block_keep[bi] == u32::MAX {
                    continue;
                }
                let mut blk = func.blocks[bi];
                if any_block_dropped {
                    match &mut blk.term {
                        Term::Br { target, .. } => *target = BlockId(scratch.block_keep[target.0 as usize]),
                        Term::BrIf { then_bb, else_bb, .. } => {
                            *then_bb = BlockId(scratch.block_keep[then_bb.0 as usize]);
                            *else_bb = BlockId(scratch.block_keep[else_bb.0 as usize]);
                        }
                        _ => {}
                    }
                }
                let start = scratch.compact_insts.len() as u32;
                for ii in blk.insts_range() {
                    let inst = func.insts[ii];
                    if inst.is_nop() {
                        if inst.dst != ValueId::NONE {
                            func.val_def[inst.dst.0 as usize] = u32::MAX;
                        }
                        continue;
                    }
                    if inst.dst != ValueId::NONE {
                        func.val_def[inst.dst.0 as usize] = scratch.compact_insts.len() as u32;
                    }
                    scratch.compact_insts.push(inst);
                    if has_meta {
                        scratch.compact_meta.push(func.inst_meta[ii]);
                    }
                }
                if bi < scratch.hoist_head.len() {
                    let mut hi = scratch.hoist_head[bi];
                    while hi != u32::MAX {
                        let inst = scratch.hoist_insts[hi as usize];
                        if !inst.is_nop() {
                            if inst.dst != ValueId::NONE {
                                func.val_def[inst.dst.0 as usize] = scratch.compact_insts.len() as u32;
                            }
                            scratch.compact_insts.push(inst);
                            if has_meta {
                                scratch.compact_meta.push(scratch.hoist_meta[hi as usize]);
                            }
                        } else if inst.dst != ValueId::NONE {
                            func.val_def[inst.dst.0 as usize] = u32::MAX;
                        }
                        hi = scratch.hoist_next[hi as usize];
                    }
                }
                if do_tail && !has_live_slot_addr && scratch.compact_insts.len() as u32 > start
                    && try_convert_tail_call(
                        &mut blk, *scratch.compact_insts.last().unwrap(), &func.args, func.call_conv, max_tco_args, &mut func.val_def,
                    )
                {
                    scratch.compact_insts.pop();
                    if has_meta {
                        scratch.compact_meta.pop();
                    }
                }
                blk.insts_start = start;
                blk.insts_len = scratch.compact_insts.len() as u32 - start;
                func.blocks[write_bi] = blk;
                write_bi += 1;
            }
            func.blocks.truncate(write_bi);
            std::mem::swap(&mut func.insts, &mut scratch.compact_insts);
            if has_meta {
                std::mem::swap(&mut func.inst_meta, &mut scratch.compact_meta);
            }
        }
    }

    if !scratch.is_acyclic && func.blocks.len() == 1 {
        scratch.is_acyclic = true;
        scratch.dom.rpo.clear();
        scratch.dom.rpo.push(0);
    } else if scratch.is_acyclic && any_block_dropped {
        scratch.dom.rpo.clear();
        for &old_bi in &scratch.rpo_work {
            let new_bi = scratch.block_keep[old_bi as usize];
            if new_bi != u32::MAX {
                scratch.dom.rpo.push(new_bi);
            }
        }
    }
    scratch.use_counts_valid = true;
}

#[inline(always)]
fn resolve_redir(mut bb: BlockId, redir: &mut [u32]) -> BlockId {
    let mut steps = 0u32;
    while (bb.0 as usize) < redir.len() && steps < 16 {
        let next = redir[bb.0 as usize];
        if next == u32::MAX || next == bb.0 {
            break;
        }
        bb = BlockId(next);
        steps += 1;
    }
    bb
}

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

// ---------------------------------------------------------------------------
// Devirtualization & Mandatory `@inline` Inliner
// ---------------------------------------------------------------------------

#[inline]
fn clone_callee_inst(
    mut inst: Inst,
    callee_args: &[ValueId],
    val_map: &[ValueId],
    slot_off: u32,
    trap_loc_off: u32,
    dst_args: &mut Vec<ValueId>,
) -> Inst {
    if inst.dst != ValueId::NONE {
        inst.dst = val_map[inst.dst.0 as usize];
    }
    match &mut inst.op {
        Op::SlotAddr(s) | Op::SlotDead(s) => s.0 += slot_off,
        Op::TrapBounds { idx, len, loc_id } => {
            *idx = val_map[idx.0 as usize];
            *len = val_map[len.0 as usize];
            *loc_id = (*loc_id & TRAP_BOUNDS_ULE) | ((*loc_id & !TRAP_BOUNDS_ULE) + trap_loc_off);
        }
        Op::Call { args, .. } | Op::CallRuntime { args, .. } => {
            if args.len > 0 {
                let new_s = dst_args.len() as u32;
                for &v in &callee_args[args.as_usize()] {
                    dst_args.push(val_map[v.0 as usize]);
                }
                args.start = new_s;
            }
        }
        Op::CallIndirect { callee, args, .. } => {
            *callee = val_map[callee.0 as usize];
            if args.len > 0 {
                let new_s = dst_args.len() as u32;
                for &v in &callee_args[args.as_usize()] {
                    dst_args.push(val_map[v.0 as usize]);
                }
                args.start = new_s;
            }
        }
        Op::AsmOp { args_start, argc, .. } => {
            if *argc > 0 {
                let old_s = *args_start as usize;
                let new_s = dst_args.len() as u32;
                for &v in &callee_args[old_s..old_s + (*argc as usize)] {
                    dst_args.push(val_map[v.0 as usize]);
                }
                *args_start = new_s;
            }
        }
        Op::Arm64StN { ptr, vals_start, count, .. } => {
            *ptr = val_map[ptr.0 as usize];
            let old_s = *vals_start as usize;
            let new_s = dst_args.len() as u32;
            for &v in &callee_args[old_s..old_s + (*count as usize)] {
                dst_args.push(val_map[v.0 as usize]);
            }
            *vals_start = new_s;
        }
        _ => inst.rewrite_uses_id(val_map, &mut []),
    }
    inst
}

/// Rewrites `CallIndirect` whose callee is a statically known `FnAddr(fid)` into `Op::Call`.
pub fn pass_devirtualize(func: &mut IrFunc) -> bool {
    let mut fn_addr = Vec::new();
    pass_devirtualize_with(func, &mut fn_addr)
}

fn pass_devirtualize_with(func: &mut IrFunc, fn_addr: &mut Vec<u32>) -> bool {
    if (func.ir_flags & (IR_FLAG_HAS_CALL_INDIRECT | IR_FLAG_HAS_FN_ADDR))
        != (IR_FLAG_HAS_CALL_INDIRECT | IR_FLAG_HAS_FN_ADDR)
        && !func.insts.iter().any(|i| matches!(i.op, Op::CallIndirect { .. }))
    {
        return false;
    }
    fn_addr.clear();
    fn_addr.resize(func.value_types.len(), u32::MAX);
    let mut any_fn = false;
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
                Op::FnAddr(fid) => {
                    fn_addr[di] = fid;
                    any_fn = true;
                }
                Op::Copy(src) if any_fn => {
                    let si = src.0 as usize;
                    if si < fn_addr.len() {
                        fn_addr[di] = fn_addr[si];
                    }
                }
                _ => {}
            }
        }
    }
    if !any_fn {
        return false;
    }
    let mut changed = false;
    for b in &func.blocks {
        for ii in b.insts_range() {
            if let Op::CallIndirect { callee, args, call_conv } = func.insts[ii].op {
                let ci = callee.0 as usize;
                if ci < fn_addr.len() && fn_addr[ci] != u32::MAX {
                    func.insts[ii].op = Op::Call { target_fn: fn_addr[ci], args, call_conv };
                    func.ir_flags |= IR_FLAG_HAS_CALLS;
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
/// Returns `true` if any `Call` remains that could still be an unsatisfied `@inline` call.
pub fn pass_inline_with(
    func: &mut IrFunc,
    inline_irs: &[Option<IrFunc>],
    scratch: &mut OptScratch,
) -> bool {
    if inline_irs.is_empty()
        || (func.ir_flags & (IR_FLAG_HAS_CALLS | IR_FLAG_HAS_CALL_INDIRECT)) == 0
    {
        return false;
    }
    if (func.ir_flags & (IR_FLAG_HAS_CALL_INDIRECT | IR_FLAG_HAS_FN_ADDR))
        == (IR_FLAG_HAS_CALL_INDIRECT | IR_FLAG_HAS_FN_ADDR)
    {
        pass_devirtualize_with(func, &mut scratch.devirt_fn);
    }
    const MAX_INLINES: usize = 4096;
    let mut inlined = 0usize;
    let mut any_multiblock = false;
    let mut need_devirt = false;
    let mut any_remaining_call = false;
    let has_meta = !func.inst_meta.is_empty();

    let mut bi = 0usize;
    loop {
        while bi < func.blocks.len() && inlined < MAX_INLINES {
            let bi_range = func.blocks[bi].insts_range();
            let mut first_call = usize::MAX;
            for ii in bi_range.clone() {
                if let Op::Call { target_fn, args, .. } = func.insts[ii].op {
                    if target_fn != func.fn_id
                        && let Some(callee) = inline_irs.get(target_fn as usize).and_then(|o| o.as_ref())
                        && !callee.blocks.is_empty()
                        && callee.blocks[0].params_len == args.len
                    {
                        first_call = ii;
                        break;
                    } else {
                        any_remaining_call = true;
                    }
                }
            }
            if first_call == usize::MAX {
                bi += 1;
                continue;
            }

            scratch.compact_insts.clear();
            scratch.compact_insts.extend_from_slice(&func.insts[bi_range.start..first_call]);
            if has_meta {
                scratch.compact_meta.clear();
                scratch.compact_meta.extend_from_slice(&func.inst_meta[bi_range.start..first_call]);
            }
            let mut idx = first_call;
            let mut did_single = false;
            let mut did_split = false;
            let mut single_had_call = false;

            while idx < bi_range.end {
                let mut eligible_callee: Option<(&IrFunc, ArgRange)> = None;
                let cinst = func.insts[idx];
                if let Op::Call { target_fn, args, .. } = cinst.op {
                    if inlined < MAX_INLINES
                        && target_fn != func.fn_id
                        && let Some(callee) = inline_irs.get(target_fn as usize).and_then(|o| o.as_ref())
                        && !callee.blocks.is_empty()
                        && callee.blocks[0].params_len == args.len
                    {
                        eligible_callee = Some((callee, args));
                    } else {
                        any_remaining_call = true;
                    }
                }

                let Some((callee, call_args)) = eligible_callee else {
                    scratch.compact_insts.push(cinst);
                    if has_meta {
                        scratch.compact_meta.push(func.inst_meta[idx]);
                    }
                    idx += 1;
                    continue;
                };

                if !need_devirt
                    && (callee.ir_flags & (IR_FLAG_HAS_CALL_INDIRECT | IR_FLAG_HAS_FN_ADDR)) != 0
                {
                    need_devirt = true;
                }
                let mut tail = idx + 1;
                while tail < bi_range.end && matches!(func.insts[tail].op, Op::CallRet(_)) {
                    tail += 1;
                }
                let results = if cinst.dst == ValueId::NONE { 0 } else { tail - idx };

                let slot_off = func.slots.len() as u32;
                func.slots.extend_from_slice(&callee.slots);
                let trap_loc_off = func.trap_locs.len() as u32;
                func.trap_locs.extend_from_slice(&callee.trap_locs);
                func.ir_flags |= callee.ir_flags;

                scratch.repl.clear();
                scratch.repl.resize(callee.value_types.len(), ValueId::NONE);
                for (pi, &cp) in callee.block_params[callee.blocks[0].params_range()].iter().enumerate() {
                    scratch.repl[cp.0 as usize] = func.args[call_args.start as usize + pi];
                }
                for (vi, &ty) in callee.value_types.iter().enumerate() {
                    if scratch.repl[vi] == ValueId::NONE {
                        let nv = ValueId(func.value_types.len() as u32);
                        func.value_types.push(ty);
                        func.val_def.push(u32::MAX);
                        scratch.repl[vi] = nv;
                    }
                }
                let call_meta = if has_meta {
                    func.inst_meta.get(idx).copied().unwrap_or((Span::DUMMY, OriginTag::UserWork))
                } else {
                    (Span::DUMMY, OriginTag::UserWork)
                };

                if callee.blocks.len() == 1 && let Term::Ret(ret_args) = callee.blocks[0].term {
                    for (ci_idx, &ci) in callee.insts[callee.blocks[0].insts_range()].iter().enumerate() {
                        if ci.is_nop() {
                            continue;
                        }
                        let cloned = clone_callee_inst(
                            ci, &callee.args, &scratch.repl, slot_off, trap_loc_off, &mut func.args,
                        );
                        if matches!(cloned.op, Op::Call { .. } | Op::CallIndirect { .. }) {
                            single_had_call = true;
                        }
                        scratch.compact_insts.push(cloned);
                        if has_meta {
                            let m = callee.inst_meta.get(callee.blocks[0].insts_start as usize + ci_idx).copied().unwrap_or(call_meta);
                            scratch.compact_meta.push((call_meta.0, m.1));
                        }
                    }
                    for j in 0..results.min(ret_args.len as usize) {
                        let result = func.insts[idx + j];
                        let rv = scratch.repl[callee.args[ret_args.start as usize + j].0 as usize];
                        scratch.compact_insts.push(Inst {
                            dst: result.dst,
                            ty: result.ty,
                            op: Op::Copy(rv),
                        });
                        if has_meta {
                            scratch.compact_meta.push(call_meta);
                        }
                    }
                    idx = tail;
                    inlined += 1;
                    did_single = true;
                    continue;
                }

                let k = callee.blocks.len();
                let callee_base = func.blocks.len() as u32;
                let cont_id = BlockId(callee_base + k as u32);
                let orig_term = func.blocks[bi].term;
                let orig_cold = func.blocks[bi].is_cold;
                let tail_start = tail as u32;
                let tail_len = bi_range.end as u32 - tail_start;

                if did_single {
                    let prefix_start = func.insts.len() as u32;
                    for &pi in &scratch.compact_insts {
                        if pi.dst != ValueId::NONE {
                            func.val_def[pi.dst.0 as usize] = func.insts.len() as u32;
                        }
                        func.insts.push(pi);
                    }
                    if has_meta {
                        func.inst_meta.extend_from_slice(&scratch.compact_meta);
                    }
                    func.blocks[bi].insts_start = prefix_start;
                    func.blocks[bi].insts_len = scratch.compact_insts.len() as u32;
                } else {
                    func.blocks[bi].insts_len = (idx - bi_range.start) as u32;
                }
                func.blocks[bi].term = Term::Br { target: BlockId(callee_base), args: ArgRange::EMPTY };

                func.blocks.reserve(k + 1);
                for (cbi, cblk) in callee.blocks.iter().enumerate() {
                    let params_start = func.block_params.len() as u32;
                    let params_len = if cbi == 0 {
                        0
                    } else {
                        for &p in &callee.block_params[cblk.params_range()] {
                            func.block_params.push(scratch.repl[p.0 as usize]);
                        }
                        cblk.params_len
                    };
                    let insts_start = func.insts.len() as u32;
                    for (ci_idx, &ci) in callee.insts[cblk.insts_range()].iter().enumerate() {
                        if ci.is_nop() {
                            continue;
                        }
                        let cloned = clone_callee_inst(
                            ci, &callee.args, &scratch.repl, slot_off, trap_loc_off, &mut func.args,
                        );
                        if cloned.dst != ValueId::NONE {
                            func.val_def[cloned.dst.0 as usize] = func.insts.len() as u32;
                        }
                        func.insts.push(cloned);
                        if has_meta {
                            let m = callee.inst_meta.get(cblk.insts_start as usize + ci_idx).copied().unwrap_or(call_meta);
                            func.inst_meta.push((call_meta.0, m.1));
                        }
                    }
                    let copy_args = |range: ArgRange, dst_args: &mut Vec<ValueId>| -> ArgRange {
                        if range.len == 0 {
                            return ArgRange::EMPTY;
                        }
                        let start = dst_args.len() as u32;
                        for &a in &callee.args[range.as_usize()] {
                            dst_args.push(scratch.repl[a.0 as usize]);
                        }
                        ArgRange { start, len: range.len }
                    };
                    let term = match cblk.term {
                        Term::None => Term::None,
                        Term::Unreachable => Term::Unreachable,
                        Term::Br { target, args } => Term::Br {
                            target: BlockId(callee_base + target.0),
                            args: copy_args(args, &mut func.args),
                        },
                        Term::BrIf { cond, then_bb, then_args, else_bb, else_args } => Term::BrIf {
                            cond: scratch.repl[cond.0 as usize],
                            then_bb: BlockId(callee_base + then_bb.0),
                            then_args: copy_args(then_args, &mut func.args),
                            else_bb: BlockId(callee_base + else_bb.0),
                            else_args: copy_args(else_args, &mut func.args),
                        },
                        Term::Ret(ret_args) => Term::Br {
                            target: cont_id,
                            args: copy_args(
                                ArgRange { start: ret_args.start, len: ret_args.len.min(results as u16) },
                                &mut func.args,
                            ),
                        },
                        Term::TailCall { target_fn, args, call_conv } => {
                            let call_args = copy_args(args, &mut func.args);
                            func.ir_flags |= IR_FLAG_HAS_CALLS;
                            let br_args = if results == 0 {
                                func.insts.push(Inst {
                                    dst: ValueId::NONE,
                                    ty: IrType::Void,
                                    op: Op::Call { target_fn, args: call_args, call_conv },
                                });
                                if has_meta {
                                    func.inst_meta.push(call_meta);
                                }
                                ArgRange::EMPTY
                            } else {
                                let br_start = func.args.len() as u32;
                                let r0_ty = func.insts[idx].ty;
                                let r0 = func.new_value(r0_ty);
                                let call_ii = func.insts.len() as u32;
                                func.val_def[r0.0 as usize] = call_ii;
                                func.insts.push(Inst {
                                    dst: r0,
                                    ty: r0_ty,
                                    op: Op::Call { target_fn, args: call_args, call_conv },
                                });
                                if has_meta {
                                    func.inst_meta.push(call_meta);
                                }
                                func.args.push(r0);
                                for j in 1..results {
                                    let rj_inst = func.insts[idx + j];
                                    let ret_idx = if let Op::CallRet(k) = rj_inst.op {
                                        k
                                    } else {
                                        j as u8
                                    };
                                    let rj = func.new_value(rj_inst.ty);
                                    let rj_ii = func.insts.len() as u32;
                                    func.val_def[rj.0 as usize] = rj_ii;
                                    func.insts.push(Inst {
                                        dst: rj,
                                        ty: rj_inst.ty,
                                        op: Op::CallRet(ret_idx),
                                    });
                                    if has_meta {
                                        func.inst_meta.push(call_meta);
                                    }
                                    func.args.push(rj);
                                }
                                ArgRange { start: br_start, len: results as u16 }
                            };
                            Term::Br { target: cont_id, args: br_args }
                        }
                    };
                    let insts_len = func.insts.len() as u32 - insts_start;
                    func.blocks.push(Block {
                        params_start, params_len, insts_start, insts_len, term,
                        is_cold: cblk.is_cold || orig_cold,
                    });
                }

                let cont_params_start = func.block_params.len() as u32;
                for result in &func.insts[idx..idx + results] {
                    func.block_params.push(result.dst);
                    if result.dst != ValueId::NONE {
                        func.val_def[result.dst.0 as usize] = u32::MAX;
                    }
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
                for &si in &scratch.compact_insts {
                    if si.dst != ValueId::NONE {
                        func.val_def[si.dst.0 as usize] = func.insts.len() as u32;
                    }
                    func.insts.push(si);
                }
                if has_meta {
                    func.inst_meta.extend_from_slice(&scratch.compact_meta);
                }
                func.blocks[bi].insts_start = new_start;
                func.blocks[bi].insts_len = scratch.compact_insts.len() as u32;
            }
            if !did_single || did_split || !single_had_call {
                bi += 1;
            }
        }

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
                    Term::BrIf { then_bb, else_bb, .. } => {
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
                    Term::Br { target, .. } => *target = BlockId(dom.rpo_idx[target.0 as usize]),
                    Term::BrIf { then_bb, else_bb, .. } => {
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
            if pass_devirtualize_with(func, &mut scratch.devirt_fn) {
                bi = 0;
                continue;
            }
        }
        break;
    }

    any_remaining_call || inlined >= MAX_INLINES
}
