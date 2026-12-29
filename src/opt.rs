//! Minimal two-stage, O(N), semantics-preserving IR optimizer.
//!
//! Stage 1: Single in-place dominator-tree preorder DFS fusing devirtualization,
//! constant folding, algebraic simplification, range tracking, call-aware 4 KB
//! tag-checked dominator GVN, 16-slot bitmask memory table (GEP offset folding,
//! Load CSE, Store-to-Load forwarding, non-escaping slot SROA), Pentagon comparison
//! guards + SCCP-lite + loop BCE, pressure/call-aware LICM, and use counting.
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
const VK_AND_MASK: u8 = 6;
const VK_ZEXT_I8: u8 = 7;
const VK_ZEXT_I16: u8 = 8;
const VK_ZEXT_I32: u8 = 9;
const VK_SEXT_I8: u8 = 10;
const VK_SEXT_I16: u8 = 11;
const VK_SEXT_I32: u8 = 12;
const VK_URANGE: u8 = 13;
const VK_SRANGE_POS: u8 = 14;
const VK_SRANGE_SYM: u8 = 15;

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

#[derive(Clone, Copy, Debug)]
struct CmpGuard {
    lhs: ValueId,
    rhs: ValueId,
    cond: ICmpCond,
}

#[derive(Clone, Copy, Debug)]
struct LoopIvInfo {
    iv: ValueId,
    end_v: ValueId,
    body_entry: u32,
    end_const: i64,
    ubs: [ValueId; 8],
    ub_len: u8,
    end_loads: [(ValueId, i32, IrType); 4],
    end_loads_len: u8,
    safe_add_bases: [ValueId; 4],
    safe_add_len: u8,
}

#[derive(Debug)]
pub struct OptScratch {
    val_kind: Vec<u8>,
    val_data: Vec<u64>,
    repl: Vec<ValueId>,
    use_counts: Vec<u32>,
    pub use_counts_valid: bool,

    gvn_table: Vec<GvnSlot>,
    gvn_gen: u16,
    gvn_undo: Vec<(u16, GvnSlot)>,
    mem_undo: Vec<(u8, MemEntry)>,
    guards: Vec<CmpGuard>,
    cond_guards: Vec<(ValueId, u8)>,
    repl_undo: Vec<(ValueId, ValueId)>,

    dom: DomEulerScratch,
    loop_forest: LoopForest,
    pub loop_forest_valid: bool,
    pub is_acyclic: bool,

    dom_dfs: Vec<(u32, u8)>,
    scope_marks: Vec<(u32, u32, u32, u32, u32, u16, u16, u16)>,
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
    loop_iv: Vec<Option<LoopIvInfo>>,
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
            repl: Vec::new(),
            use_counts: Vec::new(),
            use_counts_valid: false,
            gvn_table: vec![GvnSlot::default(); GVN_SIZE],
            gvn_gen: 1,
            gvn_undo: Vec::new(),
            mem_undo: Vec::new(),
            guards: Vec::new(),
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
            loop_iv: Vec::new(),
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
fn val_unsigned_range(v: ValueId, ty: IrType, vk: &[u8], vd: &[u64]) -> Option<(u128, u128)> {
    let m = match ty {
        IrType::I8 => 0xFFu64,
        IrType::I16 => 0xFFFFu64,
        IrType::I32 => 0xFFFF_FFFFu64,
        IrType::I64 => u64::MAX,
        _ => return None,
    };
    let vi = v.0 as usize;
    match vk[vi] {
        VK_INT => {
            let u = (vd[vi] & m) as u128;
            Some((u, u))
        }
        VK_ZEXT_I8 => Some((0, u8::MAX as u128)),
        VK_ZEXT_I16 => Some((0, u16::MAX as u128)),
        VK_ZEXT_I32 => Some((0, u32::MAX as u128)),
        VK_AND_MASK | VK_URANGE | VK_SRANGE_POS => Some((0, (vd[vi] & m) as u128)),
        _ => None,
    }
}

#[inline(always)]
fn val_signed_range(v: ValueId, ty: IrType, vk: &[u8], vd: &[u64]) -> Option<(i128, i128)> {
    let smax_u = match ty {
        IrType::I8 => i8::MAX as u64,
        IrType::I16 => i16::MAX as u64,
        IrType::I32 => i32::MAX as u64,
        IrType::I64 => i64::MAX as u64,
        _ => return None,
    };
    let vi = v.0 as usize;
    match vk[vi] {
        VK_INT => {
            let c = vd[vi];
            let s = match ty {
                IrType::I8 => (c as i8) as i128,
                IrType::I16 => (c as i16) as i128,
                IrType::I32 => (c as i32) as i128,
                _ => (c as i64) as i128,
            };
            Some((s, s))
        }
        VK_ZEXT_I8 => Some((0, u8::MAX as i128)),
        VK_ZEXT_I16 => Some((0, u16::MAX as i128)),
        VK_ZEXT_I32 => Some((0, u32::MAX as i128)),
        VK_SEXT_I8 => Some((i8::MIN as i128, i8::MAX as i128)),
        VK_SEXT_I16 => Some((i16::MIN as i128, i16::MAX as i128)),
        VK_SEXT_I32 => Some((i32::MIN as i128, i32::MAX as i128)),
        VK_AND_MASK | VK_URANGE => {
            let umax = vd[vi] & ty_mask(ty);
            (umax <= smax_u).then_some((0, umax as i128))
        }
        VK_SRANGE_POS => Some((0, (vd[vi] as i64) as i128)),
        VK_SRANGE_SYM => {
            let c = (vd[vi] as i64) as i128;
            (c >= 0).then_some((-c, c))
        }
        _ => None,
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
    let (sa, sb) = (av as i64, bv as i64);
    match op {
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
    }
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

#[inline(always)]
fn guard_implies_u(g: CmpGuard, a: ValueId, b: ValueId, allow_eq: bool) -> bool {
    if g.lhs == a && g.rhs == b {
        if allow_eq {
            matches!(g.cond, ICmpCond::Ult | ICmpCond::Ule | ICmpCond::Eq)
        } else {
            g.cond == ICmpCond::Ult
        }
    } else if g.lhs == b && g.rhs == a {
        if allow_eq {
            matches!(g.cond, ICmpCond::Ugt | ICmpCond::Uge | ICmpCond::Eq)
        } else {
            g.cond == ICmpCond::Ugt
        }
    } else {
        false
    }
}

#[inline(always)]
fn guard_proves_ult(guards: &[CmpGuard], a: ValueId, b: ValueId, allow_eq: bool) -> bool {
    for &g in guards {
        if guard_implies_u(g, a, b, allow_eq) {
            return true;
        }
    }
    if guards.len() >= 2 {
        for &g1 in guards {
            let (mid, strict1) = if g1.lhs == a && matches!(g1.cond, ICmpCond::Ult | ICmpCond::Ule)
            {
                (g1.rhs, g1.cond == ICmpCond::Ult)
            } else if g1.rhs == a && matches!(g1.cond, ICmpCond::Ugt | ICmpCond::Uge) {
                (g1.lhs, g1.cond == ICmpCond::Ugt)
            } else {
                continue;
            };
            let need_strict2 = !allow_eq && !strict1;
            for &g2 in guards {
                if guard_implies_u(g2, mid, b, !need_strict2) {
                    return true;
                }
            }
        }
    }
    false
}

#[inline(always)]
fn guard_proves_lt_any(guards: &[CmpGuard], a: ValueId, signed: bool) -> bool {
    for &g in guards {
        if signed {
            if (g.lhs == a && g.cond == ICmpCond::Slt) || (g.rhs == a && g.cond == ICmpCond::Sgt) {
                return true;
            }
        } else if (g.lhs == a && g.cond == ICmpCond::Ult) || (g.rhs == a && g.cond == ICmpCond::Ugt)
        {
            return true;
        }
    }
    false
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

    // 2. Initialize compact per-value knowledge (9 B/val).
    let need_val_info = do_fold || do_cse || do_sroa || has_loops;
    if need_val_info {
        scratch.val_kind.clear();
        scratch.val_kind.resize(nvals, VK_NONE);
        if scratch.val_data.len() < nvals {
            scratch.val_data.resize(nvals, 0);
        }
        scratch.repl.clear();
        scratch.repl.reserve(nvals);
        for i in 0..nvals {
            scratch.repl.push(ValueId(i as u32));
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
                    Op::Nop | Op::ConstInt(_) | Op::ConstFloat(_) | Op::Load { .. } => {}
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
        scratch.loop_iv.clear();
        scratch.loop_iv.resize(nloops, None);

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
                                    | crate::runtime::RuntimeFn::TrapDivZero
                                    | crate::runtime::RuntimeFn::TrapOverflow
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
                                | Op::VTruncStore { ptr, .. } => Some(ptr),
                                _ => None,
                            };
                            if let Some(mut p) = store_ptr {
                                let mut from_data_load = false;
                                for _ in 0..4 {
                                    let d = func.val_def.get(p.0 as usize).copied().unwrap_or(u32::MAX);
                                    if d == u32::MAX || (d as usize) >= func.insts.len() {
                                        break;
                                    }
                                    match func.insts[d as usize].op {
                                        Op::Load { offset: 0, .. } => {
                                            from_data_load = true;
                                            break;
                                        }
                                        Op::Add(a, b) => {
                                            p = if func.val_ty(a) == IrType::Ptr { a } else { b };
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
            if !multi_ext
                && preheader != u32::MAX
                && matches!(func.blocks[preheader as usize].term, Term::Br { target, .. } if target.0 == lp.header)
            {
                scratch.loop_preheader[lp_idx] = preheader;
            }

            if func.blocks[hdr].params_len == 0 {
                continue;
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
            let hdr_params = &func.block_params[func.blocks[hdr].params_range()];
            let Some(iv_pidx) = hdr_params.iter().position(|&p| p == iv) else {
                continue;
            };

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
                    if !matches!(aop, Op::ConstInt(c) if c >= 0) {
                        valid_iv = false;
                        break;
                    }
                } else {
                    has_back = true;
                    let is_one = |v: ValueId| -> bool {
                        let d = func.val_def[v.0 as usize];
                        d != u32::MAX
                            && (d as usize) < func.insts.len()
                            && matches!(func.insts[d as usize].op, Op::ConstInt(1))
                    };
                    let ok = match aop {
                        Op::Add(a, b) | Op::SAddTrap(a, b) | Op::UAddTrap(a, b) => {
                            (a == iv && is_one(b)) || (b == iv && is_one(a))
                        }
                        _ => false,
                    };
                    if !ok {
                        valid_iv = false;
                        break;
                    }
                }
            }
            if !valid_iv || !has_entry || !has_back {
                continue;
            }

            let mut info = LoopIvInfo {
                iv,
                end_v,
                body_entry: then_bb.0,
                end_const: i64::MAX,
                ubs: [ValueId::NONE; 8],
                ub_len: 1,
                end_loads: [(ValueId::NONE, 0, IrType::Void); 4],
                end_loads_len: 0,
                safe_add_bases: [ValueId::NONE; 4],
                safe_add_len: 0,
            };
            info.ubs[0] = end_v;
            let mut ui = 0usize;
            while ui < info.ub_len as usize && (info.ub_len as usize) < 8 {
                let cur = info.ubs[ui];
                ui += 1;
                let d = func.val_def[cur.0 as usize];
                if d == u32::MAX || (d as usize) >= func.insts.len() {
                    continue;
                }
                match func.insts[d as usize].op {
                    Op::Trunc(src) => {
                        if !info.ubs[..info.ub_len as usize].contains(&src)
                            && (info.ub_len as usize) < 8
                        {
                            info.ubs[info.ub_len as usize] = src;
                            info.ub_len += 1;
                        }
                    }
                    Op::Select { cond: sc_v, a: tv, b: ev } => {
                        let sc_def = func.val_def[sc_v.0 as usize];
                        if sc_def != u32::MAX
                            && (sc_def as usize) < func.insts.len()
                            && let Op::ICmp(sc, x, y) = func.insts[sc_def as usize].op
                        {
                            let is_min = match sc {
                                ICmpCond::Ult | ICmpCond::Ule => tv == x && ev == y,
                                ICmpCond::Ugt | ICmpCond::Uge => tv == y && ev == x,
                                ICmpCond::Slt | ICmpCond::Sle => {
                                    cmp_cond == ICmpCond::Slt && tv == x && ev == y
                                }
                                ICmpCond::Sgt | ICmpCond::Sge => {
                                    cmp_cond == ICmpCond::Slt && tv == y && ev == x
                                }
                                _ => false,
                            };
                            if is_min {
                                for cand in [x, y] {
                                    if !info.ubs[..info.ub_len as usize].contains(&cand)
                                        && (info.ub_len as usize) < 8
                                    {
                                        info.ubs[info.ub_len as usize] = cand;
                                        info.ub_len += 1;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            let loop_mem = scratch.loop_mem_effects[lp_idx];
            for u_i in 0..info.ub_len as usize {
                let d = func.val_def[info.ubs[u_i].0 as usize];
                if d == u32::MAX || (d as usize) >= func.insts.len() {
                    continue;
                }
                let uinst = func.insts[d as usize];
                match uinst.op {
                    Op::ConstInt(c) if c >= 0 && c < info.end_const => {
                        info.end_const = c;
                    }
                    Op::Load { ptr: base, offset: off } => {
                        let inv_load = if loop_mem == 0 {
                            true
                        } else if has_slots
                            && scratch.val_kind[base.0 as usize] == VK_SLOT_ADDR
                            && (scratch.val_data[base.0 as usize] as usize) < nslots
                            && (scratch.slot_state[scratch.val_data[base.0 as usize] as usize]
                                & SLOT_NON_ESCAPING)
                                != 0
                            && (loop_mem & (1u64 << ((scratch.val_data[base.0 as usize] as usize) % 62)))
                                == 0
                        {
                            true
                        } else {
                            off == 8
                                && (loop_mem & (1u64 << 62)) == 0
                                && func.blocks[0]
                                    .params_range()
                                    .any(|pi| func.block_params[pi] == base)
                        };
                        if inv_load && (info.end_loads_len as usize) < 4 {
                            let key = (base, off, uinst.ty);
                            if !info.end_loads[..info.end_loads_len as usize].contains(&key) {
                                info.end_loads[info.end_loads_len as usize] = key;
                                info.end_loads_len += 1;
                            }
                        }
                    }
                    Op::USubTrap(_, sb)
                        if cmp_cond == ICmpCond::Ult && (info.safe_add_len as usize) < 4 =>
                    {
                        if !info.safe_add_bases[..info.safe_add_len as usize].contains(&sb) {
                            info.safe_add_bases[info.safe_add_len as usize] = sb;
                            info.safe_add_len += 1;
                        }
                    }
                    _ => {}
                }
            }
            scratch.loop_iv[lp_idx] = Some(info);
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
    scratch.guards.clear();
    scratch.cond_guards.clear();
    scratch.repl_undo.clear();
    scratch.scope_marks.clear();
    scratch.block_state.clear();
    if nblocks > 1 {
        scratch.block_state.resize(nblocks, 0);
    }

    let mut mem_entries = [MemEntry::EMPTY; 16];
    let mut mem_live: u16 = 0;
    let mut mem_slot_mask: u16 = 0;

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
            let (gu, mu, gl, cl, ru, saved_live, saved_smask, saved_epoch) =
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
            scratch.guards.truncate(gl as usize);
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
        let saved_gl = scratch.guards.len() as u32;
        let saved_cl = scratch.cond_guards.len() as u32;
        let saved_ru = scratch.repl_undo.len() as u32;
        let saved_live = mem_live;
        let saved_smask = mem_slot_mask;
        let saved_epoch = gvn_epoch;
        if track_scope && !is_dom_leaf {
            scratch.scope_marks.push((
                saved_gu, saved_mu, saved_gl, saved_cl, saved_ru, saved_live, saved_smask, saved_epoch,
            ));
            scratch.dom_dfs.push((bi_u32, 1));
        }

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
                            if scratch.guards.len() < 12 {
                                scratch.guards.push(CmpGuard { lhs, rhs, cond: cc });
                            }
                            if cc == ICmpCond::Eq && func.val_ty(lhs) == func.val_ty(rhs) {
                                let (lk, rk) = (
                                    scratch.val_kind[lhs.0 as usize],
                                    scratch.val_kind[rhs.0 as usize],
                                );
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
                mem_live &= if do_sroa { mem_slot_mask } else { 0 };
                let mut m = mem_live;
                while m != 0 {
                    let mi = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let s = mem_entries[mi].slot as usize;
                    if (scratch.slot_state[s] & SLOT_SINGLE_WRITE) == 0
                        || scratch.slot_write_bb[s] == bi_u32
                    {
                        mem_live &= !(1u16 << mi);
                    }
                }
            }
        }

        let cur_lpos = if has_loops { scratch.loop_forest.block_lpos[bi] } else { 0 };
        let cur_loop = if has_loops && (cur_lpos as usize) < scratch.loop_forest.num_reachable {
            scratch.loop_forest.layout_loop[cur_lpos as usize] as usize
        } else {
            0
        };
        if has_loops {
            for &pv in &func.block_params[func.blocks[bi].params_range()] {
                scratch.val_def_lpos[pv.0 as usize] = cur_lpos;
            }
        }
        let active_loop_iv = if has_loops && cur_loop != 0 {
            let mut found_iv = None;
            let mut lp = cur_loop;
            while lp != 0 {
                if let Some(iv_info) = scratch.loop_iv[lp] {
                    if bi_u32 == iv_info.body_entry {
                        let resolved_end = scratch.repl[iv_info.end_v.0 as usize];
                        if scratch.guards.len() < 12 {
                            scratch.guards.push(CmpGuard {
                                lhs: iv_info.iv,
                                rhs: resolved_end,
                                cond: ICmpCond::Ult,
                            });
                        }
                        for u_i in 1..iv_info.ub_len as usize {
                            let rub = scratch.repl[iv_info.ubs[u_i].0 as usize];
                            if rub != resolved_end && scratch.guards.len() < 12 {
                                scratch.guards.push(CmpGuard {
                                    lhs: iv_info.iv,
                                    rhs: rub,
                                    cond: ICmpCond::Ult,
                                });
                            }
                        }
                    }
                    if found_iv.is_none() {
                        found_iv = Some((lp, iv_info));
                    }
                }
                lp = scratch.loop_forest.loops[lp].parent as usize;
            }
            found_iv
        } else {
            None
        };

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
                    | Op::VLoad { ptr, offset }
                    | Op::VLoadExtend { ptr, offset, .. }
                    | Op::LoadRelaxed64 { ptr, offset }
                    | Op::VolatileLoad { ptr, offset }
                    | Op::Store { ptr, offset, .. }
                    | Op::VStore { ptr, offset, .. }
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

            // Inline TrapBounds elision.
            if do_fold && let Op::TrapBounds { idx, len, loc_id } = inst.op {
                let is_ule = (loc_id & TRAP_BOUNDS_ULE) != 0;
                let mut proven_ok = false;
                if scratch.val_kind[idx.0 as usize] == VK_INT
                    && scratch.val_kind[len.0 as usize] == VK_INT
                {
                    let (iv, lv) = (
                        scratch.val_data[idx.0 as usize],
                        scratch.val_data[len.0 as usize],
                    );
                    proven_ok = if is_ule { iv <= lv } else { iv < lv };
                } else if is_ule && idx == len {
                    proven_ok = true;
                } else if scratch.val_kind[len.0 as usize] == VK_INT
                    && let Some((_, imax)) = val_unsigned_range(
                        idx,
                        func.val_ty(idx),
                        &scratch.val_kind,
                        &scratch.val_data,
                    )
                {
                    let lv = scratch.val_data[len.0 as usize] as u128;
                    proven_ok = if is_ule { imax <= lv } else { imax < lv };
                } else if !scratch.guards.is_empty()
                    && guard_proves_ult(&scratch.guards, idx, len, is_ule)
                {
                    proven_ok = true;
                } else if is_ule
                    && let Some(di) =
                        get_def_inst(idx, &func.val_def, &func.insts, &scratch.hoist_insts)
                {
                    let inner = match di.op {
                        Op::SExt(s) | Op::ZExt(s) => {
                            get_def_inst(s, &func.val_def, &func.insts, &scratch.hoist_insts)
                        }
                        _ => Some(di),
                    };
                    if let Some(add_i) = inner
                        && let Op::Add(aa, ab) | Op::SAddTrap(aa, ab) | Op::UAddTrap(aa, ab) =
                            add_i.op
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
                            proven_ok = guard_proves_ult(&scratch.guards, base, len, false)
                                || active_loop_iv.is_some_and(|(_, iv_info)| {
                                    base == iv_info.iv
                                        && iv_info.end_const != i64::MAX
                                        && scratch.val_kind[len.0 as usize] == VK_INT
                                        && (iv_info.end_const as u64)
                                            <= scratch.val_data[len.0 as usize]
                                });
                        }
                    }
                }
                if !proven_ok && let Some((_, iv_info)) = active_loop_iv {
                    let idx_is_iv = idx == iv_info.iv
                        || matches!(
                            get_def_inst(idx, &func.val_def, &func.insts, &scratch.hoist_insts),
                            Some(di) if matches!(di.op, Op::SExt(s) | Op::ZExt(s) if s == iv_info.iv)
                        );
                    if idx_is_iv {
                        if iv_info.end_const != i64::MAX
                            && scratch.val_kind[len.0 as usize] == VK_INT
                            && (iv_info.end_const as u64) <= scratch.val_data[len.0 as usize]
                        {
                            proven_ok = true;
                        } else if is_ule
                            && let Some(ldi) =
                                get_def_inst(len, &func.val_def, &func.insts, &scratch.hoist_insts)
                        {
                            let inner = match ldi.op {
                                Op::SExt(s) | Op::ZExt(s) => {
                                    get_def_inst(s, &func.val_def, &func.insts, &scratch.hoist_insts)
                                }
                                _ => Some(ldi),
                            };
                            if let Some(ai) = inner
                                && let Op::Add(aa, ab)
                                    | Op::SAddTrap(aa, ab)
                                    | Op::UAddTrap(aa, ab) = ai.op
                                && ((aa == iv_info.iv
                                    && scratch.val_kind[ab.0 as usize] == VK_INT
                                    && scratch.val_data[ab.0 as usize] == 1)
                                    || (ab == iv_info.iv
                                        && scratch.val_kind[aa.0 as usize] == VK_INT
                                        && scratch.val_data[aa.0 as usize] == 1))
                            {
                                proven_ok = true;
                            }
                        } else if iv_info.end_loads_len > 0
                            && let Some(linst) =
                                get_def_inst(len, &func.val_def, &func.insts, &scratch.hoist_insts)
                            && let Op::Load { ptr, offset } = linst.op
                        {
                            let key = (ptr, offset, linst.ty);
                            if iv_info.end_loads[..iv_info.end_loads_len as usize].contains(&key) {
                                proven_ok = true;
                            }
                        }
                    }
                }
                if proven_ok {
                    func.insts[ii].op = Op::Nop;
                    any_nop = true;
                    continue;
                }
                if scratch.guards.len() < 12 {
                    scratch.guards.push(CmpGuard {
                        lhs: idx,
                        rhs: len,
                        cond: if is_ule { ICmpCond::Ule } else { ICmpCond::Ult },
                    });
                }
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
                        } else {
                            e.slot == u32::MAX && slot == u32::MAX
                        };
                        if alias {
                            mem_live &= !(1u16 << mi);
                        }
                    }
                    if sz > 0 && (do_cse || slot != u32::MAX) && mem_live != u16::MAX {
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
                        mem_live |= 1u16 << mi;
                        if slot != u32::MAX {
                            mem_slot_mask |= 1u16 << mi;
                        } else {
                            mem_slot_mask &= !(1u16 << mi);
                        }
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
                }
                mem_live &= mem_slot_mask;
            }

            let dst = inst.dst;
            if dst == ValueId::NONE {
                func.insts[ii] = inst;
                add_inst_uses(func, inst, &mut scratch.use_counts);
                continue;
            }

            let d = dst.0 as usize;
            let ty = inst.ty;

            // Load CSE & Store-to-Load forwarding.
            if let Op::Load { ptr: base, offset: off } = inst.op
                && (do_cse || do_sroa)
            {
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
                if do_cse && mem_live != u16::MAX {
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
                        mem_live |= 1u16 << mi;
                        if slot != u32::MAX {
                            mem_slot_mask |= 1u16 << mi;
                        } else {
                            mem_slot_mask &= !(1u16 << mi);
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
                        scratch.val_data[d] = c as u64;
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
                    Op::BitCast(a) if do_fold && func.val_ty(a) == ty => {
                        replaced_with = a;
                    }
                    _ if !do_fold => {}
                    Op::VSplat(a) => {
                        if scratch.val_kind[a.0 as usize] == VK_INT {
                            scratch.val_kind[d] = VK_VSPLAT_INT;
                            scratch.val_data[d] = scratch.val_data[a.0 as usize];
                        }
                    }
                    Op::VShl(a, b) | Op::VLShr(a, b) | Op::VAShr(a, b) => {
                        if scratch.val_kind[b.0 as usize] == VK_VSPLAT_INT
                            && matches!(
                                ty,
                                IrType::V128(V128Lane::I16x8 | V128Lane::I32x4 | V128Lane::I64x2)
                                    | IrType::V256(V256Lane::I16x16 | V256Lane::I32x8)
                            )
                        {
                            let imm = scratch.val_data[b.0 as usize].min(255) as u8;
                            inst.op = match inst.op {
                                Op::VShl(..) => Op::VShlImm(a, imm),
                                Op::VLShr(..) => Op::VLShrImm(a, imm),
                                _ => Op::VAShrImm(a, imm),
                            };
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
                        let is_comm = matches!(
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
                        );
                        if is_comm
                            && scratch.val_kind[a.0 as usize] == VK_INT
                            && scratch.val_kind[b.0 as usize] != VK_INT
                            && func.val_ty(a) == func.val_ty(b)
                        {
                            std::mem::swap(&mut a, &mut b);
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
                        let (ak, bk) = (
                            scratch.val_kind[a.0 as usize],
                            scratch.val_kind[b.0 as usize],
                        );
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
                                Op::And(..) => {
                                    scratch.val_kind[d] = VK_AND_MASK;
                                    scratch.val_data[d] = bv;
                                }
                                Op::LShr(..) if bv < ty_bits(ty) => {
                                    scratch.val_kind[d] = VK_URANGE;
                                    scratch.val_data[d] = m >> (bv as u32);
                                }
                                Op::URem(..) if bv > 0 => {
                                    scratch.val_kind[d] = VK_URANGE;
                                    scratch.val_data[d] = bv - 1;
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
                                Op::Sub(..) | Op::SSubTrap(..) | Op::USubTrap(..) | Op::Xor(..) => {
                                    inst.op = Op::ConstInt(0);
                                }
                                Op::And(..) | Op::Or(..) => replaced_with = a,
                                _ => {}
                            }
                        }

                        // Range / guard untrapping for surviving trapping arithmetic.
                        if replaced_with == ValueId::NONE {
                            let untrapped = match inst.op {
                                Op::SAddTrap(..) => {
                                    if ((bk == VK_INT
                                        && bv == 1
                                        && guard_proves_lt_any(&scratch.guards, a, true))
                                        || (ak == VK_INT
                                            && av == 1
                                            && guard_proves_lt_any(&scratch.guards, b, true)))
                                        || signed_ty_bounds(ty)
                                            .zip(val_signed_range(a, ty, &scratch.val_kind, &scratch.val_data))
                                            .zip(val_signed_range(b, ty, &scratch.val_kind, &scratch.val_data))
                                            .is_some_and(|(((lo, hi), (a0, a1)), (b0, b1))| {
                                                a0 + b0 >= lo && a1 + b1 <= hi
                                            })
                                    {
                                        Some(Op::Add(a, b))
                                    } else {
                                        None
                                    }
                                }
                                Op::UAddTrap(..) => {
                                    let guard_ok = (bk == VK_INT
                                        && bv == 1
                                        && guard_proves_lt_any(&scratch.guards, a, false))
                                        || (ak == VK_INT
                                            && av == 1
                                            && guard_proves_lt_any(&scratch.guards, b, false))
                                        || active_loop_iv.is_some_and(|(_, iv_info)| {
                                            let bs = &iv_info.safe_add_bases[..iv_info.safe_add_len as usize];
                                            (a == iv_info.iv
                                                && bs.iter().any(|&x| scratch.repl[x.0 as usize] == b))
                                                || (b == iv_info.iv
                                                    && bs.iter().any(|&x| scratch.repl[x.0 as usize] == a))
                                        });
                                    if guard_ok {
                                        Some(Op::Add(a, b))
                                    } else if let Some((_, amax)) =
                                        val_unsigned_range(a, ty, &scratch.val_kind, &scratch.val_data)
                                        && let Some((_, bmax)) =
                                            val_unsigned_range(b, ty, &scratch.val_kind, &scratch.val_data)
                                        && amax + bmax <= ty_mask(ty) as u128
                                    {
                                        scratch.val_kind[d] = VK_URANGE;
                                        scratch.val_data[d] = (amax + bmax) as u64;
                                        Some(Op::Add(a, b))
                                    } else {
                                        None
                                    }
                                }
                                Op::SSubTrap(..) => {
                                    if signed_ty_bounds(ty)
                                        .zip(val_signed_range(a, ty, &scratch.val_kind, &scratch.val_data))
                                        .zip(val_signed_range(b, ty, &scratch.val_kind, &scratch.val_data))
                                        .is_some_and(|(((lo, hi), (a0, a1)), (b0, b1))| {
                                            a0 - b1 >= lo && a1 - b0 <= hi
                                        })
                                    {
                                        Some(Op::Sub(a, b))
                                    } else {
                                        None
                                    }
                                }
                                Op::USubTrap(..) => {
                                    if (!scratch.guards.is_empty()
                                        && guard_proves_ult(&scratch.guards, b, a, true))
                                        || val_unsigned_range(a, ty, &scratch.val_kind, &scratch.val_data)
                                            .zip(val_unsigned_range(b, ty, &scratch.val_kind, &scratch.val_data))
                                            .is_some_and(|((a0, _), (_, b1))| a0 >= b1)
                                    {
                                        Some(Op::Sub(a, b))
                                    } else {
                                        None
                                    }
                                }
                                Op::SMulTrap(..) => {
                                    if let Some((lo, hi)) = signed_ty_bounds(ty)
                                        && let Some((a0, a1)) =
                                            val_signed_range(a, ty, &scratch.val_kind, &scratch.val_data)
                                        && let Some((b0, b1)) =
                                            val_signed_range(b, ty, &scratch.val_kind, &scratch.val_data)
                                    {
                                        let (p0, p1, p2, p3) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
                                        if p0.min(p1).min(p2).min(p3) >= lo
                                            && p0.max(p1).max(p2).max(p3) <= hi
                                        {
                                            Some(Op::Mul(a, b))
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                }
                                Op::UMulTrap(..) => {
                                    if let Some((_, amax)) =
                                        val_unsigned_range(a, ty, &scratch.val_kind, &scratch.val_data)
                                        && let Some((_, bmax)) =
                                            val_unsigned_range(b, ty, &scratch.val_kind, &scratch.val_data)
                                        && let Some(pmax) = amax.checked_mul(bmax)
                                        && pmax <= ty_mask(ty) as u128
                                    {
                                        scratch.val_kind[d] = VK_URANGE;
                                        scratch.val_data[d] = pmax as u64;
                                        Some(Op::Mul(a, b))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some(new_op) = untrapped {
                                inst.op = new_op;
                                if has_meta && func.inst_meta[ii].1 == OriginTag::OverflowTrap {
                                    func.inst_meta[ii].1 = OriginTag::UserWork;
                                }
                            }
                        }
                    }
                    Op::Neg(a) | Op::Not(a) => {
                        if scratch.val_kind[a.0 as usize] == VK_INT {
                            let av = scratch.val_data[a.0 as usize];
                            let v = if matches!(inst.op, Op::Neg(..)) {
                                (av as i64).wrapping_neg()
                            } else {
                                (!av) as i64
                            };
                            inst.op = Op::ConstInt(v);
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
                            scratch.val_kind[d] = VK_URANGE;
                            scratch.val_data[d] = if is64 { 64 } else { 32 };
                        }
                    }
                    Op::SExt(a) => {
                        let st = func.val_ty(a);
                        if scratch.val_kind[a.0 as usize] == VK_INT {
                            let x = scratch.val_data[a.0 as usize] as i64;
                            let r = match st {
                                IrType::I8 => (x as i8) as i64,
                                IrType::I16 => (x as i16) as i64,
                                IrType::I32 => (x as i32) as i64,
                                _ => x,
                            };
                            inst.op = Op::ConstInt(r);
                        } else if let Some((s0, s1)) =
                            val_signed_range(a, st, &scratch.val_kind, &scratch.val_data)
                            && s0 >= 0
                        {
                            scratch.val_kind[d] = VK_URANGE;
                            scratch.val_data[d] = s1 as u64;
                        } else {
                            scratch.val_kind[d] = match st {
                                IrType::I8 => VK_SEXT_I8,
                                IrType::I16 => VK_SEXT_I16,
                                IrType::I32 => VK_SEXT_I32,
                                _ => VK_NONE,
                            };
                        }
                    }
                    Op::ZExt(a) => {
                        let st = func.val_ty(a);
                        if scratch.val_kind[a.0 as usize] == VK_INT {
                            let v = scratch.val_data[a.0 as usize] & ty_mask(st);
                            inst.op = Op::ConstInt(v as i64);
                        } else if let Some((_, u1)) =
                            val_unsigned_range(a, st, &scratch.val_kind, &scratch.val_data)
                        {
                            scratch.val_kind[d] = VK_URANGE;
                            scratch.val_data[d] = u1 as u64;
                        } else {
                            scratch.val_kind[d] = match st {
                                IrType::I8 => VK_ZEXT_I8,
                                IrType::I16 => VK_ZEXT_I16,
                                IrType::I32 => VK_ZEXT_I32,
                                _ => VK_NONE,
                            };
                        }
                    }
                    Op::Trunc(a) => {
                        if scratch.val_kind[a.0 as usize] == VK_INT {
                            let v = scratch.val_data[a.0 as usize] & ty_mask(ty);
                            inst.op = Op::ConstInt(v as i64);
                        }
                    }
                    Op::ICmp(cond, a, b) => {
                        let mut res = if a == b {
                            Some(matches!(
                                cond,
                                ICmpCond::Eq | ICmpCond::Sle | ICmpCond::Sge | ICmpCond::Ule | ICmpCond::Uge
                            ))
                        } else if scratch.val_kind[a.0 as usize] == VK_INT
                            && scratch.val_kind[b.0 as usize] == VK_INT
                        {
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
                        } else if scratch.val_kind[b.0 as usize] == VK_INT
                            && let Some((_, amax)) = val_unsigned_range(
                                a,
                                func.val_ty(a),
                                &scratch.val_kind,
                                &scratch.val_data,
                            )
                        {
                            let bv = (scratch.val_data[b.0 as usize] & ty_mask(func.val_ty(a))) as u128;
                            match cond {
                                ICmpCond::Uge if amax < bv => Some(false),
                                ICmpCond::Ult if amax < bv => Some(true),
                                ICmpCond::Ugt if amax <= bv => Some(false),
                                ICmpCond::Ule if amax <= bv => Some(true),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if res.is_none() && !scratch.guards.is_empty() {
                            res = match cond {
                                ICmpCond::Ult if guard_proves_ult(&scratch.guards, a, b, false) => Some(true),
                                ICmpCond::Uge if guard_proves_ult(&scratch.guards, a, b, false) => Some(false),
                                ICmpCond::Ule if guard_proves_ult(&scratch.guards, a, b, true) => Some(true),
                                ICmpCond::Ugt if guard_proves_ult(&scratch.guards, a, b, true) => Some(false),
                                _ => scratch.guards.iter().find_map(|&g| {
                                    if g.lhs == a && g.rhs == b {
                                        if g.cond == cond { Some(true) } else if g.cond == cond.invert() { Some(false) } else { None }
                                    } else if g.lhs == b && g.rhs == a {
                                        let sc = g.cond.swap();
                                        if sc == cond { Some(true) } else if sc == cond.invert() { Some(false) } else { None }
                                    } else {
                                        None
                                    }
                                }),
                            };
                        }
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
                            inst.op = Op::ConstInt(if signed { f as i64 } else { (f as u64) as i64 });
                        }
                    }
                    Op::Select { cond, a: sa, b: sb } => {
                        if sa == sb {
                            replaced_with = sa;
                        } else if scratch.val_kind[cond.0 as usize] == VK_INT {
                            replaced_with = if scratch.val_data[cond.0 as usize] != 0 { sa } else { sb };
                        } else if ty.is_int()
                            && let Some(cinst) = get_def_inst(cond, &func.val_def, &func.insts, &scratch.hoist_insts)
                            && let Op::ICmp(cc, lhs, rhs) = cinst.op
                        {
                            let u_min = (matches!(cc, ICmpCond::Ult | ICmpCond::Ule) && sa == lhs && sb == rhs)
                                || (matches!(cc, ICmpCond::Ugt | ICmpCond::Uge) && sa == rhs && sb == lhs);
                            let c_opt = if scratch.val_kind[rhs.0 as usize] == VK_INT {
                                Some((lhs, scratch.val_data[rhs.0 as usize]))
                            } else if scratch.val_kind[lhs.0 as usize] == VK_INT {
                                Some((rhs, scratch.val_data[lhs.0 as usize]))
                            } else {
                                None
                            };
                            if let Some((other, cu)) = c_opt {
                                let cs = cu as i64;
                                if u_min {
                                    scratch.val_kind[d] = VK_URANGE;
                                    scratch.val_data[d] = cu;
                                } else if cs >= 0 {
                                    let is_smax = (matches!(cc, ICmpCond::Sgt | ICmpCond::Sge) && sa == lhs && sb == rhs)
                                        || (matches!(cc, ICmpCond::Slt | ICmpCond::Sle) && sa == rhs && sb == lhs);
                                    let is_smin = (matches!(cc, ICmpCond::Slt | ICmpCond::Sle) && sa == lhs && sb == rhs)
                                        || (matches!(cc, ICmpCond::Sgt | ICmpCond::Sge) && sa == rhs && sb == lhs);
                                    if is_smax {
                                        if let Some((_, tmax)) = signed_ty_bounds(ty) {
                                            scratch.val_kind[d] = VK_SRANGE_POS;
                                            scratch.val_data[d] = tmax as u64;
                                        }
                                    } else if is_smin
                                        && let Some((omin, _)) = val_signed_range(other, ty, &scratch.val_kind, &scratch.val_data)
                                    {
                                        if omin >= 0 {
                                            scratch.val_kind[d] = VK_SRANGE_POS;
                                            scratch.val_data[d] = cu;
                                        } else if omin >= -(cs as i128) {
                                            scratch.val_kind[d] = VK_SRANGE_SYM;
                                            scratch.val_data[d] = cu;
                                        }
                                    }
                                }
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
                    scratch.val_data[d] = c as u64;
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
                            !lp.contains_lpos(scratch.val_def_lpos[ha.0 as usize])
                                && !lp.contains_lpos(scratch.val_def_lpos[hb.0 as usize])
                        };
                        if !inv {
                            break;
                        }
                        target_lp = lp_i;
                        lp_i = lp.parent as usize;
                    }
                    if target_lp != 0 {
                        let pre = scratch.loop_preheader[target_lp] as usize;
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
                Some(scratch.val_data[cond.0 as usize] != 0)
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
                scratch.guards.truncate(saved_gl as usize);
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

    let max_tco_args: u16 = if cfg!(windows) { 4 } else { 6 };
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
                        continue;
                    }
                    if write_i != ii {
                        func.insts[write_i] = inst;
                        if has_meta {
                            func.inst_meta[write_i] = func.inst_meta[ii];
                        }
                        if inst.dst != ValueId::NONE {
                            func.val_def[inst.dst.0 as usize] = write_i as u32;
                        }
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
        Op::SlotAddr(s) => s.0 += slot_off,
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
                    let insts_len = func.insts.len() as u32 - insts_start;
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
                        Term::TailCall { target_fn, args, call_conv } => Term::TailCall {
                            target_fn,
                            args: copy_args(args, &mut func.args),
                            call_conv,
                        },
                    };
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
