//! Single architecture-independent AST → flat typed SSA `IrFunc` lowering.
//!
//! Handles scalars (in SSA virtual registers with zero stack spills), aggregates
//! (`struct`, payload `enum`, `Option`, `Result`, `str`, `[T]` in `StackSlot`s),
//! multi-return in registers (`Term::Ret(ArgRange)` + `Op::CallRet`), `match` &
//! `if let`, `?`/`or_return`/`or_else`, `loop x in 0..n where cond`, UFCS,
//! comptime reflection, math/clock/IO intrinsics, and unified LIFO cleanups
//! (`defer`, `@drop` + conditional drop flags, `@with(exit_fn)`).

use crate::ast::*;
use crate::ir::*;
use crate::lexer::unescape_string_literal;
use crate::runtime::RuntimeFn;
use crate::sema::*;
use crate::span::{Span, SymId, SymInterner};

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlicePredKind {
    Position,
    Any,
    All,
    Count,
    Find,
}

enum LoweredColMask {
    CmpScalar {
        col_ptr: ValueId,
        col_ty: TypeId,
        esz_v: ValueId,
        op: BinOp,
        rhs_val: ValueId,
        rhs_splat: ValueId,
    },
    CmpCols {
        lhs_ptr: ValueId,
        rhs_ptr: ValueId,
        col_ty: TypeId,
        esz_v: ValueId,
        op: BinOp,
    },
    And(Box<LoweredColMask>, Box<LoweredColMask>),
    Or(Box<LoweredColMask>, Box<LoweredColMask>),
    Not(Box<LoweredColMask>),
}

/// Converts a scalar Neolang `TypeId` to its `IrType`.
#[inline]
pub fn lower_scalar_type(index: &ProgramIndex, ty: TypeId) -> IrType {
    match ty {
        TypeId::VOID | TypeId::NEVER | TypeId::ERROR => IrType::Void,
        TypeId::BOOL | TypeId::I8 | TypeId::U8 | TypeId::ORDERING => IrType::I8,
        TypeId::I16 | TypeId::U16 => IrType::I16,
        TypeId::I32 | TypeId::U32 | TypeId::UTF8_ERROR => IrType::I32,
        TypeId::I64 | TypeId::U64 => IrType::I64,
        TypeId::F32 => IrType::F32,
        TypeId::F64 => IrType::F64,
        TypeId::REGION => IrType::Ptr,
        _ => match &index.type_meta(ty).kind {
            TypeKind::Distinct { underlying, .. } => lower_scalar_type(index, *underlying),
            TypeKind::Enum(em) if !em.has_payload => lower_scalar_type(index, em.repr_ty),
            TypeKind::Flags(fm) => lower_scalar_type(index, fm.repr_ty),
            TypeKind::Mask(_) => IrType::I64,
            TypeKind::Handle(_) | TypeKind::RowId(_) | TypeKind::GpuPtr { .. } => IrType::I64,
            _ => IrType::Ptr,
        },
    }
}

/// Fills `out` with the flat list of IR return types for a function return `TypeId`.
pub fn fill_fn_ir_ret_types(index: &ProgramIndex, ret_ty: TypeId, out: &mut Vec<IrType>) {
    out.clear();
    if ret_ty == TypeId::VOID || ret_ty == TypeId::ERROR || ret_ty == TypeId::NEVER {
        return;
    }
    if let TypeKind::Tuple(elems) = &index.type_meta(ret_ty).kind {
        if elems.len() <= 4 && elems.iter().all(|&e| index.is_scalar_ir(e)) {
            for &e in elems {
                out.push(lower_scalar_type(index, e));
            }
            return;
        }
    }
    if index.is_scalar_ir(ret_ty) {
        out.push(lower_scalar_type(index, ret_ty));
    }
}

/// Returns the flat list of IR return types for a function return `TypeId`.
/// Tuples up to 4 scalar elements return directly in registers (`items.fn.multi-return`).
pub fn fn_ir_ret_types(index: &ProgramIndex, ret_ty: TypeId) -> Vec<IrType> {
    let mut out = Vec::new();
    fill_fn_ir_ret_types(index, ret_ty, &mut out);
    out
}

/// True if a function returning `ret_ty` uses a hidden `sret: Ptr` first parameter.
#[inline]
pub fn fn_uses_sret(index: &ProgramIndex, ret_ty: TypeId) -> bool {
    if ret_ty == TypeId::VOID || ret_ty == TypeId::ERROR || ret_ty == TypeId::NEVER {
        return false;
    }
    if let TypeKind::Tuple(elems) = &index.type_meta(ret_ty).kind {
        if elems.len() <= 4 && elems.iter().all(|&e| index.is_scalar_ir(e)) {
            return false;
        }
    }
    !index.is_scalar_ir(ret_ty)
}

/// Reusable scratch buffers for Pass 1.5 IR lowering (zero per-function heap allocations).
#[derive(Debug, Default)]
pub struct LowerScratch {
    local_vals: Vec<ValueId>,
    cursor_rems: Vec<ValueId>,
    local_live: Vec<bool>,
    drop_flag_slots: Vec<Option<SlotId>>,
    cleanups: Vec<CleanupEntry>,
    loop_stack: Vec<LoopCtx>,
    saved_locals_stack: Vec<ValueId>,
    mutated_buf: Vec<LocalId>,
    tys_buf: Vec<IrType>,
    vals_buf: Vec<ValueId>,
    pub enable_avx2: bool,
    pub target_arch: Option<crate::config::TargetArch>,
}

impl LowerScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.local_vals.clear();
        self.cursor_rems.clear();
        self.local_live.clear();
        self.drop_flag_slots.clear();
        self.cleanups.clear();
        self.loop_stack.clear();
        self.saved_locals_stack.clear();
        self.mutated_buf.clear();
        self.tys_buf.clear();
        self.vals_buf.clear();
    }
}

/// Lowers one checked function body into `out` (`IrFunc` in `WorkerScratch`),
/// appending any string literal bytes into `rodata`.
pub fn lower_fn<I: SymInterner>(
    full_src: &str,
    index: &ProgramIndex,
    interner: &I,
    fn_id: FnId,
    ast: &AstArena,
    body: ParsedBody,
    typed: &mut TypedBody,
    rodata: &mut Vec<Vec<u8>>,
    out: &mut IrFunc,
) {
    let mut scratch = LowerScratch::new();
    lower_fn_with_scratch(
        full_src,
        index,
        interner,
        fn_id,
        ast,
        body,
        typed,
        &mut scratch,
        false,
        true,
        rodata,
        out,
    );
}

/// Zero-allocation version of `lower_fn` reusing `WorkerScratch::lower`.
#[allow(clippy::too_many_arguments)]
pub fn lower_fn_with_scratch<I: SymInterner>(
    full_src: &str,
    index: &ProgramIndex,
    interner: &I,
    fn_id: FnId,
    ast: &AstArena,
    body: ParsedBody,
    typed: &mut TypedBody,
    scratch: &mut LowerScratch,
    enable_profiling: bool,
    check_overflow: bool,
    rodata: &mut Vec<Vec<u8>>,
    out: &mut IrFunc,
) {
    let mut unused_extra = Vec::new();
    lower_fn_with_outlining(
        full_src,
        index,
        interner,
        fn_id,
        ast,
        body,
        typed,
        scratch,
        enable_profiling,
        check_overflow,
        rodata,
        0,
        &mut unused_extra,
        false,
        out,
    );
}

/// Full IR lowerer supporting outlined companion helper functions for real
/// multi-threaded `spawn`, `parallel:`, and `par loop` / `par simd loop` (`spec/08`).
#[allow(clippy::too_many_arguments)]
pub fn lower_fn_with_outlining<I: SymInterner>(
    full_src: &str,
    index: &ProgramIndex,
    interner: &I,
    fn_id: FnId,
    ast: &AstArena,
    body: ParsedBody,
    typed: &mut TypedBody,
    scratch: &mut LowerScratch,
    enable_profiling: bool,
    check_overflow: bool,
    rodata: &mut Vec<Vec<u8>>,
    extra_fn_base: u32,
    extra_funcs: &mut Vec<IrFunc>,
    enable_outlining: bool,
    out: &mut IrFunc,
) {
    out.clear();
    scratch.clear();
    let sig = &index.fns[fn_id.0 as usize];
    out.fn_id = fn_id.0;
    fill_fn_ir_ret_types(index, sig.ret_ty, &mut out.ret_types);
    let is_void_main = sig.owner_type.is_none()
        && sig.ret_ty == TypeId::VOID
        && interner.resolve_sym(sig.name) == "main";
    if is_void_main {
        out.ret_types.push(IrType::I32);
    }
    let uses_sret = fn_uses_sret(index, sig.ret_ty);

    scratch.tys_buf.clear();
    if uses_sret {
        out.param_types.push(IrType::Ptr);
        scratch.tys_buf.push(IrType::Ptr);
    }
    for p in &sig.params {
        let pt = lower_scalar_type(index, p.ty);
        out.param_types.push(pt);
        scratch.tys_buf.push(pt);
    }
    // `items.fn.set.lowering`: append plain `set` fields as direct parameters, and pass each
    // `set ..Struct as alias` spread group as a single `Ptr` parameter pointing to the struct.
    let set_param_count = sig.set_fields.len();
    let mut si = 0usize;
    while si < set_param_count {
        let sf = &sig.set_fields[si];
        if let Some(alias) = sf.spread_alias {
            out.param_types.push(IrType::Ptr);
            scratch.tys_buf.push(IrType::Ptr);
            while si < set_param_count && sig.set_fields[si].spread_alias == Some(alias) {
                si += 1;
            }
        } else {
            let pt = lower_scalar_type(index, sf.ty);
            out.param_types.push(pt);
            scratch.tys_buf.push(pt);
            si += 1;
        }
    }

    let entry_bb = out.create_block(&scratch.tys_buf);
    out.begin_block(entry_bb);

    let sret_ptr = if uses_sret {
        Some(out.block_param(entry_bb, 0))
    } else {
        None
    };
    let param_offset = usize::from(uses_sret);

    scratch.local_vals.resize(typed.locals.len(), ValueId::NONE);
    scratch.cursor_rems.resize(typed.locals.len(), ValueId::NONE);
    scratch.local_live.resize(typed.locals.len(), true);
    scratch.drop_flag_slots.resize(typed.locals.len(), None);
    for i in 0..sig.params.len() {
        if i < scratch.local_vals.len() {
            let pv = out.block_param(entry_bb, i + param_offset);
            scratch.local_vals[i] = pv;
            if out.record_meta {
                out.set_val_name(pv, index.interner.resolve(sig.params[i].name));
            }
        }
    }
    let mut alias_idx = sig.params.len() + set_param_count;
    let mut ir_param_idx = sig.params.len() + param_offset;
    let mut si = 0usize;
    while si < set_param_count {
        let sf = &sig.set_fields[si];
        if let Some(alias) = sf.spread_alias {
            let sptr = out.block_param(entry_bb, ir_param_idx);
            ir_param_idx += 1;
            while si < set_param_count && sig.set_fields[si].spread_alias == Some(alias) {
                si += 1;
            }
            if alias_idx < scratch.local_vals.len() {
                scratch.local_vals[alias_idx] = sptr;
            }
            alias_idx += 1;
        } else {
            let lid = sig.params.len() + si;
            if lid < scratch.local_vals.len() {
                scratch.local_vals[lid] = out.block_param(entry_bb, ir_param_idx);
            }
            ir_param_idx += 1;
            si += 1;
        }
    }

    let mut lowerer = Lowerer {
        full_src,
        index,
        interner,
        ast,
        typed,
        rodata,
        ir: out,
        cur_bb: entry_bb,
        terminated: false,
        sret_ptr,
        pending_dest: None,
        last_scope_exit_val: ValueId::NONE,
        local_vals: &mut scratch.local_vals,
        cursor_rems: &mut scratch.cursor_rems,
        local_live: &mut scratch.local_live,
        drop_flag_slots: &mut scratch.drop_flag_slots,
        cleanups: &mut scratch.cleanups,
        loop_stack: &mut scratch.loop_stack,
        saved_locals_stack: &mut scratch.saved_locals_stack,
        mutated_buf: &mut scratch.mutated_buf,
        tys_buf: &mut scratch.tys_buf,
        vals_buf: &mut scratch.vals_buf,
        enable_profiling,
        check_overflow: check_overflow
            && !sig.is_wrapping
            && !matches!(sig.kind, crate::ast::FnKind::Asm(_)),
        extra_fn_base,
        extra_funcs,
        enable_outlining,
        trap_bb: None,
        fields_of_targets: Vec::new(),
        in_validated_simd_tail: false,
        enable_avx2: scratch.enable_avx2,
        target_arch: scratch.target_arch.unwrap_or_else(crate::config::TargetArch::host),
        avx2_body: false,
    };

    // Register `own` non-Copy parameters for drop on scope exit (disarmed automatically if moved).
    let num_locals = lowerer.typed.locals.len();
    for (i, p) in sig.params.iter().enumerate() {
        if p.mode == ParamMode::Own && i < num_locals {
            lowerer.register_local_drop(LocalId(i as u32));
        }
    }

    // `@profile` function-level instrumentation (`prof.attr`, `prof.overhead`):
    // emits ZERO instructions when `!enable_profiling`!
    if enable_profiling {
        if let Some(tag) = &sig.profile_tag {
            lowerer.emit_profile_scope_enter(tag.as_bytes());
        }
    }

    let tail = lowerer.lower_block(body.stmts, true);
    if !lowerer.terminated {
        if lowerer.sret_ptr.is_some() {
            if let Some(tv) = tail {
                let sz = index.type_meta(sig.ret_ty).size;
                lowerer.ir.push_inst(
                    lowerer.cur_bb,
                    IrType::Void,
                    Op::Memcpy {
                        dst: lowerer.sret_ptr.unwrap(),
                        src: tv,
                        size: sz,
                    },
                );
            }
            lowerer.emit_cleanups_to(0);
            lowerer
                .ir
                .set_term(lowerer.cur_bb, Term::Ret(ArgRange::EMPTY));
        } else if lowerer.ir.ret_types.is_empty() {
            lowerer.emit_cleanups_to(0);
            lowerer
                .ir
                .set_term(lowerer.cur_bb, Term::Ret(ArgRange::EMPTY));
        } else if is_void_main {
            lowerer.emit_cleanups_to(0);
            let zero = lowerer
                .ir
                .push_inst(lowerer.cur_bb, IrType::I32, Op::ConstInt(0));
            let r = lowerer.ir.push_args(&[zero]);
            lowerer.ir.set_term(lowerer.cur_bb, Term::Ret(r));
        } else if lowerer.ir.ret_types.len() > 1 {
            let elem_tys = match &index.type_meta(sig.ret_ty).kind {
                TypeKind::Tuple(es) => es.as_slice(),
                _ => &[],
            };
            let mut ret_arr = [ValueId::NONE; 4];
            let ret_count = if let Some(v0) = tail {
                lowerer.unpack_scalar_tuple_ret(v0, elem_tys, &mut ret_arr)
            } else {
                let nret = lowerer.ir.ret_types.len().min(4);
                for i in 0..nret {
                    let rt = lowerer.ir.ret_types[i];
                    ret_arr[i] = lowerer.ir.push_inst(lowerer.cur_bb, rt, Op::ConstInt(0));
                }
                nret
            };
            lowerer.emit_cleanups_to(0);
            let r = lowerer.ir.push_args(&ret_arr[..ret_count]);
            lowerer.ir.set_term(lowerer.cur_bb, Term::Ret(r));
        } else {
            let v = tail.unwrap_or_else(|| {
                let rt = lowerer.ir.ret_types[0];
                lowerer.ir.push_inst(lowerer.cur_bb, rt, Op::ConstInt(0))
            });
            let v = lowerer.coerce_value(v, sig.ret_ty);
            lowerer.emit_cleanups_to(0);
            let r = lowerer.ir.push_args(&[v]);
            lowerer.ir.set_term(lowerer.cur_bb, Term::Ret(r));
        }
    }
    lowerer.finalize_trap_blocks();
    drop(lowerer);

    if sig.is_offthread {
        let user_fid = extra_fn_base + extra_funcs.len() as u32;
        let mut user_ir = std::mem::replace(out, IrFunc::new());
        user_ir.fn_id = user_fid;
        extra_funcs.push(user_ir);

        out.fn_id = fn_id.0;
        out.ret_types.push(IrType::I32);
        let bb = out.create_block(&[]);
        out.begin_block(bb);
        let fn_ptr = out.push_inst(bb, IrType::Ptr, Op::FnAddr(user_fid));
        let args = out.push_args(&[fn_ptr]);
        let rc = out.push_inst(
            bb,
            IrType::I32,
            Op::CallRuntime {
                func: RuntimeFn::AppRunMain,
                args,
            },
        );
        let ret_args = out.push_args(&[rc]);
        out.set_term(bb, Term::Ret(ret_args));
    }
}

#[derive(Clone, Debug)]
enum CleanupEntry {
    Defer(ExprId),
    DropValue {
        lid: LocalId,
    },
    RegionRestore {
        region_val: ValueId,
        cp_val: ValueId,
    },
    RingWriteEnd {
        ring_val: ValueId,
    },
    RingReadEnd {
        ring_val: ValueId,
    },
    ProfileExit {
        tag_ptr: ValueId,
        tag_len: ValueId,
        start_cycles: ValueId,
    },
    ScopeExit {
        exit_fn: FnId,
        receiver_val: ValueId,
        state_val: Option<ValueId>,
        ret_mode: ScopeExitRet,
    },
    WriteBackLocal {
        orig: LocalId,
        alias: LocalId,
    },
    WriteBackPtr {
        ptr: ValueId,
        offset: i32,
        alias: LocalId,
    },
}

#[derive(Debug, Clone, Copy)]
enum ScopeExitRet {
    Discard,
    CaptureScalar,
    StorePtr(ValueId),
}

#[derive(Debug)]
struct LoopCtx {
    header_bb: BlockId,
    exit_bb: BlockId,
    mut_start: usize,
    mut_end: usize,
    /// For `loop i in ...`: precomputed next index/pos value to pass to `header_bb` on `continue`.
    for_step: Option<ValueId>,
    cleanup_depth: usize,
}

struct Lowerer<'a, I: SymInterner> {
    full_src: &'a str,
    index: &'a ProgramIndex,
    interner: &'a I,
    ast: &'a AstArena,
    typed: &'a mut TypedBody,
    rodata: &'a mut Vec<Vec<u8>>,
    ir: &'a mut IrFunc,
    cur_bb: BlockId,
    terminated: bool,
    sret_ptr: Option<ValueId>,
    pending_dest: Option<(ValueId, TypeId)>,
    last_scope_exit_val: ValueId,
    local_vals: &'a mut Vec<ValueId>,
    cursor_rems: &'a mut Vec<ValueId>,
    local_live: &'a mut Vec<bool>,
    drop_flag_slots: &'a mut Vec<Option<SlotId>>,
    cleanups: &'a mut Vec<CleanupEntry>,
    loop_stack: &'a mut Vec<LoopCtx>,
    saved_locals_stack: &'a mut Vec<ValueId>,
    mutated_buf: &'a mut Vec<LocalId>,
    tys_buf: &'a mut Vec<IrType>,
    vals_buf: &'a mut Vec<ValueId>,
    enable_profiling: bool,
    check_overflow: bool,
    extra_fn_base: u32,
    extra_funcs: &'a mut Vec<IrFunc>,
    enable_outlining: bool,
    trap_bb: Option<BlockId>,
    fields_of_targets: Vec<(u32, ValueId)>,
    in_validated_simd_tail: bool,
    enable_avx2: bool,
    target_arch: crate::config::TargetArch,
    avx2_body: bool,
}

impl<'a, I: SymInterner> Lowerer<'a, I> {
    fn unpack_scalar_tuple_ret(
        &mut self,
        v0: ValueId,
        elem_tys: &[TypeId],
        ret_arr: &mut [ValueId; 4],
    ) -> usize {
        let br = self.ir.blocks[self.cur_bb.0 as usize].insts_range();
        let is_reg_call = self.ir.insts[br].last().is_some_and(|inst| {
            inst.dst == v0 && matches!(inst.op, Op::Call { .. } | Op::CallIndirect { .. })
        });
        let mut ret_count = 0usize;
        if is_reg_call {
            ret_arr[0] = v0;
            ret_count = 1;
            for (k, &et) in elem_tys.iter().enumerate().skip(1).take(3) {
                ret_arr[ret_count] =
                    self.ir
                        .push_inst(self.cur_bb, self.scalar_ty(et), Op::CallRet(k as u8));
                ret_count += 1;
            }
            for i in 0..ret_count {
                if let Some(&et) = elem_tys.get(i) {
                    ret_arr[i] = self.coerce_value(ret_arr[i], et);
                }
            }
        } else {
            let mut off = 0u32;
            for (i, &et) in elem_tys.iter().take(4).enumerate() {
                let (em_align, em_size) = {
                    let em = self.tmeta(et);
                    (em.align, em.size)
                };
                off = align_up(off, em_align);
                let ir_ty = self.ir.ret_types[i];
                ret_arr[ret_count] = self.ir.push_inst(
                    self.cur_bb,
                    ir_ty,
                    Op::Load {
                        ptr: v0,
                        offset: off as i32,
                    },
                );
                ret_count += 1;
                off += em_size;
            }
        }
        ret_count
    }

    fn emit_bounds_trap_block(&mut self, has_vals: bool) -> BlockId {
        let bb = if has_vals {
            self.ir.create_block(&[IrType::I64, IrType::I64])
        } else {
            self.ir.create_block(&[])
        };
        self.ir.blocks[bb.0 as usize].is_cold = true;
        self.ir.begin_block(bb);
        let loc_str = self.format_span_loc(self.ir.cur_span);
        let loc_bytes = loc_str.into_bytes();
        let loc_len = loc_bytes.len() as i64;
        let did = DataId(self.rodata.len() as u32);
        self.rodata.push(loc_bytes);
        let lp = self.ir.push_inst(bb, IrType::Ptr, Op::DataAddr(did));
        let ll = self.ir.push_inst(bb, IrType::I64, Op::ConstInt(loc_len));
        let (iv, lv) = if has_vals {
            (self.ir.block_param(bb, 0), self.ir.block_param(bb, 1))
        } else {
            (
                self.ir.push_inst(bb, IrType::I64, Op::ConstInt(0)),
                self.ir.push_inst(bb, IrType::I64, Op::ConstInt(-1)),
            )
        };
        let args = self.ir.push_args(&[lp, ll, iv, lv]);
        self.ir.push_inst(
            bb,
            IrType::Void,
            Op::CallRuntime {
                func: RuntimeFn::TrapBoundsAt,
                args,
            },
        );
        self.ir.set_term(bb, Term::Unreachable);
        bb
    }

    #[inline]
    fn get_bounds_trap_bb(&mut self) -> BlockId {
        self.emit_bounds_trap_block(false)
    }

    #[inline]
    fn get_bounds_trap_bb_vals(&mut self, idx: ValueId, len: ValueId) -> (BlockId, ArgRange) {
        let bb = self.emit_bounds_trap_block(true);
        let args = self.ir.push_args(&[idx, len]);
        (bb, args)
    }

    #[inline]
    fn get_trap_bb(&mut self) -> BlockId {
        if let Some(bb) = self.trap_bb {
            bb
        } else {
            let bb = self.ir.create_block(&[]);
            self.trap_bb = Some(bb);
            bb
        }
    }

    fn finalize_trap_blocks(&mut self) {
        if let Some(bb) = self.trap_bb {
            self.ir.begin_block(bb);
            self.ir.push_inst(bb, IrType::Void, Op::Trap);
            self.ir.set_term(bb, Term::Unreachable);
        }
    }
    fn emit_profile_scope_enter(&mut self, tag_bytes: &[u8]) {
        let data_id = DataId(self.rodata.len() as u32);
        self.rodata.push(tag_bytes.to_vec());
        let tp = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(data_id));
        let tl = self.ir.push_inst(
            self.cur_bb,
            IrType::I64,
            Op::ConstInt(tag_bytes.len() as i64),
        );
        let args = self.ir.push_args(&[tp, tl]);
        let start_cycles = self.ir.push_inst(
            self.cur_bb,
            IrType::I64,
            Op::CallRuntime {
                func: RuntimeFn::ProfileEnter,
                args,
            },
        );
        self.cleanups.push(CleanupEntry::ProfileExit {
            tag_ptr: tp,
            tag_len: tl,
            start_cycles,
        });
    }
    fn emit_cleanups_to(&mut self, target_depth: usize) {
        if self.cleanups.len() <= target_depth {
            return;
        }
        let entries: Vec<CleanupEntry> = self.cleanups[target_depth..]
            .iter()
            .rev()
            .cloned()
            .collect();
        for entry in entries {
            if self.terminated {
                break;
            }
            match entry {
                CleanupEntry::Defer(expr) => {
                    self.lower_expr(expr);
                }
                CleanupEntry::DropValue { lid } => {
                    self.emit_drop_local(lid);
                }
                CleanupEntry::RegionRestore { region_val, cp_val } => {
                    let args = self.ir.push_args(&[region_val, cp_val]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::RegionRestore,
                            args,
                        },
                    );
                }
                CleanupEntry::RingWriteEnd { ring_val } => {
                    let args = self.ir.push_args(&[ring_val]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::RingWriteEnd,
                            args,
                        },
                    );
                }
                CleanupEntry::RingReadEnd { ring_val } => {
                    let args = self.ir.push_args(&[ring_val]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::RingReadEnd,
                            args,
                        },
                    );
                }
                CleanupEntry::ProfileExit {
                    tag_ptr,
                    tag_len,
                    start_cycles,
                } => {
                    let args = self.ir.push_args(&[tag_ptr, tag_len, start_cycles]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::ProfileExit,
                            args,
                        },
                    );
                }
                CleanupEntry::ScopeExit {
                    exit_fn,
                    receiver_val,
                    state_val,
                    ret_mode,
                } => {
                    let exit_ret_ty = self.index.fns[exit_fn.0 as usize].ret_ty;
                    let uses_sret = fn_uses_sret(self.index, exit_ret_ty);
                    if uses_sret {
                        let sret_ptr = match ret_mode {
                            ScopeExitRet::StorePtr(p) => p,
                            _ => {
                                let m = self.index.type_meta(exit_ret_ty);
                                let slot = self.ir.new_slot(m.size.max(1), m.align);
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                            }
                        };
                        let args = if let Some(sv) = state_val {
                            self.ir.push_args(&[sret_ptr, receiver_val, sv])
                        } else {
                            self.ir.push_args(&[sret_ptr, receiver_val])
                        };
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Call {
                                target_fn: exit_fn.0,
                                args,
                                call_conv: CallConv::Default,
                            },
                        );
                        if matches!(ret_mode, ScopeExitRet::Discard)
                            && exit_ret_ty != TypeId::VOID
                            && exit_ret_ty != TypeId::ERROR
                            && exit_ret_ty != TypeId::NEVER
                            && !self.index.type_meta(exit_ret_ty).is_copy
                        {
                            self.emit_drop_value(sret_ptr, exit_ret_ty);
                        }
                    } else {
                        let tuple_elems = match &self.index.type_meta(exit_ret_ty).kind {
                            TypeKind::Tuple(elems) => Some(elems.clone()),
                            _ => None,
                        };
                        let call_ret_ty = if exit_ret_ty == TypeId::VOID
                            || exit_ret_ty == TypeId::ERROR
                            || exit_ret_ty == TypeId::NEVER
                        {
                            IrType::Void
                        } else if let Some(ref elems) = tuple_elems {
                            elems
                                .first()
                                .map(|&e| self.scalar_ty(e))
                                .unwrap_or(IrType::Void)
                        } else {
                            self.scalar_ty(exit_ret_ty)
                        };
                        let args = if let Some(sv) = state_val {
                            self.ir.push_args(&[receiver_val, sv])
                        } else {
                            self.ir.push_args(&[receiver_val])
                        };
                        let res = self.ir.push_inst(
                            self.cur_bb,
                            call_ret_ty,
                            Op::Call {
                                target_fn: exit_fn.0,
                                args,
                                call_conv: CallConv::Default,
                            },
                        );
                        if let Some(ref elems) = tuple_elems {
                            if let ScopeExitRet::StorePtr(ptr) = ret_mode {
                                let mut off = 0u32;
                                for (k, &et) in elems.iter().enumerate() {
                                    let em = self.index.type_meta(et);
                                    off = align_up(off, em.align);
                                    let v = if k == 0 {
                                        res
                                    } else {
                                        self.ir.push_inst(
                                            self.cur_bb,
                                            self.scalar_ty(et),
                                            Op::CallRet(k as u8),
                                        )
                                    };
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::Store {
                                            ptr,
                                            offset: off as i32,
                                            val: v,
                                        },
                                    );
                                    off += em.size;
                                }
                            }
                        } else {
                            match ret_mode {
                                ScopeExitRet::CaptureScalar => {
                                    self.last_scope_exit_val = res;
                                }
                                ScopeExitRet::StorePtr(ptr) => {
                                    if call_ret_ty != IrType::Void {
                                        self.ir.push_inst(
                                            self.cur_bb,
                                            IrType::Void,
                                            Op::Store {
                                                ptr,
                                                offset: 0,
                                                val: res,
                                            },
                                        );
                                    }
                                }
                                ScopeExitRet::Discard => {
                                    if call_ret_ty != IrType::Void
                                        && !self.index.type_meta(exit_ret_ty).is_copy
                                    {
                                        self.emit_drop_value(res, exit_ret_ty);
                                    }
                                }
                            }
                        }
                    }
                }
                CleanupEntry::WriteBackLocal { orig, alias } => {
                    self.local_vals[orig.0 as usize] = self.local_vals[alias.0 as usize];
                }
                CleanupEntry::WriteBackPtr { ptr, offset, alias } => {
                    let v = self.local_vals[alias.0 as usize];
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr,
                            offset,
                            val: v,
                        },
                    );
                }
            }
        }
    }

    fn lower_with(
        &mut self,
        is_mut: bool,
        expr: ExprId,
        alias: Option<SymId>,
        body: IdRange,
        alias_lid: Option<LocalId>,
        want_result: bool,
        dest: Option<(ValueId, TypeId)>,
    ) -> Option<ValueId> {
        let cleanup_mark = self.cleanups.len();
        let ety = self.typed.expr_types[expr.0 as usize];
        let mut orig_scalar_place: Option<(ValueId, i32)> = None;
        let val = if is_mut
            && alias.is_some()
            && self.typed.is_scalar_ir(self.index, ety)
            && self.typed.expr_locals[expr.0 as usize].is_none()
        {
            match self.ast.expr(expr).kind {
                ExprKind::Field(base, _) => {
                    if let ResolvedField::StructField { offset, .. } =
                        self.typed.field_targets[expr.0 as usize]
                    {
                        let bp = self.lower_expr(base);
                        orig_scalar_place = Some((bp, offset as i32));
                        self.ir.push_inst(
                            self.cur_bb,
                            self.scalar_ty(ety),
                            Op::Load {
                                ptr: bp,
                                offset: offset as i32,
                            },
                        )
                    } else {
                        self.lower_expr(expr)
                    }
                }
                ExprKind::Index(base, idx_expr) => {
                    let bty = self.typed.expr_types[base.0 as usize];
                    match self.tmeta(bty).kind {
                        TypeKind::Array { elem, len } => {
                            let bp = self.lower_expr(base);
                            let iv64 = self.coerce_index_u64(idx_expr);
                            let ep =
                                self.emit_array_bounds_checked_elem_ptr(bp, len, iv64, elem);
                            orig_scalar_place = Some((ep, 0));
                            self.ir.push_inst(
                                self.cur_bb,
                                self.scalar_ty(ety),
                                Op::Load { ptr: ep, offset: 0 },
                            )
                        }
                        TypeKind::Slice { elem, .. } | TypeKind::Vec(elem) => {
                            let bp = self.lower_expr(base);
                            let iv64 = self.coerce_index_u64(idx_expr);
                            let ep = self.emit_bounds_checked_elem_ptr(bp, iv64, elem);
                            orig_scalar_place = Some((ep, 0));
                            self.ir.push_inst(
                                self.cur_bb,
                                self.scalar_ty(ety),
                                Op::Load { ptr: ep, offset: 0 },
                            )
                        }
                        _ => self.lower_expr(expr),
                    }
                }
                _ => self.lower_expr(expr),
            }
        } else {
            self.lower_expr(expr)
        };
        if let Some(lid) = alias_lid {
            self.local_vals[lid.0 as usize] = val;
        }
        let orig_scalar_lid = if is_mut && alias_lid.is_some() {
            if self.typed.is_scalar_ir(self.index, ety) {
                self.typed.expr_locals[expr.0 as usize]
            } else {
                None
            }
        } else {
            None
        };
        // Check `with r.checkpoint():` (`mem.region` @scope_exit restore)!
        if let ResolvedCall::RegionMethod {
            recv,
            op: RegionOp::Checkpoint,
        } = self.typed.call_targets[expr.0 as usize]
        {
            let rval = self.lower_expr(recv);
            self.cleanups.push(CleanupEntry::RegionRestore {
                region_val: rval,
                cp_val: val,
            });
        }
        if let ResolvedCall::RingMethod { recv, op, .. } =
            self.typed.call_targets[expr.0 as usize]
        {
            match op {
                RingOp::WriteSlice => {
                    let rval = self.lower_expr(recv);
                    self.cleanups
                        .push(CleanupEntry::RingWriteEnd { ring_val: rval });
                }
                RingOp::ReadSlice => {
                    let rval = self.lower_expr(recv);
                    self.cleanups
                        .push(CleanupEntry::RingReadEnd { ring_val: rval });
                }
                _ => {}
            }
        }
        // Check `@with(fn_name)` exit hook on `with r.enter():` (walking `set` chains)!
        let mut scope_exit_ret: Option<ScopeExitRet> = None;
        let mut scope_root = expr;
        while let ResolvedCall::SetOverride { base_expr, .. }
        | ResolvedCall::SetSpreadOverride { base_expr, .. } =
            self.typed.call_targets[scope_root.0 as usize]
        {
            scope_root = base_expr;
        }
        let fn_exit_opt = match self.typed.call_targets[scope_root.0 as usize] {
            ResolvedCall::DirectFn(fid) | ResolvedCall::UfcsFn { fid, .. } => {
                self.index.fns[fid.0 as usize].scope_exit_fn
            }
            _ => None,
        };
        if let ExprKind::Call { callee, args, .. } = self.ast.expr(scope_root).kind {
            let recv_opt = match self.ast.expr(callee).kind {
                ExprKind::Field(recv, _) => Some(recv),
                _ => match self.typed.call_targets[scope_root.0 as usize] {
                    ResolvedCall::DirectFn(fid)
                        if self.index.fns[fid.0 as usize].requires_with && args.len >= 1 =>
                    {
                        Some(self.ast.call_args[args.start as usize].expr)
                    }
                    _ => None,
                },
            };
            if let Some(recv) = recv_opt {
                if let Some(exit_fn) = fn_exit_opt {
                        let rval = self.lower_expr(recv);
                        let exit_sig = &self.index.fns[exit_fn.0 as usize];
                        let exit_ret_ty = exit_sig.ret_ty;
                        let state_val =
                            if exit_sig.params.len() == 2 && val != ValueId::NONE {
                                Some(val)
                            } else {
                                None
                            };
                        let ret_mode = if want_result
                            && exit_ret_ty != TypeId::VOID
                            && exit_ret_ty != TypeId::ERROR
                            && exit_ret_ty != TypeId::NEVER
                        {
                            let uses_sret = fn_uses_sret(self.index, exit_ret_ty);
                            let is_tuple = matches!(
                                self.index.type_meta(exit_ret_ty).kind,
                                TypeKind::Tuple(_)
                            );
                            if uses_sret || is_tuple {
                                let ptr = if uses_sret {
                                    dest.and_then(|(dp, dt)| (dt == exit_ret_ty).then_some(dp))
                                } else {
                                    None
                                }
                                .unwrap_or_else(|| {
                                    let m = self.index.type_meta(exit_ret_ty);
                                    let slot = self.ir.new_slot(m.size.max(1), m.align);
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Ptr,
                                        Op::SlotAddr(slot),
                                    )
                                });
                                scope_exit_ret = Some(ScopeExitRet::StorePtr(ptr));
                                ScopeExitRet::StorePtr(ptr)
                            } else {
                                scope_exit_ret = Some(ScopeExitRet::CaptureScalar);
                                ScopeExitRet::CaptureScalar
                            }
                        } else {
                            ScopeExitRet::Discard
                        };
                        self.cleanups.push(CleanupEntry::ScopeExit {
                            exit_fn,
                            receiver_val: rval,
                            state_val,
                            ret_mode,
                        });
                    }
            }
        }
        if let (Some(orig), Some(alid)) = (orig_scalar_lid, alias_lid) {
            self.cleanups
                .push(CleanupEntry::WriteBackLocal { orig, alias: alid });
        }
        if let (Some((ptr, offset)), Some(alid)) = (orig_scalar_place, alias_lid) {
            self.cleanups.push(CleanupEntry::WriteBackPtr {
                ptr,
                offset,
                alias: alid,
            });
        }
        let body_val = if want_result && scope_exit_ret.is_none() && body.len == 1 {
            let sid = self.ast.stmt_ids[body.start as usize];
            if let StmtKind::Expr(e) = self.ast.stmt(sid).kind {
                self.pending_dest = dest;
                Some(self.lower_expr(e))
            } else {
                self.lower_block(body, false)
            }
        } else {
            self.lower_block(body, false)
        };
        if !self.terminated {
            if (!want_result || scope_exit_ret.is_some()) && body.len > 0 {
                let last_sid = self.ast.stmt_ids[(body.start + body.len - 1) as usize];
                if let (StmtKind::Expr(e), Some(v)) = (&self.ast.stmt(last_sid).kind, body_val) {
                    let inner_e = self.strip_parens(*e);
                    let ety = self.typed.expr_types[inner_e.0 as usize];
                    if !self.tmeta(ety).is_copy
                        && self.typed.expr_locals[inner_e.0 as usize].is_none()
                        && !matches!(
                            self.ast.expr(inner_e).kind,
                            ExprKind::Field(..) | ExprKind::Index(..)
                        )
                    {
                        self.emit_drop_value(v, ety);
                    }
                }
            }
            self.emit_cleanups_to(cleanup_mark);
        }
        self.cleanups.truncate(cleanup_mark);
        if !want_result || self.terminated {
            None
        } else {
            match scope_exit_ret {
                Some(ScopeExitRet::StorePtr(ptr)) => Some(ptr),
                Some(ScopeExitRet::CaptureScalar) => Some(self.last_scope_exit_val),
                _ => body_val,
            }
        }
    }

    #[inline]
    fn tmeta(&self, tid: TypeId) -> &TypeMeta {
        self.typed.type_meta(self.index, tid)
    }

    #[inline]
    fn simd_shape(&self, ty: TypeId) -> Option<(TypeId, u8)> {
        match &self.tmeta(ty).kind {
            TypeKind::Struct(sm) if sm.is_simd && sm.simd_lane.is_some() => {
                Some((sm.simd_lane.unwrap(), sm.simd_lanes))
            }
            TypeKind::Distinct {
                underlying,
                is_simd: true,
            } => match self.tmeta(*underlying).kind {
                TypeKind::Array { elem, len } if elem.is_numeric() && len >= 2 && len <= 64 => {
                    Some((elem, len as u8))
                }
                _ => None,
            },
            TypeKind::SimdVec { elem, len } => Some((*elem, *len)),
            _ => None,
        }
    }

    #[inline]
    fn scalar_ty(&self, tid: TypeId) -> IrType {
        if (tid.0 as usize) < self.index.types.len() {
            lower_scalar_type(self.index, tid)
        } else {
            match self.tmeta(tid).kind {
                TypeKind::Handle(_) | TypeKind::RowId(_) | TypeKind::Mask(_) | TypeKind::GpuPtr { .. } => IrType::I64,
                TypeKind::AsmVec(it) => it,
                TypeKind::Task(_) => IrType::Ptr,
                _ => IrType::Ptr,
            }
        }
    }

    fn ensure_drop_flag_zero(&mut self, lid: LocalId) {
        let info = self.typed.locals[lid.0 as usize];
        if info.is_borrowed() || self.tmeta(info.ty).is_copy {
            return;
        }
        let prev_orig = self.ir.cur_origin;
        if self.ir.record_meta {
            self.ir.cur_origin = crate::link::OriginTag::DropFlag;
        }
        let slot = match self.drop_flag_slots[lid.0 as usize] {
            Some(s) => s,
            None => {
                let s = self.ir.new_slot(1, 1);
                self.drop_flag_slots[lid.0 as usize] = Some(s);
                s
            }
        };
        let fptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
        let zero = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr: fptr,
                offset: 0,
                val: zero,
            },
        );
        self.ir.cur_origin = prev_orig;
    }

    fn register_local_drop(&mut self, lid: LocalId) {
        let info = self.typed.locals[lid.0 as usize];
        if self.tmeta(info.ty).is_copy {
            return;
        }
        let needs_flag = info.needs_drop_flag
            || matches!(self.tmeta(info.ty).kind, TypeKind::Task(_))
            || self.drop_flag_slots[lid.0 as usize].is_some();
        if needs_flag {
            let prev_orig = self.ir.cur_origin;
            if self.ir.record_meta {
                self.ir.cur_origin = crate::link::OriginTag::DropFlag;
            }
            let slot = match self.drop_flag_slots[lid.0 as usize] {
                Some(s) => s,
                None => {
                    let s = self.ir.new_slot(1, 1);
                    self.drop_flag_slots[lid.0 as usize] = Some(s);
                    s
                }
            };
            let fptr = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            let one = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: fptr,
                    offset: 0,
                    val: one,
                },
            );
            self.ir.cur_origin = prev_orig;
        }
        self.cleanups.push(CleanupEntry::DropValue { lid });
    }

    fn emit_drop_local(&mut self, lid: LocalId) {
        let val = self.local_vals[lid.0 as usize];
        if val == ValueId::NONE {
            return;
        }
        let ty = self.typed.locals[lid.0 as usize].ty;
        if self.tmeta(ty).is_copy {
            return;
        }
        let prev_orig = self.ir.cur_origin;
        if let Some(flag_slot) = self.drop_flag_slots[lid.0 as usize] {
            if self.ir.record_meta {
                self.ir.cur_origin = crate::link::OriginTag::DropFlag;
            }
            let fptr = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(flag_slot));
            let flag = self.ir.push_inst(
                self.cur_bb,
                IrType::I8,
                Op::Load {
                    ptr: fptr,
                    offset: 0,
                },
            );
            let run_bb = self.ir.create_block(&[]);
            let skip_bb = self.ir.create_block(&[]);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: flag,
                    then_bb: run_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb: skip_bb,
                    else_args: ArgRange::EMPTY,
                },
            );
            self.cur_bb = run_bb;
            self.ir.begin_block(run_bb);
            if self.ir.record_meta {
                self.ir.cur_origin = crate::link::OriginTag::DropCleanup;
            }
            self.emit_drop_value(val, ty);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: skip_bb,
                    args: ArgRange::EMPTY,
                },
            );
            self.cur_bb = skip_bb;
            self.ir.begin_block(skip_bb);
        } else if self.local_live[lid.0 as usize] {
            if self.ir.record_meta {
                self.ir.cur_origin = crate::link::OriginTag::DropCleanup;
            }
            self.emit_drop_value(val, ty);
        }
        self.ir.cur_origin = prev_orig;
    }

    #[inline]
    fn load_or_gep(&mut self, base: ValueId, offset: u32, ty: TypeId) -> ValueId {
        if self.typed.is_scalar_ir(self.index, ty) {
            self.ir.push_inst(
                self.cur_bb,
                self.scalar_ty(ty),
                Op::Load {
                    ptr: base,
                    offset: offset as i32,
                },
            )
        } else if offset == 0 {
            base
        } else {
            let off_v = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(offset as i64));
            self.ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base, off_v))
        }
    }

    fn emit_drop_contiguous_elements(&mut self, base_ptr: ValueId, len: ValueId, elem_ty: TypeId) {
        let esz = self.tmeta(elem_ty).size.max(1) as i64;
        let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
        let esz_v = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
        let hdr = self.ir.create_block(&[IrType::I64]);
        let body = self.ir.create_block(&[]);
        let exit = self.ir.create_block(&[]);
        let init_a = self.ir.push_args(&[zero]);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: hdr,
                args: init_a,
            },
        );
        self.cur_bb = hdr;
        self.ir.begin_block(hdr);
        let ci = self.ir.block_param(hdr, 0);
        let cond = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, ci, len));
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond,
                then_bb: body,
                then_args: ArgRange::EMPTY,
                else_bb: exit,
                else_args: ArgRange::EMPTY,
            },
        );
        self.cur_bb = body;
        self.ir.begin_block(body);
        let boff = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::Mul(ci, esz_v));
        let eptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, boff));
        let eval = self.load_or_gep(eptr, 0, elem_ty);
        self.emit_drop_value(eval, elem_ty);
        let ni = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::Add(ci, one));
        let ba = self.ir.push_args(&[ni]);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: hdr,
                args: ba,
            },
        );
        self.cur_bb = exit;
        self.ir.begin_block(exit);
    }

    fn emit_drop_value(&mut self, val: ValueId, ty: TypeId) {
        if self.tmeta(ty).is_copy {
            return;
        }
        enum DropAction {
            None,
            Distinct(TypeId),
            Struct {
                drop_fn: Option<FnId>,
                n_fields: usize,
            },
            Enum(usize),
            Tuple(usize),
            Array {
                elem: TypeId,
                len: u32,
            },
            Option(TypeId),
            Result(TypeId, TypeId),
            Vec(TypeId),
            Runtime(RuntimeFn),
        }
        let action = match &self.tmeta(ty).kind {
            TypeKind::Distinct { underlying, .. } => DropAction::Distinct(*underlying),
            TypeKind::Struct(sm) => DropAction::Struct {
                drop_fn: sm.drop_fn,
                n_fields: sm.fields.len(),
            },
            TypeKind::Enum(em) if em.has_payload => DropAction::Enum(em.variants.len()),
            TypeKind::Tuple(elems) => DropAction::Tuple(elems.len()),
            TypeKind::Array { elem, len } => DropAction::Array {
                elem: *elem,
                len: *len,
            },
            TypeKind::Option(inner) => DropAction::Option(*inner),
            TypeKind::Result(ok, err) => DropAction::Result(*ok, *err),
            TypeKind::Vec(elem_ty) => DropAction::Vec(*elem_ty),
            TypeKind::String => DropAction::Vec(TypeId::U8),
            TypeKind::Map(..) => DropAction::Runtime(RuntimeFn::MapDrop),
            TypeKind::Region => DropAction::Runtime(RuntimeFn::RegionDrop),
            TypeKind::Table(_) => DropAction::Runtime(RuntimeFn::TableDrop),
            TypeKind::RingTx(_) | TypeKind::RingRx(_) => DropAction::Runtime(RuntimeFn::RingDrop),
            TypeKind::TripleWriter(_) | TypeKind::TripleReader(_) => {
                DropAction::Runtime(RuntimeFn::TripleDrop)
            }
            TypeKind::Task(_) => DropAction::Runtime(RuntimeFn::TaskDrop),
            TypeKind::Atomic(elem) => {
                if matches!(*elem, TypeId::I64 | TypeId::U64 | TypeId::F64) {
                    DropAction::Runtime(RuntimeFn::AtomicDrop64)
                } else {
                    DropAction::Runtime(RuntimeFn::AtomicDrop32)
                }
            }
            _ => DropAction::None,
        };
        match action {
            DropAction::None => {}
            DropAction::Distinct(underlying) => self.emit_drop_value(val, underlying),
            DropAction::Struct { drop_fn, n_fields } => {
                if let Some(drop_fn) = drop_fn {
                    let args = self.ir.push_args(&[val]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Call {
                            target_fn: drop_fn.0,
                            args,
                            call_conv: CallConv::Default,
                        },
                    );
                }
                for fi in 0..n_fields {
                    let (fty, foff) = match &self.tmeta(ty).kind {
                        TypeKind::Struct(sm) => (sm.fields[fi].ty, sm.fields[fi].offset),
                        _ => unreachable!(),
                    };
                    if self.tmeta(fty).is_copy {
                        continue;
                    }
                    let fval = self.load_or_gep(val, foff, fty);
                    self.emit_drop_value(fval, fty);
                }
            }
            DropAction::Enum(n_variants) => {
                // Collect variants that actually have non-Copy payload fields.
                let mut drop_variants: Vec<(i64, Vec<(TypeId, u32)>)> = Vec::new();
                for vi in 0..n_variants {
                    let (tag, base_off, fields_info): (i64, u32, Vec<(TypeId, u32)>) = match &self
                        .tmeta(ty)
                        .kind
                    {
                        TypeKind::Enum(em) => {
                            let v = &em.variants[vi];
                            let fs = v
                                .payload
                                .iter()
                                .enumerate()
                                .map(|(pi, &pt)| (pt, em.payload_offset + v.payload_offsets[pi]))
                                .collect();
                            (v.tag, em.payload_offset, fs)
                        }
                        _ => unreachable!(),
                    };
                    let _ = base_off;
                    let non_copy: Vec<(TypeId, u32)> = fields_info
                        .into_iter()
                        .filter(|&(pt, _)| !self.tmeta(pt).is_copy)
                        .collect();
                    if !non_copy.is_empty() {
                        drop_variants.push((tag, non_copy));
                    }
                }
                if !drop_variants.is_empty() {
                    let tag_v = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I32,
                        Op::Load {
                            ptr: val,
                            offset: 0,
                        },
                    );
                    let done_bb = self.ir.create_block(&[]);
                    for (tag, fields) in drop_variants {
                        let c_tag = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I32, Op::ConstInt(tag));
                        let cond = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Eq, tag_v, c_tag),
                        );
                        let run_bb = self.ir.create_block(&[]);
                        let next_bb = self.ir.create_block(&[]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond,
                                then_bb: run_bb,
                                then_args: ArgRange::EMPTY,
                                else_bb: next_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = run_bb;
                        self.ir.begin_block(run_bb);
                        for (pt, poff) in fields {
                            let pval = self.load_or_gep(val, poff, pt);
                            self.emit_drop_value(pval, pt);
                        }
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: done_bb,
                                args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = next_bb;
                        self.ir.begin_block(next_bb);
                    }
                    self.ir.set_term(
                        self.cur_bb,
                        Term::Br {
                            target: done_bb,
                            args: ArgRange::EMPTY,
                        },
                    );
                    self.cur_bb = done_bb;
                    self.ir.begin_block(done_bb);
                }
            }
            DropAction::Tuple(n_elems) => {
                let mut off = 0u32;
                for ei in 0..n_elems {
                    let et = match &self.tmeta(ty).kind {
                        TypeKind::Tuple(elems) => elems[ei],
                        _ => unreachable!(),
                    };
                    let em = self.tmeta(et);
                    let (esz, ealign, ecopy) = (em.size, em.align.max(1), em.is_copy);
                    off = (off + ealign - 1) & !(ealign - 1);
                    if !ecopy {
                        let eval = self.load_or_gep(val, off, et);
                        self.emit_drop_value(eval, et);
                    }
                    off += esz;
                }
            }
            DropAction::Array { elem, len } => {
                if !self.tmeta(elem).is_copy && len > 0 {
                    let lim = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(len as i64));
                    self.emit_drop_contiguous_elements(val, lim, elem);
                }
            }
            DropAction::Option(inner) => {
                if !self.tmeta(inner).is_copy {
                    let tag = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I8,
                        Op::Load {
                            ptr: val,
                            offset: 0,
                        },
                    );
                    let run_bb = self.ir.create_block(&[]);
                    let skip_bb = self.ir.create_block(&[]);
                    self.ir.set_term(
                        self.cur_bb,
                        Term::BrIf {
                            cond: tag,
                            then_bb: run_bb,
                            then_args: ArgRange::EMPTY,
                            else_bb: skip_bb,
                            else_args: ArgRange::EMPTY,
                        },
                    );
                    self.cur_bb = run_bb;
                    self.ir.begin_block(run_bb);
                    let p_off = self.tmeta(inner).align.max(1);
                    let ival = self.load_or_gep(val, p_off, inner);
                    self.emit_drop_value(ival, inner);
                    self.ir.set_term(
                        self.cur_bb,
                        Term::Br {
                            target: skip_bb,
                            args: ArgRange::EMPTY,
                        },
                    );
                    self.cur_bb = skip_bb;
                    self.ir.begin_block(skip_bb);
                }
            }
            DropAction::Result(ok, err) => {
                let drop_ok = !self.tmeta(ok).is_copy;
                let drop_err = !self.tmeta(err).is_copy;
                if drop_ok || drop_err {
                    let tag = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I8,
                        Op::Load {
                            ptr: val,
                            offset: 0,
                        },
                    );
                    let p_off = self.tmeta(ok).align.max(self.tmeta(err).align).max(1);
                    let err_bb = self.ir.create_block(&[]);
                    let ok_bb = self.ir.create_block(&[]);
                    let join_bb = self.ir.create_block(&[]);
                    self.ir.set_term(
                        self.cur_bb,
                        Term::BrIf {
                            cond: tag,
                            then_bb: err_bb,
                            then_args: ArgRange::EMPTY,
                            else_bb: ok_bb,
                            else_args: ArgRange::EMPTY,
                        },
                    );
                    self.cur_bb = ok_bb;
                    self.ir.begin_block(ok_bb);
                    if drop_ok {
                        let oval = self.load_or_gep(val, p_off, ok);
                        self.emit_drop_value(oval, ok);
                    }
                    self.ir.set_term(
                        self.cur_bb,
                        Term::Br {
                            target: join_bb,
                            args: ArgRange::EMPTY,
                        },
                    );
                    self.cur_bb = err_bb;
                    self.ir.begin_block(err_bb);
                    if drop_err {
                        let eval = self.load_or_gep(val, p_off, err);
                        self.emit_drop_value(eval, err);
                    }
                    self.ir.set_term(
                        self.cur_bb,
                        Term::Br {
                            target: join_bb,
                            args: ArgRange::EMPTY,
                        },
                    );
                    self.cur_bb = join_bb;
                    self.ir.begin_block(join_bb);
                }
            }
            DropAction::Vec(elem_ty) => {
                let esz = self.tmeta(elem_ty).size.max(1) as i64;
                if !self.tmeta(elem_ty).is_copy {
                    let data_ptr = self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::Load {
                            ptr: val,
                            offset: 0,
                        },
                    );
                    let len = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load {
                            ptr: val,
                            offset: 8,
                        },
                    );
                    self.emit_drop_contiguous_elements(data_ptr, len, elem_ty);
                }
                let ev = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                let args = self.ir.push_args(&[val, ev]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime {
                        func: RuntimeFn::VecDrop,
                        args,
                    },
                );
            }
            DropAction::Runtime(func) => {
                let args = self.ir.push_args(&[val]);
                self.ir
                    .push_inst(self.cur_bb, IrType::Void, Op::CallRuntime { func, args });
            }
        }
    }

    fn clear_drop_flag(&mut self, lid: LocalId) {
        if let Some(slot) = self.drop_flag_slots[lid.0 as usize] {
            let fptr = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            let zero = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: fptr,
                    offset: 0,
                    val: zero,
                },
            );
        }
    }

    fn lower_block(&mut self, stmts: IdRange, is_fn_root: bool) -> Option<ValueId> {
        let cleanup_mark = self.cleanups.len();
        let start = stmts.start as usize;
        let len = stmts.len as usize;
        let mut last = None;
        for i in 0..len {
            if self.terminated {
                break;
            }
            let sid = self.ast.stmt_ids[start + i];
            last = self.lower_stmt(sid);
            // Drop discarded non-Copy rvalue temporaries produced by non-tail expression statements.
            if i + 1 < len && !self.terminated {
                if let (StmtKind::Expr(e), Some(v)) = (&self.ast.stmt(sid).kind, last) {
                    let inner_e = self.strip_parens(*e);
                    let ty = self.typed.expr_types[inner_e.0 as usize];
                    if !self.tmeta(ty).is_copy
                        && self.typed.expr_locals[inner_e.0 as usize].is_none()
                        && !matches!(
                            self.ast.expr(inner_e).kind,
                            ExprKind::Field(..) | ExprKind::Index(..)
                        )
                    {
                        self.emit_drop_value(v, ty);
                    }
                }
            }
        }
        if !is_fn_root && !self.terminated {
            if len > 0 && last.is_some() {
                if let StmtKind::Expr(tail_e) =
                    self.ast.stmt(self.ast.stmt_ids[start + len - 1]).kind
                {
                    let tail_e = self.strip_parens(tail_e);
                    if let ExprKind::Ident(_) = self.ast.expr(tail_e).kind {
                        if let Some(tail_lid) = self.typed.expr_locals[tail_e.0 as usize] {
                            let tty = self.typed.locals[tail_lid.0 as usize].ty;
                            if !self.tmeta(tty).is_copy && self.typed.is_expr_move(tail_e) {
                                self.local_live[tail_lid.0 as usize] = false;
                                self.clear_drop_flag(tail_lid);
                            }
                        }
                    }
                }
            }
            self.emit_cleanups_to(cleanup_mark);
            self.cleanups.truncate(cleanup_mark);
        }
        last
    }

    #[inline]
    fn strip_parens(&self, mut eid: ExprId) -> ExprId {
        while let ExprKind::Paren(p) = self.ast.expr(eid).kind {
            eid = p;
        }
        eid
    }

    fn emit_store_place(
        &mut self,
        base_ptr: ValueId,
        offset: i32,
        val: ValueId,
        ty: TypeId,
        ir_ty: IrType,
        drop_old: bool,
    ) {
        let should_drop = drop_old && !self.tmeta(ty).is_copy;
        if self.typed.is_scalar_ir(self.index, ty) {
            if should_drop {
                let old_v = self.ir.push_inst(
                    self.cur_bb,
                    ir_ty,
                    Op::Load {
                        ptr: base_ptr,
                        offset,
                    },
                );
                self.emit_drop_value(old_v, ty);
            }
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: base_ptr,
                    offset,
                    val,
                },
            );
        } else {
            let dst_p = if offset == 0 {
                base_ptr
            } else {
                let off_c = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(offset as i64));
                self.ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, off_c))
            };
            if should_drop {
                self.emit_drop_value(dst_p, ty);
            }
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Memcpy {
                    dst: dst_p,
                    src: val,
                    size: self.tmeta(ty).size,
                },
            );
        }
    }

    fn lower_stmt(&mut self, sid: StmtId) -> Option<ValueId> {
        let stmt = self.ast.stmt(sid);
        let stmt_is_cold = stmt.is_cold;
        let stmt_is_wrapping = stmt.is_wrapping;
        let cold_start_bb = self.ir.blocks.len();
        if stmt_is_cold {
            self.ir.blocks[self.cur_bb.0 as usize].is_cold = true;
        }
        let prev_overflow = self.check_overflow;
        if stmt_is_wrapping {
            self.check_overflow = false;
        }
        self.ir.cur_span = stmt.span;
        let res = self.lower_stmt_inner(sid);
        self.check_overflow = prev_overflow;
        if stmt_is_cold {
            for bi in cold_start_bb..self.ir.blocks.len() {
                self.ir.blocks[bi].is_cold = true;
            }
        }
        res
    }

    fn lower_stmt_inner(&mut self, sid: StmtId) -> Option<ValueId> {
        let stmt = self.ast.stmt(sid);
        match &stmt.kind {
            StmtKind::VarDecl { init, align, .. } => {
                let lid = self.typed.stmt_locals[sid.0 as usize].expect("var local");
                let dst_ty = self.typed.locals[lid.0 as usize].ty;
                let init_ty = self.typed.expr_types[init.0 as usize];
                if let ResolvedCall::CursorInit { recv, .. } = self.typed.call_targets[init.0 as usize] {
                    let sptr = self.lower_expr(recv);
                    let dptr = self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::Load { ptr: sptr, offset: 0 },
                    );
                    let len = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load { ptr: sptr, offset: 8 },
                    );
                    self.local_vals[lid.0 as usize] = dptr;
                    self.cursor_rems[lid.0 as usize] = len;
                    return None;
                }
                let copy_agg = !self.typed.is_scalar_ir(self.index, dst_ty)
                    && self.tmeta(dst_ty).is_copy;
                let dst_slot_p = if copy_agg {
                    let (sz, al) = {
                        let dm = self.tmeta(dst_ty);
                        (dm.size, dm.align.max(1).max(align.unwrap_or(1)))
                    };
                    let slot = self.ir.new_slot(sz.max(1), al);
                    Some((
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot)),
                        sz,
                    ))
                } else {
                    None
                };
                let prev_dest = if let Some((dp, _)) = dst_slot_p {
                    if init_ty == dst_ty {
                        self.pending_dest.replace((dp, dst_ty))
                    } else {
                        self.pending_dest
                    }
                } else {
                    self.pending_dest
                };
                let v = self.lower_expr(*init);
                self.pending_dest = prev_dest;
                if dst_slot_p.is_none() {
                    if let Some(a) = *align {
                        if let Some(inst) = self.ir.insts.iter().rev().find(|i| i.dst == v) {
                            if let Op::SlotAddr(slot) = inst.op {
                                let cur = &mut self.ir.slots[slot.0 as usize].align;
                                *cur = (*cur).max(a);
                            }
                        }
                    }
                }
                let v = self.coerce_expr_value(v, init_ty, dst_ty);
                let v = if let Some((dst_p, sz)) = dst_slot_p {
                    if matches!(self.ir.val_ty(v), IrType::V128(_)) {
                        v
                    } else {
                        if v != dst_p && v != ValueId::NONE && sz > 0 {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Memcpy {
                                    dst: dst_p,
                                    src: v,
                                    size: sz,
                                },
                            );
                        }
                        dst_p
                    }
                } else {
                    v
                };
                self.local_vals[lid.0 as usize] = v;
                if self.ir.record_meta {
                    let sym = self.typed.locals[lid.0 as usize].name;
                    let name = self.interner.resolve_sym(sym);
                    self.ir.set_val_name(v, name);
                }
                self.register_local_drop(lid);
                None
            }
            StmtKind::Assign {
                op, target, value, ..
            } => {
                // Case A: Field assignment `p.x = v` / `p.x += v` / write swizzle `c.bgra = other`
                if let ExprKind::Field(base, _) = self.ast.expr(*target).kind {
                    if let ResolvedField::Swizzle {
                        struct_ty,
                        lane_ty,
                        lanes,
                        perm,
                    } = self.typed.field_targets[target.0 as usize]
                    {
                        let base_ptr = self.lower_expr(base);
                        let rhs_ptr = self.lower_expr(*value);
                        let lane_ir = lower_scalar_type(self.index, lane_ty);
                        let elem_sz = self.tmeta(lane_ty).size as i32;
                        // Load all RHS lanes first so aliasing (`c.bgra = c`) is safe.
                        let mut rhs_lanes = [ValueId::NONE; 4];
                        for i in 0..lanes as usize {
                            rhs_lanes[i] = self.ir.push_inst(
                                self.cur_bb,
                                lane_ir,
                                Op::Load {
                                    ptr: rhs_ptr,
                                    offset: (i as i32) * elem_sz,
                                },
                            );
                        }
                        let _ = struct_ty;
                        for i in 0..lanes as usize {
                            let dst_off = (perm[i] as i32) * elem_sz;
                            let val = if *op == AssignOp::Assign {
                                rhs_lanes[i]
                            } else {
                                let cur = self.ir.push_inst(
                                    self.cur_bb,
                                    lane_ir,
                                    Op::Load {
                                        ptr: base_ptr,
                                        offset: dst_off,
                                    },
                                );
                                self.emit_compound_bin(
                                    *op,
                                    cur,
                                    rhs_lanes[i],
                                    lane_ty,
                                    lane_ty,
                                    lane_ir,
                                    None,
                                )
                            };
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: base_ptr,
                                    offset: dst_off,
                                    val,
                                },
                            );
                        }
                        return None;
                    }
                    if let ResolvedField::StructField { offset, field_ty } =
                        self.typed.field_targets[target.0 as usize]
                    {
                        let base_ptr = self.lower_expr(base);
                        let rhs = self.lower_expr(*value);
                        let rhs = self.coerce_value(rhs, field_ty);
                        let ir_ty = self.scalar_ty(field_ty);
                        let final_val = if *op == AssignOp::Assign {
                            rhs
                        } else {
                            let cur = self.ir.push_inst(
                                self.cur_bb,
                                ir_ty,
                                Op::Load {
                                    ptr: base_ptr,
                                    offset: offset as i32,
                                },
                            );
                            let rhs_ty = self.typed.expr_types[value.0 as usize];
                            self.emit_compound_bin(
                                *op,
                                cur,
                                rhs,
                                field_ty,
                                rhs_ty,
                                ir_ty,
                                self.const_int_expr(*value),
                            )
                        };
                        self.emit_store_place(
                            base_ptr,
                            offset as i32,
                            final_val,
                            field_ty,
                            ir_ty,
                            *op == AssignOp::Assign,
                        );
                        return None;
                    }
                }

                // Case A2: Index assignment `s[i] = v`, `v[i] = v`, `t.col[i] = v`, `view.col[i] = v`
                if let ExprKind::Index(base, idx_expr) = self.ast.expr(*target).kind {
                    match self.typed.field_targets[base.0 as usize] {
                        ResolvedField::TableColGroup {
                            root_expr,
                            is_view,
                            owner_ty,
                            col_start,
                            col_count,
                            ..
                        } => {
                            let owner_ptr = self.lower_expr(root_expr);
                            let idx_64 = self.coerce_index_u64(idx_expr);
                            if !matches!(self.tmeta(self.typed.expr_types[idx_expr.0 as usize]).kind, TypeKind::RowId(_)) {
                                self.emit_count_bounds_check(owner_ptr, idx_64);
                            }
                            let rhs_ptr = self.lower_expr(*value);
                            self.emit_col_group_transfer(
                                owner_ptr, idx_64, is_view, owner_ty, col_start, col_count,
                                rhs_ptr, true,
                            );
                            return None;
                        }
                        ResolvedField::TableCol {
                            col_idx, col_ty, ..
                        } => {
                            if let Some(tbl_expr) = self.table_or_view_root_expr(base) {
                                let tbl_ptr = self.lower_expr(tbl_expr);
                                let idx_64 = self.coerce_index_u64(idx_expr);
                                if !matches!(self.tmeta(self.typed.expr_types[idx_expr.0 as usize]).kind, TypeKind::RowId(_)) {
                                    self.emit_count_bounds_check(tbl_ptr, idx_64);
                                }
                                let col_ptr = self.emit_col_ptr(tbl_ptr, col_idx as usize, false);
                                let esz = self.tmeta(col_ty).size.max(1) as i64;
                                let esz_v =
                                    self.ir
                                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                                let byte_off = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I64,
                                    Op::Mul(idx_64, esz_v),
                                );
                                let elem_ptr = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Add(col_ptr, byte_off),
                                );
                                let rhs = self.lower_expr(*value);
                                if !self.index.is_scalar_ir(col_ty) {
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::Memcpy {
                                            dst: elem_ptr,
                                            src: rhs,
                                            size: esz as u32,
                                        },
                                    );
                                    return None;
                                }
                                let ir_ty = self.scalar_ty(col_ty);
                                let rhs = self.coerce_value(rhs, col_ty);
                                let final_val = if *op == AssignOp::Assign {
                                    rhs
                                } else {
                                    let cur = self.ir.push_inst(
                                        self.cur_bb,
                                        ir_ty,
                                        Op::Load {
                                            ptr: elem_ptr,
                                            offset: 0,
                                        },
                                    );
                                    let rhs_ty = self.typed.expr_types[value.0 as usize];
                                    self.emit_compound_bin(
                                        *op,
                                        cur,
                                        rhs,
                                        col_ty,
                                        rhs_ty,
                                        ir_ty,
                                        self.const_int_expr(*value),
                                    )
                                };
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store {
                                        ptr: elem_ptr,
                                        offset: 0,
                                        val: final_val,
                                    },
                                );
                                return None;
                            }
                        }
                        ResolvedField::ViewCol {
                            col_idx, col_ty, ..
                        } => {
                            if let Some(view_expr) = self.table_or_view_root_expr(base) {
                                let view_ptr = self.lower_expr(view_expr);
                                let idx_64 = self.coerce_index_u64(idx_expr);
                                self.emit_count_bounds_check(view_ptr, idx_64);
                                let col_ptr = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Load {
                                        ptr: view_ptr,
                                        offset: 8 + (col_idx as i32) * 8,
                                    },
                                );
                                let esz = self.tmeta(col_ty).size.max(1) as i64;
                                let esz_v =
                                    self.ir
                                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                                let byte_off = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I64,
                                    Op::Mul(idx_64, esz_v),
                                );
                                let elem_ptr = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Add(col_ptr, byte_off),
                                );
                                let rhs = self.lower_expr(*value);
                                if !self.index.is_scalar_ir(col_ty) {
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::Memcpy {
                                            dst: elem_ptr,
                                            src: rhs,
                                            size: esz as u32,
                                        },
                                    );
                                    return None;
                                }
                                let ir_ty = self.scalar_ty(col_ty);
                                let rhs = self.coerce_value(rhs, col_ty);
                                let final_val = if *op == AssignOp::Assign {
                                    rhs
                                } else {
                                    let cur = self.ir.push_inst(
                                        self.cur_bb,
                                        ir_ty,
                                        Op::Load {
                                            ptr: elem_ptr,
                                            offset: 0,
                                        },
                                    );
                                    let rhs_ty = self.typed.expr_types[value.0 as usize];
                                    self.emit_compound_bin(
                                        *op,
                                        cur,
                                        rhs,
                                        col_ty,
                                        rhs_ty,
                                        ir_ty,
                                        self.const_int_expr(*value),
                                    )
                                };
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store {
                                        ptr: elem_ptr,
                                        offset: 0,
                                        val: final_val,
                                    },
                                );
                                return None;
                            }
                        }
                        _ => {
                            let bty = self.typed.expr_types[base.0 as usize];
                            let (elem_ty, arr_len) = match self.tmeta(bty).kind {
                                TypeKind::Slice { elem, .. } | TypeKind::Vec(elem) => (elem, None),
                                TypeKind::Array { elem, len } => (elem, Some(len)),
                                TypeKind::SimdVec { elem, len } => (elem, Some(len as u32)),
                                TypeKind::Distinct {
                                    underlying,
                                    is_simd: true,
                                } => match self.tmeta(underlying).kind {
                                    TypeKind::Array { elem, len } => (elem, Some(len)),
                                    _ => (TypeId::I32, None),
                                },
                                _ => (TypeId::I32, None),
                            };
                            let base_ptr = self.lower_expr(base);
                            let idx_64 = self.coerce_index_u64(idx_expr);
                            let proven = self.typed.is_expr_in_bounds(*target);
                            let elem_ptr = if let Some(len) = arr_len {
                                if proven || self.is_statically_in_bounds(idx_expr, len) {
                                    self.emit_unchecked_elem_ptr(base_ptr, idx_64, elem_ty)
                                } else {
                                    self.emit_array_bounds_checked_elem_ptr(
                                        base_ptr, len, idx_64, elem_ty,
                                    )
                                }
                            } else if proven {
                                let data = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Load { ptr: base_ptr, offset: 0 },
                                );
                                self.emit_unchecked_elem_ptr(data, idx_64, elem_ty)
                            } else {
                                self.emit_bounds_checked_elem_ptr(base_ptr, idx_64, elem_ty)
                            };
                            let ir_ty = self.scalar_ty(elem_ty);
                            let rhs = self.lower_expr(*value);
                            let rhs = self.coerce_value(rhs, elem_ty);
                            let final_val = if *op == AssignOp::Assign {
                                rhs
                            } else {
                                let cur = self.ir.push_inst(
                                    self.cur_bb,
                                    ir_ty,
                                    Op::Load {
                                        ptr: elem_ptr,
                                        offset: 0,
                                    },
                                );
                                let rhs_ty = self.typed.expr_types[value.0 as usize];
                                self.emit_compound_bin(
                                    *op,
                                    cur,
                                    rhs,
                                    elem_ty,
                                    rhs_ty,
                                    ir_ty,
                                    self.const_int_expr(*value),
                                )
                            };
                            self.emit_store_place(
                                elem_ptr,
                                0,
                                final_val,
                                elem_ty,
                                ir_ty,
                                *op == AssignOp::Assign,
                            );
                            return None;
                        }
                    }
                }

                // Case B: Local variable assignment / declaration
                let lid = self.typed.stmt_locals[sid.0 as usize].expect("assign local");
                let dst_ty = self.typed.locals[lid.0 as usize].ty;
                let is_new = self.local_vals[lid.0 as usize] == ValueId::NONE;
                let is_agg_assign = *op == AssignOp::Assign
                    && !self.typed.is_scalar_ir(self.index, dst_ty);
                let copy_agg = is_agg_assign && self.tmeta(dst_ty).is_copy;
                let mut rhs_root = *value;
                while let ExprKind::Paren(e) | ExprKind::Field(e, _) =
                    &self.ast.exprs[rhs_root.0 as usize].kind
                {
                    rhs_root = *e;
                }
                let src_is_mut = matches!(
                    self.typed.expr_locals[rhs_root.0 as usize],
                    Some(slid) if self.typed.locals[slid.0 as usize].is_mut
                );
                let owned_noncopy_agg = is_agg_assign
                    && !self.tmeta(dst_ty).is_copy
                    && (self.typed.locals[lid.0 as usize].is_mut || src_is_mut)
                    && !self.typed.locals[lid.0 as usize].is_borrowed();
                // Copy aggregates always copy into their dedicated slot; mutable owned
                // non-Copy aggregates allocate a dedicated slot on init (`is_new`) and
                // drop-then-copy on reassignment so they never alias loop-reused temp slots.
                let dst_slot_p = if copy_agg || (owned_noncopy_agg && is_new) {
                    let (sz, al) = {
                        let dm = self.tmeta(dst_ty);
                        (dm.size, dm.align.max(1))
                    };
                    let dp = if is_new {
                        let slot = self.ir.new_slot(sz.max(1), al);
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                    } else {
                        self.local_vals[lid.0 as usize]
                    };
                    Some((dp, sz))
                } else {
                    None
                };
                let prev_dest = if is_new {
                    if let Some((dp, _)) = dst_slot_p {
                        self.pending_dest.replace((dp, dst_ty))
                    } else {
                        self.pending_dest
                    }
                } else {
                    self.pending_dest
                };
                let rhs = self.lower_expr(*value);
                self.pending_dest = prev_dest;
                let rhs = self.coerce_value(rhs, dst_ty);
                let new_val = if *op == AssignOp::Assign {
                    if let Some((dst_p, sz)) = dst_slot_p {
                        if rhs != dst_p && rhs != ValueId::NONE && sz > 0 {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Memcpy {
                                    dst: dst_p,
                                    src: rhs,
                                    size: sz,
                                },
                            );
                        }
                        dst_p
                    } else {
                        rhs
                    }
                } else {
                    let cur = self.local_vals[lid.0 as usize];
                    let ir_ty = lower_scalar_type(self.index, dst_ty);
                    let rhs_ty = self.typed.expr_types[value.0 as usize];
                    self.emit_compound_bin(
                        *op,
                        cur,
                        rhs,
                        dst_ty,
                        rhs_ty,
                        ir_ty,
                        self.const_int_expr(*value),
                    )
                };
                let mut stored_val = new_val;
                if !is_new && *op == AssignOp::Assign && !self.tmeta(dst_ty).is_copy {
                    let is_borrowed_agg = self.typed.locals[lid.0 as usize].is_borrowed()
                        && !self.typed.is_scalar_ir(self.index, dst_ty);
                    if is_borrowed_agg || owned_noncopy_agg {
                        let old_ptr = self.local_vals[lid.0 as usize];
                        if new_val != old_ptr {
                            if is_borrowed_agg {
                                self.emit_drop_value(old_ptr, dst_ty);
                            } else {
                                self.emit_drop_local(lid);
                            }
                            let sz = self.tmeta(dst_ty).size;
                            if new_val != ValueId::NONE && sz > 0 {
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Memcpy {
                                        dst: old_ptr,
                                        src: new_val,
                                        size: sz,
                                    },
                                );
                            }
                        }
                        if is_borrowed_agg {
                            return None;
                        }
                        stored_val = old_ptr;
                    } else {
                        // Drop the previous live value before overwriting it.
                        self.emit_drop_local(lid);
                    }
                }
                self.local_vals[lid.0 as usize] = stored_val;
                self.local_live[lid.0 as usize] = true;
                if is_new {
                    self.register_local_drop(lid);
                } else if let Some(slot) = self.drop_flag_slots[lid.0 as usize] {
                    // Re-arm drop flag on reassignment (`mem.own.drop-flags`).
                    let fptr = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    let one = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: fptr,
                            offset: 0,
                            val: one,
                        },
                    );
                }
                None
            }
            StmtKind::MultiAssign { targets, values } => {
                let tlist: Vec<MultiTarget> = self.ast.multi_targets[targets.as_usize()].to_vec();
                let vlist: Vec<ExprId> = self.ast.expr_ids[values.as_usize()].to_vec();
                let mut rhs = Vec::new();
                if vlist.len() == 1 && tlist.len() > 1 {
                    // Single multi-return call `a, b = f(...)` or `s, c = sincos(x)` / `s, c = x.sincos()`!
                    let sincos_expr = match self.typed.call_targets[vlist[0].0 as usize] {
                        ResolvedCall::MathSinCos => {
                            if let ExprKind::Call { args, .. } = self.ast.expr(vlist[0]).kind {
                                Some(self.ast.call_args[args.start as usize].expr)
                            } else {
                                None
                            }
                        }
                        ResolvedCall::UfcsMathSinCos(recv) => Some(recv),
                        _ => None,
                    };
                    if let Some(x_expr) = sincos_expr {
                        let xv = self.lower_expr(x_expr);
                        let x64 = self.coerce_value(xv, TypeId::F64);
                        let r1 = self.ir.push_args(&[x64]);
                        let sv = self.ir.push_inst(
                            self.cur_bb,
                            IrType::F64,
                            Op::CallRuntime {
                                func: RuntimeFn::MathSin,
                                args: r1,
                            },
                        );
                        let r2 = self.ir.push_args(&[x64]);
                        let cv = self.ir.push_inst(
                            self.cur_bb,
                            IrType::F64,
                            Op::CallRuntime {
                                func: RuntimeFn::MathCos,
                                args: r2,
                            },
                        );
                        let x_is_f32 = self.typed.expr_types[x_expr.0 as usize] == TypeId::F32;
                        let sv = if x_is_f32 {
                            self.ir
                                .push_inst(self.cur_bb, IrType::F32, Op::FloatCast(sv))
                        } else {
                            sv
                        };
                        let cv = if x_is_f32 {
                            self.ir
                                .push_inst(self.cur_bb, IrType::F32, Op::FloatCast(cv))
                        } else {
                            cv
                        };
                        let sc_ty = if x_is_f32 { TypeId::F32 } else { TypeId::F64 };
                        rhs.push((sv, sc_ty));
                        rhs.push((cv, sc_ty));
                    } else {
                        let is_ld4 = matches!(
                            self.typed.call_targets[vlist[0].0 as usize],
                            ResolvedCall::AsmIntrinsic(crate::asm_verify::AsmIntrinsic::NeonLd4U8)
                        );
                        if is_ld4 {
                            let v0 = self.lower_expr(vlist[0]);
                            let vt = self.typed.expr_types[vlist[0].0 as usize];
                            if let TypeKind::Tuple(elems) = self.tmeta(vt).kind.clone() {
                                rhs.push((v0, elems[0]));
                                for (k, &et) in elems.iter().enumerate().skip(1) {
                                    let vk = self.ir.push_inst(
                                        self.cur_bb,
                                        self.scalar_ty(et),
                                        Op::Arm64Ld4Lane {
                                            ld4: v0,
                                            lane: k as u8,
                                        },
                                    );
                                    rhs.push((vk, et));
                                }
                            }
                        } else {
                        let v0 = self.lower_expr(vlist[0]);
                        let vt = self.typed.expr_types[vlist[0].0 as usize];
                        if let TypeKind::Tuple(elems) = self.tmeta(vt).kind.clone() {
                            let mut rhs_e = vlist[0];
                            while let ExprKind::Paren(inner) = self.ast.expr(rhs_e).kind {
                                rhs_e = inner;
                            }
                            let is_call = matches!(
                                self.ast.expr(rhs_e).kind,
                                ExprKind::Call { .. }
                            );
                            let is_asm_intrinsic = matches!(
                                self.typed.call_targets[rhs_e.0 as usize],
                                ResolvedCall::AsmIntrinsic(_)
                            );
                            let sret_tuple = !is_call
                                || is_asm_intrinsic
                                || elems.len() > 4
                                || !elems
                                    .iter()
                                    .all(|&e| self.typed.is_scalar_ir(self.index, e));
                            if sret_tuple {
                                // Callee returned a pointer to the `sret` tuple buffer: unpack each element!
                                let mut off = 0u32;
                                for &et in &elems {
                                    let (esize, ealign) = {
                                        let em = self.tmeta(et);
                                        (em.size, em.align)
                                    };
                                    off = align_up(off, ealign);
                                    let st = self.scalar_ty(et);
                                    let ev = if matches!(st, IrType::V128(_) | IrType::V256(_)) {
                                        self.ir.push_inst(
                                            self.cur_bb,
                                            st,
                                            Op::VLoad {
                                                ptr: v0,
                                                offset: off as i32,
                                            },
                                        )
                                    } else {
                                        self.load_field_val(v0, off as i32, et)
                                    };
                                    rhs.push((ev, et));
                                    off += esize;
                                }
                            } else {
                                rhs.push((v0, elems[0]));
                                for (k, &et) in elems.iter().enumerate().skip(1) {
                                    let rk = self.ir.push_inst(
                                        self.cur_bb,
                                        self.scalar_ty(et),
                                        Op::CallRet(k as u8),
                                    );
                                    rhs.push((rk, et));
                                }
                            }
                        } else {
                            rhs.push((v0, vt));
                        }
                        }
                    }
                } else {
                    for ve in vlist {
                        rhs.push((self.lower_expr(ve), self.typed.expr_types[ve.0 as usize]));
                    }
                }
                // Bind each non-wildcard target to its local slot; drop discarded non-Copy wildcards.
                for (i, t) in tlist.iter().enumerate() {
                    if t.is_wildcard {
                        if let Some(&(v, rt)) = rhs.get(i) {
                            if v != ValueId::NONE && !self.tmeta(rt).is_copy {
                                self.emit_drop_value(v, rt);
                            }
                        }
                        continue;
                    }
                    let Some(lid) = self.typed.multi_target_locals[targets.start as usize + i]
                    else {
                        continue;
                    };
                    if let Some(&(v, _)) = rhs.get(i) {
                        let idx = lid.0 as usize;
                        let dst_ty = self.typed.locals[idx].ty;
                        let is_new = self.local_vals[idx] == ValueId::NONE;
                        let v = self.coerce_value(v, dst_ty);
                        let is_owned_noncopy_agg = !self.tmeta(dst_ty).is_copy
                            && !self.typed.is_scalar_ir(self.index, dst_ty)
                            && self.typed.locals[idx].is_mut
                            && !self.typed.locals[idx].is_borrowed();
                        let mut stored = v;
                        if is_owned_noncopy_agg {
                            let (sz, al) = {
                                let dm = self.tmeta(dst_ty);
                                (dm.size, dm.align.max(1))
                            };
                            if is_new {
                                let slot = self.ir.new_slot(sz.max(1), al);
                                let dp =
                                    self.ir
                                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                                if v != dp && v != ValueId::NONE && sz > 0 {
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::Memcpy {
                                            dst: dp,
                                            src: v,
                                            size: sz,
                                        },
                                    );
                                }
                                stored = dp;
                            } else {
                                let old_ptr = self.local_vals[idx];
                                if v != old_ptr {
                                    self.emit_drop_local(lid);
                                    if v != ValueId::NONE && sz > 0 {
                                        self.ir.push_inst(
                                            self.cur_bb,
                                            IrType::Void,
                                            Op::Memcpy {
                                                dst: old_ptr,
                                                src: v,
                                                size: sz,
                                            },
                                        );
                                    }
                                }
                                stored = old_ptr;
                            }
                        } else if !is_new && !self.tmeta(dst_ty).is_copy {
                            self.emit_drop_local(lid);
                        }
                        self.local_vals[idx] = stored;
                        self.local_live[idx] = true;
                        if is_new {
                            self.register_local_drop(lid);
                        } else if let Some(slot) = self.drop_flag_slots[idx] {
                            let fptr =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                            let one = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: fptr,
                                    offset: 0,
                                    val: one,
                                },
                            );
                        }
                    }
                }
                None
            }
            StmtKind::StructDestruct {
                targets, value, ..
            } => {
                let val_ptr = self.lower_expr(*value);
                let val_ty = self.typed.expr_types[value.0 as usize];
                let (val_is_copy, n_fields) = {
                    let tm = self.tmeta(val_ty);
                    match &tm.kind {
                        TypeKind::Struct(sm) => (tm.is_copy, sm.fields.len()),
                        _ => return None,
                    }
                };
                let mut bound_mask = 0u64;
                let mut bound_extra: Vec<bool> = if n_fields > 64 {
                    vec![false; n_fields]
                } else {
                    Vec::new()
                };
                let mut val_root = *value;
                while let ExprKind::Paren(e) | ExprKind::Field(e, _) =
                    &self.ast.exprs[val_root.0 as usize].kind
                {
                    val_root = *e;
                }
                let src_is_mut = matches!(
                    self.typed.expr_locals[val_root.0 as usize],
                    Some(slid) if self.typed.locals[slid.0 as usize].is_mut
                );
                let tstart = targets.start as usize;
                let tlen = targets.len as usize;
                for i in 0..tlen {
                    let Some((lid, fi_u32)) = self.typed.struct_target_locals[tstart + i] else {
                        continue;
                    };
                    let fi = fi_u32 as usize;
                    if fi < 64 {
                        bound_mask |= 1u64 << fi;
                    } else {
                        bound_extra[fi] = true;
                    }
                    let (fty, foff) = match &self.tmeta(val_ty).kind {
                        TypeKind::Struct(sm) => {
                            let f = &sm.fields[fi];
                            (f.ty, f.offset)
                        }
                        _ => continue,
                    };
                    let fval = self.load_field_val(val_ptr, foff as i32, fty);
                    let v = if (val_is_copy
                        || src_is_mut
                        || self.typed.locals[lid.0 as usize].is_mut)
                        && !self.typed.is_scalar_ir(self.index, fty)
                    {
                        let (sz, al) = {
                            let fm = self.tmeta(fty);
                            (fm.size, fm.align.max(1))
                        };
                        let slot = self.ir.new_slot(sz.max(1), al);
                        let dst_p =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        if fval != ValueId::NONE && sz > 0 {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Memcpy {
                                    dst: dst_p,
                                    src: fval,
                                    size: sz,
                                },
                            );
                        }
                        dst_p
                    } else {
                        fval
                    };
                    let idx = lid.0 as usize;
                    self.local_vals[idx] = v;
                    self.local_live[idx] = true;
                    self.register_local_drop(lid);
                }
                if !val_is_copy {
                    for fi in 0..n_fields {
                        let is_bound = if fi < 64 {
                            (bound_mask & (1u64 << fi)) != 0
                        } else {
                            bound_extra[fi]
                        };
                        if is_bound {
                            continue;
                        }
                        let (fty, foff) = match &self.tmeta(val_ty).kind {
                            TypeKind::Struct(sm) => {
                                let f = &sm.fields[fi];
                                (f.ty, f.offset)
                            }
                            _ => continue,
                        };
                        if !self.tmeta(fty).is_copy {
                            let fval = self.load_field_val(val_ptr, foff as i32, fty);
                            self.emit_drop_value(fval, fty);
                        }
                    }
                }
                None
            }
            StmtKind::Return(vals) => {
                let vstart = vals.start as usize;
                let vlen = vals.len as usize;
                let sig = &self.index.fns[self.ir.fn_id as usize];
                let mut ret_arr = [ValueId::NONE; 4];
                let mut ret_count = 0usize;
                if let Some(sret) = self.sret_ptr {
                    if vlen > 1 {
                        // Multi-return tuple via `sret` (>4 values or containing non-scalar aggregates):
                        let elem_tys: Vec<TypeId> = match &self.index.type_meta(sig.ret_ty).kind {
                            TypeKind::Tuple(es) => es.clone(),
                            _ => Vec::new(),
                        };
                        let mut off = 0u32;
                        for i in 0..vlen {
                            let ei = self.ast.expr_ids[vstart + i];
                            let et = elem_tys
                                .get(i)
                                .copied()
                                .unwrap_or(self.typed.expr_types[ei.0 as usize]);
                            let em = self.tmeta(et).clone();
                            off = align_up(off, em.align);
                            let v = self.lower_expr(ei);
                            if self.typed.is_scalar_ir(self.index, et) {
                                let v = self.coerce_value(v, et);
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store {
                                        ptr: sret,
                                        offset: off as i32,
                                        val: v,
                                    },
                                );
                            } else {
                                let off_v = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I64,
                                    Op::ConstInt(off as i64),
                                );
                                let dst_p = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Add(sret, off_v),
                                );
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Memcpy {
                                        dst: dst_p,
                                        src: v,
                                        size: em.size,
                                    },
                                );
                            }
                            off += em.size;
                        }
                    } else if vlen == 1 {
                        let e0 = self.ast.expr_ids[vstart];
                        let prev_dest = self.pending_dest.replace((sret, sig.ret_ty));
                        let v = self.lower_expr(e0);
                        self.pending_dest = prev_dest;
                        if v != sret {
                            let sz = self.index.type_meta(sig.ret_ty).size;
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Memcpy {
                                    dst: sret,
                                    src: v,
                                    size: sz,
                                },
                            );
                        }
                    }
                } else if vlen == 1 {
                    let e0 = self.ast.expr_ids[vstart];
                    if self.ir.ret_types.len() > 1 {
                        let elem_tys = match &self.index.type_meta(sig.ret_ty).kind {
                            TypeKind::Tuple(es) => es.as_slice(),
                            _ => &[],
                        };
                        let mut inner_e = e0;
                        while let ExprKind::Paren(inner) = self.ast.expr(inner_e).kind {
                            inner_e = inner;
                        }
                        if let ExprKind::Tuple(elems) = self.ast.expr(inner_e).kind {
                            let estart = elems.start as usize;
                            let elen = (elems.len as usize).min(4);
                            for i in 0..elen {
                                let vid = self.ast.expr_ids[estart + i];
                                let v = self.lower_expr(vid);
                                let v = elem_tys
                                    .get(i)
                                    .map(|&et| self.coerce_value(v, et))
                                    .unwrap_or(v);
                                ret_arr[ret_count] = v;
                                ret_count += 1;
                            }
                        } else {
                            let v0 = self.lower_expr(inner_e);
                            ret_count = self.unpack_scalar_tuple_ret(v0, elem_tys, &mut ret_arr);
                        }
                    } else {
                        let v = self.lower_expr(e0);
                        ret_arr[0] = self.coerce_value(v, sig.ret_ty);
                        ret_count = 1;
                    }
                } else if vlen > 1 {
                    let elem_tys = match &self.index.type_meta(sig.ret_ty).kind {
                        TypeKind::Tuple(es) => es.as_slice(),
                        _ => &[],
                    };
                    for i in 0..vlen.min(4) {
                        let vid = self.ast.expr_ids[vstart + i];
                        let v = self.lower_expr(vid);
                        let v = elem_tys
                            .get(i)
                            .map(|&et| self.coerce_value(v, et))
                            .unwrap_or(v);
                        ret_arr[ret_count] = v;
                        ret_count += 1;
                    }
                }
                if !self.terminated {
                    self.emit_cleanups_to(0);
                    // Void `main` is lowered with an implicit i32 exit code. A
                    // `return <void-expr>` (e.g. `return print(...)`) must still
                    // produce that exit code — same as fallthrough.
                    if self.sret_ptr.is_none()
                        && !self.ir.ret_types.is_empty()
                        && (ret_count == 0
                            || (ret_count == 1 && ret_arr[0] == ValueId::NONE))
                    {
                        ret_arr[0] = self.ir.push_inst(
                            self.cur_bb,
                            self.ir.ret_types[0],
                            Op::ConstInt(0),
                        );
                        ret_count = 1;
                    }
                    let r = self.ir.push_args(&ret_arr[..ret_count]);
                    self.ir.set_term(self.cur_bb, Term::Ret(r));
                    self.terminated = true;
                }
                None
            }
            StmtKind::Defer(e) => {
                self.cleanups.push(CleanupEntry::Defer(*e));
                None
            }
            StmtKind::With {
                is_mut,
                expr,
                alias,
                body,
            } => {
                let alias_lid = if alias.is_some() {
                    self.typed.stmt_locals[sid.0 as usize]
                } else {
                    None
                };
                self.lower_with(*is_mut, *expr, *alias, *body, alias_lid, false, None);
                None
            }
            StmtKind::Unsafe { body } => self.lower_block(*body, false),
            StmtKind::Parallel { body } => {
                self.lower_parallel_block(*body);
                None
            }
            StmtKind::Profile { tag, body } => {
                let mark = self.cleanups.len();
                if self.enable_profiling {
                    let raw = &self.full_src[tag.start as usize..tag.end as usize];
                    let tag_str = unescape_string_literal(raw);
                    self.emit_profile_scope_enter(tag_str.as_bytes());
                }
                self.lower_block(*body, false);
                if !self.terminated {
                    self.emit_cleanups_to(mark);
                    self.cleanups.truncate(mark);
                }
                None
            }
            StmtKind::ParLoop {
                is_simd,
                iter,
                filter,
                reductions,
                body,
                ..
            } => {
                self.lower_par_loop(sid, *is_simd, *iter, *filter, *reductions, *body);
                None
            }
            StmtKind::LoopInfinite { body } => {
                self.lower_loop(None, *body);
                None
            }
            StmtKind::LoopCond { cond, body } => {
                self.lower_loop(Some(*cond), *body);
                None
            }
            StmtKind::LoopFor {
                is_simd,
                is_stream,
                simd_width,
                iter,
                filter,
                body,
                ..
            } => {
                if let ResolvedField::FieldsOfLoop(plan_idx) =
                    self.typed.field_targets[iter.0 as usize]
                {
                    self.lower_fields_of_loop(plan_idx, *filter, *body);
                    return None;
                }
                if *is_simd {
                    assert!(
                        self.try_lower_simd_loop(
                            sid,
                            *is_stream,
                            *simd_width,
                            *iter,
                            *filter,
                            *body,
                        ),
                        "ICE: `simd loop` passed sema validation but failed SIMD lowering (scalar fallback is forbidden by `data.simd-loop`)"
                    );
                    return None;
                }
                self.lower_loop_for(sid, *iter, *filter, *body);
                None
            }
            StmtKind::Break => {
                if let Some(ctx) = self.loop_stack.last() {
                    let depth = ctx.cleanup_depth;
                    let exit_bb = ctx.exit_bb;
                    let ms = ctx.mut_start;
                    let me = ctx.mut_end;
                    self.emit_cleanups_to(depth);
                    let vm = self.vals_buf.len();
                    for i in ms..me {
                        let l = self.mutated_buf[i];
                        self.vals_buf.push(self.local_vals[l.0 as usize]);
                        if self.is_cursor_local(l) {
                            self.vals_buf.push(self.cursor_rems[l.0 as usize]);
                        }
                    }
                    let args = self.ir.push_args(&self.vals_buf[vm..]);
                    self.vals_buf.truncate(vm);
                    self.ir.set_term(
                        self.cur_bb,
                        Term::Br {
                            target: exit_bb,
                            args,
                        },
                    );
                    self.terminated = true;
                }
                None
            }
            StmtKind::Continue => {
                if let Some(ctx) = self.loop_stack.last() {
                    let depth = ctx.cleanup_depth;
                    let header_bb = ctx.header_bb;
                    let ms = ctx.mut_start;
                    let me = ctx.mut_end;
                    let for_step = ctx.for_step;
                    self.emit_cleanups_to(depth);
                    let vm = self.vals_buf.len();
                    if let Some(next_i) = for_step {
                        self.vals_buf.push(next_i);
                    }
                    for i in ms..me {
                        let l = self.mutated_buf[i];
                        self.vals_buf.push(self.local_vals[l.0 as usize]);
                        if self.is_cursor_local(l) {
                            self.vals_buf.push(self.cursor_rems[l.0 as usize]);
                        }
                    }
                    let args = self.ir.push_args(&self.vals_buf[vm..]);
                    self.vals_buf.truncate(vm);
                    self.ir.set_term(
                        self.cur_bb,
                        Term::Br {
                            target: header_bb,
                            args,
                        },
                    );
                    self.terminated = true;
                }
                None
            }
            StmtKind::Expr(e) => {
                let v = self.lower_expr(*e);
                if v == ValueId::NONE { None } else { Some(v) }
            }
        }
    }

    fn emit_trap_if(&mut self, cond: ValueId) {
        let trap_bb = self.ir.create_block(&[]);
        let ok_bb = self.ir.create_block(&[]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond,
                then_bb: trap_bb,
                then_args: ArgRange::EMPTY,
                else_bb: ok_bb,
                else_args: ArgRange::EMPTY,
            },
        );
        self.ir.begin_block(trap_bb);
        self.ir.push_inst(trap_bb, IrType::Void, Op::Trap);
        self.ir.set_term(trap_bb, Term::Unreachable);
        self.ir.begin_block(ok_bb);
        self.cur_bb = ok_bb;
    }

    fn int_type_bounds(base_ty: TypeId) -> Option<(u32, bool, i64, i64)> {
        Some(match base_ty {
            TypeId::I8 => (8, false, i8::MIN as i64, i8::MAX as i64),
            TypeId::I16 => (16, false, i16::MIN as i64, i16::MAX as i64),
            TypeId::I32 => (32, false, i32::MIN as i64, i32::MAX as i64),
            TypeId::I64 => (64, false, i64::MIN, i64::MAX),
            TypeId::U8 => (8, true, 0, u8::MAX as i64),
            TypeId::U16 => (16, true, 0, u16::MAX as i64),
            TypeId::U32 => (32, true, 0, u32::MAX as i64),
            TypeId::U64 => (64, true, 0, u64::MAX as i64),
            _ => return None,
        })
    }

    fn emit_int_arith(
        &mut self,
        op: BinOp,
        lv: ValueId,
        rv: ValueId,
        base_ty: TypeId,
        ir_ty: IrType,
    ) -> ValueId {
        let Some((bits, unsigned, min_v, max_v)) = Self::int_type_bounds(base_ty) else {
            let iop = match op {
                BinOp::Add | BinOp::WrappingAdd | BinOp::SaturatingAdd => Op::Add(lv, rv),
                BinOp::Sub | BinOp::WrappingSub | BinOp::SaturatingSub => Op::Sub(lv, rv),
                BinOp::Mul | BinOp::WrappingMul | BinOp::SaturatingMul => Op::Mul(lv, rv),
                _ => Op::Trap,
            };
            return self.ir.push_inst(self.cur_bb, ir_ty, iop);
        };

        // Always-wrapping explicit operators (`+%`, `-%`, `*%`)
        match op {
            BinOp::WrappingAdd | BinOp::WrappingSub | BinOp::WrappingMul => {
                let iop = match op {
                    BinOp::WrappingAdd => Op::Add(lv, rv),
                    BinOp::WrappingSub => Op::Sub(lv, rv),
                    BinOp::WrappingMul => Op::Mul(lv, rv),
                    _ => unreachable!(),
                };
                let res = self.ir.push_inst(self.cur_bb, ir_ty, iop);
                if bits < 32 {
                    let mask =
                        self.ir
                            .push_inst(self.cur_bb, ir_ty, Op::ConstInt((1i64 << bits) - 1));
                    return self.ir.push_inst(self.cur_bb, ir_ty, Op::And(res, mask));
                }
                return res;
            }
            _ => {}
        }

        // Always-saturating explicit operators (`+|`, `-|`, `*|`)
        if matches!(
            op,
            BinOp::SaturatingAdd | BinOp::SaturatingSub | BinOp::SaturatingMul
        ) {
            if bits < 64 {
                let lw = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    if unsigned { Op::ZExt(lv) } else { Op::SExt(lv) },
                );
                let rw = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    if unsigned { Op::ZExt(rv) } else { Op::SExt(rv) },
                );
                let wide = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    match op {
                        BinOp::SaturatingAdd => Op::Add(lw, rw),
                        BinOp::SaturatingSub => Op::Sub(lw, rw),
                        BinOp::SaturatingMul => Op::Mul(lw, rw),
                        _ => unreachable!(),
                    },
                );
                let lo_c = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(min_v));
                let hi_c = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(max_v));
                let is_lo =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Slt, wide, lo_c));
                let clamped_lo = self.emit_select(is_lo, lo_c, wide, IrType::I64);
                let is_hi = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::ICmp(ICmpCond::Sgt, clamped_lo, hi_c),
                );
                let clamped = self.emit_select(is_hi, hi_c, clamped_lo, IrType::I64);
                return self.ir.push_inst(self.cur_bb, ir_ty, Op::Trunc(clamped));
            }
            if unsigned {
                let max_c =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(u64::MAX as i64));
                let zero_c = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                return match op {
                    BinOp::SaturatingAdd => {
                        let res = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(lv, rv));
                        let ovf = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ult, res, lv),
                        );
                        self.emit_select(ovf, max_c, res, IrType::I64)
                    }
                    BinOp::SaturatingSub => {
                        let res = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Sub(lv, rv));
                        let ovf = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ult, lv, rv),
                        );
                        self.emit_select(ovf, zero_c, res, IrType::I64)
                    }
                    BinOp::SaturatingMul => {
                        let nz_bb = self.ir.create_block(&[]);
                        let merge_bb = self.ir.create_block(&[IrType::I64]);
                        let is_z = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Eq, rv, zero_c),
                        );
                        let za = self.ir.push_args(&[zero_c]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond: is_z,
                                then_bb: merge_bb,
                                then_args: za,
                                else_bb: nz_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.ir.begin_block(nz_bb);
                        self.cur_bb = nz_bb;
                        let lim = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::UDiv(max_c, rv));
                        let ovf = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ugt, lv, lim),
                        );
                        let prod = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(lv, rv));
                        let sat = self.emit_select(ovf, max_c, prod, IrType::I64);
                        let sa = self.ir.push_args(&[sat]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: merge_bb,
                                args: sa,
                            },
                        );
                        self.ir.begin_block(merge_bb);
                        self.cur_bb = merge_bb;
                        self.ir.block_param(merge_bb, 0)
                    }
                    _ => unreachable!(),
                };
            } else {
                // Signed i64 saturating
                let min_c = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(i64::MIN));
                let max_c = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(i64::MAX));
                let zero_c = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                return match op {
                    BinOp::SaturatingAdd => {
                        let res = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(lv, rv));
                        let x1 = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Xor(res, lv));
                        let x2 = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Xor(res, rv));
                        let and = self.ir.push_inst(self.cur_bb, IrType::I64, Op::And(x1, x2));
                        let ovf = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Slt, and, zero_c),
                        );
                        let lneg = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Slt, lv, zero_c),
                        );
                        let bound = self.emit_select(lneg, min_c, max_c, IrType::I64);
                        self.emit_select(ovf, bound, res, IrType::I64)
                    }
                    BinOp::SaturatingSub => {
                        let res = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Sub(lv, rv));
                        let x1 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Xor(lv, rv));
                        let x2 = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Xor(lv, res));
                        let and = self.ir.push_inst(self.cur_bb, IrType::I64, Op::And(x1, x2));
                        let ovf = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Slt, and, zero_c),
                        );
                        let lneg = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Slt, lv, zero_c),
                        );
                        let bound = self.emit_select(lneg, min_c, max_c, IrType::I64);
                        self.emit_select(ovf, bound, res, IrType::I64)
                    }
                    BinOp::SaturatingMul => {
                        let nz_bb = self.ir.create_block(&[]);
                        let div_bb = self.ir.create_block(&[]);
                        let merge_bb = self.ir.create_block(&[IrType::I64]);
                        let is_z = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Eq, rv, zero_c),
                        );
                        let za = self.ir.push_args(&[zero_c]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond: is_z,
                                then_bb: merge_bb,
                                then_args: za,
                                else_bb: nz_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.ir.begin_block(nz_bb);
                        self.cur_bb = nz_bb;
                        let neg1 = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(-1));
                        let is_min = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Eq, lv, min_c),
                        );
                        let is_neg1 = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Eq, rv, neg1),
                        );
                        let special =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I8, Op::And(is_min, is_neg1));
                        let ma = self.ir.push_args(&[max_c]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond: special,
                                then_bb: merge_bb,
                                then_args: ma,
                                else_bb: div_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.ir.begin_block(div_bb);
                        self.cur_bb = div_bb;
                        let prod = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(lv, rv));
                        let check = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::SDiv(prod, rv));
                        let ovf = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ne, check, lv),
                        );
                        let sign = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Xor(lv, rv));
                        let is_neg = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Slt, sign, zero_c),
                        );
                        let bound = self.emit_select(is_neg, min_c, max_c, IrType::I64);
                        let sat = self.emit_select(ovf, bound, prod, IrType::I64);
                        let sa = self.ir.push_args(&[sat]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: merge_bb,
                                args: sa,
                            },
                        );
                        self.ir.begin_block(merge_bb);
                        self.cur_bb = merge_bb;
                        self.ir.block_param(merge_bb, 0)
                    }
                    _ => unreachable!(),
                };
            }
        }

        // Default operators (`+`, `-`, `*`, `<<`, `>>`): trap on overflow when `check_overflow` is enabled.
        if !self.check_overflow {
            let rv_eff = if bits < 32 && matches!(op, BinOp::Shl | BinOp::Shr) {
                let sh_mask = self
                    .ir
                    .push_inst(self.cur_bb, ir_ty, Op::ConstInt((bits - 1) as i64));
                self.ir.push_inst(self.cur_bb, ir_ty, Op::And(rv, sh_mask))
            } else {
                rv
            };
            let iop = match (op, unsigned) {
                (BinOp::Add, _) => Op::Add(lv, rv_eff),
                (BinOp::Sub, _) => Op::Sub(lv, rv_eff),
                (BinOp::Mul, _) => Op::Mul(lv, rv_eff),
                (BinOp::Shl, _) => Op::Shl(lv, rv_eff),
                (BinOp::Shr, false) => Op::AShr(lv, rv_eff),
                (BinOp::Shr, true) => Op::LShr(lv, rv_eff),
                _ => Op::Trap,
            };
            let res = self.ir.push_inst(self.cur_bb, ir_ty, iop);
            if bits < 32 && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Shl) {
                let mask = self
                    .ir
                    .push_inst(self.cur_bb, ir_ty, Op::ConstInt((1i64 << bits) - 1));
                return self.ir.push_inst(self.cur_bb, ir_ty, Op::And(res, mask));
            }
            return res;
        }

        if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul) {
            if bits == 64 && unsigned {
                let is_zext32 = |v: ValueId| -> bool {
                    self.ir.insts.iter().rev().take(8).any(|ins| {
                        ins.dst == v
                            && matches!(ins.op, Op::ZExt(s) if self.ir.val_ty(s) == IrType::I32)
                    })
                };
                if op == BinOp::Mul && is_zext32(lv) && is_zext32(rv) {
                    return self.ir.push_inst(self.cur_bb, ir_ty, Op::Mul(lv, rv));
                }
                if op == BinOp::Add {
                    let is_widening_mul = |v: ValueId| -> bool {
                        self.ir.insts.iter().rev().take(8).any(|ins| {
                            ins.dst == v
                                && matches!(ins.op, Op::Mul(a, b) if is_zext32(a) && is_zext32(b))
                        })
                    };
                    if (is_widening_mul(lv) && is_zext32(rv))
                        || (is_widening_mul(rv) && is_zext32(lv))
                    {
                        return self.ir.push_inst(self.cur_bb, ir_ty, Op::Add(lv, rv));
                    }
                }
            }
            let iop = match (op, unsigned) {
                (BinOp::Add, false) => Op::SAddTrap(lv, rv),
                (BinOp::Add, true) => Op::UAddTrap(lv, rv),
                (BinOp::Sub, false) => Op::SSubTrap(lv, rv),
                (BinOp::Sub, true) => Op::USubTrap(lv, rv),
                (BinOp::Mul, false) => Op::SMulTrap(lv, rv),
                (BinOp::Mul, true) => Op::UMulTrap(lv, rv),
                _ => unreachable!(),
            };
            return self.ir.push_inst(self.cur_bb, ir_ty, iop);
        }

        if matches!(op, BinOp::Shl | BinOp::Shr) {
            let bw = self
                .ir
                .push_inst(self.cur_bb, ir_ty, Op::ConstInt(bits as i64));
            let oob = self
                .ir
                .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Uge, rv, bw));
            self.emit_trap_if(oob);
            let iop = match (op, unsigned) {
                (BinOp::Shl, _) => Op::Shl(lv, rv),
                (BinOp::Shr, false) => Op::AShr(lv, rv),
                (BinOp::Shr, true) => Op::LShr(lv, rv),
                _ => unreachable!(),
            };
            return self.ir.push_inst(self.cur_bb, ir_ty, iop);
        }

        unreachable!()
    }

    fn emit_op_fn_call(&mut self, fid: FnId, raw_args: &[ValueId]) -> ValueId {
        let sig = &self.index.fns[fid.0 as usize];
        let uses_sret = fn_uses_sret(self.index, sig.ret_ty);
        let mut call_args = Vec::with_capacity(raw_args.len() + usize::from(uses_sret));
        let sret_val = if uses_sret {
            let m = self.index.type_meta(sig.ret_ty);
            let slot = self.ir.new_slot(m.size.max(1), m.align);
            let p = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            call_args.push(p);
            Some(p)
        } else {
            None
        };
        for (i, &v) in raw_args.iter().enumerate() {
            let cv = if let Some(p) = sig.params.get(i) {
                self.coerce_value(v, p.ty)
            } else {
                v
            };
            call_args.push(cv);
        }
        let arg_range = self.ir.push_args(&call_args);
        let ret_ir = if uses_sret || sig.ret_ty == TypeId::VOID {
            IrType::Void
        } else {
            lower_scalar_type(self.index, sig.ret_ty)
        };
        let res = self.ir.push_inst(
            self.cur_bb,
            ret_ir,
            Op::Call {
                target_fn: fid.0,
                args: arg_range,
                call_conv: CallConv::Default,
            },
        );
        sret_val.unwrap_or(res)
    }

    #[inline]
    fn const_int_expr(&self, eid: ExprId) -> Option<i64> {
        match self.typed.expr_consts[eid.0 as usize] {
            Some(ConstVal::Int(c)) => Some(c),
            _ => match self.ast.expr(eid).kind {
                ExprKind::Int(v) => Some(v as i64),
                _ => None,
            },
        }
    }

    fn emit_compound_bin(
        &mut self,
        op: AssignOp,
        cur: ValueId,
        rhs: ValueId,
        dst_ty: TypeId,
        rhs_ty: TypeId,
        ir_ty: IrType,
        rhs_const: Option<i64>,
    ) -> ValueId {
        let base_ty = if (dst_ty.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(dst_ty)
        } else {
            dst_ty
        };
        if let TypeKind::Struct(sm) = &self.tmeta(base_ty).kind {
            if let Some(aop) = crate::sema::assignop_to_attrop(op) {
                if let Some(b) = sm
                    .ops
                    .iter()
                    .find(|b| {
                        !b.is_unary
                            && b.op == aop
                            && b.ret_ty == base_ty
                            && (b.rhs_ty == rhs_ty || rhs_ty.can_widen_to(b.rhs_ty))
                    })
                    .or_else(|| {
                        sm.ops
                            .iter()
                            .find(|b| !b.is_unary && b.op == aop && b.ret_ty == base_ty)
                    })
                {
                    let fid = b.fn_id;
                    return self.emit_op_fn_call(fid, &[cur, rhs]);
                }
            }
            if self.simd_shape(base_ty).is_some() {
                let bop = match op {
                    AssignOp::AddAssign => BinOp::Add,
                    AssignOp::SubAssign => BinOp::Sub,
                    AssignOp::MulAssign => BinOp::Mul,
                    AssignOp::DivAssign => BinOp::Div,
                    AssignOp::WrappingAddAssign => BinOp::WrappingAdd,
                    AssignOp::WrappingSubAssign => BinOp::WrappingSub,
                    AssignOp::WrappingMulAssign => BinOp::WrappingMul,
                    AssignOp::SaturatingAddAssign => BinOp::SaturatingAdd,
                    AssignOp::SaturatingSubAssign => BinOp::SaturatingSub,
                    AssignOp::SaturatingMulAssign => BinOp::SaturatingMul,
                    AssignOp::Assign => unreachable!(),
                };
                return self.emit_simd_bin_vals(
                    bop,
                    cur,
                    rhs,
                    Some(base_ty),
                    Some(base_ty),
                    base_ty,
                    None,
                );
            }
        }
        if self.simd_shape(base_ty).is_some() {
            let bop = match op {
                AssignOp::AddAssign => BinOp::Add,
                AssignOp::SubAssign => BinOp::Sub,
                AssignOp::MulAssign => BinOp::Mul,
                AssignOp::DivAssign => BinOp::Div,
                AssignOp::WrappingAddAssign => BinOp::WrappingAdd,
                AssignOp::WrappingSubAssign => BinOp::WrappingSub,
                AssignOp::WrappingMulAssign => BinOp::WrappingMul,
                AssignOp::SaturatingAddAssign => BinOp::SaturatingAdd,
                AssignOp::SaturatingSubAssign => BinOp::SaturatingSub,
                AssignOp::SaturatingMulAssign => BinOp::SaturatingMul,
                AssignOp::Assign => unreachable!(),
            };
            return self.emit_simd_bin_vals(
                bop,
                cur,
                rhs,
                Some(base_ty),
                Some(base_ty),
                base_ty,
                None,
            );
        }
        if !base_ty.is_float() {
            let mapped = match op {
                AssignOp::AddAssign => Some(BinOp::Add),
                AssignOp::SubAssign => Some(BinOp::Sub),
                AssignOp::MulAssign => Some(BinOp::Mul),
                AssignOp::WrappingAddAssign => Some(BinOp::WrappingAdd),
                AssignOp::WrappingSubAssign => Some(BinOp::WrappingSub),
                AssignOp::WrappingMulAssign => Some(BinOp::WrappingMul),
                AssignOp::SaturatingAddAssign => Some(BinOp::SaturatingAdd),
                AssignOp::SaturatingSubAssign => Some(BinOp::SaturatingSub),
                AssignOp::SaturatingMulAssign => Some(BinOp::SaturatingMul),
                _ => None,
            };
            if let Some(bop) = mapped {
                return self.emit_int_arith(bop, cur, rhs, base_ty, ir_ty);
            }
            if op == AssignOp::DivAssign {
                return self.emit_int_div_rem(BinOp::Div, cur, rhs, base_ty, ir_ty, rhs_const, false);
            }
        }
        let bin = match (op, base_ty.is_float(), base_ty.is_unsigned_int()) {
            (AssignOp::AddAssign, true, _) => Op::FAdd(cur, rhs),
            (AssignOp::SubAssign, true, _) => Op::FSub(cur, rhs),
            (AssignOp::MulAssign, true, _) => Op::FMul(cur, rhs),
            (AssignOp::DivAssign, true, _) => Op::FDiv(cur, rhs),
            _ => unreachable!(),
        };
        self.ir.push_inst(self.cur_bb, ir_ty, bin)
    }

    /// Coerces an integer range upper bound to `u64`, clamping negative signed values to `0`
    /// so `0..-5` runs 0 iterations instead of tripping unsigned bounds checks.
    fn clamp_nonneg_u64(&mut self, val: ValueId, ty: TypeId) -> ValueId {
        if matches!(ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64) {
            let v64 = self.coerce_value(val, TypeId::I64);
            let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
            let is_neg =
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Slt, v64, zero));
            let merge_bb = self.ir.create_block(&[IrType::I64]);
            let neg_args = self.ir.push_args(&[zero]);
            let pos_args = self.ir.push_args(&[v64]);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: is_neg,
                    then_bb: merge_bb,
                    then_args: neg_args,
                    else_bb: merge_bb,
                    else_args: pos_args,
                },
            );
            self.ir.begin_block(merge_bb);
            self.cur_bb = merge_bb;
            self.ir.block_param(merge_bb, 0)
        } else {
            self.coerce_value(val, TypeId::U64)
        }
    }

    fn unwrap_distinct_ty(&self, mut ty: TypeId) -> TypeId {
        let mut guard = 0;
        while let TypeKind::Distinct { underlying, .. } = self.tmeta(ty).kind {
            if underlying == TypeId::ERROR || underlying == ty || guard >= 16 {
                break;
            }
            ty = underlying;
            guard += 1;
        }
        ty
    }

    fn simd_lane_for(&self, ty: TypeId, step: usize) -> Option<V128Lane> {
        if step == 4 {
            match self.simd_shape(ty) {
                Some((TypeId::I16 | TypeId::U16, 2)) => return Some(V128Lane::I16x8),
                Some((TypeId::I8 | TypeId::U8, 4)) => return Some(V128Lane::I8x16),
                _ => {}
            }
        }
        let base = self.unwrap_distinct_ty(ty);
        match (base, step) {
            (TypeId::F64, 2) => Some(V128Lane::F64x2),
            (TypeId::F32, 4) => Some(V128Lane::F32x4),
            (
                TypeId::I64
                | TypeId::U64
                | TypeId::I32
                | TypeId::U32
                | TypeId::I16
                | TypeId::U16
                | TypeId::I8
                | TypeId::U8
                | TypeId::BOOL,
                2,
            ) => Some(V128Lane::I64x2),
            (
                TypeId::I32
                | TypeId::U32
                | TypeId::I16
                | TypeId::U16
                | TypeId::I8
                | TypeId::U8
                | TypeId::BOOL,
                4,
            ) => Some(V128Lane::I32x4),
            (TypeId::I16 | TypeId::U16 | TypeId::I8 | TypeId::U8 | TypeId::BOOL, 8) => {
                Some(V128Lane::I16x8)
            }
            (TypeId::I8 | TypeId::U8 | TypeId::BOOL, 16) => Some(V128Lane::I8x16),
            _ => match &self.tmeta(base).kind {
                TypeKind::Struct(sm)
                    if step == 4
                        && sm.is_simd
                        && sm.simd_lanes == 4
                        && matches!(sm.simd_lane, Some(TypeId::U8 | TypeId::I8)) =>
                {
                    Some(V128Lane::I8x16)
                }
                _ => None,
            },
        }
    }

    fn simd_int_lane(step: usize) -> V128Lane {
        match step {
            2 => V128Lane::I64x2,
            4 => V128Lane::I32x4,
            8 => V128Lane::I16x8,
            _ => V128Lane::I8x16,
        }
    }

    #[inline]
    fn simd_vty(&self, ty: TypeId, step: usize) -> IrType {
        if self.avx2_body {
            match self.simd_shape(ty) {
                Some((TypeId::I8 | TypeId::U8, 4)) => IrType::V256(V256Lane::I8x32),
                Some((TypeId::I16 | TypeId::U16, 2)) => IrType::V256(V256Lane::I16x16),
                _ if self.unwrap_distinct_ty(ty) == TypeId::F32 => IrType::V256(V256Lane::F32x8),
                _ => IrType::V256(V256Lane::I32x8),
            }
        } else {
            let vlane = self.simd_lane_for(ty, step).unwrap_or(Self::simd_int_lane(step));
            IrType::V128(vlane)
        }
    }

    #[inline]
    fn simd_int_vty(&self, step: usize) -> IrType {
        if self.avx2_body {
            IrType::V256(V256Lane::I32x8)
        } else {
            IrType::V128(Self::simd_int_lane(step))
        }
    }

    fn simd_is_unsigned(&self, ty: TypeId) -> bool {
        let base = if let Some((lane, _)) = self.simd_shape(ty) {
            lane
        } else {
            self.unwrap_distinct_ty(ty)
        };
        matches!(
            base,
            TypeId::U8 | TypeId::U16 | TypeId::U32 | TypeId::U64 | TypeId::BOOL
        )
    }

    fn simd_assign_op(op: AssignOp, cur: ValueId, rhs: ValueId, unsigned: bool) -> Op {
        match (op, unsigned) {
            (AssignOp::AddAssign | AssignOp::WrappingAddAssign, _) => Op::VAdd(cur, rhs),
            (AssignOp::SubAssign | AssignOp::WrappingSubAssign, _) => Op::VSub(cur, rhs),
            (AssignOp::MulAssign | AssignOp::WrappingMulAssign, _) => Op::VMul(cur, rhs),
            (AssignOp::DivAssign, _) => Op::VDiv(cur, rhs),
            (AssignOp::SaturatingAddAssign, true) => Op::VUAddSat(cur, rhs),
            (AssignOp::SaturatingAddAssign, false) => Op::VSAddSat(cur, rhs),
            (AssignOp::SaturatingSubAssign, true) => Op::VUSubSat(cur, rhs),
            (AssignOp::SaturatingSubAssign, false) => Op::VSSubSat(cur, rhs),
            _ => Op::VAdd(cur, rhs),
        }
    }

    fn same_field_place(&self, a: ExprId, b: ExprId) -> bool {
        match (&self.ast.expr(a).kind, &self.ast.expr(b).kind) {
            (ExprKind::Ident(_), ExprKind::Ident(_)) => {
                let la = self.typed.expr_locals[a.0 as usize];
                la.is_some() && la == self.typed.expr_locals[b.0 as usize]
            }
            (ExprKind::Field(ba, fa), ExprKind::Field(bb, fb)) => {
                fa == fb && self.same_field_place(*ba, *bb)
            }
            _ => false,
        }
    }

    fn same_simd_idx_expr(&self, a: ExprId, b: ExprId) -> bool {
        match (&self.ast.expr(a).kind, &self.ast.expr(b).kind) {
            (ExprKind::Paren(ia), _) => self.same_simd_idx_expr(*ia, b),
            (_, ExprKind::Paren(ib)) => self.same_simd_idx_expr(a, *ib),
            (ExprKind::Ident(_), ExprKind::Ident(_)) => {
                let la = self.typed.expr_locals[a.0 as usize];
                la.is_some() && la == self.typed.expr_locals[b.0 as usize]
            }
            (ExprKind::Int(va), ExprKind::Int(vb)) => va == vb,
            (ExprKind::Field(ba, fa), ExprKind::Field(bb, fb)) => {
                fa == fb && self.same_field_place(*ba, *bb)
            }
            (ExprKind::Binary(oa, la, ra), ExprKind::Binary(ob, lb, rb)) => {
                oa == ob
                    && self.same_simd_idx_expr(*la, *lb)
                    && self.same_simd_idx_expr(*ra, *rb)
            }
            _ => false,
        }
    }

    fn simd_expr_uses_var(&self, eid: ExprId, var_lid: LocalId) -> bool {
        if self.typed.expr_locals[eid.0 as usize] == Some(var_lid) {
            return true;
        }
        match self.ast.expr(eid).kind {
            ExprKind::Paren(inner) => self.simd_expr_uses_var(inner, var_lid),
            ExprKind::Binary(_, l, r) => {
                self.simd_expr_uses_var(l, var_lid) || self.simd_expr_uses_var(r, var_lid)
            }
            _ => false,
        }
    }

    /// Lowers the loop-invariant offset component of an affine index expression `+1 * var_lid + off`
    /// into an `i64` `ValueId` (`None` when the index is bare `var_lid`).
    fn lower_simd_offset(&mut self, eid: ExprId, var_lid: LocalId) -> Option<ValueId> {
        match self.ast.expr(eid).kind {
            ExprKind::Paren(inner) => self.lower_simd_offset(inner, var_lid),
            ExprKind::Ident(_) if self.typed.expr_locals[eid.0 as usize] == Some(var_lid) => None,
            ExprKind::Binary(
                op @ (BinOp::Add | BinOp::WrappingAdd | BinOp::Sub | BinOp::WrappingSub),
                l,
                r,
            ) if self.simd_expr_uses_var(l, var_lid) || self.simd_expr_uses_var(r, var_lid) => {
                let lo = self.lower_simd_offset(l, var_lid);
                let ro = self.lower_simd_offset(r, var_lid);
                match (lo, ro) {
                    (None, None) => None,
                    (Some(v), None) | (None, Some(v)) => Some(v),
                    (Some(lv), Some(rv)) => {
                        let iop = match op {
                            BinOp::Sub | BinOp::WrappingSub => Op::Sub(lv, rv),
                            _ => Op::Add(lv, rv),
                        };
                        Some(self.ir.push_inst(self.cur_bb, IrType::I64, iop))
                    }
                }
            }
            _ => {
                let raw = self.lower_expr(eid);
                Some(self.coerce_value(raw, TypeId::I64))
            }
        }
    }

    fn resolve_simd_base_ptr(
        &self,
        base: ExprId,
        idx: ExprId,
        col_ptrs: &[(ExprId, u16, ValueId, TypeId)],
        slice_ptrs: &[(ExprId, ExprId, ValueId, TypeId)],
    ) -> Option<(ValueId, TypeId)> {
        match self.typed.field_targets[base.0 as usize] {
            ResolvedField::TableCol {
                col_idx, col_ty, ..
            }
            | ResolvedField::ViewCol {
                col_idx, col_ty, ..
            } => {
                let mut tbl_expr = base;
                while let ExprKind::Field(inner, _) = self.ast.expr(tbl_expr).kind {
                    tbl_expr = inner;
                    if matches!(
                        self.tmeta(self.typed.expr_types[tbl_expr.0 as usize]).kind,
                        TypeKind::Table(_) | TypeKind::View(_)
                    ) {
                        break;
                    }
                }
                let cptr = col_ptrs
                    .iter()
                    .find(|c| c.1 == col_idx && self.same_field_place(c.0, tbl_expr))?
                    .2;
                Some((cptr, col_ty))
            }
            _ => {
                if let Some(&(_, _, dptr, selem)) = slice_ptrs
                    .iter()
                    .find(|s| s.1 == idx && self.same_field_place(s.0, base))
                {
                    return Some((dptr, selem));
                }
                let &(_, _, dptr, selem) = slice_ptrs
                    .iter()
                    .find(|s| self.same_field_place(s.0, base))?;
                Some((dptr, selem))
            }
        }
    }

    /// Hoists Table/View column pointers and Slice/Array data/len pointers (including struct-field
    /// arrays/slices and chained loop-invariant affine offsets) from a precomputed `SimdLoopPlan`.
    fn hoist_simd_ptrs_from_plan(
        &mut self,
        plan: &crate::sema::SimdLoopPlan,
        var_lid: LocalId,
        bounds_end_u64: Option<ValueId>,
    ) -> (
        Vec<(ExprId, u16, ValueId, TypeId)>,
        Vec<(ExprId, ExprId, ValueId, TypeId)>,
    ) {
        let mut col_ptrs = Vec::with_capacity(plan.cols.len());
        for &(tbl_expr, col_idx, is_table, col_ty) in &plan.cols {
            let bptr = self.lower_expr(tbl_expr);
            let cptr = self.emit_col_ptr(bptr, col_idx as usize, !is_table);
            col_ptrs.push((tbl_expr, col_idx, cptr, col_ty));
        }

        let mut slice_ptrs: Vec<(ExprId, ExprId, ValueId, TypeId)> =
            Vec::with_capacity(plan.slices.len());
        let mut oob_any: Option<ValueId> = None;
        for acc in &plan.slices {
            // Deduplicate identical `(base_place, idx_expr)` accesses (e.g. read-modify-write `fb[off + x]`).
            if let Some(&(_, _, prev_dptr, _)) = slice_ptrs.iter().find(|&&(prev_base, prev_idx, _, _)| {
                self.same_field_place(prev_base, acc.base_expr)
                    && self.same_simd_idx_expr(prev_idx, acc.idx_expr)
            }) {
                slice_ptrs.push((acc.base_expr, acc.idx_expr, prev_dptr, acc.elem_ty));
                continue;
            }
            let sptr = self.lower_expr(acc.base_expr);
            let (base_dptr, slen) = if let Some(arr_len) = acc.array_len {
                let len_c =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(arr_len as i64));
                (sptr, len_c)
            } else {
                let dptr = self.ir.push_inst(
                    self.cur_bb,
                    IrType::Ptr,
                    Op::Load {
                        ptr: sptr,
                        offset: 0,
                    },
                );
                let len_v = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    Op::Load {
                        ptr: sptr,
                        offset: 8,
                    },
                );
                (dptr, len_v)
            };

            let off_val = if acc.has_offset {
                self.lower_simd_offset(acc.idx_expr, var_lid)
            } else {
                None
            };
            let dptr = if let Some(off_i64) = off_val {
                let esz = self.tmeta(acc.elem_ty).size.max(1) as i64;
                let esz_c = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                let byte_off = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Mul(off_i64, esz_c));
                self.ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_dptr, byte_off))
            } else {
                base_dptr
            };

            if let Some(end_u64) = bounds_end_u64 {
                if let Some(off_i64) = off_val {
                    // Wrap-safe single hoisted check: `off <= slen && end <= slen - off`.
                    let oob1 = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I8,
                        Op::ICmp(ICmpCond::Ugt, off_i64, slen),
                    );
                    let rem = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::Sub(slen, off_i64));
                    let oob2 = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I8,
                        Op::ICmp(ICmpCond::Ugt, end_u64, rem),
                    );
                    let oob = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I8, Op::Or(oob1, oob2));
                    oob_any = Some(match oob_any {
                        None => oob,
                        Some(prev) => self
                            .ir
                            .push_inst(self.cur_bb, IrType::I8, Op::Or(prev, oob)),
                    });
                } else {
                    let proven_in_bounds = acc.array_len.is_some_and(|arr_len| {
                        self.ir
                            .insts
                            .iter()
                            .rev()
                            .find(|i| i.dst == end_u64)
                            .and_then(|i| match i.op {
                                Op::ConstInt(v) => Some(v),
                                _ => None,
                            })
                            .is_some_and(|e| e >= 0 && (e as u64) <= arr_len)
                    });
                    if !proven_in_bounds {
                        let oob = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ugt, end_u64, slen),
                        );
                        oob_any = Some(match oob_any {
                            None => oob,
                            Some(prev) => self
                                .ir
                                .push_inst(self.cur_bb, IrType::I8, Op::Or(prev, oob)),
                        });
                    }
                }
            }
            slice_ptrs.push((acc.base_expr, acc.idx_expr, dptr, acc.elem_ty));
        }
        if let Some(oob) = oob_any {
            self.emit_trap_if(oob);
        }

        (col_ptrs, slice_ptrs)
    }

    fn simd_load_elem(
        &mut self,
        base_ptr: ValueId,
        vi: ValueId,
        elem_ty: TypeId,
        step: usize,
    ) -> ValueId {
        let esz = self.tmeta(elem_ty).size.max(1) as i64;
        let esz_c = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
        let off = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::Mul(vi, esz_c));
        let ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, off));
        let vty = self.simd_vty(elem_ty, step);
        let full_bytes = if self.avx2_body { 32 } else { 16 };
        if (esz as usize) * step == full_bytes {
            self.ir
                .push_inst(self.cur_bb, vty, Op::VLoad { ptr, offset: 0 })
        } else {
            let signed = !self.simd_is_unsigned(elem_ty);
            self.ir.push_inst(
                self.cur_bb,
                vty,
                Op::VLoadExtend {
                    ptr,
                    offset: 0,
                    src_bytes: esz as u8,
                    signed,
                },
            )
        }
    }

    fn simd_store_elem(
        &mut self,
        base_ptr: ValueId,
        vi: ValueId,
        elem_ty: TypeId,
        step: usize,
        val: ValueId,
        active_mask: Option<ValueId>,
    ) {
        let esz = self.tmeta(elem_ty).size.max(1) as i64;
        let esz_c = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
        let off = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::Mul(vi, esz_c));
        let ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, off));
        let vty = self.simd_vty(elem_ty, step);
        let full_bytes = if self.avx2_body { 32 } else { 16 };
        let full_width = (esz as usize) * step == full_bytes;
        let final_val = if let Some(mask) = active_mask {
            let old = if full_width {
                self.ir
                    .push_inst(self.cur_bb, vty, Op::VLoad { ptr, offset: 0 })
            } else {
                self.ir.push_inst(
                    self.cur_bb,
                    vty,
                    Op::VLoadExtend {
                        ptr,
                        offset: 0,
                        src_bytes: esz as u8,
                        signed: !self.simd_is_unsigned(elem_ty),
                    },
                )
            };
            self.ir.push_inst(
                self.cur_bb,
                vty,
                Op::VSelect {
                    mask,
                    a: val,
                    b: old,
                },
            )
        } else {
            val
        };
        if full_width {
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::VStore {
                    ptr,
                    offset: 0,
                    val: final_val,
                },
            );
        } else {
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::VTruncStore {
                    ptr,
                    offset: 0,
                    val: final_val,
                    dst_bytes: esz as u8,
                },
            );
        }
    }

    fn reinterpret_vector(&mut self, value: ValueId, ty: IrType) -> ValueId {
        if self.ir.val_ty(value) == ty {
            value
        } else {
            self.ir.push_inst(self.cur_bb, ty, Op::BitCast(value))
        }
    }

    fn lower_simd_expr(
        &mut self,
        eid: ExprId,
        step: usize,
        var_lid: LocalId,
        vi: ValueId,
        slice_iter: Option<(ValueId, TypeId)>,
        col_ptrs: &[(ExprId, u16, ValueId, TypeId)],
        slice_ptrs: &[(ExprId, ExprId, ValueId, TypeId)],
        vlocals: &[(LocalId, ValueId, TypeId)],
    ) -> ValueId {
        let ety = self.typed.expr_types[eid.0 as usize];
        let vlane = self
            .simd_lane_for(ety, step)
            .unwrap_or(Self::simd_int_lane(step));
        let vty = self.simd_vty(ety, step);
        let cv = match self.typed.expr_consts[eid.0 as usize] {
            Some(c) => Some(c),
            None => match self.ast.expr(eid).kind {
                ExprKind::Int(n) => Some(ConstVal::Int(n as i64)),
                ExprKind::Float(f) => Some(ConstVal::Float(f)),
                ExprKind::Bool(b) => Some(ConstVal::Bool(b)),
                _ => None,
            },
        };
        if let Some(cv) = cv {
            let c = match cv {
                ConstVal::Int(n) => {
                    let s_ir = match vty {
                        IrType::V128(V128Lane::I64x2) => IrType::I64,
                        IrType::V128(V128Lane::I16x8) | IrType::V256(V256Lane::I16x16) => {
                            IrType::I16
                        }
                        IrType::V128(V128Lane::I8x16) | IrType::V256(V256Lane::I8x32) => IrType::I8,
                        _ => IrType::I32,
                    };
                    self.ir.push_inst(self.cur_bb, s_ir, Op::ConstInt(n))
                }
                ConstVal::Float(f) => {
                    let (s_ir, bits) = if vlane == V128Lane::F64x2 {
                        (IrType::F64, f.to_bits())
                    } else {
                        (IrType::F32, (f as f32).to_bits() as u64)
                    };
                    self.ir.push_inst(self.cur_bb, s_ir, Op::ConstFloat(bits))
                }
                ConstVal::Bool(b) => self.ir.push_inst(
                    self.cur_bb,
                    IrType::I32,
                    Op::ConstInt(if b { -1 } else { 0 }),
                ),
                _ => return ValueId::NONE,
            };
            return self.ir.push_inst(self.cur_bb, vty, Op::VSplat(c));
        }
        match self.ast.expr(eid).kind {
            ExprKind::Byte(b) => {
                let c = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(b as i64));
                self.ir.push_inst(self.cur_bb, vty, Op::VSplat(c))
            }
            ExprKind::Ident(_) => {
                let lid = self.typed.expr_locals[eid.0 as usize].unwrap();
                if lid == var_lid {
                    if let Some((sdata, selem)) = slice_iter {
                        return self.simd_load_elem(sdata, vi, selem, step);
                    }
                    if let Some(&(_, index, _)) = vlocals.iter().find(|v| v.0 == lid) {
                        return index;
                    }
                    return self.ir.push_inst(self.cur_bb, vty, Op::VStep(vi));
                }
                if let Some(&(_, vv, _)) = vlocals.iter().rev().find(|x| x.0 == lid) {
                    return vv;
                }
                let sv = self.local_vals[lid.0 as usize];
                let sv_coerced = if vlane == V128Lane::I64x2 && !self.ir.val_ty(sv).is_64() {
                    self.coerce_value(
                        sv,
                        if self.simd_is_unsigned(ety) {
                            TypeId::U64
                        } else {
                            TypeId::I64
                        },
                    )
                } else if (vlane == V128Lane::I32x4 || self.avx2_body)
                    && matches!(self.ir.val_ty(sv), IrType::I8 | IrType::I16)
                {
                    // AVX2 bodies splat into V256(I32x8); step==8 makes simd_lane_for
                    // return I16x8 for i8/i16, so also coerce when avx2_body is set.
                    self.coerce_value(
                        sv,
                        if self.simd_is_unsigned(ety) {
                            TypeId::U32
                        } else {
                            TypeId::I32
                        },
                    )
                } else {
                    sv
                };
                self.ir.push_inst(self.cur_bb, vty, Op::VSplat(sv_coerced))
            }
            ExprKind::Index(base, idx) => {
                if let Some((bptr, ety)) =
                    self.resolve_simd_base_ptr(base, idx, col_ptrs, slice_ptrs)
                {
                    return self.simd_load_elem(bptr, vi, ety, step);
                }
                ValueId::NONE
            }
            ExprKind::Paren(inner) => self.lower_simd_expr(
                inner, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
            ),
            ExprKind::Unary(op, inner) => {
                let iv = self.lower_simd_expr(
                    inner, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                );
                match op {
                    UnOp::Neg => self.ir.push_inst(self.cur_bb, vty, Op::VNeg(iv)),
                    UnOp::Not => {
                        let m = self.lower_simd_mask(
                            inner, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                        );
                        self.ir.push_inst(self.cur_bb, vty, Op::VNot(m))
                    }
                    UnOp::BitNot => self.ir.push_inst(self.cur_bb, vty, Op::VNot(iv)),
                }
            }
            ExprKind::Binary(op, l, r) => {
                if matches!(op, BinOp::And | BinOp::Or) {
                    let lm = self.lower_simd_mask(
                        l, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                    );
                    let rm = self.lower_simd_mask(
                        r, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                    );
                    let mask_ty = self.simd_int_vty(step);
                    return self.ir.push_inst(
                        self.cur_bb,
                        mask_ty,
                        if op == BinOp::And {
                            Op::VAnd(lm, rm)
                        } else {
                            Op::VOr(lm, rm)
                        },
                    );
                }
                let lv = self.lower_simd_expr(
                    l, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                );
                let rv = self.lower_simd_expr(
                    r, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                );
                let lty = self.typed.expr_types[l.0 as usize];
                let unsigned = self.simd_is_unsigned(lty);
                match op {
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let cc = match (op, unsigned) {
                            (BinOp::Eq, _) => ICmpCond::Eq,
                            (BinOp::Ne, _) => ICmpCond::Ne,
                            (BinOp::Lt, true) => ICmpCond::Ult,
                            (BinOp::Lt, false) => ICmpCond::Slt,
                            (BinOp::Le, true) => ICmpCond::Ule,
                            (BinOp::Le, false) => ICmpCond::Sle,
                            (BinOp::Gt, true) => ICmpCond::Ugt,
                            (BinOp::Gt, false) => ICmpCond::Sgt,
                            (BinOp::Ge, true) => ICmpCond::Uge,
                            (BinOp::Ge, false) => ICmpCond::Sge,
                            _ => unreachable!(),
                        };
                        let mask_ty = self.simd_int_vty(step);
                        self.ir
                            .push_inst(self.cur_bb, mask_ty, Op::VCmp(cc, lv, rv))
                    }
                    BinOp::SaturatingMul
                    | BinOp::SaturatingAdd
                    | BinOp::SaturatingSub
                        if op == BinOp::SaturatingMul
                            || !matches!(
                                vty,
                                IrType::V128(V128Lane::I8x16 | V128Lane::I16x8)
                                    | IrType::V256(V256Lane::I8x32 | V256Lane::I16x16)
                            ) =>
                    {
                        let lane_sz = self.tmeta(lty).size.max(1) as i32;
                        let lane_ir = self.scalar_ty(lty);
                        let bytes = (lane_sz * step as i32).max(16) as u32;
                        let l_slot = self.ir.new_slot(bytes, 16);
                        let r_slot = self.ir.new_slot(bytes, 16);
                        let d_slot = self.ir.new_slot(bytes, 16);
                        let lp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(l_slot));
                        let rp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(r_slot));
                        let dp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(d_slot));
                        self.ir.push_inst(self.cur_bb, IrType::Void, Op::VStore { ptr: lp, offset: 0, val: lv });
                        self.ir.push_inst(self.cur_bb, IrType::Void, Op::VStore { ptr: rp, offset: 0, val: rv });
                        for i in 0..step as i32 {
                            let off = i * lane_sz;
                            let la = self.ir.push_inst(self.cur_bb, lane_ir, Op::Load { ptr: lp, offset: off });
                            let lb = self.ir.push_inst(self.cur_bb, lane_ir, Op::Load { ptr: rp, offset: off });
                            let prod = self.emit_int_arith(op, la, lb, lty, lane_ir);
                            self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: dp, offset: off, val: prod });
                        }
                        self.ir.push_inst(self.cur_bb, vty, Op::VLoad { ptr: dp, offset: 0 })
                    }
                    _ => {
                        let vop = match (op, unsigned) {
                            (BinOp::Add | BinOp::WrappingAdd, _) => Op::VAdd(lv, rv),
                            (BinOp::Sub | BinOp::WrappingSub, _) => Op::VSub(lv, rv),
                            (BinOp::Mul | BinOp::WrappingMul, _) => Op::VMul(lv, rv),
                            (BinOp::Div, _) => Op::VDiv(lv, rv),
                            (BinOp::SaturatingAdd, true) => Op::VUAddSat(lv, rv),
                            (BinOp::SaturatingAdd, false) => Op::VSAddSat(lv, rv),
                            (BinOp::SaturatingSub, true) => Op::VUSubSat(lv, rv),
                            (BinOp::SaturatingSub, false) => Op::VSSubSat(lv, rv),
                            (BinOp::BitAnd, _) => Op::VAnd(lv, rv),
                            (BinOp::BitOr, _) => Op::VOr(lv, rv),
                            (BinOp::BitXor, _) => Op::VXor(lv, rv),
                            (BinOp::Shl, _) => Op::VShl(lv, rv),
                            (BinOp::Shr, true) => Op::VLShr(lv, rv),
                            (BinOp::Shr, false) => Op::VAShr(lv, rv),
                            _ => Op::VAdd(lv, rv),
                        };
                        self.ir.push_inst(self.cur_bb, vty, vop)
                    }
                }
            }
            ExprKind::Cast(inner, _, _) => {
                let iv = self.lower_simd_expr(
                    inner, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                );
                let src_ty = self.typed.expr_types[inner.0 as usize];
                let src_vty = self.ir.val_ty(iv);
                if src_vty == vty {
                    iv
                } else {
                    let signed =
                        !self.simd_is_unsigned(if src_ty.is_float() { ety } else { src_ty });
                    self.ir
                        .push_inst(self.cur_bb, vty, Op::VCast { val: iv, signed })
                }
            }
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                ..
            } => {
                let mask = self.lower_simd_mask(
                    cond, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                );
                let StmtKind::Expr(te) = self
                    .ast
                    .stmt(self.ast.stmt_ids[then_stmts.as_usize()][0])
                    .kind
                else {
                    unreachable!()
                };
                let StmtKind::Expr(ee) = self
                    .ast
                    .stmt(self.ast.stmt_ids[else_stmts.as_usize()][0])
                    .kind
                else {
                    unreachable!()
                };
                let tv = self.lower_simd_expr(
                    te, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                );
                let ev = self.lower_simd_expr(
                    ee, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                );
                self.ir
                    .push_inst(self.cur_bb, vty, Op::VSelect { mask, a: tv, b: ev })
            }
            ExprKind::Field(..) => {
                let sv = self.lower_expr(eid);
                self.ir.push_inst(self.cur_bb, vty, Op::VSplat(sv))
            }
            ExprKind::Call { args, .. } => {
                let call = self.typed.call_targets[eid.0 as usize];
                let call_args = &self.ast.call_args[args.as_usize()];
                match call {
                    ResolvedCall::Select(_) if call_args.len() == 3 => {
                        let mask = self.lower_simd_mask(
                            call_args[0].expr,
                            step,
                            var_lid,
                            vi,
                            slice_iter,
                            col_ptrs,
                            slice_ptrs,
                            vlocals,
                        );
                        let tv = self.lower_simd_expr(
                            call_args[1].expr,
                            step,
                            var_lid,
                            vi,
                            slice_iter,
                            col_ptrs,
                            slice_ptrs,
                            vlocals,
                        );
                        let ev = self.lower_simd_expr(
                            call_args[2].expr,
                            step,
                            var_lid,
                            vi,
                            slice_iter,
                            col_ptrs,
                            slice_ptrs,
                            vlocals,
                        );
                        self.ir
                            .push_inst(self.cur_bb, vty, Op::VSelect { mask, a: tv, b: ev })
                    }
                    ResolvedCall::Reinterpret => {
                        let v = self.lower_simd_expr(
                            call_args[0].expr, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                        );
                        self.reinterpret_vector(v, vty)
                    }
                    ResolvedCall::PolyMath { op, ty, receiver } => {
                        let mut vargs = Vec::with_capacity(call_args.len() + 1);
                        if let Some(recv) = receiver {
                            vargs.push(self.lower_simd_expr(
                                recv, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                            ));
                        }
                        for a in call_args {
                            vargs.push(self.lower_simd_expr(
                                a.expr, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs,
                                vlocals,
                            ));
                        }
                        let unsigned = self.simd_is_unsigned(ty);
                        match op {
                            PolyMathOp::Min => self.ir.push_inst(
                                self.cur_bb,
                                vty,
                                Op::VMin(vargs[0], vargs[1], unsigned),
                            ),
                            PolyMathOp::Max => self.ir.push_inst(
                                self.cur_bb,
                                vty,
                                Op::VMax(vargs[0], vargs[1], unsigned),
                            ),
                            PolyMathOp::Abs => {
                                self.ir.push_inst(self.cur_bb, vty, Op::VAbs(vargs[0]))
                            }
                            PolyMathOp::Clamp => {
                                let lo = self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    Op::VMax(vargs[0], vargs[1], unsigned),
                                );
                                self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    Op::VMin(lo, vargs[2], unsigned),
                                )
                            }
                            PolyMathOp::Fma => self.ir.push_inst(
                                self.cur_bb,
                                vty,
                                Op::VFma(vargs[0], vargs[1], vargs[2]),
                            ),
                            PolyMathOp::Lerp => {
                                let diff = self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    Op::VSub(vargs[1], vargs[0]),
                                );
                                self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    Op::VFma(diff, vargs[2], vargs[0]),
                                )
                            }
                            PolyMathOp::Sign => {
                                let (z_s, p_s, n_s) = if ty.is_float() {
                                    let ir_l = lower_scalar_type(self.index, ty);
                                    let one_bits = if ir_l == IrType::F64 {
                                        1.0f64.to_bits()
                                    } else {
                                        1.0f32.to_bits() as u64
                                    };
                                    let neg_bits = if ir_l == IrType::F64 {
                                        (-1.0f64).to_bits()
                                    } else {
                                        (-1.0f32).to_bits() as u64
                                    };
                                    (
                                        self.ir.push_inst(self.cur_bb, ir_l, Op::ConstFloat(0)),
                                        self.ir.push_inst(self.cur_bb, ir_l, Op::ConstFloat(one_bits)),
                                        self.ir.push_inst(self.cur_bb, ir_l, Op::ConstFloat(neg_bits)),
                                    )
                                } else {
                                    let ir_l = lower_scalar_type(self.index, ty);
                                    (
                                        self.ir.push_inst(self.cur_bb, ir_l, Op::ConstInt(0)),
                                        self.ir.push_inst(self.cur_bb, ir_l, Op::ConstInt(1)),
                                        self.ir.push_inst(self.cur_bb, ir_l, Op::ConstInt(-1)),
                                    )
                                };
                                let vz = self.ir.push_inst(self.cur_bb, vty, Op::VSplat(z_s));
                                let vp = self.ir.push_inst(self.cur_bb, vty, Op::VSplat(p_s));
                                let vn = self.ir.push_inst(self.cur_bb, vty, Op::VSplat(n_s));
                                let gt = self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    Op::VCmp(if unsigned { ICmpCond::Ugt } else { ICmpCond::Sgt }, vargs[0], vz),
                                );
                                if unsigned {
                                    self.ir.push_inst(self.cur_bb, vty, Op::VSelect { mask: gt, a: vp, b: vz })
                                } else {
                                    let lt = self.ir.push_inst(self.cur_bb, vty, Op::VCmp(ICmpCond::Slt, vargs[0], vz));
                                    let neg_or_z = self.ir.push_inst(self.cur_bb, vty, Op::VSelect { mask: lt, a: vn, b: vz });
                                    self.ir.push_inst(self.cur_bb, vty, Op::VSelect { mask: gt, a: vp, b: neg_or_z })
                                }
                            }
                        }
                    }
                    ResolvedCall::Runtime(RuntimeFn::MathSqrt) => {
                        let av = self.lower_simd_expr(
                            call_args[0].expr,
                            step,
                            var_lid,
                            vi,
                            slice_iter,
                            col_ptrs,
                            slice_ptrs,
                            vlocals,
                        );
                        self.ir.push_inst(self.cur_bb, vty, Op::VSqrt(av))
                    }
                    ResolvedCall::UfcsRuntime {
                        func: RuntimeFn::MathSqrt,
                        receiver: recv,
                    } => {
                        let av = self.lower_simd_expr(
                            recv, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                        );
                        self.ir.push_inst(self.cur_bb, vty, Op::VSqrt(av))
                    }
                    ResolvedCall::DirectFn(_) | ResolvedCall::UfcsFn { .. } => ValueId::NONE,
                    _ => ValueId::NONE,
                }
            }
            _ => ValueId::NONE,
        }
    }

    /// Evaluates a boolean expression as a `V128` lane mask (all-1s or all-0s per lane).
    fn lower_simd_mask(
        &mut self,
        eid: ExprId,
        step: usize,
        var_lid: LocalId,
        vi: ValueId,
        slice_iter: Option<(ValueId, TypeId)>,
        col_ptrs: &[(ExprId, u16, ValueId, TypeId)],
        slice_ptrs: &[(ExprId, ExprId, ValueId, TypeId)],
        vlocals: &[(LocalId, ValueId, TypeId)],
    ) -> ValueId {
        match self.ast.expr(eid).kind {
            ExprKind::Paren(inner) => self.lower_simd_mask(
                inner, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
            ),
            ExprKind::Binary(
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or,
                ..,
            )
            | ExprKind::Unary(UnOp::Not, _)
            | ExprKind::Bool(_) => self.lower_simd_expr(
                eid, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
            ),
            _ => {
                // `bool` column or local (0/1 per lane) -> compare != 0 to form all-1s/all-0s mask
                let v = self.lower_simd_expr(
                    eid, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                );
                let ilane = Self::simd_int_lane(step);
                let vty = self.simd_int_vty(step);
                let z = self.ir.push_inst(
                    self.cur_bb,
                    if ilane == V128Lane::I64x2 {
                        IrType::I64
                    } else {
                        IrType::I32
                    },
                    Op::ConstInt(0),
                );
                let vz = self.ir.push_inst(self.cur_bb, vty, Op::VSplat(z));
                self.ir
                    .push_inst(self.cur_bb, vty, Op::VCmp(ICmpCond::Ne, v, vz))
            }
        }
    }

    /// Vector-inlines a pure `@inline` leaf function inside a `simd loop`.
    fn lower_simd_body_stmts(
        &mut self,
        body: IdRange,
        step: usize,
        var_lid: LocalId,
        vi: ValueId,
        slice_iter: Option<(ValueId, TypeId)>,
        col_ptrs: &[(ExprId, u16, ValueId, TypeId)],
        slice_ptrs: &[(ExprId, ExprId, ValueId, TypeId)],
        vlocals: &mut Vec<(LocalId, ValueId, TypeId)>,
        red_ops: &[(LocalId, ReduceOp)],
        active_mask: Option<ValueId>,
        loop_stream: bool,
        used_stream_store: &mut bool,
    ) {
        let s_start = body.start as usize;
        let s_len = body.len as usize;
        for si in 0..s_len {
            let bsid = self.ast.stmt_ids[s_start + si];
            match self.ast.stmt(bsid).kind {
                StmtKind::VarDecl { init, .. } => {
                    let vv = self.lower_simd_expr(
                        init, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                    );
                    if let Some(lid) = self.typed.stmt_locals[bsid.0 as usize] {
                        let lty = self.typed.locals[lid.0 as usize].ty;
                        vlocals.push((lid, vv, lty));
                    }
                }
                StmtKind::Assign {
                    op,
                    target,
                    value,
                    is_stream,
                } => {
                    let rhs = self.lower_simd_expr(
                        value, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                    );
                    if let ExprKind::Index(base, idx) = self.ast.expr(target).kind {
                        let Some((base_ptr, elem_ty)) =
                            self.resolve_simd_base_ptr(base, idx, col_ptrs, slice_ptrs)
                        else {
                            continue;
                        };
                        let vty = self.simd_vty(elem_ty, step);
                        let unsigned = self.simd_is_unsigned(elem_ty);
                        let new_val = if op == AssignOp::Assign {
                            rhs
                        } else {
                            let cur = self.simd_load_elem(base_ptr, vi, elem_ty, step);
                            let vop = Self::simd_assign_op(op, cur, rhs, unsigned);
                            self.ir.push_inst(self.cur_bb, vty, vop)
                        };
                        let esz = self.tmeta(elem_ty).size.max(1) as i64;
                        let full_bytes = if self.avx2_body { 32 } else { 16 };
                        if (loop_stream || is_stream)
                            && active_mask.is_none()
                            && (esz as usize) * step == full_bytes
                        {
                            let is_table_col =
                                matches!(
                                    self.typed.field_targets[base.0 as usize],
                                    ResolvedField::TableCol { .. }
                                ) && matches!(self.ast.expr(idx).kind, ExprKind::Ident(_));
                            let esz_c =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                            let off =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::I64, Op::Mul(vi, esz_c));
                            let ptr =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, off));
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::VStreamStore {
                                    ptr,
                                    offset: 0,
                                    val: new_val,
                                    aligned: is_table_col,
                                },
                            );
                            *used_stream_store = true;
                        } else {
                            self.simd_store_elem(base_ptr, vi, elem_ty, step, new_val, active_mask);
                        }
                    } else if let Some(lid) = self.typed.stmt_locals[bsid.0 as usize]
                        .or(self.typed.expr_locals[target.0 as usize])
                    {
                        if let Some(pos) = vlocals.iter().rposition(|x| x.0 == lid) {
                            let (_, cur, lty) = vlocals[pos];
                            let vty = self.ir.val_ty(cur);
                            let unsigned = self.simd_is_unsigned(lty);
                            let updated =
                                if let Some(&(_, rop)) = red_ops.iter().find(|r| r.0 == lid) {
                                    let vop = match (rop, op) {
                                        (ReduceOp::Sum, AssignOp::SubAssign) => Op::VSub(cur, rhs),
                                        (ReduceOp::Sum, _) => Op::VAdd(cur, rhs),
                                        (ReduceOp::Prod, _) => Op::VMul(cur, rhs),
                                        (ReduceOp::Min, _) => Op::VMin(cur, rhs, unsigned),
                                        (ReduceOp::Max, _) => Op::VMax(cur, rhs, unsigned),
                                        (ReduceOp::BitOr, _) => Op::VOr(cur, rhs),
                                        (ReduceOp::BitAnd, _) => Op::VAnd(cur, rhs),
                                        (ReduceOp::Collect, _) => unreachable!(),
                                    };
                                    self.ir.push_inst(self.cur_bb, vty, vop)
                                } else if op == AssignOp::Assign {
                                    rhs
                                } else {
                                    let vop = Self::simd_assign_op(op, cur, rhs, unsigned);
                                    self.ir.push_inst(self.cur_bb, vty, vop)
                                };
                            let blended = if let Some(mask) = active_mask {
                                self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    Op::VSelect {
                                        mask,
                                        a: updated,
                                        b: cur,
                                    },
                                )
                            } else {
                                updated
                            };
                            vlocals[pos].1 = blended;
                        } else {
                            let lty = self.typed.locals[lid.0 as usize].ty;
                            vlocals.push((lid, rhs, lty));
                        }
                    }
                }
                StmtKind::Expr(e) => {
                    let _ = self.lower_simd_expr(
                        e, step, var_lid, vi, slice_iter, col_ptrs, slice_ptrs, vlocals,
                    );
                }
                _ => {}
            }
        }
    }

    /// Unified SIMD vector loop + optional tail-mask / scalar-tail + horizontal reduction emitter,
    /// shared by both sequential `simd loop` and outlined `par simd loop` workers.
    #[allow(clippy::too_many_arguments)]
    fn emit_simd_loop_ir(
        &mut self,
        plan: &crate::sema::SimdLoopPlan,
        var_lid: LocalId,
        var_ty: TypeId,
        vec_start: ValueId,
        vec_end: ValueId,
        is_table_rows: bool,
        slice_iter: Option<(ValueId, TypeId)>,
        bounds_end_u64: Option<ValueId>,
        signed_tail_cmp: bool,
        loop_stream: bool,
        simd_width: u8,
        filter: Option<ExprId>,
        body: IdRange,
        reds: &[(ReduceOp, LocalId, TypeId, ValueId)],
        exit_bb: BlockId,
    ) {
        let step = plan.step;
        let (col_ptrs, slice_ptrs) = self.hoist_simd_ptrs_from_plan(plan, var_lid, bounds_end_u64);
        let red_ops: Vec<(LocalId, ReduceOp)> = reds.iter().map(|r| (r.1, r.0)).collect();

        let mut vhdr_tys = Vec::with_capacity(1 + reds.len());
        let mut shdr_tys = Vec::with_capacity(1 + reds.len());
        let mut init_vargs = Vec::with_capacity(1 + reds.len());
        vhdr_tys.push(IrType::I64);
        shdr_tys.push(IrType::I64);
        init_vargs.push(vec_start);
        for &(_, _, rty, init_s) in reds {
            let vlane = self
                .simd_lane_for(rty, step)
                .unwrap_or(Self::simd_int_lane(step));
            let vty = IrType::V128(vlane);
            let vid = self.ir.push_inst(self.cur_bb, vty, Op::VSplat(init_s));
            vhdr_tys.push(vty);
            shdr_tys.push(self.scalar_ty(rty));
            init_vargs.push(vid);
        }

        let const_bounds = {
            let c_start = self
                .ir
                .insts
                .iter()
                .rev()
                .find(|i| i.dst == vec_start)
                .and_then(|i| match i.op {
                    Op::ConstInt(v) => Some(v),
                    _ => None,
                });
            let c_end = self
                .ir
                .insts
                .iter()
                .rev()
                .find(|i| i.dst == vec_end)
                .and_then(|i| match i.op {
                    Op::ConstInt(v) => Some(v),
                    _ => None,
                });
            match (c_start, c_end) {
                (Some(s), Some(e)) if e >= s => Some((e - s) as usize),
                _ => None,
            }
        };
        // Simplified `simd loop`: uniform 128-bit `V128` vector loop + scalar tail.
        // Use `kernel` + `asm avx2.<name>` for explicit 256-bit AVX2 vectorization.
        let _ = simd_width;
        let can_avx2 = false;
        let effective_step = if can_avx2 { 8 } else { step };
        let exact_multiple = matches!(const_bounds, Some(len) if len % effective_step == 0);
        // Carry consecutive integer indices through the vector loop. Convert to
        // float at the use, not on the backedge (large f32 coordinates lose bits).
        let carry_index =
            plan.index_as_value && slice_iter.is_none() && matches!(step, 2 | 4) && var_ty.is_int();
        let induction = if carry_index && !can_avx2 {
            let ty = self.simd_int_vty(step);
            let init = self.ir.push_inst(self.cur_bb, ty, Op::VStep(vec_start));
            let scalar = if step == 4 { IrType::I32 } else { IrType::I64 };
            let delta = self
                .ir
                .push_inst(self.cur_bb, scalar, Op::ConstInt(step as i64));
            let stride = self.ir.push_inst(self.cur_bb, ty, Op::VSplat(delta));
            vhdr_tys.push(ty);
            init_vargs.push(init);
            Some((ty, stride))
        } else {
            None
        };
        let avx_index_ty = IrType::V256(V256Lane::I32x8);
        let avx_blocks = if can_avx2 {
            let mut avx_params = vhdr_tys.clone();
            if carry_index {
                avx_params.push(avx_index_ty);
            }
            Some((
                self.ir.create_block(&[]),
                self.ir.create_block(&avx_params),
                self.ir.create_block(&[]),
                self.ir.create_block(&vhdr_tys),
            ))
        } else {
            None
        };
        let tail_pair = if is_table_rows || exact_multiple {
            None
        } else {
            Some((self.ir.create_block(&shdr_tys), self.ir.create_block(&[])))
        };

        let init_a = self.ir.push_args(&init_vargs);
        let mut used_stream_store = false;
        let mut reduced_scalars = Vec::with_capacity(reds.len());
        let build_active_mask = |this: &mut Self,
                                 idx: ValueId,
                                 lstep: usize,
                                 mty: IrType,
                                 vlocs: &[(LocalId, ValueId, TypeId)]|
         -> Option<ValueId> {
            let tail_m = if is_table_rows && (filter.is_some() || !reds.is_empty()) {
                let v_idx = this.ir.push_inst(this.cur_bb, mty, Op::VStep(idx));
                let end_s = if matches!(mty, IrType::V128(V128Lane::I64x2)) {
                    vec_end
                } else {
                    this.ir.push_inst(this.cur_bb, IrType::I32, Op::Trunc(vec_end))
                };
                let v_end = this.ir.push_inst(this.cur_bb, mty, Op::VSplat(end_s));
                Some(this.ir.push_inst(this.cur_bb, mty, Op::VCmp(ICmpCond::Ult, v_idx, v_end)))
            } else {
                None
            };
            match (filter, tail_m) {
                (Some(flt), Some(tm)) => {
                    let wm = this.lower_simd_mask(
                        flt, lstep, var_lid, idx, slice_iter, &col_ptrs, &slice_ptrs, vlocs,
                    );
                    Some(this.ir.push_inst(this.cur_bb, mty, Op::VAnd(wm, tm)))
                }
                (Some(flt), None) => Some(this.lower_simd_mask(
                    flt, lstep, var_lid, idx, slice_iter, &col_ptrs, &slice_ptrs, vlocs,
                )),
                (None, tm) => tm,
            }
        };

        if let Some((avx_pre, avx_hdr, avx_body, avx_exit)) = avx_blocks {
            let avx_step = 8usize;
            let avx_step_c = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(avx_step as i64));
            // Guard AVX2 preheader so narrow spans (< 8 lanes, e.g. 1-7 px glyphs)
            // skip all YMM splats completely and jump directly to the scalar tail.
            let enter_avx = if is_table_rows {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::ICmp(ICmpCond::Ult, vec_start, vec_end),
                )
            } else {
                let first_end = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Add(vec_start, avx_step_c));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::ICmp(
                        if signed_tail_cmp {
                            ICmpCond::Sle
                        } else {
                            ICmpCond::Ule
                        },
                        first_end,
                        vec_end,
                    ),
                )
            };
            let (skip_bb, skip_args) = if let Some((tail_hdr, _)) = tail_pair {
                (tail_hdr, init_a)
            } else {
                (exit_bb, ArgRange::EMPTY)
            };
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: enter_avx,
                    then_bb: avx_pre,
                    then_args: ArgRange::EMPTY,
                    else_bb: skip_bb,
                    else_args: skip_args,
                },
            );

            self.ir.begin_block(avx_pre);
            self.cur_bb = avx_pre;
            self.terminated = false;
            let avx_stride = if carry_index {
                let index = self.ir.push_inst(avx_pre, avx_index_ty, Op::VStep(vec_start));
                init_vargs.push(index);
                let n = self.ir.push_inst(avx_pre, IrType::I32, Op::ConstInt(avx_step as i64));
                Some(self.ir.push_inst(avx_pre, avx_index_ty, Op::VSplat(n)))
            } else {
                None
            };
            let avx_args = self.ir.push_args(&init_vargs);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: avx_hdr,
                    args: avx_args,
                },
            );

            self.ir.begin_block(avx_hdr);
            self.cur_bb = avx_hdr;
            self.terminated = false;
            let avi = self.ir.block_param(avx_hdr, 0);
            let avi_next = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::Add(avi, avx_step_c));
            let has_avx = if is_table_rows {
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, avi, vec_end))
            } else {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::ICmp(
                        if signed_tail_cmp {
                            ICmpCond::Sle
                        } else {
                            ICmpCond::Ule
                        },
                        avi_next,
                        vec_end,
                    ),
                )
            };
            let avx_pass = self.ir.push_args(&[avi]);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: has_avx,
                    then_bb: avx_body,
                    then_args: ArgRange::EMPTY,
                    else_bb: avx_exit,
                    else_args: avx_pass,
                },
            );

            self.ir.begin_block(avx_body);
            self.cur_bb = avx_body;
            self.terminated = false;
            let mut avlocals: Vec<(LocalId, ValueId, TypeId)> = Vec::with_capacity(8);
            if carry_index {
                avlocals.push((var_lid, self.ir.block_param(avx_hdr, 1), var_ty));
            }
            self.avx2_body = true;
            let avx_mask = build_active_mask(
                self,
                avi,
                avx_step,
                IrType::V256(V256Lane::I32x8),
                &avlocals,
            );
            self.lower_simd_body_stmts(
                body,
                avx_step,
                var_lid,
                avi,
                slice_iter,
                &col_ptrs,
                &slice_ptrs,
                &mut avlocals,
                &red_ops,
                avx_mask,
                loop_stream,
                &mut used_stream_store,
            );
            self.avx2_body = false;
            let aback_args = if let Some(stride) = avx_stride {
                let index = self.ir.block_param(avx_hdr, 1);
                let next = self.ir.push_inst(self.cur_bb, avx_index_ty, Op::VAdd(index, stride));
                self.ir.push_args(&[avi_next, next])
            } else {
                self.ir.push_args(&[avi_next])
            };
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: avx_hdr,
                    args: aback_args,
                },
            );

            self.ir.begin_block(avx_exit);
            self.cur_bb = avx_exit;
            self.terminated = false;
            let avx_out_i = self.ir.block_param(avx_exit, 0);
            if used_stream_store {
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::StoreFence);
            }
            // Route directly to the scalar tail (or exit_bb) without a middle
            // 4-lane SSE loop so YMM registers never compete with XMM live ranges.
            if let Some((tail_hdr, _)) = tail_pair {
                let t_args = self.ir.push_args(&[avx_out_i]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: tail_hdr,
                        args: t_args,
                    },
                );
            } else {
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: exit_bb,
                        args: ArgRange::EMPTY,
                    },
                );
            }
        } else {
            let vec_hdr = self.ir.create_block(&vhdr_tys);
            let vec_body = self.ir.create_block(&[]);
            let vec_done = self.ir.create_block(&[]);
            let step_c = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(step as i64));
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: vec_hdr,
                    args: init_a,
                },
            );

            self.ir.begin_block(vec_hdr);
            self.cur_bb = vec_hdr;
            self.terminated = false;
            let vi = self.ir.block_param(vec_hdr, 0);
            let vi_next = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::Add(vi, step_c));
            let has_vec = if is_table_rows {
                // `Table[T]` is 16-row SIMD-padded: pure vector loop `vi < count` with NO scalar tail!
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::ICmp(ICmpCond::Ult, vi, vec_end),
                )
            } else {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::ICmp(
                        if signed_tail_cmp {
                            ICmpCond::Sle
                        } else {
                            ICmpCond::Ule
                        },
                        vi_next,
                        vec_end,
                    ),
                )
            };
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: has_vec,
                    then_bb: vec_body,
                    then_args: ArgRange::EMPTY,
                    else_bb: vec_done,
                    else_args: ArgRange::EMPTY,
                },
            );

            self.ir.begin_block(vec_body);
            self.cur_bb = vec_body;
            self.terminated = false;
            let mut vlocals: Vec<(LocalId, ValueId, TypeId)> = Vec::with_capacity(reds.len() + 4);
            for (ri, &(_, rlid, rty, _)) in reds.iter().enumerate() {
                vlocals.push((rlid, self.ir.block_param(vec_hdr, 1 + ri), rty));
            }
            if induction.is_some() {
                vlocals.push((
                    var_lid,
                    self.ir.block_param(vec_hdr, 1 + reds.len()),
                    var_ty,
                ));
            }
            let active_mask = build_active_mask(
                self,
                vi,
                step,
                IrType::V128(Self::simd_int_lane(step)),
                &vlocals,
            );
            self.lower_simd_body_stmts(
                body,
                step,
                var_lid,
                vi,
                slice_iter,
                &col_ptrs,
                &slice_ptrs,
                &mut vlocals,
                &red_ops,
                active_mask,
                loop_stream,
                &mut used_stream_store,
            );
            let mut back_v = Vec::with_capacity(1 + reds.len());
            back_v.push(vi_next);
            for ri in 0..reds.len() {
                back_v.push(vlocals[ri].1);
            }
            if let Some((ty, stride)) = induction {
                let index = self.ir.block_param(vec_hdr, 1 + reds.len());
                back_v.push(self.ir.push_inst(self.cur_bb, ty, Op::VAdd(index, stride)));
            }
            let back_args = self.ir.push_args(&back_v);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: vec_hdr,
                    args: back_args,
                },
            );

            // Horizontally reduce vector accumulators (no-op when `reds` is empty).
            self.ir.begin_block(vec_done);
            self.cur_bb = vec_done;
            self.terminated = false;
            if used_stream_store {
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::StoreFence);
            }
            for (ri, &(rop, _, rty, _)) in reds.iter().enumerate() {
                let vacc = self.ir.block_param(vec_hdr, 1 + ri);
                let vrop = match rop {
                    ReduceOp::Sum => VReduceOp::Sum,
                    ReduceOp::Prod => VReduceOp::Prod,
                    ReduceOp::Min => VReduceOp::Min,
                    ReduceOp::Max => VReduceOp::Max,
                    ReduceOp::BitOr => VReduceOp::BitOr,
                    ReduceOp::BitAnd => VReduceOp::BitAnd,
                    ReduceOp::Collect => unreachable!(),
                };
                let unsigned = self.simd_is_unsigned(rty);
                let sc = self.ir.push_inst(
                    self.cur_bb,
                    self.scalar_ty(rty),
                    Op::VReduce {
                        op: vrop,
                        val: vacc,
                        unsigned,
                    },
                );
                reduced_scalars.push(sc);
            }
            if let Some((tail_hdr, _)) = tail_pair {
                let mut t_init = Vec::with_capacity(1 + reds.len());
                t_init.push(vi);
                t_init.extend_from_slice(&reduced_scalars);
                let t_args = self.ir.push_args(&t_init);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: tail_hdr,
                        args: t_args,
                    },
                );
            } else {
                let exit_args = self.ir.push_args(&reduced_scalars);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: exit_bb,
                        args: exit_args,
                    },
                );
            }
        }

        if let Some((tail_hdr, tail_body)) = tail_pair {
            // Scalar tail loop for remaining `len % effective_step` slice/range elements.
            self.ir.begin_block(tail_hdr);
            self.cur_bb = tail_hdr;
            self.terminated = false;
            let ti = self.ir.block_param(tail_hdr, 0);
            for (ri, &(_, rlid, _, _)) in reds.iter().enumerate() {
                self.local_vals[rlid.0 as usize] = self.ir.block_param(tail_hdr, 1 + ri);
            }
            let has_tail = self.ir.push_inst(
                self.cur_bb,
                IrType::I8,
                Op::ICmp(
                    if signed_tail_cmp {
                        ICmpCond::Slt
                    } else {
                        ICmpCond::Ult
                    },
                    ti,
                    vec_end,
                ),
            );
            let exit_vals: Vec<ValueId> = reds
                .iter()
                .map(|r| self.local_vals[r.1.0 as usize])
                .collect();
            let exit_args = self.ir.push_args(&exit_vals);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: has_tail,
                    then_bb: tail_body,
                    then_args: ArgRange::EMPTY,
                    else_bb: exit_bb,
                    else_args: exit_args,
                },
            );

            self.ir.begin_block(tail_body);
            self.cur_bb = tail_body;
            self.terminated = false;
            if let Some((dptr, elem)) = slice_iter {
                let esz = self.tmeta(elem).size.max(1) as i64;
                let esz_c = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                let off = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Mul(ti, esz_c));
                let eptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(dptr, off));
                let ev = self.ir.push_inst(
                    self.cur_bb,
                    self.scalar_ty(elem),
                    Op::Load {
                        ptr: eptr,
                        offset: 0,
                    },
                );
                self.local_vals[var_lid.0 as usize] = ev;
            } else {
                self.local_vals[var_lid.0 as usize] = self.coerce_value(ti, var_ty);
            }
            let emit_tail_back = |this: &mut Self, ti: ValueId| {
                let one = this.ir.push_inst(this.cur_bb, IrType::I64, Op::ConstInt(1));
                let ti_next = this
                    .ir
                    .push_inst(this.cur_bb, IrType::I64, Op::Add(ti, one));
                let mut tb = Vec::with_capacity(1 + reds.len());
                tb.push(ti_next);
                for r in reds {
                    tb.push(this.local_vals[r.1.0 as usize]);
                }
                let tn_a = this.ir.push_args(&tb);
                this.ir.set_term(
                    this.cur_bb,
                    Term::Br {
                        target: tail_hdr,
                        args: tn_a,
                    },
                );
            };
            if let Some(flt) = filter {
                let fv = self.lower_expr(flt);
                let run_bb = self.ir.create_block(&[]);
                let skip_bb = self.ir.create_block(&[]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: fv,
                        then_bb: run_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: skip_bb,
                        else_args: ArgRange::EMPTY,
                    },
                );
                self.ir.begin_block(skip_bb);
                self.cur_bb = skip_bb;
                emit_tail_back(self, ti);
                self.ir.begin_block(run_bb);
                self.cur_bb = run_bb;
            }
            let prev_simd_tail = self.in_validated_simd_tail;
            let prev_orig = self.ir.cur_origin;
            self.in_validated_simd_tail = true;
            if self.ir.record_meta {
                self.ir.cur_origin = crate::link::OriginTag::SimdTail;
            }
            self.lower_block(body, false);
            self.in_validated_simd_tail = prev_simd_tail;
            self.ir.cur_origin = prev_orig;
            if !self.terminated {
                emit_tail_back(self, ti);
            }
        }
    }

    fn emit_trap_unless(&mut self, cond: ValueId) {
        let ok_bb = self.ir.create_block(&[]);
        let trap_bb = self.get_bounds_trap_bb();
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond,
                then_bb: ok_bb,
                then_args: ArgRange::EMPTY,
                else_bb: trap_bb,
                else_args: ArgRange::EMPTY,
            },
        );
        self.cur_bb = ok_bb;
        self.ir.begin_block(ok_bb);
    }

    /// Lowers a `Table.rows`, `Table.rows[lo..hi]`, `zip(...)`, `0..n`, or slice iterator
    /// into `(start_u64, end_u64, is_full_table_rows, slice_iter)`.
    fn lower_simd_iter_bounds(
        &mut self,
        iter: ExprId,
    ) -> Option<(ValueId, ValueId, bool, Option<(ValueId, TypeId)>)> {
        let iter_ty = self.typed.expr_types[iter.0 as usize];
        match self.typed.field_targets[iter.0 as usize] {
            ResolvedField::TableRows => {
                let ExprKind::Field(base, _) = self.ast.expr(iter).kind else {
                    return None;
                };
                let bptr = self.lower_expr(base);
                let cnt32 = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I32,
                    Op::Load {
                        ptr: bptr,
                        offset: 0,
                    },
                );
                let cnt64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(cnt32));
                let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                Some((zero, cnt64, true, None))
            }
            ResolvedField::TableRowSlice => {
                let ExprKind::Index(rows_e, rng_e) = self.ast.expr(iter).kind else {
                    return None;
                };
                let ExprKind::Field(base, _) = self.ast.expr(rows_e).kind else {
                    return None;
                };
                let ExprKind::Binary(BinOp::Range, lo_e, hi_e) = self.ast.expr(rng_e).kind else {
                    return None;
                };
                let bptr = self.lower_expr(base);
                let cnt32 = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I32,
                    Op::Load {
                        ptr: bptr,
                        offset: 0,
                    },
                );
                let cnt64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(cnt32));
                let lo64 = self.coerce_index_u64(lo_e);
                let hi64 = self.coerce_index_u64(hi_e);
                let lo_le_hi =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ule, lo64, hi64));
                self.emit_trap_unless(lo_le_hi);
                let hi_le_cnt = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::ICmp(ICmpCond::Ule, hi64, cnt64),
                );
                self.emit_trap_unless(hi_le_cnt);
                Some((lo64, hi64, false, None))
            }
            ResolvedField::ZipIter => {
                let ExprKind::Call { args, .. } = self.ast.expr(iter).kind else {
                    return None;
                };
                let astart = args.start as usize;
                let alen = args.len as usize;
                if alen < 2 {
                    return None;
                }
                let e0 = self.ast.call_args[astart].expr;
                let (s0, end0, mut all_full, sl0) = self.lower_simd_iter_bounds(e0)?;
                let len0 = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Sub(end0, s0));
                for k in 1..alen {
                    let ek = self.ast.call_args[astart + k].expr;
                    let (sk, endk, fullk, _) = self.lower_simd_iter_bounds(ek)?;
                    let lenk = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::Sub(endk, sk));
                    let same = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I8,
                        Op::ICmp(ICmpCond::Eq, lenk, len0),
                    );
                    self.emit_trap_unless(same);
                    all_full &= fullk;
                }
                Some((s0, end0, all_full, sl0))
            }
            _ => {
                if let ExprKind::Binary(BinOp::Range, lo_e, hi_e) = self.ast.expr(iter).kind {
                    let lo_const = {
                        if let Some(crate::sema::ConstVal::Int(v)) =
                            self.typed.expr_consts[lo_e.0 as usize]
                        {
                            Some(v)
                        } else {
                            let mut cur = lo_e;
                            loop {
                                match self.ast.expr(cur).kind {
                                    ExprKind::Int(n) => break Some(n as i64),
                                    ExprKind::Paren(inner) | ExprKind::Cast(inner, _, _) => {
                                        cur = inner
                                    }
                                    _ => break None,
                                }
                            }
                        }
                    };
                    let hi_const = {
                        if let Some(crate::sema::ConstVal::Int(v)) =
                            self.typed.expr_consts[hi_e.0 as usize]
                        {
                            Some(v)
                        } else {
                            let mut cur = hi_e;
                            loop {
                                match self.ast.expr(cur).kind {
                                    ExprKind::Int(n) => break Some(n as i64),
                                    ExprKind::Paren(inner) | ExprKind::Cast(inner, _, _) => {
                                        cur = inner
                                    }
                                    _ => break None,
                                }
                            }
                        }
                    };
                    let start_u64 = if let Some(s) = lo_const {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(s.max(0)))
                    } else {
                        let lo_raw = self.lower_expr(lo_e);
                        let lo_ty = self.typed.expr_types[lo_e.0 as usize];
                        self.clamp_nonneg_u64(lo_raw, lo_ty)
                    };
                    let end_u64 = if let Some(e) = hi_const {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(e.max(0)))
                    } else {
                        let end_raw = self.lower_expr(hi_e);
                        let end_ty = self.typed.expr_types[hi_e.0 as usize];
                        self.clamp_nonneg_u64(end_raw, end_ty)
                    };
                    Some((start_u64, end_u64, false, None))
                } else if let TypeKind::Slice { elem, .. } | TypeKind::Vec(elem) = self.tmeta(iter_ty).kind {
                    let sptr = self.lower_expr(iter);
                    let dptr = self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::Load {
                            ptr: sptr,
                            offset: 0,
                        },
                    );
                    let len = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load {
                            ptr: sptr,
                            offset: 8,
                        },
                    );
                    let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                    Some((zero, len, false, Some((dptr, elem))))
                } else {
                    None
                }
            }
        }
    }

    /// Generalized `simd loop` vectorizer for `Table.rows`, `view.rows`, row sub-ranges, `zip(...)`, `0..n` ranges, and slices.
    fn try_lower_simd_loop(
        &mut self,
        sid: StmtId,
        loop_stream: bool,
        simd_width: u8,
        iter: ExprId,
        filter: Option<ExprId>,
        body: IdRange,
    ) -> bool {
        let Some(plan) = self.typed.simd_plan(sid).cloned() else {
            return false;
        };
        let Some(var_lid) = self.typed.stmt_locals[sid.0 as usize] else {
            return false;
        };
        let var_ty = self.typed.locals[var_lid.0 as usize].ty;
        let Some((start_u64, end_u64, is_table_rows, slice_iter)) =
            self.lower_simd_iter_bounds(iter)
        else {
            return false;
        };

        let exit_bb = self.ir.create_block(&[]);
        self.emit_simd_loop_ir(
            &plan,
            var_lid,
            var_ty,
            start_u64,
            end_u64,
            is_table_rows,
            slice_iter,
            if is_table_rows { None } else { Some(end_u64) },
            false,
            loop_stream,
            simd_width,
            filter,
            body,
            &[],
            exit_bb,
        );
        self.ir.begin_block(exit_bb);
        self.cur_bb = exit_bb;
        self.terminated = false;
        true
    }

    /// Statically unrolls `loop field in fields_of(val_or_Type):` (`refl.unroll`).
    fn lower_fields_of_loop(&mut self, plan_idx: u32, filter: Option<ExprId>, body: IdRange) {
        let plan = self.typed.fields_of_plans[plan_idx as usize].clone();
        let target_val = plan.target_expr.map(|e| self.lower_expr(e));
        if plan.iterations.is_empty() {
            return;
        }
        if let Some(tv) = target_val {
            self.fields_of_targets.push((plan_idx, tv));
        }

        // Collect outer `mut` locals assigned across the unrolled body using iter 0's local bindings.
        let mut_mark = self.mutated_buf.len();
        let mut mask = 0u64;
        let saved_probe = self.swap_fields_of_iter(&plan.iterations[0]);
        let _ = self.collect_assigned_locals_mask(body, &mut mask);
        self.restore_fields_of_iter(saved_probe);
        let mut_end = self.finalize_mutated_from_mask(mut_mark, mask, None);

        let tys_mark = self.tys_buf.len();
        for i in mut_mark..mut_end {
            let l = self.mutated_buf[i];
            self.tys_buf
                .push(self.scalar_ty(self.typed.locals[l.0 as usize].ty));
        }
        let exit_bb = self.ir.create_block(&self.tys_buf[tys_mark..]);
        let cleanup_depth = self.cleanups.len();

        for it in &plan.iterations {
            let saved = self.swap_fields_of_iter(it);
            let next_bb = self.ir.create_block(&self.tys_buf[tys_mark..]);
            self.loop_stack.push(LoopCtx {
                header_bb: next_bb,
                exit_bb,
                mut_start: mut_mark,
                mut_end,
                for_step: None,
                cleanup_depth,
            });

            if let Some(flt) = filter {
                let cond = self.lower_expr(flt);
                let body_bb = self.ir.create_block(&[]);
                let vm = self.vals_buf.len();
                for i in mut_mark..mut_end {
                    let l = self.mutated_buf[i];
                    self.vals_buf.push(self.local_vals[l.0 as usize]);
                }
                let else_args = self.ir.push_args(&self.vals_buf[vm..]);
                self.vals_buf.truncate(vm);
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond,
                        then_bb: body_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: next_bb,
                        else_args,
                    },
                );
                self.ir.begin_block(body_bb);
                self.cur_bb = body_bb;
                self.terminated = false;
            }

            let _ = self.lower_block(body, false);
            self.loop_stack.pop();

            if !self.terminated {
                let vm = self.vals_buf.len();
                for i in mut_mark..mut_end {
                    let l = self.mutated_buf[i];
                    self.vals_buf.push(self.local_vals[l.0 as usize]);
                }
                let args = self.ir.push_args(&self.vals_buf[vm..]);
                self.vals_buf.truncate(vm);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: next_bb,
                        args,
                    },
                );
            }

            self.ir.begin_block(next_bb);
            self.cur_bb = next_bb;
            self.terminated = false;
            for (pi, i) in (mut_mark..mut_end).enumerate() {
                let l = self.mutated_buf[i];
                self.local_vals[l.0 as usize] = self.ir.block_param(next_bb, pi);
            }
            self.restore_fields_of_iter(saved);
        }

        // Branch from final iteration's `next_bb` into `exit_bb`.
        let vm = self.vals_buf.len();
        for i in mut_mark..mut_end {
            let l = self.mutated_buf[i];
            self.vals_buf.push(self.local_vals[l.0 as usize]);
        }
        let args = self.ir.push_args(&self.vals_buf[vm..]);
        self.vals_buf.truncate(vm);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: exit_bb,
                args,
            },
        );

        self.ir.begin_block(exit_bb);
        self.cur_bb = exit_bb;
        self.terminated = false;
        for (pi, i) in (mut_mark..mut_end).enumerate() {
            let l = self.mutated_buf[i];
            self.local_vals[l.0 as usize] = self.ir.block_param(exit_bb, pi);
        }

        self.tys_buf.truncate(tys_mark);
        self.mutated_buf.truncate(mut_mark);
        if target_val.is_some() {
            self.fields_of_targets.pop();
        }
    }

    fn swap_fields_of_iter(
        &mut self,
        it: &crate::sema::FieldsOfIter,
    ) -> (
        Vec<crate::sema::FieldsOfExprOverride>,
        Vec<(StmtId, Option<LocalId>)>,
    ) {
        let mut saved_exprs = Vec::with_capacity(it.expr_overrides.len());
        for ov in &it.expr_overrides {
            let i = ov.eid.0 as usize;
            let prev_move = self.typed.expr_moves.get(i).copied().unwrap_or(false);
            saved_exprs.push(crate::sema::FieldsOfExprOverride {
                eid: ov.eid,
                ty: self.typed.expr_types[i],
                local: self.typed.expr_locals[i],
                is_move: prev_move,
                const_val: self.typed.expr_consts[i],
                call: self.typed.call_targets[i],
                field: self.typed.field_targets[i],
            });
            self.typed.expr_types[i] = ov.ty;
            self.typed.expr_locals[i] = ov.local;
            if let Some(m) = self.typed.expr_moves.get_mut(i) {
                *m = ov.is_move;
            }
            self.typed.expr_consts[i] = ov.const_val;
            self.typed.call_targets[i] = ov.call;
            self.typed.field_targets[i] = ov.field;
        }
        let mut saved_stmts = Vec::with_capacity(it.stmt_overrides.len());
        for &(sid, loc) in &it.stmt_overrides {
            let i = sid.0 as usize;
            saved_stmts.push((sid, self.typed.stmt_locals[i]));
            self.typed.stmt_locals[i] = loc;
        }
        (saved_exprs, saved_stmts)
    }

    fn restore_fields_of_iter(
        &mut self,
        saved: (
            Vec<crate::sema::FieldsOfExprOverride>,
            Vec<(StmtId, Option<LocalId>)>,
        ),
    ) {
        let (saved_exprs, saved_stmts) = saved;
        for ov in saved_exprs {
            let i = ov.eid.0 as usize;
            self.typed.expr_types[i] = ov.ty;
            self.typed.expr_locals[i] = ov.local;
            if let Some(m) = self.typed.expr_moves.get_mut(i) {
                *m = ov.is_move;
            }
            self.typed.expr_consts[i] = ov.const_val;
            self.typed.call_targets[i] = ov.call;
            self.typed.field_targets[i] = ov.field;
        }
        for (sid, loc) in saved_stmts {
            self.typed.stmt_locals[sid.0 as usize] = loc;
        }
    }

    fn lower_loop_for(&mut self, sid: StmtId, iter: ExprId, filter: Option<ExprId>, body: IdRange) {
        let var_lid = self.typed.stmt_locals[sid.0 as usize].expect("loop var");
        let var_ty = self.typed.locals[var_lid.0 as usize].ty;
        let iter_ty = self.typed.expr_types[iter.0 as usize];
        let (is_wildcard_var, extra_var_count) = match self.ast.stmt(sid).kind {
            StmtKind::LoopFor {
                var, extra_vars, ..
            } => (
                extra_vars.len == 0 && self.interner.resolve_sym(var) == "_",
                extra_vars.len as usize,
            ),
            _ => (false, 0),
        };

        // Fast path: bottom-tested countdown loop for `loop _ in 0..n:` (with optional `@nonzero`).
        if is_wildcard_var && filter.is_none() {
            if let ExprKind::Binary(BinOp::Range, lo, hi) = self.ast.expr(iter).kind {
                let mut cur_lo = lo;
                loop {
                    match self.ast.expr(cur_lo).kind {
                        ExprKind::Paren(inner) | ExprKind::Cast(inner, ..) => cur_lo = inner,
                        _ => break,
                    }
                }
                let lo_is_zero = matches!(self.ast.expr(cur_lo).kind, ExprKind::Int(0));
                if lo_is_zero {
                    let mut_mark = self.mutated_buf.len();
                    let mut mask = 0u64;
                    let has_bc = self.collect_assigned_locals_mask(body, &mut mask);
                    let mut_end = self.finalize_mutated_from_mask(mut_mark, mask, None);
                    if !has_bc {
                        let hi_v = self.lower_expr(hi);
                        let hi_v = self.coerce_value(hi_v, var_ty);
                        let cnt_ir = self.scalar_ty(var_ty);
                        let tys_mark = self.tys_buf.len();
                        self.tys_buf.push(cnt_ir);
                        for i in mut_mark..mut_end {
                            let l = self.mutated_buf[i];
                            self.tys_buf.push(self.scalar_ty(self.typed.locals[l.0 as usize].ty));
                        }
                        let body_bb = self.ir.create_block(&self.tys_buf[tys_mark..]);
                        let exit_bb = self.ir.create_block(&self.tys_buf[tys_mark + 1..]);
                        self.tys_buf.truncate(tys_mark);

                        let vm = self.vals_buf.len();
                        self.vals_buf.push(hi_v);
                        for i in mut_mark..mut_end {
                            let l = self.mutated_buf[i];
                            self.vals_buf.push(self.local_vals[l.0 as usize]);
                        }
                        let init_args = self.ir.push_args(&self.vals_buf[vm..]);
                        let exit_init_args = self.ir.push_args(&self.vals_buf[vm + 1..]);
                        self.vals_buf.truncate(vm);

                        if self.typed.is_expr_nonzero(hi) {
                            self.ir.set_term(self.cur_bb, Term::Br { target: body_bb, args: init_args });
                        } else {
                            let zero = self.ir.push_inst(self.cur_bb, cnt_ir, Op::ConstInt(0));
                            let cmp_op = if var_ty.is_unsigned_int() {
                                Op::ICmp(ICmpCond::Ne, hi_v, zero)
                            } else {
                                Op::ICmp(ICmpCond::Sgt, hi_v, zero)
                            };
                            let cond = self.ir.push_inst(self.cur_bb, IrType::I8, cmp_op);
                            self.ir.set_term(
                                self.cur_bb,
                                Term::BrIf {
                                    cond,
                                    then_bb: body_bb,
                                    then_args: init_args,
                                    else_bb: exit_bb,
                                    else_args: exit_init_args,
                                },
                            );
                        }

                        self.cur_bb = body_bb;
                        self.terminated = false;
                        self.ir.begin_block(body_bb);
                        let rem = self.ir.block_param(body_bb, 0);
                        for (idx, i) in (mut_mark..mut_end).enumerate() {
                            let l = self.mutated_buf[i];
                            self.local_vals[l.0 as usize] = self.ir.block_param(body_bb, idx + 1);
                        }
                        self.lower_block(body, false);
                        if !self.terminated {
                            let one = self.ir.push_inst(self.cur_bb, cnt_ir, Op::ConstInt(1));
                            let next_rem = self.ir.push_inst(self.cur_bb, cnt_ir, Op::Sub(rem, one));
                            let zero = self.ir.push_inst(self.cur_bb, cnt_ir, Op::ConstInt(0));
                            let cond = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ne, next_rem, zero));
                            let vm = self.vals_buf.len();
                            self.vals_buf.push(next_rem);
                            for i in mut_mark..mut_end {
                                let l = self.mutated_buf[i];
                                self.vals_buf.push(self.local_vals[l.0 as usize]);
                            }
                            let back_args = self.ir.push_args(&self.vals_buf[vm..]);
                            let done_args = self.ir.push_args(&self.vals_buf[vm + 1..]);
                            self.vals_buf.truncate(vm);
                            self.ir.set_term(
                                self.cur_bb,
                                Term::BrIf {
                                    cond,
                                    then_bb: body_bb,
                                    then_args: back_args,
                                    else_bb: exit_bb,
                                    else_args: done_args,
                                },
                            );
                        }
                        self.cur_bb = exit_bb;
                        self.terminated = false;
                        self.ir.begin_block(exit_bb);
                        for (idx, i) in (mut_mark..mut_end).enumerate() {
                            let l = self.mutated_buf[i];
                            self.local_vals[l.0 as usize] = self.ir.block_param(exit_bb, idx);
                        }
                        self.mutated_buf.truncate(mut_mark);
                        return;
                    }
                    self.mutated_buf.truncate(mut_mark);
                }
            }
        }

        let mut slice_ptr_opt: Option<(TypeId, i64)> = None;
        let mut str_lines_opt: Option<(ValueId, ValueId, ValueId)> = None;
        let mut str_chars_opt: Option<(ValueId, ValueId, ValueId)> = None;
        let mut col_mask_opt: Option<LoweredColMask> = None;
        let mut mask_indices = false;
        let (idx_ty, idx_ir, start_v, end_v) =
            if let TypeKind::ColMask { is_view, .. } = self.tmeta(iter_ty).kind {
                let Some(root_expr) = self.find_col_mask_root(iter) else {
                    return;
                };
                let root_ptr = self.lower_expr(root_expr);
                let cnt32 = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I32,
                    Op::Load { ptr: root_ptr, offset: 0 },
                );
                let cnt64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(cnt32));
                let plan = self.prepare_col_mask(iter, root_ptr, is_view);
                let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                col_mask_opt = Some(plan);
                (TypeId::U64, IrType::I64, zero, cnt64)
            } else if let ResolvedField::MaskIndices { recv, .. } = self.typed.field_targets[iter.0 as usize] {
                let init_bits = self.lower_expr(recv);
                let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                mask_indices = true;
                (TypeId::U64, IrType::I64, init_bits, zero)
            } else if let ResolvedField::StrLines(recv) = self.typed.field_targets[iter.0 as usize] {
                let sptr = self.lower_expr(recv);
                let data_ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: sptr, offset: 0 });
                let total_len = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: sptr, offset: 8 });
                let line_slot = self.ir.new_slot(16, 8);
                let line_ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(line_slot));
                let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                str_lines_opt = Some((data_ptr, total_len, line_ptr));
                (TypeId::U64, IrType::I64, zero, total_len)
            } else if let ResolvedField::StrChars(recv) = self.typed.field_targets[iter.0 as usize] {
                let sptr = self.lower_expr(recv);
                let data_ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: sptr, offset: 0 });
                let total_len = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: sptr, offset: 8 });
                let cp_slot = self.ir.new_slot(4, 4);
                let cp_ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(cp_slot));
                let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                str_chars_opt = Some((data_ptr, total_len, cp_ptr));
                (TypeId::U64, IrType::I64, zero, total_len)
            } else if let ExprKind::Binary(BinOp::Range, lo, hi) = self.ast.expr(iter).kind {
                let lv = self.lower_expr(lo);
                let lv = self.coerce_value(lv, var_ty);
                let rv = self.lower_expr(hi);
                let rv = self.coerce_value(rv, var_ty);
                (var_ty, self.scalar_ty(var_ty), lv, rv)
            } else if matches!(
                self.typed.field_targets[iter.0 as usize],
                ResolvedField::TableRows | ResolvedField::TableRowSlice | ResolvedField::ZipIter
            ) {
                if let Some((s64, e64, _, _)) = self.lower_simd_iter_bounds(iter) {
                    let s32 = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Trunc(s64));
                    let e32 = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Trunc(e64));
                    (TypeId::U32, IrType::I32, s32, e32)
                } else {
                    return;
                }
            } else if let TypeKind::Slice { elem, .. } | TypeKind::Vec(elem) = self.tmeta(iter_ty).kind {
                let sptr = self.lower_expr(iter);
                let dptr = self.ir.push_inst(
                    self.cur_bb,
                    IrType::Ptr,
                    Op::Load { ptr: sptr, offset: 0 },
                );
                let len = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    Op::Load { ptr: sptr, offset: 8 },
                );
                let esz = self.tmeta(elem).size.max(1) as i64;
                let byte_len = if esz == 1 {
                    len
                } else if (esz as u64).is_power_of_two() {
                    let sh = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz.trailing_zeros() as i64));
                    self.ir.push_inst(self.cur_bb, IrType::I64, Op::Shl(len, sh))
                } else {
                    let eszv = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                    self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(len, eszv))
                };
                let end_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(dptr, byte_len));
                slice_ptr_opt = Some((elem, esz));
                (TypeId::U64, IrType::Ptr, dptr, end_ptr)
            } else if let TypeKind::Array { elem, len } = self.tmeta(iter_ty).kind {
                let aptr = self.lower_expr(iter);
                let esz = self.tmeta(elem).size.max(1) as i64;
                let byte_len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt((len as i64) * esz));
                let end_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(aptr, byte_len));
                slice_ptr_opt = Some((elem, esz));
                (TypeId::U64, IrType::Ptr, aptr, end_ptr)
            } else {
                return;
            };

        let mut_mark = self.mutated_buf.len();
        let mut mask = 0u64;
        let has_bc = self.collect_assigned_locals_mask(body, &mut mask);
        let mut_end = self.finalize_mutated_from_mask(mut_mark, mask, None);

        let tys_mark = self.tys_buf.len();
        self.tys_buf.push(idx_ir);
        for i in mut_mark..mut_end {
            let l = self.mutated_buf[i];
            self.tys_buf
                .push(self.scalar_ty(self.typed.locals[l.0 as usize].ty));
        }

        let header_bb = self.ir.create_block(&self.tys_buf[tys_mark..]);
        let body_bb = self.ir.create_block(&[]);
        let exit_bb = self.ir.create_block(&self.tys_buf[tys_mark + 1..]);
        self.tys_buf.truncate(tys_mark);

        let vm = self.vals_buf.len();
        self.vals_buf.push(start_v);
        for i in mut_mark..mut_end {
            let l = self.mutated_buf[i];
            self.vals_buf.push(self.local_vals[l.0 as usize]);
        }
        let init_args = self.ir.push_args(&self.vals_buf[vm..]);
        self.vals_buf.truncate(vm);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: header_bb,
                args: init_args,
            },
        );

        self.cur_bb = header_bb;
        self.terminated = false;
        self.ir.begin_block(header_bb);
        let cur_idx = self.ir.block_param(header_bb, 0);
        if slice_ptr_opt.is_none() && str_lines_opt.is_none() && !mask_indices {
            self.local_vals[var_lid.0 as usize] = cur_idx;
        }
        for (idx, i) in (mut_mark..mut_end).enumerate() {
            let l = self.mutated_buf[i];
            self.local_vals[l.0 as usize] = self.ir.block_param(header_bb, idx + 1);
        }
        let cond_op = if mask_indices {
            Op::ICmp(ICmpCond::Ne, cur_idx, end_v)
        } else if idx_ty.is_unsigned_int() {
            Op::ICmp(ICmpCond::Ult, cur_idx, end_v)
        } else {
            Op::ICmp(ICmpCond::Slt, cur_idx, end_v)
        };
        let cv = self.ir.push_inst(self.cur_bb, IrType::I8, cond_op);
        let vm = self.vals_buf.len();
        for i in mut_mark..mut_end {
            let l = self.mutated_buf[i];
            self.vals_buf.push(self.local_vals[l.0 as usize]);
        }
        let exit_args = self.ir.push_args(&self.vals_buf[vm..]);
        self.vals_buf.truncate(vm);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: cv,
                then_bb: body_bb,
                then_args: ArgRange::EMPTY,
                else_bb: exit_bb,
                else_args: exit_args,
            },
        );

        self.cur_bb = body_bb;
        self.terminated = false;
        self.ir.begin_block(body_bb);
        let next_idx = if let Some((data_ptr, total_len, line_ptr)) = str_lines_opt {
            let call_args = self
                .ir
                .push_args(&[data_ptr, total_len, cur_idx, line_ptr]);
            let next_pos = self.ir.push_inst(
                self.cur_bb,
                IrType::I64,
                Op::CallRuntime {
                    func: RuntimeFn::StrNextLine,
                    args: call_args,
                },
            );
            self.local_vals[var_lid.0 as usize] = line_ptr;
            next_pos
        } else if let Some((data_ptr, total_len, cp_ptr)) = str_chars_opt {
            let call_args = self
                .ir
                .push_args(&[data_ptr, total_len, cur_idx, cp_ptr]);
            let next_pos = self.ir.push_inst(
                self.cur_bb,
                IrType::I64,
                Op::CallRuntime {
                    func: RuntimeFn::StrNextChar,
                    args: call_args,
                },
            );
            let cp_val = self
                .ir
                .push_inst(self.cur_bb, IrType::I32, Op::Load { ptr: cp_ptr, offset: 0 });
            self.local_vals[var_lid.0 as usize] = cp_val;
            next_pos
        } else {
            if let Some((elem_ty, esz)) = slice_ptr_opt {
                if extra_var_count > 0
                    && let TypeKind::Tuple(elems) = self.tmeta(elem_ty).kind.clone()
                {
                    let mut offset = 0u32;
                    for (ti, &et) in elems.iter().enumerate() {
                        let (e_align, e_size) = {
                            let m = self.tmeta(et);
                            (m.align, m.size)
                        };
                        offset = (offset + e_align - 1) & !(e_align - 1);
                        let val = if self.typed.is_scalar_ir(self.index, et) {
                            self.ir.push_inst(
                                self.cur_bb,
                                self.scalar_ty(et),
                                Op::Load {
                                    ptr: cur_idx,
                                    offset: offset as i32,
                                },
                            )
                        } else if offset == 0 {
                            cur_idx
                        } else {
                            let off_v = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I64,
                                Op::ConstInt(offset as i64),
                            );
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(cur_idx, off_v))
                        };
                        self.local_vals[var_lid.0 as usize + ti] = val;
                        offset += e_size;
                    }
                } else {
                    let ev = if self.typed.is_scalar_ir(self.index, elem_ty) {
                        self.ir.push_inst(
                            self.cur_bb,
                            self.scalar_ty(elem_ty),
                            Op::Load {
                                ptr: cur_idx,
                                offset: 0,
                            },
                        )
                    } else {
                        cur_idx
                    };
                    self.local_vals[var_lid.0 as usize] = ev;
                }
                let step = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(cur_idx, step))
            } else if mask_indices {
                let lane = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Ctz(cur_idx));
                self.local_vals[var_lid.0 as usize] = lane;
                let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                let m1 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Sub(cur_idx, one));
                self.ir.push_inst(self.cur_bb, IrType::I64, Op::And(cur_idx, m1))
            } else {
                let one = self.ir.push_inst(self.cur_bb, idx_ir, Op::ConstInt(1));
                self.ir.push_inst(self.cur_bb, idx_ir, Op::Add(cur_idx, one))
            }
        };

        if let Some(ref plan) = col_mask_opt {
            let matched = self.eval_col_mask_scalar(plan, cur_idx);
            let run_bb = self.ir.create_block(&[]);
            let vm = self.vals_buf.len();
            self.vals_buf.push(next_idx);
            for i in mut_mark..mut_end {
                let l = self.mutated_buf[i];
                self.vals_buf.push(self.local_vals[l.0 as usize]);
            }
            let skip_args = self.ir.push_args(&self.vals_buf[vm..]);
            self.vals_buf.truncate(vm);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: matched,
                    then_bb: run_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb: header_bb,
                    else_args: skip_args,
                },
            );
            self.cur_bb = run_bb;
            self.ir.begin_block(run_bb);
        }

        if let Some(flt) = filter {
            let fv = self.lower_expr(flt);
            let run_bb = self.ir.create_block(&[]);
            let vm = self.vals_buf.len();
            self.vals_buf.push(next_idx);
            for i in mut_mark..mut_end {
                let l = self.mutated_buf[i];
                self.vals_buf.push(self.local_vals[l.0 as usize]);
            }
            let skip_args = self.ir.push_args(&self.vals_buf[vm..]);
            self.vals_buf.truncate(vm);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: fv,
                    then_bb: run_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb: header_bb,
                    else_args: skip_args,
                },
            );
            self.cur_bb = run_bb;
            self.ir.begin_block(run_bb);
        }

        if has_bc {
            self.loop_stack.push(LoopCtx {
                header_bb,
                exit_bb,
                mut_start: mut_mark,
                mut_end,
                for_step: Some(next_idx),
                cleanup_depth: self.cleanups.len(),
            });
        }
        self.lower_block(body, false);
        if !self.terminated {
            let vm = self.vals_buf.len();
            self.vals_buf.push(next_idx);
            for i in mut_mark..mut_end {
                let l = self.mutated_buf[i];
                self.vals_buf.push(self.local_vals[l.0 as usize]);
            }
            let back_args = self.ir.push_args(&self.vals_buf[vm..]);
            self.vals_buf.truncate(vm);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: header_bb,
                    args: back_args,
                },
            );
        }
        if has_bc {
            self.loop_stack.pop();
        }

        self.cur_bb = exit_bb;
        self.terminated = false;
        self.ir.begin_block(exit_bb);
        for (idx, i) in (mut_mark..mut_end).enumerate() {
            let l = self.mutated_buf[i];
            self.local_vals[l.0 as usize] = self.ir.block_param(exit_bb, idx);
        }
        self.mutated_buf.truncate(mut_mark);
    }

    #[inline]
    fn is_cursor_local(&self, lid: LocalId) -> bool {
        matches!(
            self.tmeta(self.typed.locals[lid.0 as usize].ty).kind,
            TypeKind::Cursor { .. }
        )
    }

    fn lower_loop(&mut self, cond: Option<ExprId>, body: IdRange) {
        let mut_mark = self.mutated_buf.len();
        let mut mask = 0u64;
        let has_break_or_cont = self.collect_assigned_locals_mask(body, &mut mask);
        let mut_end = self.finalize_mutated_from_mask(mut_mark, mask, None);

        let tys_mark = self.tys_buf.len();
        for i in mut_mark..mut_end {
            let lid = self.mutated_buf[i];
            if self.is_cursor_local(lid) {
                self.tys_buf.push(IrType::Ptr);
                self.tys_buf.push(IrType::I64);
            } else {
                self.tys_buf
                    .push(self.scalar_ty(self.typed.locals[lid.0 as usize].ty));
            }
        }

        let header_bb = self.ir.create_block(&self.tys_buf[tys_mark..]);
        let body_bb = self.ir.create_block(&[]);
        let exit_bb = self.ir.create_block(&self.tys_buf[tys_mark..]);
        self.tys_buf.truncate(tys_mark);

        let vals_mark = self.vals_buf.len();
        for i in mut_mark..mut_end {
            let lid = self.mutated_buf[i];
            self.vals_buf.push(self.local_vals[lid.0 as usize]);
            if self.is_cursor_local(lid) {
                self.vals_buf.push(self.cursor_rems[lid.0 as usize]);
            }
        }
        let init_args = self.ir.push_args(&self.vals_buf[vals_mark..]);
        self.vals_buf.truncate(vals_mark);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: header_bb,
                args: init_args,
            },
        );

        self.cur_bb = header_bb;
        self.terminated = false;
        self.ir.begin_block(header_bb);
        {
            let mut pidx = 0usize;
            for i in mut_mark..mut_end {
                let lid = self.mutated_buf[i];
                self.local_vals[lid.0 as usize] = self.ir.block_param(header_bb, pidx);
                pidx += 1;
                if self.is_cursor_local(lid) {
                    self.cursor_rems[lid.0 as usize] = self.ir.block_param(header_bb, pidx);
                    pidx += 1;
                }
            }
        }

        let cond_cleanup_depth = self.cleanups.len();
        if let Some(cond_expr) = cond {
            let cv = self.lower_expr(cond_expr);
            let vm = self.vals_buf.len();
            for i in mut_mark..mut_end {
                let lid = self.mutated_buf[i];
                self.vals_buf.push(self.local_vals[lid.0 as usize]);
                if self.is_cursor_local(lid) {
                    self.vals_buf.push(self.cursor_rems[lid.0 as usize]);
                }
            }
            let exit_args = self.ir.push_args(&self.vals_buf[vm..]);
            self.vals_buf.truncate(vm);
            if self.cleanups.len() > cond_cleanup_depth {
                let cond_false_bb = self.ir.create_block(&[]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: cv,
                        then_bb: body_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: cond_false_bb,
                        else_args: ArgRange::EMPTY,
                    },
                );
                self.cur_bb = cond_false_bb;
                self.terminated = false;
                self.ir.begin_block(cond_false_bb);
                self.emit_cleanups_to(cond_cleanup_depth);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: exit_bb,
                        args: exit_args,
                    },
                );
            } else {
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: cv,
                        then_bb: body_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: exit_bb,
                        else_args: exit_args,
                    },
                );
            }
        } else {
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: body_bb,
                    args: ArgRange::EMPTY,
                },
            );
        }

        if has_break_or_cont {
            self.loop_stack.push(LoopCtx {
                header_bb,
                exit_bb,
                mut_start: mut_mark,
                mut_end,
                for_step: None,
                cleanup_depth: cond_cleanup_depth,
            });
        }
        self.cur_bb = body_bb;
        self.terminated = false;
        self.ir.begin_block(body_bb);
        self.lower_block(body, false);
        if !self.terminated {
            if self.cleanups.len() > cond_cleanup_depth {
                self.emit_cleanups_to(cond_cleanup_depth);
            }
            let vm = self.vals_buf.len();
            for i in mut_mark..mut_end {
                let lid = self.mutated_buf[i];
                self.vals_buf.push(self.local_vals[lid.0 as usize]);
                if self.is_cursor_local(lid) {
                    self.vals_buf.push(self.cursor_rems[lid.0 as usize]);
                }
            }
            let back_args = self.ir.push_args(&self.vals_buf[vm..]);
            self.vals_buf.truncate(vm);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: header_bb,
                    args: back_args,
                },
            );
        }
        if has_break_or_cont {
            self.loop_stack.pop();
        }
        self.cleanups.truncate(cond_cleanup_depth);

        self.cur_bb = exit_bb;
        self.terminated = false;
        self.ir.begin_block(exit_bb);
        {
            let mut pidx = 0usize;
            for i in mut_mark..mut_end {
                let lid = self.mutated_buf[i];
                self.local_vals[lid.0 as usize] = self.ir.block_param(exit_bb, pidx);
                pidx += 1;
                if self.is_cursor_local(lid) {
                    self.cursor_rems[lid.0 as usize] = self.ir.block_param(exit_bb, pidx);
                    pidx += 1;
                }
            }
        }
        self.mutated_buf.truncate(mut_mark);
    }

    fn const_val_is_zero(&self, cv: ConstVal) -> bool {
        match cv {
            ConstVal::Int(0) | ConstVal::Bool(false) => true,
            ConstVal::Float(f) => f.to_bits() == 0,
            ConstVal::Str(sp) => sp.start == sp.end,
            ConstVal::Aggregate(idx) => self.index.const_aggregates[idx as usize]
                .iter()
                .all(|&v| self.const_val_is_zero(v)),
            _ => false,
        }
    }

    fn type_default_is_zero(&self, ty: TypeId) -> bool {
        let TypeKind::Struct(sm) = &self.index.type_meta(ty).kind else {
            return true;
        };
        for f in &sm.fields {
            let zero = match f.default_val {
                Some(dv) => self.const_val_is_zero(dv),
                None => self.type_default_is_zero(f.ty),
            };
            if !zero {
                return false;
            }
        }
        true
    }

    fn emit_nested_struct_defaults(
        &mut self,
        base_ptr: ValueId,
        base_off: u32,
        cur_ty: TypeId,
    ) {
        let TypeKind::Struct(sm) = &self.index.type_meta(cur_ty).kind else {
            return;
        };
        for nf in &sm.fields {
            let off = base_off + nf.offset;
            if let Some(dv) = nf.default_val {
                if self.const_val_is_zero(dv) {
                    continue;
                }
                if self.index.is_scalar_ir(nf.ty) {
                    let val = self.emit_const_val(dv, nf.ty);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: base_ptr,
                            offset: off as i32,
                            val,
                        },
                    );
                } else {
                    let dst_p = if off == 0 {
                        base_ptr
                    } else {
                        let off_v = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::ConstInt(off as i64),
                        );
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, off_v))
                    };
                    self.emit_const_val_into(dv, nf.ty, Some(dst_p));
                }
            } else if matches!(self.index.type_meta(nf.ty).kind, TypeKind::Struct(_)) {
                self.emit_nested_struct_defaults(base_ptr, off, nf.ty);
            }
        }
    }

    fn try_pack_const_bytes(&self, cv: ConstVal, ty: TypeId, buf: &mut [u8]) -> bool {
        let eff_ty = self.index.peel_distinct(ty);
        match cv {
            ConstVal::Str(sp) => sp.start == sp.end,
            ConstVal::Bool(b) => {
                if !buf.is_empty() {
                    buf[0] = b as u8;
                }
                true
            }
            ConstVal::Int(v) => {
                if eff_ty == TypeId::F32 {
                    let b = (v as f32).to_bits().to_le_bytes();
                    buf[..4].copy_from_slice(&b);
                } else if eff_ty == TypeId::F64 {
                    let b = (v as f64).to_bits().to_le_bytes();
                    buf[..8].copy_from_slice(&b);
                } else {
                    let sz = self.index.type_meta(eff_ty).size as usize;
                    let b = v.to_le_bytes();
                    buf[..sz.min(8)].copy_from_slice(&b[..sz.min(8)]);
                }
                true
            }
            ConstVal::Float(f) => {
                if eff_ty == TypeId::F32 {
                    let b = (f as f32).to_bits().to_le_bytes();
                    buf[..4].copy_from_slice(&b);
                } else {
                    let b = f.to_bits().to_le_bytes();
                    buf[..8].copy_from_slice(&b);
                }
                true
            }
            ConstVal::Aggregate(idx) => {
                let vals = &self.index.const_aggregates[idx as usize];
                match &self.index.type_meta(eff_ty).kind {
                    TypeKind::Struct(sm) => {
                        for (f, &fv) in sm.fields.iter().zip(vals.iter()) {
                            let off = f.offset as usize;
                            let fsz = self.index.type_meta(f.ty).size as usize;
                            if !self.try_pack_const_bytes(fv, f.ty, &mut buf[off..off + fsz]) {
                                return false;
                            }
                        }
                        true
                    }
                    TypeKind::Array { elem, .. } => {
                        let esz = self.index.type_meta(*elem).size as usize;
                        for (i, &ev) in vals.iter().enumerate() {
                            let off = i * esz;
                            if !self.try_pack_const_bytes(ev, *elem, &mut buf[off..off + esz]) {
                                return false;
                            }
                        }
                        true
                    }
                    _ => false,
                }
            }
        }
    }

    fn emit_const_val(&mut self, cv: ConstVal, ty: TypeId) -> ValueId {
        self.emit_const_val_into(cv, ty, None)
    }

    fn emit_const_val_into(
        &mut self,
        cv: ConstVal,
        ty: TypeId,
        dest_ptr: Option<ValueId>,
    ) -> ValueId {
        match cv {
            ConstVal::Str(sp) => {
                let sptr = dest_ptr.unwrap_or_else(|| {
                    let slot = self.ir.new_slot(16, 8);
                    self.ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                });
                let (dptr, lval) = if sp.start == sp.end {
                    let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                    (zero, zero)
                } else {
                    let raw = &self.full_src[sp.start as usize..sp.end as usize];
                    let unescaped = unescape_string_literal(raw);
                    let len = unescaped.len() as i64;
                    let data_id = DataId(self.rodata.len() as u32);
                    self.rodata.push(unescaped.into_bytes());
                    let dp = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(data_id));
                    let lv = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(len));
                    (dp, lv)
                };
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sptr,
                        offset: 0,
                        val: dptr,
                    },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sptr,
                        offset: 8,
                        val: lval,
                    },
                );
                return sptr;
            }
            ConstVal::Aggregate(agg_idx) => {
                let eff_ty = self.index.peel_distinct(ty);
                let meta = self.index.type_meta(eff_ty);
                let sz = meta.size;
                let al = meta.align;
                let ptr = match dest_ptr {
                    Some(p) => p,
                    None => {
                        let slot = self.ir.new_slot(sz.max(1), al);
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                    }
                };
                if self.const_val_is_zero(cv) {
                    if sz > 0 {
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::MemZero { dst: ptr, size: sz },
                        );
                    }
                    return ptr;
                }
                if sz > 0 && sz <= 1024 {
                    let mut packed = [0u8; 1024];
                    let bytes = &mut packed[..sz as usize];
                    if self.try_pack_const_bytes(cv, eff_ty, bytes) {
                        let mut data_id = DataId(u32::MAX);
                        for (ri, existing) in self.rodata.iter().enumerate() {
                            if existing.as_slice() == bytes {
                                data_id = DataId(ri as u32);
                                break;
                            }
                        }
                        if data_id.0 == u32::MAX {
                            data_id = DataId(self.rodata.len() as u32);
                            self.rodata.push(bytes.to_vec());
                        }
                        let dptr =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(data_id));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Memcpy {
                                dst: ptr,
                                src: dptr,
                                size: sz,
                            },
                        );
                        return ptr;
                    }
                }
                if let TypeKind::Array { elem, len } = self.index.type_meta(eff_ty).kind {
                    let agg = &self.index.const_aggregates[agg_idx as usize];
                    let mut uniform = agg.len() > 4;
                    if uniform {
                        let first = agg[0];
                        for &v in &agg[1..] {
                            if v != first {
                                uniform = false;
                                break;
                            }
                        }
                    }
                    if uniform {
                        let first = agg[0];
                        let elem_sz = self.index.type_meta(elem).size;
                        let elem_scalar = self.index.is_scalar_ir(elem);
                        let elem_v = self.emit_const_val(first, elem);
                        let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                        let end_v =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(len as i64));
                        let hdr_bb = self.ir.create_block(&[IrType::I64]);
                        let body_bb = self.ir.create_block(&[]);
                        let exit_bb = self.ir.create_block(&[]);
                        let init_args = self.ir.push_args(&[zero]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: hdr_bb,
                                args: init_args,
                            },
                        );
                        self.cur_bb = hdr_bb;
                        self.ir.begin_block(hdr_bb);
                        let idx = self.ir.block_param(hdr_bb, 0);
                        let cond = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ult, idx, end_v),
                        );
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond,
                                then_bb: body_bb,
                                then_args: ArgRange::EMPTY,
                                else_bb: exit_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = body_bb;
                        self.ir.begin_block(body_bb);
                        let esz_v = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::ConstInt(elem_sz as i64),
                        );
                        let off_v =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I64, Op::Mul(idx, esz_v));
                        let dst_p =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v));
                        if elem_scalar {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: dst_p,
                                    offset: 0,
                                    val: elem_v,
                                },
                            );
                        } else {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Memcpy {
                                    dst: dst_p,
                                    src: elem_v,
                                    size: elem_sz,
                                },
                            );
                        }
                        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                        let next_i = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Add(idx, one));
                        let next_args = self.ir.push_args(&[next_i]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: hdr_bb,
                                args: next_args,
                            },
                        );
                        self.cur_bb = exit_bb;
                        self.ir.begin_block(exit_bb);
                        return ptr;
                    }
                }
                let pre_zeroed = sz >= 32;
                if pre_zeroed {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::MemZero { dst: ptr, size: sz },
                    );
                }
                let agg_len = self.index.const_aggregates[agg_idx as usize].len();
                match &self.index.type_meta(eff_ty).kind {
                    TypeKind::Struct(sm) => {
                        let n = sm.fields.len().min(agg_len);
                        for i in 0..n {
                            let fv = self.index.const_aggregates[agg_idx as usize][i];
                            if pre_zeroed && self.const_val_is_zero(fv) {
                                continue;
                            }
                            let (f_ty, f_off) = match &self.index.type_meta(eff_ty).kind {
                                TypeKind::Struct(sm) => (sm.fields[i].ty, sm.fields[i].offset),
                                _ => unreachable!(),
                            };
                            if self.index.is_scalar_ir(f_ty) {
                                let v = self.emit_const_val(fv, f_ty);
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store {
                                        ptr,
                                        offset: f_off as i32,
                                        val: v,
                                    },
                                );
                            } else {
                                let dst = if f_off == 0 {
                                    ptr
                                } else {
                                    let off_v = self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Ptr,
                                        Op::ConstInt(f_off as i64),
                                    );
                                    self.ir
                                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v))
                                };
                                self.emit_const_val_into(fv, f_ty, Some(dst));
                            }
                        }
                    }
                    TypeKind::Array { elem, .. } => {
                        let elem = *elem;
                        let elem_sz = self.index.type_meta(elem).size;
                        let is_scalar = self.index.is_scalar_ir(elem);
                        for i in 0..agg_len {
                            let ev = self.index.const_aggregates[agg_idx as usize][i];
                            if pre_zeroed && self.const_val_is_zero(ev) {
                                continue;
                            }
                            let off = (i as u32) * elem_sz;
                            if is_scalar {
                                let v = self.emit_const_val(ev, elem);
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store {
                                        ptr,
                                        offset: off as i32,
                                        val: v,
                                    },
                                );
                            } else {
                                let dst = if off == 0 {
                                    ptr
                                } else {
                                    let off_v = self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Ptr,
                                        Op::ConstInt(off as i64),
                                    );
                                    self.ir
                                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v))
                                };
                                self.emit_const_val_into(ev, elem, Some(dst));
                            }
                        }
                    }
                    _ => {}
                }
                return ptr;
            }
            _ => {}
        }
        let eff_ty_opt = self.index.peel_distinct(ty);
        if matches!(self.index.type_meta(eff_ty_opt).kind, TypeKind::Option(_)) {
            let m = self.index.type_meta(eff_ty_opt);
            let ptr = dest_ptr.unwrap_or_else(|| {
                let slot = self.ir.new_slot(m.size.max(1), m.align);
                self.ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
            });
            if m.size > 0 {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::MemZero {
                        dst: ptr,
                        size: m.size,
                    },
                );
            }
            return ptr;
        }
        if ty == TypeId::STR {
            let slot = self.ir.new_slot(16, 8);
            let p = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: p,
                    offset: 0,
                    val: zero,
                },
            );
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: p,
                    offset: 8,
                    val: zero,
                },
            );
            return p;
        }
        let ir_ty = self.scalar_ty(ty);
        match cv {
            ConstVal::Int(n) => self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(n)),
            ConstVal::Float(f) => {
                let bits = if ir_ty == IrType::F64 {
                    f.to_bits()
                } else {
                    (f as f32).to_bits() as u64
                };
                self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstFloat(bits))
            }
            ConstVal::Bool(b) => self
                .ir
                .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(b as i64)),
            ConstVal::Str(_) | ConstVal::Aggregate(_) => unreachable!(),
        }
    }

    fn lower_expr(&mut self, eid: ExprId) -> ValueId {
        let dest = self.pending_dest.take();
        let expr = self.ast.expr(eid);
        self.ir.cur_span = expr.span;
        let ty = self.typed.expr_types[eid.0 as usize];
        let ir_ty = self.scalar_ty(ty);

        // Top-level function reference in expression position (`types.fnptr.repr`).
        if let Some(fid) = self.typed.expr_fn_refs[eid.0 as usize] {
            return self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::FnAddr(fid.0));
        }

        // Compile-time evaluated `const` identifier!
        if let Some(cv) = self.typed.expr_consts[eid.0 as usize] {
            let dp = match dest {
                Some((dp, dt)) if dt == ty => Some(dp),
                _ => None,
            };
            return self.emit_const_val_into(cv, ty, dp);
        }

        match &expr.kind {
            ExprKind::Int(v) => {
                if ty.is_float() {
                    let bits = if ty == TypeId::F64 {
                        (*v as f64).to_bits()
                    } else {
                        (*v as f32).to_bits() as u64
                    };
                    self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstFloat(bits))
                } else {
                    self.ir
                        .push_inst(self.cur_bb, ir_ty, Op::ConstInt(*v as i64))
                }
            }
            ExprKind::Float(v) => {
                let bits = if ty == TypeId::F64 {
                    v.to_bits()
                } else {
                    (*v as f32).to_bits() as u64
                };
                self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstFloat(bits))
            }
            ExprKind::Bool(b) => {
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(*b as i64))
            }
            ExprKind::Byte(b) => {
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(*b as i64))
            }
            ExprKind::Str(sp) => {
                let raw = &self.full_src[sp.start as usize..sp.end as usize];
                let unescaped = unescape_string_literal(raw);
                let len = unescaped.len() as i64;
                let data_id = DataId(self.rodata.len() as u32);
                self.rodata.push(unescaped.into_bytes());
                let sptr = if let Some((dp, dt)) = dest {
                    if dt == TypeId::STR {
                        dp
                    } else {
                        let slot = self.ir.new_slot(16, 8);
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                    }
                } else {
                    let slot = self.ir.new_slot(16, 8);
                    self.ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                };
                let dptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(data_id));
                let lval = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(len));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sptr,
                        offset: 0,
                        val: dptr,
                    },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sptr,
                        offset: 8,
                        val: lval,
                    },
                );
                sptr
            }
            ExprKind::Ident(_) => {
                if let ResolvedField::EnumUnitVariant { enum_ty, tag } =
                    self.typed.field_targets[eid.0 as usize]
                {
                    if self.index.is_scalar_ir(enum_ty) {
                        let et_ir = lower_scalar_type(self.index, enum_ty);
                        return self.ir.push_inst(self.cur_bb, et_ir, Op::ConstInt(tag));
                    }
                    let meta = self.tmeta(enum_ty).clone();
                    let slot = self.ir.new_slot(meta.size.max(1), meta.align);
                    let ptr = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    let t_ir = if matches!(meta.kind, TypeKind::Option(_) | TypeKind::Result(..)) {
                        IrType::I8
                    } else {
                        IrType::I32
                    };
                    let tv = self.ir.push_inst(self.cur_bb, t_ir, Op::ConstInt(tag));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr,
                            offset: 0,
                            val: tv,
                        },
                    );
                    return ptr;
                }
                let lid = self.typed.expr_locals[eid.0 as usize].expect("ident local");
                if self.typed.is_expr_move(eid) {
                    self.local_live[lid.0 as usize] = false;
                    self.clear_drop_flag(lid);
                }
                self.local_vals[lid.0 as usize]
            }
            ExprKind::Unary(op, inner) => {
                let v = self.lower_expr(*inner);
                if let ResolvedCall::DirectFn(fid) = self.typed.call_targets[eid.0 as usize] {
                    return self.emit_op_fn_call(fid, &[v]);
                }
                let base_ty = if (ty.0 as usize) < self.index.types.len() {
                    self.index.peel_distinct(ty)
                } else {
                    ty
                };
                match op {
                    UnOp::Neg => {
                        if base_ty.is_float() {
                            self.ir.push_inst(self.cur_bb, ir_ty, Op::FNeg(v))
                        } else {
                            if self.check_overflow {
                                if let Some((_, false, min_v, _)) = Self::int_type_bounds(base_ty) {
                                    let min_c =
                                        self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(min_v));
                                    let is_min = self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::I8,
                                        Op::ICmp(ICmpCond::Eq, v, min_c),
                                    );
                                    self.emit_trap_if(is_min);
                                }
                            }
                            self.ir.push_inst(self.cur_bb, ir_ty, Op::Neg(v))
                        }
                    }
                    UnOp::BitNot => {
                        if let TypeKind::Mask(lanes) = self.tmeta(ty).kind {
                            let full = if lanes >= 64 {
                                -1i64
                            } else {
                                ((1u64 << lanes) - 1) as i64
                            };
                            let fm = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(full));
                            self.ir.push_inst(self.cur_bb, IrType::I64, Op::Xor(v, fm))
                        } else {
                            self.ir.push_inst(self.cur_bb, ir_ty, Op::Not(v))
                        }
                    }
                    UnOp::Not => {
                        let one = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
                        self.ir.push_inst(self.cur_bb, IrType::I8, Op::Xor(v, one))
                    }
                }
            }
            ExprKind::Binary(BinOp::And, lhs, rhs) => {
                self.lower_short_circuit(true, *lhs, *rhs)
            }
            ExprKind::Binary(BinOp::Or, lhs, rhs) => {
                self.lower_short_circuit(false, *lhs, *rhs)
            }
            ExprKind::Binary(op, lhs, rhs) => {
                self.lower_binary(eid, *op, *lhs, *rhs, ty, ir_ty, dest)
            }
            ExprKind::Field(base, _) => self.lower_field(eid, *base),
            ExprKind::Paren(inner) => {
                self.pending_dest = dest;
                self.lower_expr(*inner)
            }
            ExprKind::GenericInit { args, .. } => {
                self.lower_call(eid, *args, None, ty, ir_ty, dest)
            }
            ExprKind::Index(base, idx) => self.lower_index(eid, *base, *idx, ty),
            ExprKind::SliceRange { .. } => ValueId::NONE,
            ExprKind::Call { args, spread, .. } => {
                self.lower_call(eid, *args, *spread, ty, ir_ty, dest)
            }
            ExprKind::Cast(inner, _, kind) => {
                let src_ty = self.typed.expr_types[inner.0 as usize];
                let v = self.lower_expr(*inner);
                self.cast_value_with_kind(v, src_ty, ty, *kind)
            }
            ExprKind::Try(inner) => self.lower_error_prop(*inner, None, ty),
            ExprKind::Coalesce(inner, fallback) => self.lower_or_else(*inner, *fallback, ty),
            ExprKind::CoalesceBlock(inner, stmts) => self.lower_or_else_block(*inner, *stmts, ty),
            ExprKind::Is { scrutinee, pat } => self.lower_is(*scrutinee, *pat),
            ExprKind::Unsafe { body } => {
                let body = *body;
                if body.len == 1 {
                    let sid = self.ast.stmt_ids[body.start as usize];
                    if let StmtKind::Expr(e) = self.ast.stmt(sid).kind {
                        self.pending_dest = dest;
                        return self.lower_expr(e);
                    }
                }
                self.lower_block(body, false).unwrap_or(ValueId::NONE)
            }
            ExprKind::With {
                is_mut,
                expr,
                alias,
                body,
            } => {
                let alias_lid = if alias.is_some() {
                    self.typed.with_expr_local(eid)
                } else {
                    None
                };
                self.lower_with(*is_mut, *expr, *alias, *body, alias_lid, true, dest)
                    .unwrap_or(ValueId::NONE)
            }
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                ..
            } => self.lower_if(*cond, *then_stmts, *else_stmts, ty),
            ExprKind::Match { scrutinee, arms } => self.lower_match(*scrutinee, *arms, ty),
            ExprKind::Spawn(inner) => self.lower_spawn(*inner),
            ExprKind::ArrayLit(elems_range) => self.lower_array_lit(*elems_range, ty, dest),
            ExprKind::Tuple(elems_range) => {
                let (sz, align, n) = {
                    let m = self.tmeta(ty);
                    match &m.kind {
                        TypeKind::Tuple(ts) => (m.size, m.align.max(1), ts.len()),
                        _ => return ValueId::NONE,
                    }
                };
                let base_ptr = match dest {
                    Some((dp, dt)) if dt == ty => dp,
                    _ => {
                        let slot = self.ir.new_slot(sz.max(1), align);
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                    }
                };
                let mut off = 0u32;
                for i in 0..n {
                    let et = match &self.tmeta(ty).kind {
                        TypeKind::Tuple(ts) => ts[i],
                        _ => unreachable!(),
                    };
                    let eeid = self.ast.expr_ids[elems_range.start as usize + i];
                    let (esz, ealign) = {
                        let em = self.tmeta(et);
                        (em.size, em.align.max(1))
                    };
                    off = (off + ealign - 1) & !(ealign - 1);
                    if self.typed.is_scalar_ir(self.index, et) {
                        let v = self.lower_expr(eeid);
                        let v = self.coerce_value(v, et);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: base_ptr,
                                offset: off as i32,
                                val: v,
                            },
                        );
                    } else {
                        let dst = if off == 0 {
                            base_ptr
                        } else {
                            let ov =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(off as i64));
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, ov))
                        };
                        let prev = self.pending_dest.replace((dst, et));
                        let v = self.lower_expr(eeid);
                        self.pending_dest = prev;
                        let v = self.coerce_value(v, et);
                        if v != dst {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Memcpy {
                                    dst,
                                    src: v,
                                    size: esz,
                                },
                            );
                        }
                    }
                    off += esz;
                }
                base_ptr
            }
        }
    }

    fn lower_binary(
        &mut self,
        eid: ExprId,
        op: BinOp,
        lhs: ExprId,
        rhs: ExprId,
        ty: TypeId,
        ir_ty: IrType,
        dest: Option<(ValueId, TypeId)>,
    ) -> ValueId {
        if let ResolvedCall::DirectFn(fid) = self.typed.call_targets[eid.0 as usize] {
            let lv = self.lower_expr(lhs);
            let rv = self.lower_expr(rhs);
            return self.emit_op_fn_call(fid, &[lv, rv]);
        }
        let lty = self.typed.expr_types[lhs.0 as usize];
        let rty = self.typed.expr_types[rhs.0 as usize];

        // `@simd` struct or distinct array arithmetic, scalar broadcast, and lane-wise comparisons (`types.struct.simd`)
        let lhs_simd = self.simd_shape(lty).map(|_| lty);
        let rhs_simd = self.simd_shape(rty).map(|_| rty);
        if let Some(simd_ty) = lhs_simd.or(rhs_simd) {
            let lv_raw = self.lower_expr(lhs);
            let rv_raw = self.lower_expr(rhs);
            return self.emit_simd_bin_vals(op, lv_raw, rv_raw, lhs_simd, rhs_simd, simd_ty, dest);
        }

        if matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        ) {
            let lv_raw = self.lower_expr(lhs);
            let rv_raw = self.lower_expr(rhs);
            return self.emit_cmp_vals(op, lty, rty, lv_raw, rv_raw).2;
        }

        let common_ty = if lty.can_widen_to(rty) { rty } else { lty };
        let base_ty = if (common_ty.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(common_ty)
        } else {
            common_ty
        };
        let lv = self.lower_expr(lhs);
        let lv = self.coerce_value(lv, common_ty);
        let rv = self.lower_expr(rhs);
        let rv = self.coerce_value(rv, common_ty);

        match op {
            _ => {
                let _ = ty;
                if !base_ty.is_float()
                    && matches!(
                        op,
                        BinOp::Add
                            | BinOp::Sub
                            | BinOp::Mul
                            | BinOp::Shl
                            | BinOp::Shr
                            | BinOp::WrappingAdd
                            | BinOp::WrappingSub
                            | BinOp::WrappingMul
                            | BinOp::SaturatingAdd
                            | BinOp::SaturatingSub
                            | BinOp::SaturatingMul
                    )
                {
                    return self.emit_int_arith(op, lv, rv, base_ty, ir_ty);
                }
                if !base_ty.is_float() && matches!(op, BinOp::Div | BinOp::Rem) {
                    let rhs_const = self.const_int_expr(rhs);
                    let rhs_nonzero = self.typed.is_expr_nonzero(rhs);
                    return self.emit_int_div_rem(op, lv, rv, base_ty, ir_ty, rhs_const, rhs_nonzero);
                }
                let iop = match (op, base_ty.is_float(), base_ty.is_unsigned_int()) {
                    (BinOp::BitAnd, false, _) => Op::And(lv, rv),
                    (BinOp::BitOr, false, _) => Op::Or(lv, rv),
                    (BinOp::BitXor, false, _) => Op::Xor(lv, rv),
                    (BinOp::Add, true, _) => Op::FAdd(lv, rv),
                    (BinOp::Sub, true, _) => Op::FSub(lv, rv),
                    (BinOp::Mul, true, _) => Op::FMul(lv, rv),
                    (BinOp::Div, true, _) => Op::FDiv(lv, rv),
                    _ => Op::Trap,
                };
                self.ir.push_inst(self.cur_bb, ir_ty, iop)
            }
        }
    }

    fn emit_simd_bin_vals(
        &mut self,
        op: BinOp,
        lv_raw: ValueId,
        rv_raw: ValueId,
        lhs_simd: Option<TypeId>,
        rhs_simd: Option<TypeId>,
        simd_ty: TypeId,
        dest: Option<(ValueId, TypeId)>,
    ) -> ValueId {
        let (lane_ty, lanes) = self.simd_shape(simd_ty).unwrap();
        let (struct_size, struct_align) = {
            let m = self.tmeta(simd_ty);
            (m.size, m.align)
        };
        let v128_lane = match lane_ty {
            TypeId::F32 => Some(V128Lane::F32x4),
            TypeId::F64 => Some(V128Lane::F64x2),
            TypeId::I64 | TypeId::U64 => Some(V128Lane::I64x2),
            TypeId::I32 | TypeId::U32 => Some(V128Lane::I32x4),
            TypeId::I16 | TypeId::U16 => Some(V128Lane::I16x8),
            TypeId::I8 | TypeId::U8 => Some(V128Lane::I8x16),
            _ => None,
        };
        let v128_op_ok = match op {
            BinOp::Add | BinOp::Sub | BinOp::WrappingAdd | BinOp::WrappingSub => true,
            BinOp::Mul | BinOp::WrappingMul => !matches!(lane_ty, TypeId::I8 | TypeId::U8),
            BinOp::Div => lane_ty.is_float(),
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => lane_ty.is_int(),
            BinOp::SaturatingAdd | BinOp::SaturatingSub => {
                matches!(lane_ty, TypeId::I8 | TypeId::U8 | TypeId::I16 | TypeId::U16)
            }
            _ => false,
        };
        // Fast hardware 128-bit V128 multi-register lockstep path for 16B / 32B / 64B `@simd` types.
        if struct_size >= 16 && struct_size % 16 == 0 && v128_op_ok {
            if let Some(vlane) = v128_lane {
                let vty = IrType::V128(vlane);
                let chunks = (struct_size / 16) as i32;
                let slot = self.ir.new_slot(struct_size, struct_align.max(16));
                let dst_ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let lv_splat = if lhs_simd.is_none() {
                    let s = self.coerce_value(lv_raw, lane_ty);
                    Some(self.ir.push_inst(self.cur_bb, vty, Op::VSplat(s)))
                } else {
                    None
                };
                let rv_splat = if rhs_simd.is_none() {
                    let s = self.coerce_value(rv_raw, lane_ty);
                    Some(self.ir.push_inst(self.cur_bb, vty, Op::VSplat(s)))
                } else {
                    None
                };
                let is_unsigned = lane_ty.is_unsigned_int();
                for c in 0..chunks {
                    let off = c * 16;
                    let lv = lv_splat.unwrap_or_else(|| {
                        self.ir
                            .push_inst(self.cur_bb, vty, Op::VLoad { ptr: lv_raw, offset: off })
                    });
                    let rv = rv_splat.unwrap_or_else(|| {
                        self.ir
                            .push_inst(self.cur_bb, vty, Op::VLoad { ptr: rv_raw, offset: off })
                    });
                    let vop = match op {
                        BinOp::Add | BinOp::WrappingAdd => Op::VAdd(lv, rv),
                        BinOp::Sub | BinOp::WrappingSub => Op::VSub(lv, rv),
                        BinOp::Mul | BinOp::WrappingMul => Op::VMul(lv, rv),
                        BinOp::Div => Op::VDiv(lv, rv),
                        BinOp::BitAnd => Op::VAnd(lv, rv),
                        BinOp::BitOr => Op::VOr(lv, rv),
                        BinOp::BitXor => Op::VXor(lv, rv),
                        BinOp::SaturatingAdd => {
                            if is_unsigned {
                                Op::VUAddSat(lv, rv)
                            } else {
                                Op::VSAddSat(lv, rv)
                            }
                        }
                        BinOp::SaturatingSub => {
                            if is_unsigned {
                                Op::VUSubSat(lv, rv)
                            } else {
                                Op::VSSubSat(lv, rv)
                            }
                        }
                        _ => unreachable!(),
                    };
                    let res_v = self.ir.push_inst(self.cur_bb, vty, vop);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::VStore {
                            ptr: dst_ptr,
                            offset: off,
                            val: res_v,
                        },
                    );
                }
                return dst_ptr;
            }
        }

        // General unrolled lane-wise lowering for all 2/3/4-lane numeric `@simd` structs
        // (supports f32, f64, i8..i64, u8..u64, tight 3-lane layout, bitwise, wrapping, saturating).
        let lane_ir = lower_scalar_type(self.index, lane_ty);
        let elem_sz = self.tmeta(lane_ty).size as i32;
        let lv_scalar = if lhs_simd.is_none() {
            Some(self.coerce_value(lv_raw, lane_ty))
        } else {
            None
        };
        let rv_scalar = if rhs_simd.is_none() {
            Some(self.coerce_value(rv_raw, lane_ty))
        } else {
            None
        };

        if matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        ) {
            let mut acc = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
            let is_unsigned = lane_ty.is_unsigned_int();
            for i in 0..lanes as i32 {
                let off = i * elem_sz;
                let la = lv_scalar.unwrap_or_else(|| {
                    self.ir.push_inst(
                        self.cur_bb,
                        lane_ir,
                        Op::Load {
                            ptr: lv_raw,
                            offset: off,
                        },
                    )
                });
                let rb = rv_scalar.unwrap_or_else(|| {
                    self.ir.push_inst(
                        self.cur_bb,
                        lane_ir,
                        Op::Load {
                            ptr: rv_raw,
                            offset: off,
                        },
                    )
                });
                let cmp = if lane_ty.is_float() {
                    let fcond = match op {
                        BinOp::Eq => FCmpCond::Eq,
                        BinOp::Ne => FCmpCond::Ne,
                        BinOp::Lt => FCmpCond::Lt,
                        BinOp::Le => FCmpCond::Le,
                        BinOp::Gt => FCmpCond::Gt,
                        BinOp::Ge => FCmpCond::Ge,
                        _ => unreachable!(),
                    };
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::FCmp(fcond, la, rb))
                } else {
                    let icond = match (op, is_unsigned) {
                        (BinOp::Eq, _) => ICmpCond::Eq,
                        (BinOp::Ne, _) => ICmpCond::Ne,
                        (BinOp::Lt, false) => ICmpCond::Slt,
                        (BinOp::Lt, true) => ICmpCond::Ult,
                        (BinOp::Le, false) => ICmpCond::Sle,
                        (BinOp::Le, true) => ICmpCond::Ule,
                        (BinOp::Gt, false) => ICmpCond::Sgt,
                        (BinOp::Gt, true) => ICmpCond::Ugt,
                        (BinOp::Ge, false) => ICmpCond::Sge,
                        (BinOp::Ge, true) => ICmpCond::Uge,
                        _ => unreachable!(),
                    };
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ICmp(icond, la, rb))
                };
                let c64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(cmp));
                let bit = if i == 0 {
                    c64
                } else {
                    let sh = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(i as i64));
                    self.ir.push_inst(self.cur_bb, IrType::I64, Op::Shl(c64, sh))
                };
                acc = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Or(acc, bit));
            }
            return acc;
        }

        let dst_ptr = self.dest_or_slot(dest, simd_ty, struct_size.max(1), struct_align);
        for i in 0..lanes as i32 {
            let off = i * elem_sz;
            let la = lv_scalar.unwrap_or_else(|| {
                self.ir.push_inst(
                    self.cur_bb,
                    lane_ir,
                    Op::Load {
                        ptr: lv_raw,
                        offset: off,
                    },
                )
            });
            let rb = rv_scalar.unwrap_or_else(|| {
                self.ir.push_inst(
                    self.cur_bb,
                    lane_ir,
                    Op::Load {
                        ptr: rv_raw,
                        offset: off,
                    },
                )
            });
            let out_lane = if lane_ty.is_float() {
                let fop = match op {
                    BinOp::Add => Op::FAdd(la, rb),
                    BinOp::Sub => Op::FSub(la, rb),
                    BinOp::Mul => Op::FMul(la, rb),
                    BinOp::Div => Op::FDiv(la, rb),
                    _ => Op::Trap,
                };
                self.ir.push_inst(self.cur_bb, lane_ir, fop)
            } else if matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Shl
                    | BinOp::Shr
                    | BinOp::WrappingAdd
                    | BinOp::WrappingSub
                    | BinOp::WrappingMul
                    | BinOp::SaturatingAdd
                    | BinOp::SaturatingSub
                    | BinOp::SaturatingMul
            ) {
                self.emit_int_arith(op, la, rb, lane_ty, lane_ir)
            } else {
                let iop = match (op, lane_ty.is_unsigned_int()) {
                    (BinOp::Div, false) => Op::SDiv(la, rb),
                    (BinOp::Div, true) => Op::UDiv(la, rb),
                    (BinOp::Rem, false) => Op::SRem(la, rb),
                    (BinOp::Rem, true) => Op::URem(la, rb),
                    (BinOp::BitAnd, _) => Op::And(la, rb),
                    (BinOp::BitOr, _) => Op::Or(la, rb),
                    (BinOp::BitXor, _) => Op::Xor(la, rb),
                    _ => Op::Trap,
                };
                self.ir.push_inst(self.cur_bb, lane_ir, iop)
            };
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: dst_ptr,
                    offset: off,
                    val: out_lane,
                },
            );
        }
        dst_ptr
    }

    fn lower_field(&mut self, eid: ExprId, base: ExprId) -> ValueId {
        if let Some(cv) = self.typed.expr_consts[eid.0 as usize] {
            let ty = self.typed.expr_types[eid.0 as usize];
            return self.emit_const_val(cv, ty);
        }
        match self.typed.field_targets[eid.0 as usize] {
            ResolvedField::Swizzle {
                struct_ty,
                lane_ty,
                lanes,
                perm,
            } => {
                let base_ptr = self.lower_expr(base);
                let meta = self.tmeta(struct_ty);
                let slot = self.ir.new_slot(meta.size.max(1), meta.align);
                let dst_ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let lane_ir = lower_scalar_type(self.index, lane_ty);
                let elem_sz = self.tmeta(lane_ty).size as i32;
                for i in 0..lanes as usize {
                    let v = self.ir.push_inst(
                        self.cur_bb,
                        lane_ir,
                        Op::Load {
                            ptr: base_ptr,
                            offset: (perm[i] as i32) * elem_sz,
                        },
                    );
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: dst_ptr,
                            offset: (i as i32) * elem_sz,
                            val: v,
                        },
                    );
                }
                dst_ptr
            }
            ResolvedField::EnumUnitVariant { enum_ty, tag } => {
                if self.index.is_scalar_ir(enum_ty) {
                    let ir_ty = lower_scalar_type(self.index, enum_ty);
                    self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(tag))
                } else {
                    let m = self.index.type_meta(enum_ty);
                    let slot = self.ir.new_slot(m.size, m.align);
                    let ptr = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    let tv = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I32, Op::ConstInt(tag));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr,
                            offset: 0,
                            val: tv,
                        },
                    );
                    ptr
                }
            }
            ResolvedField::FlagVariant { flag_ty, value } => {
                let ir_ty = lower_scalar_type(self.index, flag_ty);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(value))
            }
            ResolvedField::OrderingConst(v) => {
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(v as i64))
            }
            ResolvedField::OptionNone(opt_ty) => {
                let m = self.index.type_meta(opt_ty);
                let slot = self.ir.new_slot(m.size.max(1), m.align);
                let ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let zero = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr,
                        offset: 0,
                        val: zero,
                    },
                );
                ptr
            }
            ResolvedField::StructField { offset, field_ty } => {
                let bptr = self.lower_expr(base);
                let is_move_non_copy =
                    self.typed.is_expr_move(eid) && !self.tmeta(field_ty).is_copy;
                if self.typed.is_scalar_ir(self.index, field_ty) {
                    let ir_ty = self.scalar_ty(field_ty);
                    let v = self.ir.push_inst(
                        self.cur_bb,
                        ir_ty,
                        Op::Load {
                            ptr: bptr,
                            offset: offset as i32,
                        },
                    );
                    if is_move_non_copy {
                        let zero = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(0));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: bptr,
                                offset: offset as i32,
                                val: zero,
                            },
                        );
                    }
                    v
                } else {
                    let off_v =
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(offset as i64));
                    let src_ptr = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(bptr, off_v));
                    if is_move_non_copy {
                        let m = self.tmeta(field_ty);
                        let sz = m.size.max(1);
                        let slot = self.ir.new_slot(sz, m.align);
                        let dst_ptr = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Memcpy {
                                dst: dst_ptr,
                                src: src_ptr,
                                size: sz,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::MemZero {
                                dst: src_ptr,
                                size: sz,
                            },
                        );
                        dst_ptr
                    } else {
                        src_ptr
                    }
                }
            }
            ResolvedField::FieldsOfName(idx) => {
                let s = self
                    .typed
                    .comptime_strs
                    .get(idx as usize)
                    .map(|s| s.as_bytes())
                    .unwrap_or(b"");
                let len = s.len() as i64;
                let data_id = DataId(self.rodata.len() as u32);
                self.rodata.push(s.to_vec());
                let slot = self.ir.new_slot(16, 8);
                let sptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let dptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(data_id));
                let lval = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(len));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sptr,
                        offset: 0,
                        val: dptr,
                    },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sptr,
                        offset: 8,
                        val: lval,
                    },
                );
                sptr
            }
            ResolvedField::FieldsOfOffset(off) => {
                self.ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(off as i64))
            }
            ResolvedField::FieldsOfValue {
                plan_idx,
                offset,
                field_ty,
            } => {
                let bptr = self
                    .fields_of_targets
                    .iter()
                    .rev()
                    .find(|(p, _)| *p == plan_idx)
                    .map(|(_, v)| *v)
                    .unwrap_or(ValueId::NONE);
                if bptr == ValueId::NONE {
                    return ValueId::NONE;
                }
                if self.index.is_scalar_ir(field_ty) {
                    let ir_ty = lower_scalar_type(self.index, field_ty);
                    self.ir.push_inst(
                        self.cur_bb,
                        ir_ty,
                        Op::Load {
                            ptr: bptr,
                            offset: offset as i32,
                        },
                    )
                } else if offset == 0 {
                    bptr
                } else {
                    let off_v =
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(offset as i64));
                    self.ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(bptr, off_v))
                }
            }
            ResolvedField::CursorRemaining => {
                if let Some(lid) = self.typed.expr_locals[base.0 as usize] {
                    self.cursor_rems[lid.0 as usize]
                } else {
                    let cptr = self.lower_expr(base);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load {
                            ptr: cptr,
                            offset: 8,
                        },
                    )
                }
            }
            ResolvedField::FieldsOfLoop(_)
            | ResolvedField::TableRows
            | ResolvedField::TableRowSlice
            | ResolvedField::ZipIter
            | ResolvedField::TableCol { .. }
            | ResolvedField::TableColGroup { .. }
            | ResolvedField::ViewCol { .. }
            | ResolvedField::StrLines(_)
            | ResolvedField::StrChars(_)
            | ResolvedField::MaskIndices { .. }
            | ResolvedField::None => ValueId::NONE,
        }
    }

    fn coerce_index_u64(&mut self, idx_expr: ExprId) -> ValueId {
        let iv = self.lower_expr(idx_expr);
        let ity = self.typed.expr_types[idx_expr.0 as usize];
        let base = if (ity.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(ity)
        } else {
            ity
        };
        let src_ir = self.ir.val_ty(iv);
        if src_ir == IrType::I64 {
            iv
        } else if base.is_unsigned_int() {
            self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(iv))
        } else {
            // Sign-extend signed indices (i8/i16/i32) so any negative index becomes >= 2^63
            // and unconditionally traps against unsigned `< len`.
            self.ir.push_inst(self.cur_bb, IrType::I64, Op::SExt(iv))
        }
    }

    fn emit_count_bounds_check(&mut self, header_ptr: ValueId, idx_u64: ValueId) {
        let cnt32 = self.ir.push_inst(
            self.cur_bb,
            IrType::I32,
            Op::Load {
                ptr: header_ptr,
                offset: 0,
            },
        );
        let cnt64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(cnt32));
        let in_bounds = self.ir.push_inst(
            self.cur_bb,
            IrType::I8,
            Op::ICmp(ICmpCond::Ult, idx_u64, cnt64),
        );
        let ok_bb = self.ir.create_block(&[]);
        let (trap_bb, trap_args) = self.get_bounds_trap_bb_vals(idx_u64, cnt64);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: in_bounds,
                then_bb: ok_bb,
                then_args: ArgRange::EMPTY,
                else_bb: trap_bb,
                else_args: trap_args,
            },
        );
        self.cur_bb = ok_bb;
        self.ir.begin_block(ok_bb);
    }

    fn emit_int_div_rem(
        &mut self,
        op: BinOp,
        lv: ValueId,
        rv: ValueId,
        base_ty: TypeId,
        ir_ty: IrType,
        rhs_const: Option<i64>,
        rhs_nonzero: bool,
    ) -> ValueId {
        // Guard against division by zero (elided when divisor is a non-zero compile-time constant or narrowed NonZero).
        if !rhs_nonzero && rhs_const.is_none_or(|c| c == 0) {
            let zero = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(0));
            let is_zero =
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, rv, zero));
            let ok_bb = self.ir.create_block(&[]);
            let trap_bb = self.get_trap_bb();
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: is_zero,
                    then_bb: trap_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb: ok_bb,
                    else_args: ArgRange::EMPTY,
                },
            );
            self.cur_bb = ok_bb;
            self.ir.begin_block(ok_bb);
        }
        // Guard against signed `MIN / -1` and `MIN % -1` hardware trap/UB.
        if !base_ty.is_unsigned_int() && rhs_const.is_none_or(|c| c == -1) {
            if let Some((_, false, min_v, _)) = Self::int_type_bounds(base_ty) {
                let neg_one = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(-1));
                let is_m1 =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, rv, neg_one));
                let min_c = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(min_v));
                let is_min =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, lv, min_c));
                let ovf = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I8, Op::And(is_m1, is_min));
                let ok_bb = self.ir.create_block(&[]);
                let trap_bb = self.get_trap_bb();
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: ovf,
                        then_bb: trap_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: ok_bb,
                        else_args: ArgRange::EMPTY,
                    },
                );
                self.cur_bb = ok_bb;
                self.ir.begin_block(ok_bb);
            }
        }
        let iop = match (op, base_ty.is_unsigned_int()) {
            (BinOp::Div, false) => Op::SDiv(lv, rv),
            (BinOp::Div, true) => Op::UDiv(lv, rv),
            (BinOp::Rem, false) => Op::SRem(lv, rv),
            (BinOp::Rem, true) => Op::URem(lv, rv),
            _ => Op::Trap,
        };
        self.ir.push_inst(self.cur_bb, ir_ty, iop)
    }

    fn checked_data_ptr(&mut self, slice_or_vec_ptr: ValueId, idx_u64: ValueId) -> ValueId {
        let data_ptr = self.ir.push_inst(
            self.cur_bb,
            IrType::Ptr,
            Op::Load {
                ptr: slice_or_vec_ptr,
                offset: 0,
            },
        );
        if !self.in_validated_simd_tail {
            let prev_orig = self.ir.cur_origin;
            if self.ir.record_meta {
                self.ir.cur_origin = crate::link::OriginTag::BoundsCheck;
            }
            let len = self.ir.push_inst(
                self.cur_bb,
                IrType::I64,
                Op::Load {
                    ptr: slice_or_vec_ptr,
                    offset: 8,
                },
            );
            let in_bounds = self.ir.push_inst(
                self.cur_bb,
                IrType::I8,
                Op::ICmp(ICmpCond::Ult, idx_u64, len),
            );
            self.ir.cur_origin = prev_orig;
            let ok_bb = self.ir.create_block(&[]);
            let (trap_bb, trap_args) = self.get_bounds_trap_bb_vals(idx_u64, len);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: in_bounds,
                    then_bb: ok_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb: trap_bb,
                    else_args: trap_args,
                },
            );

            self.cur_bb = ok_bb;
            self.ir.begin_block(ok_bb);
        }
        data_ptr
    }

    fn emit_bounds_checked_elem_ptr(&mut self, header: ValueId, idx_u64: ValueId, elem_ty: TypeId) -> ValueId {
        let data_ptr = self.checked_data_ptr(header, idx_u64);
        self.emit_unchecked_elem_ptr(data_ptr, idx_u64, elem_ty)
    }

    fn emit_array_bounds_checked_elem_ptr(
        &mut self,
        arr_ptr: ValueId,
        arr_len: u32,
        idx_u64: ValueId,
        elem_ty: TypeId,
    ) -> ValueId {
        if !self.in_validated_simd_tail {
            let len = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(arr_len as i64));
            let in_bounds = self.ir.push_inst(
                self.cur_bb,
                IrType::I8,
                Op::ICmp(ICmpCond::Ult, idx_u64, len),
            );
            let ok_bb = self.ir.create_block(&[]);
            let (trap_bb, trap_args) = self.get_bounds_trap_bb_vals(idx_u64, len);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: in_bounds,
                    then_bb: ok_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb: trap_bb,
                    else_args: trap_args,
                },
            );

            self.cur_bb = ok_bb;
            self.ir.begin_block(ok_bb);
        }
        self.emit_unchecked_elem_ptr(arr_ptr, idx_u64, elem_ty)
    }

    fn emit_unchecked_elem_ptr(&mut self, base_ptr: ValueId, idx_u64: ValueId, elem_ty: TypeId) -> ValueId {
        let esz = self.tmeta(elem_ty).size.max(1) as i64;
        let esz_v = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
        let off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(idx_u64, esz_v));
        self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, off))
    }

    fn emit_array_to_slice(&mut self, arr_ptr: ValueId, arr_len: u32) -> ValueId {
        let slot = self.ir.new_slot(16, 8);
        let sp = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
        let ln = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(arr_len as i64));
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr: sp,
                offset: 0,
                val: arr_ptr,
            },
        );
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr: sp,
                offset: 8,
                val: ln,
            },
        );
        sp
    }

    #[inline]
    fn dest_or_slot(
        &mut self,
        dest: Option<(ValueId, TypeId)>,
        ty: TypeId,
        size: u32,
        align: u32,
    ) -> ValueId {
        if let Some((dp, dt)) = dest
            && dt == ty
        {
            dp
        } else {
            let slot = self.ir.new_slot(size, align);
            self.ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
        }
    }

    /// Decomposes small (<= 8B) SIMD <-> scalar / SIMD reinterprets through an integer
    /// register using per-lane loads/stores so all slot accesses stay uniform-width
    /// and `pass_sroa` eliminates the temporary stack slots completely.
    fn lower_small_simd_reinterpret(
        &mut self,
        val: ValueId,
        src: TypeId,
        dst: TypeId,
        src_simd: Option<(TypeId, u8)>,
        dst_simd: Option<(TypeId, u8)>,
        size: u32,
        dest: Option<(ValueId, TypeId)>,
    ) -> ValueId {
        let int_ty_for_bytes = |b: u32| match b {
            1 => IrType::I8,
            2 => IrType::I16,
            4 => IrType::I32,
            _ => IrType::I64,
        };
        let bag_ty = if size <= 4 { IrType::I32 } else { IrType::I64 };
        let bits = if let Some((lane_ty, lanes)) = src_simd {
            let lane_ir = lower_scalar_type(self.index, lane_ty);
            let elem_sz = self.tmeta(lane_ty).size;
            let lane_int_ir = int_ty_for_bytes(elem_sz);
            let mut acc = ValueId::NONE;
            for i in 0..lanes as i32 {
                let mut lv = self.ir.push_inst(
                    self.cur_bb,
                    lane_ir,
                    Op::Load {
                        ptr: val,
                        offset: i * (elem_sz as i32),
                    },
                );
                if lane_ir != lane_int_ir {
                    lv = self.ir.push_inst(self.cur_bb, lane_int_ir, Op::BitCast(lv));
                }
                if lane_int_ir != bag_ty {
                    lv = self.ir.push_inst(self.cur_bb, bag_ty, Op::ZExt(lv));
                }
                if i > 0 {
                    let sh = self.ir.push_inst(
                        self.cur_bb,
                        bag_ty,
                        Op::ConstInt((i as i64) * (elem_sz as i64) * 8),
                    );
                    lv = self.ir.push_inst(self.cur_bb, bag_ty, Op::Shl(lv, sh));
                }
                acc = if i == 0 {
                    lv
                } else {
                    self.ir.push_inst(self.cur_bb, bag_ty, Op::Or(acc, lv))
                };
            }
            acc
        } else {
            let src_ir = self.scalar_ty(src);
            let src_int_ir = int_ty_for_bytes(src_ir.byte_size());
            let mut v = if src_ir == src_int_ir {
                val
            } else {
                self.ir.push_inst(self.cur_bb, src_int_ir, Op::BitCast(val))
            };
            if src_int_ir != bag_ty {
                v = self.ir.push_inst(self.cur_bb, bag_ty, Op::ZExt(v));
            }
            v
        };

        let Some((lane_ty, lanes)) = dst_simd else {
            let dst_ir = self.scalar_ty(dst);
            let dst_int_ir = int_ty_for_bytes(dst_ir.byte_size());
            let mut out = if dst_int_ir == bag_ty {
                bits
            } else {
                self.ir.push_inst(self.cur_bb, dst_int_ir, Op::Trunc(bits))
            };
            if dst_ir != dst_int_ir {
                out = self.ir.push_inst(self.cur_bb, dst_ir, Op::BitCast(out));
            }
            return out;
        };

        let lane_ir = lower_scalar_type(self.index, lane_ty);
        let elem_sz = self.tmeta(lane_ty).size;
        let lane_int_ir = int_ty_for_bytes(elem_sz);
        let ptr = self.dest_or_slot(dest, dst, size, self.tmeta(dst).align);
        for i in 0..lanes as i32 {
            let shifted = if i == 0 {
                bits
            } else {
                let sh = self.ir.push_inst(
                    self.cur_bb,
                    bag_ty,
                    Op::ConstInt((i as i64) * (elem_sz as i64) * 8),
                );
                self.ir.push_inst(self.cur_bb, bag_ty, Op::LShr(bits, sh))
            };
            let lane_int = if lane_int_ir == bag_ty {
                shifted
            } else {
                self.ir.push_inst(self.cur_bb, lane_int_ir, Op::Trunc(shifted))
            };
            let lane_val = if lane_ir == lane_int_ir {
                lane_int
            } else {
                self.ir.push_inst(self.cur_bb, lane_ir, Op::BitCast(lane_int))
            };
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr,
                    offset: i * (elem_sz as i32),
                    val: lane_val,
                },
            );
        }
        ptr
    }

    fn emit_vec_to_slice(&mut self, vec_ptr: ValueId) -> ValueId {
        // Materialize a 16-byte `{ ptr, len }` Slice copy from `NeoVec` so callee slice
        // rebinding (`s = s[1..]`) cannot overwrite the caller's `Vec` header.
        let slot = self.ir.new_slot(16, 8);
        let sp = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
        let dp = self.ir.push_inst(
            self.cur_bb,
            IrType::Ptr,
            Op::Load {
                ptr: vec_ptr,
                offset: 0,
            },
        );
        let ln = self.ir.push_inst(
            self.cur_bb,
            IrType::I64,
            Op::Load {
                ptr: vec_ptr,
                offset: 8,
            },
        );
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr: sp,
                offset: 0,
                val: dp,
            },
        );
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr: sp,
                offset: 8,
                val: ln,
            },
        );
        sp
    }

    fn lower_array_lit(
        &mut self,
        elems_range: IdRange,
        arr_ty: TypeId,
        dest: Option<(ValueId, TypeId)>,
    ) -> ValueId {
        let (elem_ty, _len) = match self.tmeta(arr_ty).kind {
            TypeKind::Array { elem, len } => (elem, len),
            _ => return ValueId::NONE,
        };
        let (sz, al) = {
            let m = self.tmeta(arr_ty);
            (m.size.max(1), m.align.max(1))
        };
        let base_ptr = if let Some((dp, dt)) = dest {
            if dt == arr_ty {
                dp
            } else {
                let slot = self.ir.new_slot(sz, al);
                self.ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
            }
        } else {
            let slot = self.ir.new_slot(sz, al);
            self.ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
        };
        let elem_sz = self.tmeta(elem_ty).size;
        let elem_scalar = self.typed.is_scalar_ir(self.index, elem_ty);
        let n = elems_range.len as usize;
        if n >= 4 && sz <= 1024 && elem_sz > 0 {
            let mut packed = [0u8; 1024];
            let mut all_const = true;
            let mut all_zero = true;
            for i in 0..n {
                let eeid = self.ast.expr_ids[elems_range.start as usize + i];
                let cv = match self.typed.expr_consts[eeid.0 as usize] {
                    Some(c) => Some(c),
                    None => match &self.ast.expr(eeid).kind {
                        ExprKind::Int(v) => Some(ConstVal::Int(*v as i64)),
                        ExprKind::Float(v) => Some(ConstVal::Float(*v)),
                        ExprKind::Bool(b) => Some(ConstVal::Bool(*b)),
                        ExprKind::Byte(b) => Some(ConstVal::Int(*b as i64)),
                        _ => None,
                    },
                };
                if let Some(cv) = cv {
                    if !self.const_val_is_zero(cv) {
                        all_zero = false;
                    }
                    let off = i * (elem_sz as usize);
                    if !self.try_pack_const_bytes(
                        cv,
                        elem_ty,
                        &mut packed[off..off + elem_sz as usize],
                    ) {
                        all_const = false;
                        break;
                    }
                } else {
                    all_const = false;
                    break;
                }
            }
            if all_const {
                if all_zero {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::MemZero {
                            dst: base_ptr,
                            size: sz,
                        },
                    );
                } else {
                    let bytes = &packed[..sz as usize];
                    let mut data_id = DataId(u32::MAX);
                    for (ri, existing) in self.rodata.iter().enumerate() {
                        if existing.as_slice() == bytes {
                            data_id = DataId(ri as u32);
                            break;
                        }
                    }
                    if data_id.0 == u32::MAX {
                        data_id = DataId(self.rodata.len() as u32);
                        self.rodata.push(bytes.to_vec());
                    }
                    let dptr = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(data_id));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Memcpy {
                            dst: base_ptr,
                            src: dptr,
                            size: sz,
                        },
                    );
                }
                return base_ptr;
            }
        }
        for i in 0..n {
            let eeid = self.ast.expr_ids[elems_range.start as usize + i];
            let byte_off = (i as u32) * elem_sz;
            if elem_scalar {
                let v = self.lower_expr(eeid);
                let v = self.coerce_value(v, elem_ty);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: base_ptr,
                        offset: byte_off as i32,
                        val: v,
                    },
                );
            } else {
                let dst = if byte_off == 0 {
                    base_ptr
                } else {
                    let off_v =
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(byte_off as i64));
                    self.ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, off_v))
                };
                let prev_dest = self.pending_dest.replace((dst, elem_ty));
                let v = self.lower_expr(eeid);
                self.pending_dest = prev_dest;
                let v = self.coerce_value(v, elem_ty);
                if v != dst {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Memcpy {
                            dst,
                            src: v,
                            size: elem_sz,
                        },
                    );
                }
            }
        }
        base_ptr
    }

    fn lower_array_repeat(
        &mut self,
        value: ExprId,
        arr_ty: TypeId,
        dest: Option<(ValueId, TypeId)>,
    ) -> ValueId {
        let (elem_ty, len) = match self.tmeta(arr_ty).kind {
            TypeKind::Array { elem, len } => (elem, len),
            _ => return ValueId::NONE,
        };
        let (sz, al) = {
            let m = self.tmeta(arr_ty);
            (m.size.max(1), m.align.max(1))
        };
        let base_ptr = match dest {
            Some((dp, dt)) if dt == arr_ty => dp,
            _ => {
                let slot = self.ir.new_slot(sz, al);
                self.ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
            }
        };
        if let Some(cv) = self.typed.expr_consts[value.0 as usize] {
            if self.const_val_is_zero(cv) {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::MemZero {
                        dst: base_ptr,
                        size: sz,
                    },
                );
                return base_ptr;
            }
        }
        let v = self.lower_expr(value);
        let v = self.coerce_value(v, elem_ty);
        let elem_sz = self.tmeta(elem_ty).size;
        let elem_scalar = self.typed.is_scalar_ir(self.index, elem_ty);

        if len <= 16 {
            for i in 0..len {
                let byte_off = i * elem_sz;
                if elem_scalar {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: base_ptr,
                            offset: byte_off as i32,
                            val: v,
                        },
                    );
                } else {
                    let off_v =
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(byte_off as i64));
                    let dst = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, off_v));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Memcpy {
                            dst,
                            src: v,
                            size: elem_sz,
                        },
                    );
                }
            }
        } else {
            let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
            let end_v = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(len as i64));
            let hdr_bb = self.ir.create_block(&[IrType::I64]);
            let body_bb = self.ir.create_block(&[]);
            let exit_bb = self.ir.create_block(&[]);
            let init_args = self.ir.push_args(&[zero]);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: hdr_bb,
                    args: init_args,
                },
            );
            self.cur_bb = hdr_bb;
            self.ir.begin_block(hdr_bb);
            let idx = self.ir.block_param(hdr_bb, 0);
            let cond =
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, idx, end_v));
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond,
                    then_bb: body_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb: exit_bb,
                    else_args: ArgRange::EMPTY,
                },
            );
            self.cur_bb = body_bb;
            self.ir.begin_block(body_bb);
            let esz_v = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(elem_sz as i64));
            let off = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::Mul(idx, esz_v));
            let dst = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, off));
            if elem_scalar {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: dst,
                        offset: 0,
                        val: v,
                    },
                );
            } else {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Memcpy {
                        dst,
                        src: v,
                        size: elem_sz,
                    },
                );
            }
            let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
            let next = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::Add(idx, one));
            let next_args = self.ir.push_args(&[next]);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: hdr_bb,
                    args: next_args,
                },
            );
            self.cur_bb = exit_bb;
            self.ir.begin_block(exit_bb);
        }
        base_ptr
    }

    /// Emits a comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`) on already-lowered operands.
    /// Returns `(coerced_lhs, coerced_rhs, cond_i8)`.
    fn emit_cmp_vals(
        &mut self,
        op: BinOp,
        lty: TypeId,
        rty: TypeId,
        lv_raw: ValueId,
        rv_raw: ValueId,
    ) -> (ValueId, ValueId, ValueId) {
        if matches!(lty, TypeId::STR | TypeId::STRING)
            && matches!(rty, TypeId::STR | TypeId::STRING)
        {
            if matches!(op, BinOp::Eq | BinOp::Ne) {
                let c = self.emit_str_eq(lv_raw, rv_raw, op == BinOp::Ne);
                return (lv_raw, rv_raw, c);
            }
            if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge) {
                let lp_data = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: lv_raw, offset: 0 });
                let lp_len = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: lv_raw, offset: 8 });
                let rp_data = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: rv_raw, offset: 0 });
                let rp_len = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: rv_raw, offset: 8 });
                let r = self.ir.push_args(&[lp_data, lp_len, rp_data, rp_len]);
                let cmp = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I32,
                    Op::CallRuntime {
                        func: RuntimeFn::StrCmp,
                        args: r,
                    },
                );
                let zero = self.ir.push_inst(self.cur_bb, IrType::I32, Op::ConstInt(0));
                let ic = match op {
                    BinOp::Lt => ICmpCond::Slt,
                    BinOp::Le => ICmpCond::Sle,
                    BinOp::Gt => ICmpCond::Sgt,
                    BinOp::Ge => ICmpCond::Sge,
                    _ => unreachable!(),
                };
                let c = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ic, cmp, zero));
                return (lv_raw, rv_raw, c);
            }
        }
        if let TypeKind::Array { elem, len } = self.tmeta(lty).kind {
            if matches!(op, BinOp::Eq | BinOp::Ne) {
                let c = self.emit_array_eq(lv_raw, rv_raw, elem, len, op == BinOp::Ne);
                return (lv_raw, rv_raw, c);
            }
        }
        if lty == rty && matches!(op, BinOp::Eq | BinOp::Ne) {
            if matches!(self.tmeta(lty).kind, TypeKind::Struct(_)) {
                let c = self.emit_struct_eq(lv_raw, rv_raw, lty, op == BinOp::Ne);
                return (lv_raw, rv_raw, c);
            }
        }
        let common_ty = if lty.can_widen_to(rty) { rty } else { lty };
        let base_ty = if (common_ty.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(common_ty)
        } else {
            common_ty
        };
        let lv = self.coerce_value(lv_raw, common_ty);
        let rv = self.coerce_value(rv_raw, common_ty);
        let cond = if base_ty.is_float() {
            let fc = match op {
                BinOp::Eq => FCmpCond::Eq,
                BinOp::Ne => FCmpCond::Ne,
                BinOp::Lt => FCmpCond::Lt,
                BinOp::Le => FCmpCond::Le,
                BinOp::Gt => FCmpCond::Gt,
                BinOp::Ge => FCmpCond::Ge,
                _ => unreachable!(),
            };
            self.ir
                .push_inst(self.cur_bb, IrType::I8, Op::FCmp(fc, lv, rv))
        } else {
            let unsigned = base_ty.is_unsigned_int();
            let ic = match (op, unsigned) {
                (BinOp::Eq, _) => ICmpCond::Eq,
                (BinOp::Ne, _) => ICmpCond::Ne,
                (BinOp::Lt, false) => ICmpCond::Slt,
                (BinOp::Le, false) => ICmpCond::Sle,
                (BinOp::Gt, false) => ICmpCond::Sgt,
                (BinOp::Ge, false) => ICmpCond::Sge,
                (BinOp::Lt, true) => ICmpCond::Ult,
                (BinOp::Le, true) => ICmpCond::Ule,
                (BinOp::Gt, true) => ICmpCond::Ugt,
                (BinOp::Ge, true) => ICmpCond::Uge,
                _ => unreachable!(),
            };
            self.ir
                .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ic, lv, rv))
        };
        (lv, rv, cond)
    }

    fn emit_str_eq(&mut self, lp: ValueId, rp: ValueId, negate: bool) -> ValueId {
        let lp_data = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: lp, offset: 0 });
        let lp_len = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: lp, offset: 8 });
        let rp_data = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: rp, offset: 0 });
        let rp_len = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: rp, offset: 8 });
        let len_eq = self.ir.push_inst(
            self.cur_bb,
            IrType::I8,
            Op::ICmp(ICmpCond::Eq, lp_len, rp_len),
        );
        let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
        let false_v = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
        let true_v = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
        let hdr_bb = self.ir.create_block(&[IrType::I64]);
        let body_bb = self.ir.create_block(&[]);
        let done_bb = self.ir.create_block(&[IrType::I8]);
        let hdr_init = self.ir.push_args(&[zero]);
        let done_false = self.ir.push_args(&[false_v]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: len_eq,
                then_bb: hdr_bb,
                then_args: hdr_init,
                else_bb: done_bb,
                else_args: done_false,
            },
        );
        self.cur_bb = hdr_bb;
        self.ir.begin_block(hdr_bb);
        let idx = self.ir.block_param(hdr_bb, 0);
        let more = self.ir.push_inst(
            self.cur_bb,
            IrType::I8,
            Op::ICmp(ICmpCond::Ult, idx, lp_len),
        );
        let done_true = self.ir.push_args(&[true_v]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: more,
                then_bb: body_bb,
                then_args: ArgRange::EMPTY,
                else_bb: done_bb,
                else_args: done_true,
            },
        );
        self.cur_bb = body_bb;
        self.ir.begin_block(body_bb);
        let lb_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(lp_data, idx));
        let rb_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(rp_data, idx));
        let lb = self.ir.push_inst(
            self.cur_bb,
            IrType::I8,
            Op::Load {
                ptr: lb_ptr,
                offset: 0,
            },
        );
        let rb = self.ir.push_inst(
            self.cur_bb,
            IrType::I8,
            Op::Load {
                ptr: rb_ptr,
                offset: 0,
            },
        );
        let beq = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, lb, rb));
        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
        let next_i = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::Add(idx, one));
        let next_args = self.ir.push_args(&[next_i]);
        let done_false2 = self.ir.push_args(&[false_v]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: beq,
                then_bb: hdr_bb,
                then_args: next_args,
                else_bb: done_bb,
                else_args: done_false2,
            },
        );
        self.cur_bb = done_bb;
        self.ir.begin_block(done_bb);
        let eq_res = self.ir.block_param(done_bb, 0);
        if negate {
            let one8 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
            self.ir
                .push_inst(self.cur_bb, IrType::I8, Op::Xor(eq_res, one8))
        } else {
            eq_res
        }
    }

    fn emit_struct_eq(
        &mut self,
        lp: ValueId,
        rp: ValueId,
        struct_ty: TypeId,
        negate: bool,
    ) -> ValueId {
        let fields: Vec<(u32, TypeId)> = match &self.tmeta(struct_ty).kind {
            TypeKind::Struct(sm) => sm.fields.iter().map(|f| (f.offset, f.ty)).collect(),
            _ => return self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1)),
        };
        let mut acc = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
        for (off, fty) in fields {
            let fcmp = if matches!(self.tmeta(fty).kind, TypeKind::Struct(_)) {
                let off_v = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(off as i64));
                let lsub = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(lp, off_v));
                let rsub = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(rp, off_v));
                self.emit_struct_eq(lsub, rsub, fty, false)
            } else if let TypeKind::Array { elem, len } = self.tmeta(fty).kind {
                let off_v = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(off as i64));
                let lsub = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(lp, off_v));
                let rsub = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(rp, off_v));
                self.emit_array_eq(lsub, rsub, elem, len, false)
            } else {
                let fir = self.scalar_ty(fty);
                let lv = self.ir.push_inst(
                    self.cur_bb,
                    fir,
                    Op::Load {
                        ptr: lp,
                        offset: off as i32,
                    },
                );
                let rv = self.ir.push_inst(
                    self.cur_bb,
                    fir,
                    Op::Load {
                        ptr: rp,
                        offset: off as i32,
                    },
                );
                let base_ty = if (fty.0 as usize) < self.index.types.len() {
                    self.index.peel_distinct(fty)
                } else {
                    fty
                };
                if base_ty.is_float() {
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::FCmp(FCmpCond::Eq, lv, rv))
                } else {
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, lv, rv))
                }
            };
            acc = self
                .ir
                .push_inst(self.cur_bb, IrType::I8, Op::And(acc, fcmp));
        }
        if negate {
            let one = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
            self.ir
                .push_inst(self.cur_bb, IrType::I8, Op::Xor(acc, one))
        } else {
            acc
        }
    }

    fn emit_print_val(&mut self, expr: ExprId, spec: &str) {
        let raw_ty = self.typed.expr_types[expr.0 as usize];
        let at = if (raw_ty.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(raw_ty)
        } else {
            raw_ty
        };
        let v = self.lower_expr(expr);
        if spec == "?" {
            let val_ptr = if self.typed.is_scalar_ir(self.index, raw_ty) {
                let (sz, al) = {
                    let m = self.tmeta(raw_ty);
                    (m.size.max(8), m.align.max(8))
                };
                let slot = self.ir.new_slot(sz, al);
                let sp = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: 0,
                        val: v,
                    },
                );
                sp
            } else {
                v
            };
            let mut meta = Vec::new();
            self.encode_assert_type_desc(raw_ty, &mut meta);
            let did = DataId(self.rodata.len() as u32);
            let mlen = meta.len() as i64;
            self.rodata.push(meta);
            let mp = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(did));
            let ml = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(mlen));
            let r = self.ir.push_args(&[mp, ml, val_ptr]);
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::CallRuntime {
                    func: RuntimeFn::PrintDebugVal,
                    args: r,
                },
            );
            return;
        }
        if at == TypeId::STR || at == TypeId::STRING {
            let p = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: v, offset: 0 });
            let l = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: v, offset: 8 });
            let r = self.ir.push_args(&[p, l]);
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::CallRuntime {
                    func: RuntimeFn::PrintStr,
                    args: r,
                },
            );
        } else if at == TypeId::BOOL {
            let r = self.ir.push_args(&[v]);
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::CallRuntime {
                    func: RuntimeFn::PrintBool,
                    args: r,
                },
            );
        } else if at.is_float() {
            let v64 = self.coerce_value(v, TypeId::F64);
            if spec.is_empty() || spec == "?" {
                let r = self.ir.push_args(&[v64]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime {
                        func: RuntimeFn::PrintF64,
                        args: r,
                    },
                );
            } else {
                let did = DataId(self.rodata.len() as u32);
                self.rodata.push(spec.as_bytes().to_vec());
                let sp_p = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(did));
                let sp_l =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(spec.len() as i64));
                let r = self.ir.push_args(&[sp_p, sp_l, v64]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime {
                        func: RuntimeFn::PrintFormattedF64,
                        args: r,
                    },
                );
            }
        } else {
            let v64 = if at.is_unsigned_int() {
                self.coerce_value(v, TypeId::U64)
            } else {
                self.coerce_value(v, TypeId::I64)
            };
            if spec.is_empty() {
                let r = self.ir.push_args(&[v64]);
                let func = if at == TypeId::U64 {
                    RuntimeFn::PrintU64
                } else {
                    RuntimeFn::PrintI64
                };
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime { func, args: r },
                );
            } else {
                let did = DataId(self.rodata.len() as u32);
                self.rodata.push(spec.as_bytes().to_vec());
                let sp_p = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(did));
                let sp_l =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(spec.len() as i64));
                let r = self.ir.push_args(&[sp_p, sp_l, v64]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime {
                        func: RuntimeFn::PrintFormattedI64,
                        args: r,
                    },
                );
            }
        }
    }

    fn emit_fmt_val(&mut self, expr: ExprId, spec: &str) {
        if spec.is_empty()
            && let ResolvedCall::FmtMod { recv, kind } = self.typed.call_targets[expr.0 as usize]
        {
            match kind {
                crate::sema::FmtModKind::FloatPrec(n) => {
                    let s = format!(".{n}");
                    self.emit_print_val(recv, &s);
                }
                crate::sema::FmtModKind::IntPad(n) => {
                    let s = format!("0{n}");
                    self.emit_print_val(recv, &s);
                }
                crate::sema::FmtModKind::Hex => self.emit_print_val(recv, "x"),
                crate::sema::FmtModKind::HexUpper => self.emit_print_val(recv, "X"),
                crate::sema::FmtModKind::Bin => self.emit_print_val(recv, "b"),
                crate::sema::FmtModKind::Debug => self.emit_print_val(recv, "?"),
            }
            return;
        }
        self.emit_print_val(expr, spec);
    }

    fn emit_print_args(&mut self, call_args: &[CallArg], newline: bool) {
        let tmpl_span = if call_args.len() >= 2 {
            if let ExprKind::Str(sp) = self.ast.expr(call_args[0].expr).kind {
                if self.full_src[sp.start as usize..sp.end as usize].contains('%') {
                    Some(sp)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(sp) = tmpl_span {
            let raw = &self.full_src[sp.start as usize..sp.end as usize];
            let tmpl = unescape_string_literal(raw);
            let mut lit_buf = Vec::new();
            let mut arg_idx = 1usize;
            let emit_lit = |this: &mut Self, buf: &mut Vec<u8>| {
                if buf.is_empty() {
                    return;
                }
                let did = DataId(this.rodata.len() as u32);
                let len = buf.len() as i64;
                this.rodata.push(std::mem::take(buf));
                let dp = this
                    .ir
                    .push_inst(this.cur_bb, IrType::Ptr, Op::DataAddr(did));
                let lv = this
                    .ir
                    .push_inst(this.cur_bb, IrType::I64, Op::ConstInt(len));
                let r = this.ir.push_args(&[dp, lv]);
                this.ir.push_inst(
                    this.cur_bb,
                    IrType::Void,
                    Op::CallRuntime {
                        func: RuntimeFn::PrintStr,
                        args: r,
                    },
                );
            };
            crate::lexer::for_each_format_part(&tmpl, |part| match part {
                crate::lexer::FormatPart::Lit(chunk) => lit_buf.extend_from_slice(chunk),
                crate::lexer::FormatPart::Spec(spec) => {
                    emit_lit(self, &mut lit_buf);
                    if let Some(arg) = call_args.get(arg_idx) {
                        arg_idx += 1;
                        self.emit_fmt_val(arg.expr, spec);
                    }
                }
            });
            emit_lit(self, &mut lit_buf);
        } else {
            for (i, a) in call_args.iter().enumerate() {
                if i > 0 {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::PrintSpace,
                            args: ArgRange::EMPTY,
                        },
                    );
                }
                self.emit_fmt_val(a.expr, "");
            }
        }
        if newline {
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::CallRuntime {
                    func: RuntimeFn::PrintNewline,
                    args: ArgRange::EMPTY,
                },
            );
        }
    }

    fn encode_assert_type_desc(&self, ty: TypeId, out: &mut Vec<u8>) {
        let base_ty = if (ty.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(ty)
        } else {
            ty
        };
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        match base_ty {
            TypeId::I8 => out.push(0),
            TypeId::I16 => out.push(1),
            TypeId::I32 => out.push(2),
            TypeId::I64 => out.push(3),
            TypeId::U8 => out.push(4),
            TypeId::U16 => out.push(5),
            TypeId::U32 => out.push(6),
            TypeId::U64 => out.push(7),
            TypeId::F32 => out.push(8),
            TypeId::F64 => out.push(9),
            TypeId::BOOL => out.push(10),
            TypeId::STR | TypeId::STRING => out.push(11),
            _ => {
                let meta = self.tmeta(base_ty);
                match &meta.kind {
                    TypeKind::Struct(sm) => {
                        out.push(12);
                        let sname = if meta.name != SymId::INVALID {
                            self.index.interner.resolve(meta.name)
                        } else {
                            "Struct"
                        };
                        push_str(out, sname);
                        out.extend_from_slice(&(sm.fields.len() as u32).to_le_bytes());
                        for f in &sm.fields {
                            let fname = self.index.interner.resolve(f.name);
                            push_str(out, fname);
                            out.extend_from_slice(&f.offset.to_le_bytes());
                            self.encode_assert_type_desc(f.ty, out);
                        }
                    }
                    TypeKind::Enum(em) => {
                        out.push(13);
                        let ename = if meta.name != SymId::INVALID {
                            self.index.interner.resolve(meta.name)
                        } else {
                            "Enum"
                        };
                        push_str(out, ename);
                        let tag_sz = self.tmeta(em.repr_ty).size.clamp(1, 8) as u8;
                        out.push(tag_sz);
                        out.extend_from_slice(&(em.variants.len() as u32).to_le_bytes());
                        for v in &em.variants {
                            let vname = self.index.interner.resolve(v.name);
                            push_str(out, vname);
                            out.extend_from_slice(&v.tag.to_le_bytes());
                        }
                    }
                    TypeKind::Slice { elem, .. } | TypeKind::Vec(elem) => {
                        out.push(14);
                        let esz = self.tmeta(*elem).size;
                        out.extend_from_slice(&esz.to_le_bytes());
                        self.encode_assert_type_desc(*elem, out);
                    }
                    TypeKind::Array { elem, len } => {
                        out.push(15);
                        out.extend_from_slice(&len.to_le_bytes());
                        let esz = self.tmeta(*elem).size;
                        out.extend_from_slice(&esz.to_le_bytes());
                        self.encode_assert_type_desc(*elem, out);
                    }
                    TypeKind::Tuple(elems) => {
                        out.push(17);
                        out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
                        let mut offset = 0u32;
                        for &et in elems {
                            let em = self.tmeta(et);
                            offset = (offset + em.align - 1) & !(em.align - 1);
                            out.extend_from_slice(&offset.to_le_bytes());
                            self.encode_assert_type_desc(et, out);
                            offset += em.size;
                        }
                    }
                    TypeKind::Flags(fm) => {
                        self.encode_assert_type_desc(fm.repr_ty, out);
                    }
                    TypeKind::Ptr(_) => {
                        out.push(18);
                    }
                    _ => {
                        out.push(16);
                        out.extend_from_slice(&meta.size.to_le_bytes());
                    }
                }
            }
        }
    }

    fn format_span_loc(&self, span: Span) -> String {
        let start = (span.start as usize).min(self.full_src.len());
        let (line, col) = if let Some(starts) = self.index.file_line_starts.get(span.file.0 as usize)
            && !starts.is_empty()
        {
            let target = start as u32;
            let idx = match starts.binary_search(&target) {
                Ok(i) => i,
                Err(i) => i.saturating_sub(1),
            };
            let line_start = starts[idx] as usize;
            (idx + 1, start.saturating_sub(line_start) + 1)
        } else {
            let prefix = &self.full_src[..start];
            let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
            let col = prefix.rfind('\n').map(|p| start - p).unwrap_or(start + 1);
            (line, col)
        };
        if let Some(name) = self.index.file_names.get(span.file.0 as usize)
            && !name.is_empty()
        {
            format!("{name}:{line}:{col}")
        } else {
            format!("line {line}:{col}")
        }
    }

    fn emit_debug_expr(&mut self, expr: ExprId, call_span: Span) -> ValueId {
        let val = self.lower_expr(expr);
        let vty = self.typed.expr_types[expr.0 as usize];
        if val == ValueId::NONE || vty == TypeId::VOID || vty == TypeId::ERROR {
            return val;
        }
        let val_ptr = if self.typed.is_scalar_ir(self.index, vty) {
            let m = self.tmeta(vty);
            let slot = self.ir.new_slot(m.size.max(8), m.align.max(8));
            let sp = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: sp,
                    offset: 0,
                    val,
                },
            );
            sp
        } else {
            val
        };
        let loc_str = self.format_span_loc(call_span);
        let esp = self.ast.expr(expr).span;
        let expr_src = self
            .full_src
            .get(esp.start as usize..esp.end as usize)
            .unwrap_or("expr")
            .trim();
        let mut meta = Vec::new();
        let push_s = |buf: &mut Vec<u8>, s: &str| {
            let b = s.as_bytes();
            buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
            buf.extend_from_slice(b);
        };
        push_s(&mut meta, &loc_str);
        push_s(&mut meta, expr_src);
        self.encode_assert_type_desc(vty, &mut meta);
        let did = DataId(self.rodata.len() as u32);
        let mlen = meta.len() as i64;
        self.rodata.push(meta);
        let mp = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(did));
        let ml = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(mlen));
        let args = self.ir.push_args(&[mp, ml, val_ptr]);
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::CallRuntime {
                func: RuntimeFn::DebugPrint,
                args,
            },
        );
        val
    }

    fn emit_assert_fail_call(
        &mut self,
        call_args: &[CallArg],
        meta: Vec<u8>,
        extra_args: &[ValueId],
        func: RuntimeFn,
    ) {
        if call_args.len() >= 2 {
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::CallRuntime {
                    func: RuntimeFn::FmtBegin,
                    args: ArgRange::EMPTY,
                },
            );
            self.emit_print_args(&call_args[1..], false);
        }
        let did = DataId(self.rodata.len() as u32);
        let mlen = meta.len() as i64;
        self.rodata.push(meta);
        let mp = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(did));
        let ml = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(mlen));
        let mut all_args = Vec::with_capacity(2 + extra_args.len());
        all_args.push(mp);
        all_args.push(ml);
        all_args.extend_from_slice(extra_args);
        let r = self.ir.push_args(&all_args);
        self.ir
            .push_inst(self.cur_bb, IrType::Void, Op::CallRuntime { func, args: r });
        self.ir.set_term(self.cur_bb, Term::Unreachable);
    }

    fn lower_assert(&mut self, call_args: &[CallArg], call_span: Span) {
        if call_args.is_empty() {
            return;
        }
        let mut cond_eid = call_args[0].expr;
        while let ExprKind::Paren(inner) = self.ast.expr(cond_eid).kind {
            cond_eid = inner;
        }
        let expr_sp = self.ast.expr(cond_eid).span;
        let expr_src = self
            .full_src
            .get(expr_sp.start as usize..expr_sp.end as usize)
            .unwrap_or("condition")
            .trim();
        let loc_str = self.format_span_loc(call_span);
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };

        // Top-level binary comparison decomposition (`==`, `!=`, `<`, `<=`, `>`, `>=`).
        if let ExprKind::Binary(op, lhs, rhs) = self.ast.expr(cond_eid).kind {
            if matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ) && self.typed.call_targets[cond_eid.0 as usize] == ResolvedCall::None
            {
                let lty = self.typed.expr_types[lhs.0 as usize];
                let rty = self.typed.expr_types[rhs.0 as usize];
                let common_ty = if lty.can_widen_to(rty) { rty } else { lty };
                let is_scalar = self.typed.is_scalar_ir(self.index, common_ty);
                let lv_raw = self.lower_expr(lhs);
                let rv_raw = self.lower_expr(rhs);
                let (lv, rv, cond_val) = self.emit_cmp_vals(op, lty, rty, lv_raw, rv_raw);

                let ok_bb = self.ir.create_block(&[]);
                let fail_bb = self.ir.create_block(&[]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: cond_val,
                        then_bb: ok_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: fail_bb,
                        else_args: ArgRange::EMPTY,
                    },
                );

                self.ir.begin_block(fail_bb);
                self.cur_bb = fail_bb;
                let (lptr, rptr) = if is_scalar {
                    let sz = self.tmeta(common_ty).size.max(1);
                    let al = self.tmeta(common_ty).align.max(1);
                    let ls = self.ir.new_slot(sz, al);
                    let rs = self.ir.new_slot(sz, al);
                    let lp = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(ls));
                    let rp = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(rs));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: lp,
                            offset: 0,
                            val: lv,
                        },
                    );
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: rp,
                            offset: 0,
                            val: rv,
                        },
                    );
                    (lp, rp)
                } else {
                    (lv, rv)
                };

                let op_str = match op {
                    BinOp::Eq => "==",
                    BinOp::Ne => "!=",
                    BinOp::Lt => "<",
                    BinOp::Le => "<=",
                    BinOp::Gt => ">",
                    BinOp::Ge => ">=",
                    _ => "==",
                };
                let lsp = self.ast.expr(lhs).span;
                let rsp = self.ast.expr(rhs).span;
                let lhs_src = self
                    .full_src
                    .get(lsp.start as usize..lsp.end as usize)
                    .unwrap_or("left")
                    .trim();
                let rhs_src = self
                    .full_src
                    .get(rsp.start as usize..rsp.end as usize)
                    .unwrap_or("right")
                    .trim();

                let mut meta = Vec::new();
                push_str(&mut meta, &loc_str);
                push_str(&mut meta, expr_src);
                push_str(&mut meta, op_str);
                push_str(&mut meta, lhs_src);
                push_str(&mut meta, rhs_src);
                self.encode_assert_type_desc(common_ty, &mut meta);

                self.emit_assert_fail_call(
                    call_args,
                    meta,
                    &[lptr, rptr],
                    RuntimeFn::AssertFailCmp,
                );
                self.ir.begin_block(ok_bb);
                self.cur_bb = ok_bb;
                return;
            }
        }

        // General boolean assertion path.
        let cond_val = self.lower_expr(cond_eid);
        let ok_bb = self.ir.create_block(&[]);
        let fail_bb = self.ir.create_block(&[]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: cond_val,
                then_bb: ok_bb,
                then_args: ArgRange::EMPTY,
                else_bb: fail_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(fail_bb);
        self.cur_bb = fail_bb;
        let mut meta = Vec::new();
        push_str(&mut meta, &loc_str);
        push_str(&mut meta, expr_src);
        self.emit_assert_fail_call(call_args, meta, &[], RuntimeFn::AssertFailBool);
        self.ir.begin_block(ok_bb);
        self.cur_bb = ok_bb;
    }

    fn emit_array_eq(
        &mut self,
        lp: ValueId,
        rp: ValueId,
        elem_ty: TypeId,
        len: u32,
        invert: bool,
    ) -> ValueId {
        if len == 0 {
            return self.ir.push_inst(
                self.cur_bb,
                IrType::I8,
                Op::ConstInt(if invert { 0 } else { 1 }),
            );
        }
        let elem_sz = self.tmeta(elem_ty).size.max(1) as i64;
        let base_elem = if (elem_ty.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(elem_ty)
        } else {
            elem_ty
        };
        let elem_ir = self.scalar_ty(elem_ty);
        let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
        let end_v = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(len as i64));
        let hdr_bb = self.ir.create_block(&[IrType::I64]);
        let body_bb = self.ir.create_block(&[]);
        let step_bb = self.ir.create_block(&[]);
        let exit_bb = self.ir.create_block(&[IrType::I8]);
        let init_args = self.ir.push_args(&[zero]);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: hdr_bb,
                args: init_args,
            },
        );

        self.cur_bb = hdr_bb;
        self.ir.begin_block(hdr_bb);
        let idx = self.ir.block_param(hdr_bb, 0);
        let cond = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, idx, end_v));
        let eq_val = self.ir.push_inst(
            self.cur_bb,
            IrType::I8,
            Op::ConstInt(if invert { 0 } else { 1 }),
        );
        let eq_args = self.ir.push_args(&[eq_val]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond,
                then_bb: body_bb,
                then_args: ArgRange::EMPTY,
                else_bb: exit_bb,
                else_args: eq_args,
            },
        );

        self.cur_bb = body_bb;
        self.ir.begin_block(body_bb);
        let esz_v = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(elem_sz));
        let off = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::Mul(idx, esz_v));
        let ep_l = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(lp, off));
        let ep_r = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(rp, off));
        let lv = self.ir.push_inst(
            self.cur_bb,
            elem_ir,
            Op::Load {
                ptr: ep_l,
                offset: 0,
            },
        );
        let rv = self.ir.push_inst(
            self.cur_bb,
            elem_ir,
            Op::Load {
                ptr: ep_r,
                offset: 0,
            },
        );
        let same = if base_elem.is_float() {
            self.ir
                .push_inst(self.cur_bb, IrType::I8, Op::FCmp(FCmpCond::Eq, lv, rv))
        } else {
            self.ir
                .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, lv, rv))
        };
        let neq_val = self.ir.push_inst(
            self.cur_bb,
            IrType::I8,
            Op::ConstInt(if invert { 1 } else { 0 }),
        );
        let neq_args = self.ir.push_args(&[neq_val]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: same,
                then_bb: step_bb,
                then_args: ArgRange::EMPTY,
                else_bb: exit_bb,
                else_args: neq_args,
            },
        );

        self.cur_bb = step_bb;
        self.ir.begin_block(step_bb);
        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
        let next = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::Add(idx, one));
        let next_args = self.ir.push_args(&[next]);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: hdr_bb,
                args: next_args,
            },
        );

        self.cur_bb = exit_bb;
        self.ir.begin_block(exit_bb);
        self.ir.block_param(exit_bb, 0)
    }

    fn table_or_view_root_expr(&self, expr: ExprId) -> Option<ExprId> {
        if let ExprKind::Field(base, _) = self.ast.expr(expr).kind {
            match self.typed.field_targets[base.0 as usize] {
                ResolvedField::TableColGroup { root_expr, .. } => Some(root_expr),
                _ => Some(base),
            }
        } else {
            None
        }
    }

    fn emit_runtime_call_f32_compat(
        &mut self,
        rt: RuntimeFn,
        receiver: Option<ExprId>,
        call_args: &[CallArg],
        ir_ty: IrType,
    ) -> ValueId {
        if matches!(
            rt,
            RuntimeFn::MathSqrt
                | RuntimeFn::MathFloor
                | RuntimeFn::MathCeil
                | RuntimeFn::MathRound
                | RuntimeFn::MathTrunc
        ) && (ir_ty == IrType::F32 || ir_ty == IrType::F64)
        {
            let arg_expr = receiver.or_else(|| call_args.first().map(|a| a.expr));
            if let Some(ae) = arg_expr {
                let mut av = self.lower_expr(ae);
                if self.ir.val_ty(av) != ir_ty {
                    av = self.ir.push_inst(self.cur_bb, ir_ty, Op::FloatCast(av));
                }
                let op = match rt {
                    RuntimeFn::MathSqrt => Op::FSqrt(av),
                    RuntimeFn::MathFloor => Op::FFloor(av),
                    RuntimeFn::MathCeil => Op::FCeil(av),
                    RuntimeFn::MathRound => Op::FRound(av),
                    RuntimeFn::MathTrunc => Op::FTrunc(av),
                    _ => unreachable!(),
                };
                return self.ir.push_inst(self.cur_bb, ir_ty, op);
            }
        }
        let mut arg_vals = Vec::with_capacity(call_args.len() + usize::from(receiver.is_some()));
        if let Some(recv) = receiver {
            let rv = self.lower_expr(recv);
            let rv = if self.ir.val_ty(rv) == IrType::F32 {
                self.ir
                    .push_inst(self.cur_bb, IrType::F64, Op::FloatCast(rv))
            } else {
                rv
            };
            arg_vals.push(rv);
        }
        for a in call_args {
            let v = self.lower_expr(a.expr);
            let v = if self.ir.val_ty(v) == IrType::F32 {
                self.ir
                    .push_inst(self.cur_bb, IrType::F64, Op::FloatCast(v))
            } else {
                v
            };
            arg_vals.push(v);
        }
        let r = self.ir.push_args(&arg_vals);
        if ir_ty == IrType::F32 {
            let v64 = self.ir.push_inst(
                self.cur_bb,
                IrType::F64,
                Op::CallRuntime { func: rt, args: r },
            );
            self.ir
                .push_inst(self.cur_bb, IrType::F32, Op::FloatCast(v64))
        } else {
            self.ir
                .push_inst(self.cur_bb, ir_ty, Op::CallRuntime { func: rt, args: r })
        }
    }

    fn emit_col_ptr(&mut self, owner_ptr: ValueId, col_idx: usize, is_view: bool) -> ValueId {
        let base_off = if is_view {
            8i32
        } else {
            crate::runtime::TABLE_COL_PTRS_OFFSET as i32
        };
        self.ir.push_inst(
            self.cur_bb,
            IrType::Ptr,
            Op::Load {
                ptr: owner_ptr,
                offset: base_off + (col_idx as i32) * 8,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_col_group_transfer(
        &mut self,
        owner_ptr: ValueId,
        idx_64: ValueId,
        is_view: bool,
        owner_ty: TypeId,
        col_start: u16,
        col_count: u16,
        struct_ptr: ValueId,
        is_write: bool,
    ) {
        let mut last_esz: Option<(i64, ValueId)> = None;
        for k in 0..(col_count as usize) {
            let ci = (col_start as usize) + k;
            let (col_ty, rel_off) = if is_view {
                let TypeKind::View(vm) = &self.tmeta(owner_ty).kind else {
                    return;
                };
                let vc = &vm.columns[ci];
                (vc.ty, vc.struct_offset as i32)
            } else {
                let TypeKind::Table(tm) = &self.tmeta(owner_ty).kind else {
                    return;
                };
                let base_off = tm.cols[col_start as usize].struct_offset;
                let col = &tm.cols[ci];
                (col.ty, (col.struct_offset - base_off) as i32)
            };
            let col_ptr = self.emit_col_ptr(owner_ptr, ci, is_view);
            let esz = self.tmeta(col_ty).size.max(1) as i64;
            let byte_off = match last_esz {
                Some((prev_esz, prev_off)) if prev_esz == esz => prev_off,
                _ => {
                    let esz_v = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                    let off = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::Mul(idx_64, esz_v));
                    last_esz = Some((esz, off));
                    off
                }
            };
            let elem_ptr = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(col_ptr, byte_off));
            if !self.index.is_scalar_ir(col_ty) {
                let field_ptr = if rel_off == 0 {
                    struct_ptr
                } else {
                    let off_v =
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(rel_off as i64));
                    self.ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(struct_ptr, off_v))
                };
                let (dst, src) = if is_write {
                    (elem_ptr, field_ptr)
                } else {
                    (field_ptr, elem_ptr)
                };
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Memcpy {
                        dst,
                        src,
                        size: esz as u32,
                    },
                );
            } else {
                let ir_ty = self.scalar_ty(col_ty);
                if is_write {
                    let fv = self.ir.push_inst(
                        self.cur_bb,
                        ir_ty,
                        Op::Load {
                            ptr: struct_ptr,
                            offset: rel_off,
                        },
                    );
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: elem_ptr,
                            offset: 0,
                            val: fv,
                        },
                    );
                } else {
                    let fv = self.ir.push_inst(
                        self.cur_bb,
                        ir_ty,
                        Op::Load {
                            ptr: elem_ptr,
                            offset: 0,
                        },
                    );
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: struct_ptr,
                            offset: rel_off,
                            val: fv,
                        },
                    );
                }
            }
        }
    }

    fn emit_slice_header(&mut self, data_ptr: ValueId, len: ValueId) -> ValueId {
        let slot = self.ir.new_slot(16, 8);
        let sptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr: sptr,
                offset: 0,
                val: data_ptr,
            },
        );
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr: sptr,
                offset: 8,
                val: len,
            },
        );
        sptr
    }

    fn emit_sub_slice(
        &mut self,
        data_ptr: ValueId,
        len: ValueId,
        elem_ty: TypeId,
        lo: Option<ExprId>,
        hi: Option<ExprId>,
    ) -> ValueId {
        let (lv64_opt, rv64, ok, trap_idx) = match (lo, hi) {
            (None, None) => return self.emit_slice_header(data_ptr, len),
            (None, Some(h)) => {
                let rv64 = self.coerce_index_u64(h);
                let ok = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ule, rv64, len));
                (None, rv64, ok, rv64)
            }
            (Some(l), None) => {
                let lv64 = self.coerce_index_u64(l);
                let ok = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ule, lv64, len));
                (Some(lv64), len, ok, lv64)
            }
            (Some(l), Some(h)) => {
                let lv64 = self.coerce_index_u64(l);
                let rv64 = self.coerce_index_u64(h);
                let ok1 = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ule, lv64, rv64));
                let ok2 = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ule, rv64, len));
                let ok = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I8, Op::And(ok1, ok2));
                (Some(lv64), rv64, ok, rv64)
            }
        };
        let ok_bb = self.ir.create_block(&[]);
        let (trap_bb, trap_args) = self.get_bounds_trap_bb_vals(trap_idx, len);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: ok,
                then_bb: ok_bb,
                then_args: ArgRange::EMPTY,
                else_bb: trap_bb,
                else_args: trap_args,
            },
        );

        self.cur_bb = ok_bb;
        self.ir.begin_block(ok_bb);
        let (new_ptr, new_len) = match lv64_opt {
            None => (data_ptr, rv64),
            Some(lv64) => {
                let esz = self.tmeta(elem_ty).size.max(1) as i64;
                let byte_off = if esz == 1 {
                    lv64
                } else {
                    let esz_v = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                    self.ir
                        .push_inst(self.cur_bb, IrType::I64, Op::Mul(lv64, esz_v))
                };
                let new_ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(data_ptr, byte_off));
                let new_len = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Sub(rv64, lv64));
                (new_ptr, new_len)
            }
        };
        self.emit_slice_header(new_ptr, new_len)
    }

    fn lower_index(
        &mut self,
        eid: ExprId,
        base: ExprId,
        idx: ExprId,
        result_ty: TypeId,
    ) -> ValueId {
        match self.typed.field_targets[base.0 as usize] {
            ResolvedField::TableColGroup {
                root_expr,
                is_view,
                owner_ty,
                struct_ty,
                col_start,
                col_count,
                ..
            } => {
                let owner_ptr = self.lower_expr(root_expr);
                let iv64 = self.coerce_index_u64(idx);
                if !matches!(self.tmeta(self.typed.expr_types[idx.0 as usize]).kind, TypeKind::RowId(_)) {
                    self.emit_count_bounds_check(owner_ptr, iv64);
                }
                let smeta = self.tmeta(struct_ty);
                let slot = self.ir.new_slot(smeta.size.max(1), smeta.align);
                let dst_ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.emit_col_group_transfer(
                    owner_ptr, iv64, is_view, owner_ty, col_start, col_count, dst_ptr, false,
                );
                return dst_ptr;
            }
            ResolvedField::TableCol { col_idx, col_ty, .. }
            | ResolvedField::ViewCol { col_idx, col_ty, .. } => {
                if let Some(root) = self.table_or_view_root_expr(base) {
                    let is_view = matches!(
                        self.typed.field_targets[base.0 as usize],
                        ResolvedField::ViewCol { .. }
                    );
                    let owner = self.lower_expr(root);
                    if let Some((lo, hi)) = self.ast.as_slice_range(idx) {
                        let cnt32 = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I32,
                            Op::Load {
                                ptr: owner,
                                offset: 0,
                            },
                        );
                        let len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(cnt32));
                        let col = self.emit_col_ptr(owner, col_idx as usize, is_view);
                        return self.emit_sub_slice(col, len, col_ty, lo, hi);
                    }
                    let index = self.coerce_index_u64(idx);
                    if !matches!(self.tmeta(self.typed.expr_types[idx.0 as usize]).kind, TypeKind::RowId(_)) {
                        self.emit_count_bounds_check(owner, index);
                    }
                    let col = self.emit_col_ptr(owner, col_idx as usize, is_view);
                    if self.typed.is_scalar_ir(self.index, col_ty) {
                        return self.indexed_load(col, index, col_ty);
                    }
                    let size = self.tmeta(col_ty).size.max(1) as i64;
                    let size = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(size));
                    let off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(index, size));
                    return self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(col, off));
                }
            }
            _ => {}
        }

        let bty = self.typed.expr_types[base.0 as usize];
        // Map lookup `m[k]` -> `Option[V]` (or `Option[str]` for `Map[K, String]`).
        if let TypeKind::Map(key_ty, _val_ty) = self.tmeta(bty).kind {
            let mp = self.lower_expr(base);
            let arg_ty = self.typed.expr_types[idx.0 as usize];
            let eff_key_ty = if key_ty == TypeId::STRING && arg_ty == TypeId::STR {
                TypeId::STR
            } else {
                key_ty
            };
            let kv = self.lower_expr(idx);
            let kv = self.coerce_value(kv, eff_key_ty);
            let kp = self.spill_scalar_to_temp(kv, eff_key_ty);
            let om = self.tmeta(result_ty).clone();
            let slot = self.ir.new_slot(om.size.max(1), om.align);
            let opt_ptr = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            let p_off = align_up(1, om.align) as i64;
            let off_v = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(p_off));
            let out_p = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(opt_ptr, off_v));
            let r = self.ir.push_args(&[mp, kp, out_p]);
            let tag = self.ir.push_inst(
                self.cur_bb,
                IrType::I8,
                Op::CallRuntime {
                    func: RuntimeFn::MapGet,
                    args: r,
                },
            );
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: opt_ptr,
                    offset: 0,
                    val: tag,
                },
            );
            return opt_ptr;
        }
        // Handle lookup `t[h]` -> `Option[Row]`!
        if let TypeKind::Table(tm) = self.tmeta(bty).kind.clone() {
            let tbl_ptr = self.lower_expr(base);
            let hval = self.lower_expr(idx);
            let h64 = self.coerce_value(hval, TypeId::U64);
            let rargs = self.ir.push_args(&[tbl_ptr, h64]);
            let dense = self.ir.push_inst(
                self.cur_bb,
                IrType::I64,
                Op::CallRuntime {
                    func: RuntimeFn::TableResolveHandle,
                    args: rargs,
                },
            );
            let opt_meta = self.tmeta(result_ty).clone();
            let slot = self.ir.new_slot(opt_meta.size.max(1), opt_meta.align);
            let opt_ptr = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            let zero64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
            let valid = self.ir.push_inst(
                self.cur_bb,
                IrType::I8,
                Op::ICmp(ICmpCond::Sge, dense, zero64),
            );
            let ok_bb = self.ir.create_block(&[]);
            let none_bb = self.ir.create_block(&[]);
            let join_bb = self.ir.create_block(&[]);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: valid,
                    then_bb: ok_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb: none_bb,
                    else_args: ArgRange::EMPTY,
                },
            );
            self.cur_bb = ok_bb;
            self.ir.begin_block(ok_bb);
            let one8 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: opt_ptr,
                    offset: 0,
                    val: one8,
                },
            );
            let p_off = align_up(1, opt_meta.align) as i64;
            let p_off_v = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(p_off));
            let row_dst = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(opt_ptr, p_off_v));
            self.emit_table_gather_row(tbl_ptr, dense, &tm, row_dst);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: join_bb,
                    args: ArgRange::EMPTY,
                },
            );

            self.cur_bb = none_bb;
            self.ir.begin_block(none_bb);
            let zero8 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: opt_ptr,
                    offset: 0,
                    val: zero8,
                },
            );
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: join_bb,
                    args: ArgRange::EMPTY,
                },
            );

            self.cur_bb = join_bb;
            self.ir.begin_block(join_bb);
            return opt_ptr;
        }

        // Sub-slicing `s[a..b]`, `s[..b]`, `s[a..]`, `s[..]` on slices, `Vec[T]`, `[T, N]`, `str`, `String`!
        if let Some((lo, hi)) = self.ast.as_slice_range(idx) {
            let (elem_ty, arr_len) = match self.tmeta(bty).kind {
                TypeKind::Slice { elem, .. } | TypeKind::Vec(elem) => (elem, None),
                TypeKind::Array { elem, len } => (elem, Some(len)),
                _ => (TypeId::U8, None),
            };
            let bptr = self.lower_expr(base);
            let (data_ptr, len) = if let Some(alen) = arr_len {
                let lv = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(alen as i64));
                (bptr, lv)
            } else {
                let dp = self.ir.push_inst(
                    self.cur_bb,
                    IrType::Ptr,
                    Op::Load {
                        ptr: bptr,
                        offset: 0,
                    },
                );
                let ln = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    Op::Load {
                        ptr: bptr,
                        offset: 8,
                    },
                );
                (dp, ln)
            };
            return self.emit_sub_slice(data_ptr, len, elem_ty, lo, hi);
        }

        // Element indexing `s[i]` / `vec[i]` / `arr[i]` / `str[i]` / `@simd` array!
        let (elem_ty, arr_len) = match self.tmeta(bty).kind {
            TypeKind::Slice { elem, .. } | TypeKind::Vec(elem) => (elem, None),
            TypeKind::Array { elem, len } => (elem, Some(len)),
            TypeKind::SimdVec { elem, len } => (elem, Some(len as u32)),
            TypeKind::Distinct {
                underlying,
                is_simd: true,
            } => match self.tmeta(underlying).kind {
                TypeKind::Array { elem, len } => (elem, Some(len)),
                _ => (TypeId::I32, None),
            },
            TypeKind::Primitive if bty == TypeId::STR => (TypeId::U8, None),
            _ => (TypeId::I32, None),
        };
        let bptr = self.lower_expr(base);
        let iv64 = self.coerce_index_u64(idx);
        let proven = self.typed.is_expr_in_bounds(eid);
        if arr_len.is_none() && self.typed.is_scalar_ir(self.index, elem_ty) {
            let data = if proven {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Ptr,
                    Op::Load { ptr: bptr, offset: 0 },
                )
            } else {
                self.checked_data_ptr(bptr, iv64)
            };
            return self.indexed_load(data, iv64, elem_ty);
        }
        if let Some(alen) = arr_len
            && self.typed.is_scalar_ir(self.index, elem_ty)
            && let Some(cidx) = self.const_int_expr(idx)
            && cidx >= 0
            && (cidx as u64) < (alen as u64)
        {
            let esz = self.tmeta(elem_ty).size as i64;
            if let Ok(offset) = i32::try_from(cidx * esz) {
                return self.ir.push_inst(
                    self.cur_bb,
                    self.scalar_ty(elem_ty),
                    Op::Load { ptr: bptr, offset },
                );
            }
        }
        if let Some(alen) = arr_len
            && self.typed.is_scalar_ir(self.index, elem_ty)
            && (proven || self.is_statically_in_bounds(idx, alen))
        {
            return self.indexed_load(bptr, iv64, elem_ty);
        }
        let eptr = if let Some(alen) = arr_len {
            if proven || self.is_statically_in_bounds(idx, alen) {
                self.emit_unchecked_elem_ptr(bptr, iv64, elem_ty)
            } else {
                self.emit_array_bounds_checked_elem_ptr(bptr, alen, iv64, elem_ty)
            }
        } else if proven {
            let data = self.ir.push_inst(
                self.cur_bb,
                IrType::Ptr,
                Op::Load { ptr: bptr, offset: 0 },
            );
            self.emit_unchecked_elem_ptr(data, iv64, elem_ty)
        } else {
            self.emit_bounds_checked_elem_ptr(bptr, iv64, elem_ty)
        };
        if self.typed.is_scalar_ir(self.index, elem_ty) {
            self.ir.push_inst(
                self.cur_bb,
                self.scalar_ty(elem_ty),
                Op::Load {
                    ptr: eptr,
                    offset: 0,
                },
            )
        } else {
            eptr
        }
    }

    /// O(1) static bounds proof for power-of-two fixed arrays (`u8` into `N >= 256`,
    /// `u16` into `N >= 65536`, or `x & mask` where `0 <= mask < N`).
    fn is_statically_in_bounds(&self, idx: ExprId, alen: u32) -> bool {
        if alen == 0 || !alen.is_power_of_two() {
            return false;
        }
        let ity = self.typed.expr_types[idx.0 as usize];
        if (ity == TypeId::U8 && alen >= 256) || (ity == TypeId::U16 && alen >= 65536) {
            return true;
        }
        if let ExprKind::Binary(BinOp::BitAnd, l, r) = self.ast.expr(idx).kind {
            if let Some(m) = self.const_int_expr(l).or_else(|| self.const_int_expr(r)) {
                return m >= 0 && (m as u64) < (alen as u64);
            }
        }
        false
    }

    fn indexed_load(&mut self, base: ValueId, index: ValueId, ty: TypeId) -> ValueId {
        let ty = self.scalar_ty(ty);
        let esz = ty.byte_size() as i64;
        let off = if esz == 1 {
            index
        } else {
            let sh = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz.trailing_zeros() as i64));
            self.ir.push_inst(self.cur_bb, IrType::I64, Op::Shl(index, sh))
        };
        let addr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(base, off));
        self.ir.push_inst(self.cur_bb, ty, Op::Load { ptr: addr, offset: 0 })
    }

    fn emit_table_gather_row(
        &mut self,
        tbl_ptr: ValueId,
        dense_idx_64: ValueId,
        tm: &TableMeta,
        dst_row_ptr: ValueId,
    ) {
        for (ci, col) in tm.cols.iter().enumerate() {
            let col_ptr = self.emit_col_ptr(tbl_ptr, ci, false);
            let esz = col.elem_size.max(1) as i64;
            let esz_v = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
            let off = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::Mul(dense_idx_64, esz_v));
            let src = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(col_ptr, off));
            let cv = self.ir.push_inst(
                self.cur_bb,
                self.scalar_ty(col.ty),
                Op::Load {
                    ptr: src,
                    offset: 0,
                },
            );
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: dst_row_ptr,
                    offset: col.struct_offset as i32,
                    val: cv,
                },
            );
        }
    }

    fn atomic_pack_val(&mut self, val: ValueId, elem_ty: TypeId) -> ValueId {
        match elem_ty {
            TypeId::BOOL => self.ir.push_inst(self.cur_bb, IrType::I32, Op::ZExt(val)),
            TypeId::F32 => {
                let slot = self.ir.new_slot(4, 4);
                let sp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: 0,
                        val,
                    },
                );
                self.ir
                    .push_inst(self.cur_bb, IrType::I32, Op::Load { ptr: sp, offset: 0 })
            }
            TypeId::F64 => {
                let slot = self.ir.new_slot(8, 8);
                let sp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: 0,
                        val,
                    },
                );
                self.ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: sp, offset: 0 })
            }
            _ => val,
        }
    }

    fn atomic_unpack_val(&mut self, raw: ValueId, elem_ty: TypeId) -> ValueId {
        match elem_ty {
            TypeId::BOOL => self.ir.push_inst(self.cur_bb, IrType::I8, Op::Trunc(raw)),
            TypeId::F32 => {
                let slot = self.ir.new_slot(4, 4);
                let sp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: 0,
                        val: raw,
                    },
                );
                self.ir
                    .push_inst(self.cur_bb, IrType::F32, Op::Load { ptr: sp, offset: 0 })
            }
            TypeId::F64 => {
                let slot = self.ir.new_slot(8, 8);
                let sp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: 0,
                        val: raw,
                    },
                );
                self.ir
                    .push_inst(self.cur_bb, IrType::F64, Op::Load { ptr: sp, offset: 0 })
            }
            _ => raw,
        }
    }

    fn spill_scalar_to_temp(&mut self, val: ValueId, ty: TypeId) -> ValueId {
        if !self.typed.is_scalar_ir(self.index, ty) {
            return val;
        }
        let m = self.tmeta(ty);
        let slot = self.ir.new_slot(m.size.max(1), m.align.max(1));
        let p = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr: p,
                offset: 0,
                val,
            },
        );
        p
    }

    fn lower_call(
        &mut self,
        eid: ExprId,
        args: IdRange,
        spread: Option<StructSpread>,
        ty: TypeId,
        ir_ty: IrType,
        dest: Option<(ValueId, TypeId)>,
    ) -> ValueId {
        let call_args: &[CallArg] = &self.ast.call_args[args.as_usize()];
        match self.typed.call_targets[eid.0 as usize] {
            ResolvedCall::ComptimeInt(val) => {
                self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(val))
            }
            ResolvedCall::ComptimeStr(idx) => {
                let s = self
                    .typed
                    .comptime_strs
                    .get(idx as usize)
                    .map(|s| s.as_bytes())
                    .unwrap_or(b"");
                let len = s.len() as i64;
                let data_id = DataId(self.rodata.len() as u32);
                self.rodata.push(s.to_vec());
                let slot = self.ir.new_slot(16, 8);
                let sptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let dptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(data_id));
                let lval = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(len));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sptr,
                        offset: 0,
                        val: dptr,
                    },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sptr,
                        offset: 8,
                        val: lval,
                    },
                );
                sptr
            }
            ResolvedCall::Noop => ValueId::NONE,
            ResolvedCall::FlagsBits(recv) => self.lower_expr(recv),
            ResolvedCall::TaskJoin(recv) => self.lower_task_join(recv),
            ResolvedCall::TaskJoinAll { elem_ty } => {
                self.lower_task_join_all(call_args[0].expr, elem_ty)
            }
            ResolvedCall::TaskTryTake(recv) => self.lower_task_try_take(recv, ty),
            ResolvedCall::TaskCancel(recv) => {
                let task_ptr = self.lower_expr(recv);
                let r = self.ir.push_args(&[task_ptr]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime {
                        func: RuntimeFn::TaskCancel,
                        args: r,
                    },
                );
                ValueId::NONE
            }
            ResolvedCall::TaskIsCancelled => {
                let r = self.ir.push_args(&[]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::CallRuntime {
                        func: RuntimeFn::TaskIsCancelled,
                        args: r,
                    },
                )
            }
            ResolvedCall::FlagsHas(recv) => {
                let rv = self.lower_expr(recv);
                let mv = self.lower_expr(call_args[0].expr);
                let fty = self.ir.val_ty(rv);
                let masked = self.ir.push_inst(self.cur_bb, fty, Op::And(rv, mv));
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, masked, mv))
            }
            ResolvedCall::DistinctInit(tid) => {
                if args.len == 0 {
                    return ValueId::NONE;
                }
                let aexpr = self.ast.call_args[args.start as usize].expr;
                let v = self.lower_expr(aexpr);
                let underlying = self.index.peel_distinct(tid);
                self.coerce_value(v, underlying)
            }
            ResolvedCall::SimdSplat(tid) => {
                let (lane_ty, lanes) = self.simd_shape(tid).unwrap();
                let meta = self.tmeta(tid);
                let (sz, al) = (meta.size, meta.align);
                let aexpr = self.ast.call_args[args.start as usize].expr;
                let s_raw = self.lower_expr(aexpr);
                let s = self.coerce_value(s_raw, lane_ty);
                let slot = self.ir.new_slot(sz.max(1), al.max(1));
                let dst = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                if sz >= 16 && sz % 16 == 0 {
                    let vlane = match lane_ty {
                        TypeId::F32 => V128Lane::F32x4,
                        TypeId::F64 => V128Lane::F64x2,
                        TypeId::I64 | TypeId::U64 => V128Lane::I64x2,
                        TypeId::I32 | TypeId::U32 => V128Lane::I32x4,
                        TypeId::I16 | TypeId::U16 => V128Lane::I16x8,
                        _ => V128Lane::I8x16,
                    };
                    let sv = self
                        .ir
                        .push_inst(self.cur_bb, IrType::V128(vlane), Op::VSplat(s));
                    for c in 0..(sz / 16) as i32 {
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::VStore {
                                ptr: dst,
                                offset: c * 16,
                                val: sv,
                            },
                        );
                    }
                } else {
                    let esz = self.tmeta(lane_ty).size as i32;
                    for i in 0..lanes as i32 {
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: dst,
                                offset: i * esz,
                                val: s,
                            },
                        );
                    }
                }
                dst
            }
            ResolvedCall::SimdLoad(tid) => {
                let (_, lanes) = self.simd_shape(tid).unwrap();
                let meta = self.tmeta(tid);
                let (sz, al) = (meta.size, meta.align);
                let aexpr = self.ast.call_args[args.start as usize].expr;
                let aty = self.typed.expr_types[aexpr.0 as usize];
                let arg_ptr = self.lower_expr(aexpr);
                let data_ptr = match self.tmeta(aty).kind {
                    TypeKind::Array { len, .. } => {
                        if len < lanes as u32 {
                            let trap_bb = self.get_bounds_trap_bb();
                            self.ir.set_term(
                                self.cur_bb,
                                Term::Br {
                                    target: trap_bb,
                                    args: ArgRange::EMPTY,
                                },
                            );
                        }
                        arg_ptr
                    }
                    _ => {
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load {
                                ptr: arg_ptr,
                                offset: 0,
                            },
                        );
                        let slen = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load {
                                ptr: arg_ptr,
                                offset: 8,
                            },
                        );
                        let need = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(lanes as i64));
                        let ok = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Uge, slen, need),
                        );
                        let ok_bb = self.ir.create_block(&[]);
                        let trap_bb = self.get_bounds_trap_bb();
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond: ok,
                                then_bb: ok_bb,
                                then_args: ArgRange::EMPTY,
                                else_bb: trap_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = ok_bb;
                        self.ir.begin_block(ok_bb);
                        dp
                    }
                };
                let slot = self.ir.new_slot(sz.max(1), al.max(1));
                let dst = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                if sz >= 16 && sz % 16 == 0 {
                    for c in 0..(sz / 16) as i32 {
                        let off = c * 16;
                        let v = self.ir.push_inst(
                            self.cur_bb,
                            IrType::V128(V128Lane::I8x16),
                            Op::VLoad {
                                ptr: data_ptr,
                                offset: off,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::VStore {
                                ptr: dst,
                                offset: off,
                                val: v,
                            },
                        );
                    }
                } else {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Memcpy {
                            dst,
                            src: data_ptr,
                            size: sz,
                        },
                    );
                }
                dst
            }
            ResolvedCall::SimdStore { recv, ty } => {
                let (_, lanes) = self.simd_shape(ty).unwrap();
                let sz = self.tmeta(ty).size;
                let src_ptr = self.lower_expr(recv);
                let aexpr = self.ast.call_args[args.start as usize].expr;
                let aty = self.typed.expr_types[aexpr.0 as usize];
                let arg_ptr = self.lower_expr(aexpr);
                let data_ptr = match self.tmeta(aty).kind {
                    TypeKind::Array { len, .. } => {
                        if len < lanes as u32 {
                            let trap_bb = self.get_bounds_trap_bb();
                            self.ir.set_term(
                                self.cur_bb,
                                Term::Br {
                                    target: trap_bb,
                                    args: ArgRange::EMPTY,
                                },
                            );
                        }
                        arg_ptr
                    }
                    _ => {
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load {
                                ptr: arg_ptr,
                                offset: 0,
                            },
                        );
                        let slen = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load {
                                ptr: arg_ptr,
                                offset: 8,
                            },
                        );
                        let need = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(lanes as i64));
                        let ok = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Uge, slen, need),
                        );
                        let ok_bb = self.ir.create_block(&[]);
                        let trap_bb = self.get_bounds_trap_bb();
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond: ok,
                                then_bb: ok_bb,
                                then_args: ArgRange::EMPTY,
                                else_bb: trap_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = ok_bb;
                        self.ir.begin_block(ok_bb);
                        dp
                    }
                };
                if sz >= 16 && sz % 16 == 0 {
                    for c in 0..(sz / 16) as i32 {
                        let off = c * 16;
                        let v = self.ir.push_inst(
                            self.cur_bb,
                            IrType::V128(V128Lane::I8x16),
                            Op::VLoad {
                                ptr: src_ptr,
                                offset: off,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::VStore {
                                ptr: data_ptr,
                                offset: off,
                                val: v,
                            },
                        );
                    }
                } else {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Memcpy {
                            dst: data_ptr,
                            src: src_ptr,
                            size: sz,
                        },
                    );
                }
                ValueId::NONE
            }
            ResolvedCall::ArrayAsSlice { recv, len, .. } => {
                let arr_ptr = self.lower_expr(recv);
                self.emit_array_to_slice(arr_ptr, len)
            }
            ResolvedCall::TableColAsSlice {
                col_expr,
                col_idx,
                is_view,
                ..
            } => {
                let root_expr = self.table_or_view_root_expr(col_expr).unwrap_or(col_expr);
                let root_ptr = self.lower_expr(root_expr);
                let cnt32 = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I32,
                    Op::Load {
                        ptr: root_ptr,
                        offset: 0,
                    },
                );
                let cnt64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(cnt32));
                let col_ptr = if is_view {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::Load {
                            ptr: root_ptr,
                            offset: 8 + (col_idx as i32) * 8,
                        },
                    )
                } else {
                    self.emit_col_ptr(root_ptr, col_idx as usize, false)
                };
                let slot = self.ir.new_slot(16, 8);
                let sp = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: 0,
                        val: col_ptr,
                    },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: 8,
                        val: cnt64,
                    },
                );
                sp
            }
            ResolvedCall::ColReduce {
                col_expr,
                col_idx,
                col_ty,
                is_view,
                op,
            } => {
                let root_expr = self.table_or_view_root_expr(col_expr).unwrap_or(col_expr);
                let root_ptr = self.lower_expr(root_expr);
                let cnt32 = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I32,
                    Op::Load {
                        ptr: root_ptr,
                        offset: 0,
                    },
                );
                let cnt64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(cnt32));
                let col_ptr = if is_view {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::Load {
                            ptr: root_ptr,
                            offset: 8 + (col_idx as i32) * 8,
                        },
                    )
                } else {
                    self.emit_col_ptr(root_ptr, col_idx as usize, false)
                };
                let (ret_ty, init_v) = match op {
                    ColReduceOp::Sum => (col_ty, self.reduction_identity(ReduceOp::Sum, col_ty)),
                    ColReduceOp::Min => (col_ty, self.reduction_identity(ReduceOp::Min, col_ty)),
                    ColReduceOp::Max => (col_ty, self.reduction_identity(ReduceOp::Max, col_ty)),
                    ColReduceOp::Any => (
                        TypeId::BOOL,
                        self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0)),
                    ),
                    ColReduceOp::All => (
                        TypeId::BOOL,
                        self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1)),
                    ),
                    ColReduceOp::Count => (
                        TypeId::U64,
                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0)),
                    ),
                };
                let ret_ir = self.scalar_ty(ret_ty);
                let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                let hdr_bb = self.ir.create_block(&[IrType::I64, ret_ir]);
                let body_bb = self.ir.create_block(&[]);
                let exit_bb = self.ir.create_block(&[ret_ir]);
                let init_args = self.ir.push_args(&[zero, init_v]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: hdr_bb,
                        args: init_args,
                    },
                );
                self.cur_bb = hdr_bb;
                self.ir.begin_block(hdr_bb);
                let idx_v = self.ir.block_param(hdr_bb, 0);
                let acc_v = self.ir.block_param(hdr_bb, 1);
                let cond = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::ICmp(ICmpCond::Ult, idx_v, cnt64),
                );
                let exit_args = self.ir.push_args(&[acc_v]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond,
                        then_bb: body_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: exit_bb,
                        else_args: exit_args,
                    },
                );
                self.cur_bb = body_bb;
                self.ir.begin_block(body_bb);
                let esz = self.tmeta(col_ty).size.max(1) as i64;
                let esz_v = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                let byte_off = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Mul(idx_v, esz_v));
                let eptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(col_ptr, byte_off));
                let elem_v = self.ir.push_inst(
                    self.cur_bb,
                    self.scalar_ty(col_ty),
                    Op::Load {
                        ptr: eptr,
                        offset: 0,
                    },
                );
                let next_acc = match op {
                    ColReduceOp::Sum => {
                        self.combine_reduction(ReduceOp::Sum, col_ty, acc_v, elem_v)
                    }
                    ColReduceOp::Min => {
                        self.combine_reduction(ReduceOp::Min, col_ty, acc_v, elem_v)
                    }
                    ColReduceOp::Max => {
                        self.combine_reduction(ReduceOp::Max, col_ty, acc_v, elem_v)
                    }
                    ColReduceOp::Any => {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I8, Op::Or(acc_v, elem_v))
                    }
                    ColReduceOp::All => {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I8, Op::And(acc_v, elem_v))
                    }
                    ColReduceOp::Count => {
                        let z8 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                        let nz = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ne, elem_v, z8),
                        );
                        let inc = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(nz));
                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(acc_v, inc))
                    }
                };
                let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                let next_idx = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Add(idx_v, one));
                let back_args = self.ir.push_args(&[next_idx, next_acc]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: hdr_bb,
                        args: back_args,
                    },
                );
                self.cur_bb = exit_bb;
                self.ir.begin_block(exit_bb);
                self.ir.block_param(exit_bb, 0)
            }
            ResolvedCall::ColMaskMethod {
                mask_expr,
                is_view,
                op,
                ..
            } => {
                self.lower_col_mask_method(mask_expr, is_view, op, ty)
            }
            ResolvedCall::ArrayLen(n) => {
                self.ir
                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(n as i64))
            }
            ResolvedCall::AsBytes { arg, arg_ty } => {
                let val = self.lower_expr(arg);
                let meta = self.tmeta(arg_ty);
                let size = meta.size;
                let align = meta.align.max(1);
                let ptr = if self.ir.val_ty(val) == IrType::Ptr {
                    val
                } else {
                    let slot = self.ir.new_slot(size.max(1), align);
                    let sp = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: sp,
                            offset: 0,
                            val,
                        },
                    );
                    sp
                };
                self.emit_array_to_slice(ptr, size)
            }
            ResolvedCall::ArraySplat(arr_ty) => {
                if args.len == 0 {
                    return ValueId::NONE;
                }
                let val_expr = self.ast.call_args[args.start as usize].expr;
                self.lower_array_repeat(val_expr, arr_ty, dest)
            }
            ResolvedCall::Uninit(uninit_ty) => {
                if self.typed.is_scalar_ir(self.index, uninit_ty) {
                    match lower_scalar_type(self.index, uninit_ty) {
                        IrType::F32 => self.ir.push_inst(self.cur_bb, IrType::F32, Op::ConstFloat(0)),
                        IrType::F64 => self.ir.push_inst(self.cur_bb, IrType::F64, Op::ConstFloat(0)),
                        scalar_ty => self.ir.push_inst(self.cur_bb, scalar_ty, Op::ConstInt(0)),
                    }
                } else if let Some((dp, dt)) = dest {
                    if dt == uninit_ty {
                        dp
                    } else {
                        let m = self.tmeta(uninit_ty);
                        let slot = self.ir.new_slot(m.size.max(1), m.align);
                        self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                    }
                } else {
                    let m = self.tmeta(uninit_ty);
                    let slot = self.ir.new_slot(m.size.max(1), m.align);
                    self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                }
            }
            ResolvedCall::SimdStreamFence => {
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::StoreFence);
                self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0))
            }
            ResolvedCall::MaskMethod { recv, lanes, op } => {
                let mv = self.lower_expr(recv);
                match op {
                    MaskOp::Bits => {
                        if lanes > 32 {
                            mv
                        } else {
                            self.ir.push_inst(self.cur_bb, IrType::I32, Op::Trunc(mv))
                        }
                    }
                    MaskOp::Any => {
                        let z = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                        self.ir
                            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ne, mv, z))
                    }
                    MaskOp::All => {
                        let full = if lanes >= 64 {
                            -1i64
                        } else {
                            ((1u64 << lanes) - 1) as i64
                        };
                        let fc = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(full));
                        self.ir
                            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, mv, fc))
                    }
                    MaskOp::Count => self.ir.push_inst(self.cur_bb, IrType::I32, Op::Popcnt(mv)),
                    MaskOp::First => {
                        let slot = self.ir.new_slot(8, 4);
                        let opt_ptr =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let z64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                        let has_bit = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ne, mv, z64),
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: opt_ptr,
                                offset: 0,
                                val: has_bit,
                            },
                        );
                        let set_bb = self.ir.create_block(&[]);
                        let done_bb = self.ir.create_block(&[]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond: has_bit,
                                then_bb: set_bb,
                                then_args: ArgRange::EMPTY,
                                else_bb: done_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = set_bb;
                        self.ir.begin_block(set_bb);
                        let tz = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Ctz(mv));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: opt_ptr,
                                offset: 4,
                                val: tz,
                            },
                        );
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: done_bb,
                                args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = done_bb;
                        self.ir.begin_block(done_bb);
                        opt_ptr
                    }
                    MaskOp::Select => {
                        let a_e = self.ast.call_args[args.start as usize].expr;
                        let b_e = self.ast.call_args[args.start as usize + 1].expr;
                        let a_ptr = self.lower_expr(a_e);
                        let b_ptr = self.lower_expr(b_e);
                        let sel_ty = self.typed.expr_types[a_e.0 as usize];
                        let (lane_ty, _) = self.simd_shape(sel_ty).unwrap();
                        let meta = self.tmeta(sel_ty);
                        let (sz, al) = (meta.size, meta.align);
                        let slot = self.ir.new_slot(sz.max(1), al.max(1));
                        let dst = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let esz = self.tmeta(lane_ty).size as i32;
                        let int_ir = match esz {
                            1 => IrType::I8,
                            2 => IrType::I16,
                            4 => IrType::I32,
                            _ => IrType::I64,
                        };
                        let one64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                        let zero64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                        for i in 0..lanes as i32 {
                            let off = i * esz;
                            let la = self.ir.push_inst(
                                self.cur_bb,
                                int_ir,
                                Op::Load { ptr: a_ptr, offset: off },
                            );
                            let lb = self.ir.push_inst(
                                self.cur_bb,
                                int_ir,
                                Op::Load { ptr: b_ptr, offset: off },
                            );
                            let shifted = if i == 0 {
                                mv
                            } else {
                                let sh = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(i as i64));
                                self.ir.push_inst(self.cur_bb, IrType::I64, Op::LShr(mv, sh))
                            };
                            let bit = self.ir.push_inst(self.cur_bb, IrType::I64, Op::And(shifted, one64));
                            let cond = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ne, bit, zero64));
                            let sel = self.ir.push_inst(
                                self.cur_bb,
                                int_ir,
                                Op::Select { cond, a: la, b: lb },
                            );
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store { ptr: dst, offset: off, val: sel },
                            );
                        }
                        dst
                    }
                }
            }
            ResolvedCall::SimdCompact { recv, ty, lanes } => {
                let src_ptr = self.lower_expr(recv);
                let mask_e = self.ast.call_args[args.start as usize].expr;
                let mask_bits = self.lower_expr(mask_e);
                let (lane_ty, _) = self.simd_shape(ty).unwrap();
                let meta = self.tmeta(ty);
                let (sz, al) = (meta.size, meta.align);
                let esz = self.tmeta(lane_ty).size as i64;
                let count_off = align_up(sz, 4);
                let t_al = al.max(4);
                let t_sz = align_up(count_off + 4, t_al);
                let slot = self.ir.new_slot(t_sz.max(1), t_al);
                let dst = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::MemZero { dst, size: sz },
                );
                let int_ir = match esz {
                    1 => IrType::I8,
                    2 => IrType::I16,
                    4 => IrType::I32,
                    _ => IrType::I64,
                };
                let cond_bb = self.ir.create_block(&[IrType::I64, IrType::I64]);
                let body_bb = self.ir.create_block(&[]);
                let done_bb = self.ir.create_block(&[]);
                let z64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                let init_args = self.ir.push_args(&[mask_bits, z64]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: cond_bb,
                        args: init_args,
                    },
                );

                self.cur_bb = cond_bb;
                self.ir.begin_block(cond_bb);
                let b = self.ir.block_param(cond_bb, 0);
                let out_idx = self.ir.block_param(cond_bb, 1);
                let z0 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                let more = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ne, b, z0));
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: more,
                        then_bb: body_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: done_bb,
                        else_args: ArgRange::EMPTY,
                    },
                );

                self.cur_bb = body_bb;
                self.ir.begin_block(body_bb);
                let lane32 = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Ctz(b));
                let lane64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(lane32));
                let esz_v = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                let src_off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(lane64, esz_v));
                let sptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(src_ptr, src_off));
                let val = self.ir.push_inst(
                    self.cur_bb,
                    int_ir,
                    Op::Load { ptr: sptr, offset: 0 },
                );
                let dst_off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(out_idx, esz_v));
                let dptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(dst, dst_off));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store { ptr: dptr, offset: 0, val },
                );
                let one64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                let b_m1 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Sub(b, one64));
                let next_b = self.ir.push_inst(self.cur_bb, IrType::I64, Op::And(b, b_m1));
                let next_out = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(out_idx, one64));
                let next_args = self.ir.push_args(&[next_b, next_out]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: cond_bb,
                        args: next_args,
                    },
                );

                self.cur_bb = done_bb;
                self.ir.begin_block(done_bb);
                let _ = lanes;
                let cnt32 = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Trunc(out_idx));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: dst,
                        offset: count_off as i32,
                        val: cnt32,
                    },
                );
                dst
            }
            ResolvedCall::SimdMethod { recv, ty, op } => {
                let a_ptr = self.lower_expr(recv);
                let (lane_ty, lanes) = self.simd_shape(ty).unwrap();
                let meta = self.tmeta(ty);
                let (sz, al) = (meta.size, meta.align);
                let esz = self.tmeta(lane_ty).size as i32;
                let lane_ir = lower_scalar_type(self.index, lane_ty);
                match op {
                    SimdMethodOp::Lookup => {
                        let idx_e = self.ast.call_args[args.start as usize].expr;
                        let idx_ptr = self.lower_expr(idx_e);
                        let bounded = match self.ast.expr(idx_e).kind {
                            ExprKind::Binary(BinOp::BitAnd, _, r) => {
                                self.const_int_expr(r).is_some_and(|m| (0..=15).contains(&m))
                            }
                            ExprKind::Binary(BinOp::Shr, _, r) => {
                                self.const_int_expr(r).is_some_and(|s| s >= 4)
                            }
                            _ => false,
                        };
                        let slot = self.ir.new_slot(sz, 16);
                        let dst = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let vty = IrType::V128(V128Lane::I8x16);
                        if lanes == 16 {
                            let vlut = self.ir.push_inst(
                                self.cur_bb,
                                vty,
                                Op::VLoad { ptr: a_ptr, offset: 0 },
                            );
                            let vidx = self.ir.push_inst(
                                self.cur_bb,
                                vty,
                                Op::VLoad { ptr: idx_ptr, offset: 0 },
                            );
                            let res = self.ir.push_inst(
                                self.cur_bb,
                                vty,
                                Op::VPermuteU8 {
                                    lut: vlut,
                                    idx: vidx,
                                    bounded,
                                },
                            );
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::VStore { ptr: dst, offset: 0, val: res },
                            );
                        } else {
                            let lut_lo = self.ir.push_inst(
                                self.cur_bb,
                                vty,
                                Op::VLoad { ptr: a_ptr, offset: 0 },
                            );
                            let lut_hi = self.ir.push_inst(
                                self.cur_bb,
                                vty,
                                Op::VLoad { ptr: a_ptr, offset: 16 },
                            );
                            let c16 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(16));
                            let v16 = self.ir.push_inst(self.cur_bb, vty, Op::VSplat(c16));
                            for half in 0..2i32 {
                                let vidx = self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    Op::VLoad { ptr: idx_ptr, offset: half * 16 },
                                );
                                let p_lo = self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    Op::VPermuteU8 { lut: lut_lo, idx: vidx, bounded: false },
                                );
                                let idx_hi = self.ir.push_inst(self.cur_bb, vty, Op::VSub(vidx, v16));
                                let p_hi = self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    Op::VPermuteU8 { lut: lut_hi, idx: idx_hi, bounded: false },
                                );
                                let comb = self.ir.push_inst(self.cur_bb, vty, Op::VOr(p_lo, p_hi));
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::VStore { ptr: dst, offset: half * 16, val: comb },
                                );
                            }
                        }
                        dst
                    }
                    SimdMethodOp::Slide => {
                        let b_ptr = self.lower_expr(self.ast.call_args[args.start as usize].expr);
                        let k = self
                            .const_int_expr(self.ast.call_args[args.start as usize + 1].expr)
                            .unwrap_or(0) as i32;
                        let slot = self.ir.new_slot(sz.max(1), al.max(1));
                        let dst = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        if sz == 16 && k >= 0 && k <= lanes as i32 {
                            let byte_shift = k * esz;
                            let va = self.ir.push_inst(
                                self.cur_bb,
                                IrType::V128(V128Lane::I8x16),
                                Op::VLoad { ptr: a_ptr, offset: 0 },
                            );
                            let vb = self.ir.push_inst(
                                self.cur_bb,
                                IrType::V128(V128Lane::I8x16),
                                Op::VLoad { ptr: b_ptr, offset: 0 },
                            );
                            let vres = if byte_shift == 0 {
                                va
                            } else if byte_shift >= 16 {
                                vb
                            } else {
                                let mut idx_a = [0u8; 16];
                                let mut idx_b = [0u8; 16];
                                for bi in 0..16usize {
                                    let pos = byte_shift as usize + bi;
                                    if pos < 16 {
                                        idx_a[bi] = pos as u8;
                                        idx_b[bi] = 0x80;
                                    } else {
                                        idx_a[bi] = 0x80;
                                        idx_b[bi] = (pos - 16) as u8;
                                    }
                                }
                                let vidx_a = self.emit_v128_const(idx_a);
                                let vidx_b = self.emit_v128_const(idx_b);
                                let pa = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::V128(V128Lane::I8x16),
                                    Op::VPermuteU8 { lut: va, idx: vidx_a, bounded: false },
                                );
                                let pb = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::V128(V128Lane::I8x16),
                                    Op::VPermuteU8 { lut: vb, idx: vidx_b, bounded: false },
                                );
                                self.ir.push_inst(self.cur_bb, IrType::V128(V128Lane::I8x16), Op::VOr(pa, pb))
                            };
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::VStore { ptr: dst, offset: 0, val: vres },
                            );
                        } else {
                            for i in 0..lanes as i32 {
                                let pos = k + i;
                                let (src_p, src_off) = if pos < lanes as i32 {
                                    (a_ptr, pos * esz)
                                } else {
                                    (b_ptr, (pos - lanes as i32) * esz)
                                };
                                let v = self.ir.push_inst(
                                    self.cur_bb,
                                    lane_ir,
                                    Op::Load { ptr: src_p, offset: src_off },
                                );
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store { ptr: dst, offset: i * esz, val: v },
                                );
                            }
                        }
                        dst
                    }
                    SimdMethodOp::Shuffle => {
                        let mut idxs = Vec::with_capacity(args.len as usize);
                        for j in 0..args.len as usize {
                            let e = self.ast.call_args[args.start as usize + j].expr;
                            idxs.push(self.const_int_expr(e).unwrap_or(0) as i32);
                        }
                        let slot = self.ir.new_slot(sz.max(1), al.max(1));
                        let dst = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        if sz == 16 && idxs.len() == lanes as usize {
                            // Vectorized single-instruction byte-permute (`tbl` / `pshufb`) for all 16-byte SIMD types.
                            let mut idx_bytes = [0u8; 16];
                            for (i, &k) in idxs.iter().enumerate() {
                                for b in 0..esz {
                                    idx_bytes[i * esz as usize + b as usize] = (k * esz + b) as u8;
                                }
                            }
                            let vlut = self.ir.push_inst(
                                self.cur_bb,
                                IrType::V128(V128Lane::I8x16),
                                Op::VLoad { ptr: a_ptr, offset: 0 },
                            );
                            let vidx = self.emit_v128_const(idx_bytes);
                            let vres = self.ir.push_inst(
                                self.cur_bb,
                                IrType::V128(V128Lane::I8x16),
                                Op::VPermuteU8 { lut: vlut, idx: vidx, bounded: true },
                            );
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::VStore { ptr: dst, offset: 0, val: vres },
                            );
                        } else {
                            for (i, &k) in idxs.iter().enumerate().take(lanes as usize) {
                                let v = self.ir.push_inst(
                                    self.cur_bb,
                                    lane_ir,
                                    Op::Load { ptr: a_ptr, offset: k * esz },
                                );
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store { ptr: dst, offset: (i as i32) * esz, val: v },
                                );
                            }
                        }
                        dst
                    }
                    SimdMethodOp::Dot => {
                        let b_ptr = self.lower_expr(self.ast.call_args[args.start as usize].expr);
                        let mut acc = if lane_ty.is_float() {
                            self.ir.push_inst(self.cur_bb, lane_ir, Op::ConstFloat(0))
                        } else {
                            self.ir.push_inst(self.cur_bb, lane_ir, Op::ConstInt(0))
                        };
                        for i in 0..lanes as i32 {
                            let off = i * esz;
                            let la = self.ir.push_inst(
                                self.cur_bb,
                                lane_ir,
                                Op::Load { ptr: a_ptr, offset: off },
                            );
                            let lb = self.ir.push_inst(
                                self.cur_bb,
                                lane_ir,
                                Op::Load { ptr: b_ptr, offset: off },
                            );
                            if lane_ty.is_float() {
                                let p = self.ir.push_inst(self.cur_bb, lane_ir, Op::FMul(la, lb));
                                acc = self.ir.push_inst(self.cur_bb, lane_ir, Op::FAdd(acc, p));
                            } else {
                                let p = self.ir.push_inst(self.cur_bb, lane_ir, Op::Mul(la, lb));
                                acc = self.ir.push_inst(self.cur_bb, lane_ir, Op::Add(acc, p));
                            }
                        }
                        acc
                    }
                    SimdMethodOp::Avg => {
                        let b_ptr = self.lower_expr(self.ast.call_args[args.start as usize].expr);
                        let slot = self.ir.new_slot(sz.max(1), al.max(1));
                        let dst = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let is_unsigned = lane_ty.is_unsigned_int();
                        if sz >= 16 && sz % 16 == 0 {
                            let vlane = match esz {
                                1 => V128Lane::I8x16,
                                2 => V128Lane::I16x8,
                                4 => V128Lane::I32x4,
                                _ => V128Lane::I64x2,
                            };
                            let vty = IrType::V128(vlane);
                            let one_s = self.ir.push_inst(self.cur_bb, lane_ir, Op::ConstInt(1));
                            let vone = self.ir.push_inst(self.cur_bb, vty, Op::VSplat(one_s));
                            for c in 0..(sz / 16) as i32 {
                                let off = c * 16;
                                let va = self.ir.push_inst(self.cur_bb, vty, Op::VLoad { ptr: a_ptr, offset: off });
                                let vb = self.ir.push_inst(self.cur_bb, vty, Op::VLoad { ptr: b_ptr, offset: off });
                                // Overflow-free rounding-up average: (a | b) - ((a ^ b) >> 1)
                                let vor = self.ir.push_inst(self.cur_bb, vty, Op::VOr(va, vb));
                                let vxor = self.ir.push_inst(self.cur_bb, vty, Op::VXor(va, vb));
                                let vhalf = self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    if is_unsigned { Op::VLShr(vxor, vone) } else { Op::VAShr(vxor, vone) },
                                );
                                let vres = self.ir.push_inst(self.cur_bb, vty, Op::VSub(vor, vhalf));
                                self.ir.push_inst(self.cur_bb, IrType::Void, Op::VStore { ptr: dst, offset: off, val: vres });
                            }
                        } else {
                            let one64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                            for i in 0..lanes as i32 {
                                let off = i * esz;
                                let la = self.ir.push_inst(
                                    self.cur_bb,
                                    lane_ir,
                                    Op::Load { ptr: a_ptr, offset: off },
                                );
                                let lb = self.ir.push_inst(
                                    self.cur_bb,
                                    lane_ir,
                                    Op::Load { ptr: b_ptr, offset: off },
                                );
                                let res = if esz < 8 {
                                    let wa = if is_unsigned {
                                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(la))
                                    } else {
                                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::SExt(la))
                                    };
                                    let wb = if is_unsigned {
                                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(lb))
                                    } else {
                                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::SExt(lb))
                                    };
                                    let s1 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(wa, wb));
                                    let s2 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(s1, one64));
                                    let shifted = if is_unsigned {
                                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::LShr(s2, one64))
                                    } else {
                                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::AShr(s2, one64))
                                    };
                                    self.ir.push_inst(self.cur_bb, lane_ir, Op::Trunc(shifted))
                                } else {
                                    let or_v = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Or(la, lb));
                                    let xor_v = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Xor(la, lb));
                                    let half = if is_unsigned {
                                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::LShr(xor_v, one64))
                                    } else {
                                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::AShr(xor_v, one64))
                                    };
                                    self.ir.push_inst(self.cur_bb, IrType::I64, Op::Sub(or_v, half))
                                };
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store { ptr: dst, offset: off, val: res },
                                );
                            }
                        }
                        dst
                    }
                    SimdMethodOp::RcpApprox | SimdMethodOp::RsqrtApprox => {
                        let slot = self.ir.new_slot(sz.max(1), al.max(1));
                        let dst = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let one_bits = if lane_ty == TypeId::F32 {
                            (1.0f32).to_bits() as u64
                        } else {
                            (1.0f64).to_bits()
                        };
                        let one_f = self
                            .ir
                            .push_inst(self.cur_bb, lane_ir, Op::ConstFloat(one_bits));
                        if sz >= 16 && sz % 16 == 0 {
                            let vlane = if lane_ty == TypeId::F32 {
                                V128Lane::F32x4
                            } else {
                                V128Lane::F64x2
                            };
                            let vty = IrType::V128(vlane);
                            let vone = self.ir.push_inst(self.cur_bb, vty, Op::VSplat(one_f));
                            for c in 0..(sz / 16) as i32 {
                                let off = c * 16;
                                let v = self.ir.push_inst(
                                    self.cur_bb,
                                    vty,
                                    Op::VLoad { ptr: a_ptr, offset: off },
                                );
                                let denom = if op == SimdMethodOp::RsqrtApprox {
                                    self.ir.push_inst(self.cur_bb, vty, Op::VSqrt(v))
                                } else {
                                    v
                                };
                                let res = self.ir.push_inst(self.cur_bb, vty, Op::VDiv(vone, denom));
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::VStore { ptr: dst, offset: off, val: res },
                                );
                            }
                        } else {
                            for i in 0..lanes as i32 {
                                let off = i * esz;
                                let v = self.ir.push_inst(
                                    self.cur_bb,
                                    lane_ir,
                                    Op::Load { ptr: a_ptr, offset: off },
                                );
                                let denom = if op == SimdMethodOp::RsqrtApprox {
                                    self.ir.push_inst(self.cur_bb, lane_ir, Op::FSqrt(v))
                                } else {
                                    v
                                };
                                let res = self.ir.push_inst(self.cur_bb, lane_ir, Op::FDiv(one_f, denom));
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store { ptr: dst, offset: off, val: res },
                                );
                            }
                        }
                        dst
                    }
                }
            }
            ResolvedCall::SoaLoad {
                soa_ty,
                elem_ty,
                len,
            } => {
                let aexpr = self.ast.call_args[args.start as usize].expr;
                let aty = self.typed.expr_types[aexpr.0 as usize];
                let arg_ptr = self.lower_expr(aexpr);
                let data_ptr = match self.tmeta(aty).kind {
                    TypeKind::Array { len: alen, .. } => {
                        if alen < len as u32 {
                            let trap_bb = self.get_bounds_trap_bb();
                            self.ir.set_term(
                                self.cur_bb,
                                Term::Br {
                                    target: trap_bb,
                                    args: ArgRange::EMPTY,
                                },
                            );
                        }
                        arg_ptr
                    }
                    _ => {
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: arg_ptr, offset: 0 },
                        );
                        let slen = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: arg_ptr, offset: 8 },
                        );
                        let need = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(len as i64));
                        let ok = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Uge, slen, need),
                        );
                        let ok_bb = self.ir.create_block(&[]);
                        let trap_bb = self.get_bounds_trap_bb();
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond: ok,
                                then_bb: ok_bb,
                                then_args: ArgRange::EMPTY,
                                else_bb: trap_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = ok_bb;
                        self.ir.begin_block(ok_bb);
                        dp
                    }
                };
                let (soa_sz, soa_al) = {
                    let m = self.tmeta(soa_ty);
                    (m.size, m.align)
                };
                let elem_stride = self.tmeta(elem_ty).size as i32;
                let fields: Vec<(u32, TypeId, u32)> = match &self.tmeta(elem_ty).kind {
                    TypeKind::Struct(sm) => sm
                        .fields
                        .iter()
                        .map(|f| (f.offset, f.ty, self.tmeta(f.ty).size))
                        .collect(),
                    _ => Vec::new(),
                };
                let slot = self.ir.new_slot(soa_sz.max(1), soa_al.max(16));
                let dst = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let mut chan_off = 0i32;
                for (foff, fty, fsz) in fields {
                    let fir = lower_scalar_type(self.index, fty);
                    for i in 0..len as i32 {
                        let v = self.ir.push_inst(
                            self.cur_bb,
                            fir,
                            Op::Load {
                                ptr: data_ptr,
                                offset: i * elem_stride + foff as i32,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: dst,
                                offset: chan_off + i * fsz as i32,
                                val: v,
                            },
                        );
                    }
                    chan_off += (len as i32) * fsz as i32;
                }
                dst
            }
            ResolvedCall::SoaStore {
                recv,
                elem_ty,
                len,
                ..
            } => {
                let src_ptr = self.lower_expr(recv);
                let aexpr = self.ast.call_args[args.start as usize].expr;
                let aty = self.typed.expr_types[aexpr.0 as usize];
                let arg_ptr = self.lower_expr(aexpr);
                let data_ptr = match self.tmeta(aty).kind {
                    TypeKind::Array { len: alen, .. } => {
                        if alen < len as u32 {
                            let trap_bb = self.get_bounds_trap_bb();
                            self.ir.set_term(
                                self.cur_bb,
                                Term::Br {
                                    target: trap_bb,
                                    args: ArgRange::EMPTY,
                                },
                            );
                        }
                        arg_ptr
                    }
                    _ => {
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: arg_ptr, offset: 0 },
                        );
                        let slen = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: arg_ptr, offset: 8 },
                        );
                        let need = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(len as i64));
                        let ok = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Uge, slen, need),
                        );
                        let ok_bb = self.ir.create_block(&[]);
                        let trap_bb = self.get_bounds_trap_bb();
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond: ok,
                                then_bb: ok_bb,
                                then_args: ArgRange::EMPTY,
                                else_bb: trap_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = ok_bb;
                        self.ir.begin_block(ok_bb);
                        dp
                    }
                };
                let elem_stride = self.tmeta(elem_ty).size as i32;
                let fields: Vec<(u32, TypeId, u32)> = match &self.tmeta(elem_ty).kind {
                    TypeKind::Struct(sm) => sm
                        .fields
                        .iter()
                        .map(|f| (f.offset, f.ty, self.tmeta(f.ty).size))
                        .collect(),
                    _ => Vec::new(),
                };
                let mut chan_off = 0i32;
                for (foff, fty, fsz) in fields {
                    let fir = lower_scalar_type(self.index, fty);
                    for i in 0..len as i32 {
                        let v = self.ir.push_inst(
                            self.cur_bb,
                            fir,
                            Op::Load {
                                ptr: src_ptr,
                                offset: chan_off + i * fsz as i32,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: data_ptr,
                                offset: i * elem_stride + foff as i32,
                                val: v,
                            },
                        );
                    }
                    chan_off += (len as i32) * fsz as i32;
                }
                ValueId::NONE
            }
            ResolvedCall::SimdMoveMask(vty) => {
                if args.len != 1 {
                    return self.ir.push_inst(self.cur_bb, IrType::I32, Op::ConstInt(0));
                }
                let arg_e = self.ast.call_args[args.start as usize].expr;
                let ptr = self.lower_expr(arg_e);
                let (lane_ty, lanes) = self.simd_shape(vty).unwrap_or((TypeId::F32, 4));
                let vlane = match self.index.peel_distinct(lane_ty) {
                    TypeId::F32 => V128Lane::F32x4,
                    TypeId::F64 => V128Lane::F64x2,
                    TypeId::I64 | TypeId::U64 => V128Lane::I64x2,
                    TypeId::I16 | TypeId::U16 => V128Lane::I16x8,
                    TypeId::I8 | TypeId::U8 => V128Lane::I8x16,
                    _ => V128Lane::I32x4,
                };
                let per_chunk = vlane.lanes() as u8;
                let chunks = (lanes + per_chunk - 1) / per_chunk;
                let mut acc = self.ir.push_inst(self.cur_bb, IrType::I32, Op::ConstInt(0));
                for c in 0..chunks {
                    let vec_val = self.ir.push_inst(
                        self.cur_bb,
                        IrType::V128(vlane),
                        Op::VLoad {
                            ptr,
                            offset: (c as i32) * 16,
                        },
                    );
                    let part = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I32, Op::VMoveMask(vec_val));
                    if c == 0 {
                        acc = part;
                    } else {
                        let sh = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I32,
                            Op::ConstInt((c * per_chunk) as i64),
                        );
                        let shifted = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Shl(part, sh));
                        acc = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Or(acc, shifted));
                    }
                }
                if lanes < 32 && (lanes as u32) < (chunks as u32 * per_chunk as u32) {
                    let valid_bits = ((1u64 << lanes) - 1) as i64;
                    let m = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I32, Op::ConstInt(valid_bits));
                    self.ir.push_inst(self.cur_bb, IrType::I32, Op::And(acc, m))
                } else {
                    acc
                }
            }
            ResolvedCall::BitIntrinsic {
                op,
                arg_ty,
                ufcs_recv,
            } => {
                let arg_e = if let Some(r) = ufcs_recv {
                    r
                } else {
                    if args.len != 1 {
                        return self.ir.push_inst(self.cur_bb, IrType::I32, Op::ConstInt(0));
                    }
                    self.ast.call_args[args.start as usize].expr
                };
                let v = self.lower_expr(arg_e);
                match arg_ty {
                    TypeId::I8 | TypeId::U8 => {
                        let z = self.ir.push_inst(self.cur_bb, IrType::I32, Op::ZExt(v));
                        match op {
                            BitOp::Ctz => {
                                let sentinel = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I32,
                                    Op::ConstInt(0x100),
                                );
                                let ored = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I32,
                                    Op::Or(z, sentinel),
                                );
                                self.ir.push_inst(self.cur_bb, IrType::I32, Op::Ctz(ored))
                            }
                            BitOp::Clz => {
                                let c = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Clz(z));
                                let bias =
                                    self.ir
                                        .push_inst(self.cur_bb, IrType::I32, Op::ConstInt(24));
                                self.ir
                                    .push_inst(self.cur_bb, IrType::I32, Op::Sub(c, bias))
                            }
                            BitOp::Popcnt => {
                                self.ir.push_inst(self.cur_bb, IrType::I32, Op::Popcnt(z))
                            }
                        }
                    }
                    TypeId::I16 | TypeId::U16 => {
                        let z = self.ir.push_inst(self.cur_bb, IrType::I32, Op::ZExt(v));
                        match op {
                            BitOp::Ctz => {
                                let sentinel = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I32,
                                    Op::ConstInt(0x10000),
                                );
                                let ored = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I32,
                                    Op::Or(z, sentinel),
                                );
                                self.ir.push_inst(self.cur_bb, IrType::I32, Op::Ctz(ored))
                            }
                            BitOp::Clz => {
                                let c = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Clz(z));
                                let bias =
                                    self.ir
                                        .push_inst(self.cur_bb, IrType::I32, Op::ConstInt(16));
                                self.ir
                                    .push_inst(self.cur_bb, IrType::I32, Op::Sub(c, bias))
                            }
                            BitOp::Popcnt => {
                                self.ir.push_inst(self.cur_bb, IrType::I32, Op::Popcnt(z))
                            }
                        }
                    }
                    _ => match op {
                        BitOp::Ctz => self.ir.push_inst(self.cur_bb, IrType::I32, Op::Ctz(v)),
                        BitOp::Clz => self.ir.push_inst(self.cur_bb, IrType::I32, Op::Clz(v)),
                        BitOp::Popcnt => self.ir.push_inst(self.cur_bb, IrType::I32, Op::Popcnt(v)),
                    },
                }
            }
            ResolvedCall::Reinterpret => {
                let input = call_args[0].expr;
                let src = self.typed.expr_types[input.0 as usize];
                let val = self.lower_expr(input);
                let scalar_src = self.typed.is_scalar_ir(self.index, src);
                let scalar_dst = self.typed.is_scalar_ir(self.index, ty);
                if scalar_src && scalar_dst {
                    let dst_ir = self.scalar_ty(ty);
                    if self.scalar_ty(src) == dst_ir {
                        return val;
                    }
                    return self.ir.push_inst(self.cur_bb, dst_ir, Op::BitCast(val));
                }
                let size = self.tmeta(src).size;
                if size > 0 && size <= 8 {
                    let src_simd = (!scalar_src).then(|| self.simd_shape(src)).flatten();
                    let dst_simd = (!scalar_dst).then(|| self.simd_shape(ty)).flatten();
                    if (scalar_src || src_simd.is_some()) && (scalar_dst || dst_simd.is_some()) {
                        return self.lower_small_simd_reinterpret(
                            val, src, ty, src_simd, dst_simd, size, dest,
                        );
                    }
                }
                if scalar_dst {
                    return self.load_or_gep(val, 0, ty);
                }
                let align = self.tmeta(src).align.max(self.tmeta(ty).align);
                let ptr = self.dest_or_slot(dest, ty, size, align);
                let write = if scalar_src {
                    Op::Store { ptr, offset: 0, val }
                } else {
                    Op::Memcpy { dst: ptr, src: val, size }
                };
                self.ir.push_inst(self.cur_bb, IrType::Void, write);
                self.load_or_gep(ptr, 0, ty)
            }
            ResolvedCall::StructInit(stid) => {
                let meta = self.index.type_meta(stid);
                let ptr = if let Some((dp, dt)) = dest {
                    if dt == stid {
                        dp
                    } else {
                        let slot = self.ir.new_slot(meta.size.max(1), meta.align);
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                    }
                } else {
                    let slot = self.ir.new_slot(meta.size.max(1), meta.align);
                    self.ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                };
                let fields = match &meta.kind {
                    TypeKind::Struct(sm) => sm.fields.as_slice(),
                    _ => &[][..],
                };
                if let Some(StructSpread::Base(base_expr)) = spread {
                    // Evaluate explicit override expressions first, then copy `base` and overwrite.
                    let mut overrides: Vec<(SymId, TypeId, u32, ValueId)> =
                        Vec::with_capacity(call_args.len());
                    for a in call_args {
                        if let Some(fname) = a.name {
                            if let Some(f) = fields.iter().find(|f| f.name == fname) {
                                let v = self.lower_expr(a.expr);
                                let v = self.coerce_value(v, f.ty);
                                overrides.push((fname, f.ty, f.offset, v));
                            }
                        }
                    }
                    let base_ptr = self.lower_expr(base_expr);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Memcpy {
                            dst: ptr,
                            src: base_ptr,
                            size: meta.size,
                        },
                    );
                    for (_, fty, foff, val) in overrides {
                        // Drop the overridden affine field from `base` before overwriting (`types.struct.construct`).
                        if !self.tmeta(fty).is_copy {
                            let old_val = self.load_or_gep(ptr, foff, fty);
                            self.emit_drop_value(old_val, fty);
                        }
                        if self.typed.is_scalar_ir(self.index, fty) {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr,
                                    offset: foff as i32,
                                    val,
                                },
                            );
                        } else {
                            let off_v = self.ir.push_inst(
                                self.cur_bb,
                                IrType::Ptr,
                                Op::ConstInt(foff as i64),
                            );
                            let dst_p =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v));
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Memcpy {
                                    dst: dst_p,
                                    src: val,
                                    size: self.tmeta(fty).size,
                                },
                            );
                        }
                    }
                    return ptr;
                }
                let named = call_args.iter().any(|a| a.name.is_some());
                // `@simd` scalar splat `T(s)` and sub-vector concatenation `Vec4(pos, 1.0)`
                if !named && spread.is_none() {
                    if let TypeKind::Struct(sm) = &meta.kind {
                        if sm.is_simd
                            && call_args.len() < sm.simd_lanes as usize
                            && !call_args.is_empty()
                        {
                            let lane_ty = sm.simd_lane.unwrap();
                            let elem_sz = self.tmeta(lane_ty).size as i32;
                            if call_args.len() == 1 {
                                let v = self.lower_expr(call_args[0].expr);
                                let v = self.coerce_value(v, lane_ty);
                                for i in 0..sm.simd_lanes as i32 {
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::Store {
                                            ptr,
                                            offset: i * elem_sz,
                                            val: v,
                                        },
                                    );
                                }
                                return ptr;
                            } else {
                                let lane_ir = lower_scalar_type(self.index, lane_ty);
                                let mut out_lane = 0i32;
                                for a in call_args {
                                    let aty = self.typed.expr_types[a.expr.0 as usize];
                                    let av = self.lower_expr(a.expr);
                                    if let TypeKind::Struct(asm) = &self.tmeta(aty).kind {
                                        if asm.is_simd {
                                            for k in 0..asm.simd_lanes as i32 {
                                                let lv = self.ir.push_inst(
                                                    self.cur_bb,
                                                    lane_ir,
                                                    Op::Load {
                                                        ptr: av,
                                                        offset: k * elem_sz,
                                                    },
                                                );
                                                self.ir.push_inst(
                                                    self.cur_bb,
                                                    IrType::Void,
                                                    Op::Store {
                                                        ptr,
                                                        offset: out_lane * elem_sz,
                                                        val: lv,
                                                    },
                                                );
                                                out_lane += 1;
                                            }
                                            continue;
                                        }
                                    }
                                    let sv = self.coerce_value(av, lane_ty);
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::Store {
                                            ptr,
                                            offset: out_lane * elem_sz,
                                            val: sv,
                                        },
                                    );
                                    out_lane += 1;
                                }
                                return ptr;
                            }
                        }
                    }
                }
                let pre_zeroed = if meta.size >= 32 {
                    let mut zero_omitted = 0usize;
                    for f in fields {
                        let has_arg = if named {
                            call_args.iter().any(|a| a.name == Some(f.name))
                        } else {
                            call_args.get(f.decl_index as usize).is_some()
                        };
                        let is_zero = match f.default_val {
                            Some(dv) => self.const_val_is_zero(dv),
                            None => self.type_default_is_zero(f.ty),
                        };
                        if !has_arg && is_zero {
                            zero_omitted += 1;
                            if zero_omitted >= 4 {
                                break;
                            }
                        }
                    }
                    zero_omitted >= 4
                } else {
                    false
                };
                if pre_zeroed {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::MemZero {
                            dst: ptr,
                            size: meta.size,
                        },
                    );
                }
                for f in fields {
                    let arg_expr = if named {
                        call_args
                            .iter()
                            .find(|a| a.name == Some(f.name))
                            .map(|a| a.expr)
                    } else {
                        call_args.get(f.decl_index as usize).map(|a| a.expr)
                    };
                    if self.index.is_scalar_ir(f.ty) {
                        if pre_zeroed
                            && arg_expr.is_none()
                            && f.default_val.map_or(true, |dv| self.const_val_is_zero(dv))
                        {
                            continue;
                        }
                        let val = if let Some(ae) = arg_expr {
                            let v = self.lower_expr(ae);
                            self.coerce_value(v, f.ty)
                        } else if let Some(dv) = f.default_val {
                            self.emit_const_val(dv, f.ty)
                        } else {
                            let ft = lower_scalar_type(self.index, f.ty);
                            if ft.is_float() {
                                self.ir.push_inst(self.cur_bb, ft, Op::ConstFloat(0))
                            } else {
                                self.ir.push_inst(self.cur_bb, ft, Op::ConstInt(0))
                            }
                        };
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr,
                                offset: f.offset as i32,
                                val,
                            },
                        );
                    } else if let Some(ae) = arg_expr {
                        let dst_p = if f.offset == 0 {
                            ptr
                        } else {
                            let off_v = self.ir.push_inst(
                                self.cur_bb,
                                IrType::Ptr,
                                Op::ConstInt(f.offset as i64),
                            );
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v))
                        };
                        let prev_dest = self.pending_dest.replace((dst_p, f.ty));
                        let v = self.lower_expr(ae);
                        self.pending_dest = prev_dest;
                        let val = self.coerce_value(v, f.ty);
                        if val != dst_p {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Memcpy {
                                    dst: dst_p,
                                    src: val,
                                    size: self.index.type_meta(f.ty).size,
                                },
                            );
                        }
                    } else if let Some(dv) = f.default_val {
                        if pre_zeroed && self.const_val_is_zero(dv) {
                            continue;
                        }
                        let dst_p = if f.offset == 0 {
                            ptr
                        } else {
                            let off_v = self.ir.push_inst(
                                self.cur_bb,
                                IrType::Ptr,
                                Op::ConstInt(f.offset as i64),
                            );
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v))
                        };
                        self.emit_const_val_into(dv, f.ty, Some(dst_p));
                    } else {
                        if !pre_zeroed {
                            let fsz = self.index.type_meta(f.ty).size;
                            if fsz > 0 {
                                let dst_p = if f.offset == 0 {
                                    ptr
                                } else {
                                    let off_v = self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Ptr,
                                        Op::ConstInt(f.offset as i64),
                                    );
                                    self.ir
                                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v))
                                };
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::MemZero {
                                        dst: dst_p,
                                        size: fsz,
                                    },
                                );
                            }
                        }
                        if matches!(self.index.type_meta(f.ty).kind, TypeKind::Struct(_)) {
                            self.emit_nested_struct_defaults(ptr, f.offset, f.ty);
                        }
                    }
                }
                ptr
            }
            ResolvedCall::EnumInit {
                enum_ty,
                variant_idx,
            } => {
                let meta = self.index.type_meta(enum_ty);
                let (tag, payload_off, payload_tys, payload_offs): (i64, u32, &[TypeId], &[u32]) =
                    match &meta.kind {
                        TypeKind::Enum(em) => {
                            let v = &em.variants[variant_idx as usize];
                            (v.tag, em.payload_offset, &v.payload, &v.payload_offsets)
                        }
                        _ => return ValueId::NONE,
                    };
                let slot = self.ir.new_slot(meta.size.max(4), meta.align);
                let ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let tv = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I32, Op::ConstInt(tag));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr,
                        offset: 0,
                        val: tv,
                    },
                );
                for (i, a) in call_args.iter().enumerate() {
                    let pt = payload_tys[i];
                    let v = self.lower_expr(a.expr);
                    let off = (payload_off + payload_offs[i]) as i32;
                    if self.index.is_scalar_ir(pt) {
                        let v = self.coerce_value(v, pt);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr,
                                offset: off,
                                val: v,
                            },
                        );
                    } else {
                        let off_v =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(off as i64));
                        let dst_p =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Memcpy {
                                dst: dst_p,
                                src: v,
                                size: self.index.type_meta(pt).size,
                            },
                        );
                    }
                }
                ptr
            }
            ResolvedCall::EnumFromInt(enum_ty) => {
                let val = self.lower_expr(call_args[0].expr);
                let opt_meta = self.index.type_meta(ty);
                let slot = self.ir.new_slot(opt_meta.size.max(4), opt_meta.align);
                let ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let (repr_ty, tags): (TypeId, Vec<i64>) = match &self.index.type_meta(enum_ty).kind
                {
                    TypeKind::Enum(em) => (em.repr_ty, em.variants.iter().map(|v| v.tag).collect()),
                    _ => return ptr,
                };
                let val = self.coerce_value(val, repr_ty);
                let payload_off = align_up(1, self.index.type_meta(enum_ty).align) as i32;
                let mut matched = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                let v_ir = lower_scalar_type(self.index, repr_ty);
                for tag in tags {
                    let tc = self.ir.push_inst(self.cur_bb, v_ir, Op::ConstInt(tag));
                    let eq =
                        self.ir
                            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, val, tc));
                    matched = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I8, Op::Or(matched, eq));
                }
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr,
                        offset: 0,
                        val: matched,
                    },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr,
                        offset: payload_off,
                        val,
                    },
                );
                ptr
            }
            ResolvedCall::OptionSome(opt_ty) => {
                let inner_ty = match self.tmeta(opt_ty).kind {
                    TypeKind::Option(t) => t,
                    _ => return ValueId::NONE,
                };
                self.emit_tagged_value(opt_ty, 1, call_args[0].expr, inner_ty)
            }
            ResolvedCall::ResultOk(res_ty) => {
                let ok_ty = match self.tmeta(res_ty).kind {
                    TypeKind::Result(ok, _) => ok,
                    _ => return ValueId::NONE,
                };
                if let Some(arg) = call_args.first() {
                    self.emit_tagged_value(res_ty, 0, arg.expr, ok_ty)
                } else {
                    let meta = self.tmeta(res_ty);
                    let slot = self.ir.new_slot(meta.size.max(1), meta.align.max(1));
                    let ptr = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    let tag = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr,
                            offset: 0,
                            val: tag,
                        },
                    );
                    ptr
                }
            }
            ResolvedCall::ResultErr(res_ty) => {
                let err_ty = match self.index.type_meta(res_ty).kind {
                    TypeKind::Result(_, err) => err,
                    _ => return ValueId::NONE,
                };
                self.emit_tagged_value(res_ty, 1, call_args[0].expr, err_ty)
            }
            ResolvedCall::Select(sel_ty) => {
                let s_ir = self.scalar_ty(sel_ty);
                let can_cmov = matches!(
                    s_ir,
                    IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64 | IrType::Ptr
                ) && self.is_speculatable(call_args[1].expr)
                    && self.is_speculatable(call_args[2].expr);
                let cv = self.lower_expr(call_args[0].expr);
                if can_cmov {
                    let av = self.lower_expr(call_args[1].expr);
                    let av = self.coerce_value(av, sel_ty);
                    let bv = self.lower_expr(call_args[2].expr);
                    let bv = self.coerce_value(bv, sel_ty);
                    self.emit_select(cv, av, bv, s_ir)
                } else {
                    let then_bb = self.ir.create_block(&[]);
                    let else_bb = self.ir.create_block(&[]);
                    let join_bb = self.ir.create_block(&[s_ir]);
                    self.ir.set_term(
                        self.cur_bb,
                        Term::BrIf {
                            cond: cv,
                            then_bb,
                            then_args: ArgRange::EMPTY,
                            else_bb,
                            else_args: ArgRange::EMPTY,
                        },
                    );

                    self.cur_bb = then_bb;
                    self.terminated = false;
                    self.ir.begin_block(then_bb);
                    let av = self.lower_expr(call_args[1].expr);
                    let av = self.coerce_value(av, sel_ty);
                    let then_live = !self.terminated;
                    if then_live {
                        let ta = self.ir.push_args(&[av]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: join_bb,
                                args: ta,
                            },
                        );
                    }

                    self.cur_bb = else_bb;
                    self.terminated = false;
                    self.ir.begin_block(else_bb);
                    let bv = self.lower_expr(call_args[2].expr);
                    let bv = self.coerce_value(bv, sel_ty);
                    let else_live = !self.terminated;
                    if else_live {
                        let ea = self.ir.push_args(&[bv]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: join_bb,
                                args: ea,
                            },
                        );
                    }

                    self.cur_bb = join_bb;
                    self.terminated = !(then_live || else_live);
                    self.ir.begin_block(join_bb);
                    self.ir.block_param(join_bb, 0)
                }
            }
            ResolvedCall::PolyMath { op, ty, receiver } => {
                let mut exprs: Vec<ExprId> = Vec::with_capacity(call_args.len() + 1);
                if let Some(recv) = receiver {
                    exprs.push(recv);
                }
                for a in call_args {
                    exprs.push(a.expr);
                }
                if let Some((lane_ty, _lanes)) = self.simd_shape(ty) {
                    let meta = self.tmeta(ty);
                    let (sz, al) = (meta.size, meta.align);
                    let vlane = match lane_ty {
                        TypeId::F32 => Some(V128Lane::F32x4),
                        TypeId::F64 => Some(V128Lane::F64x2),
                        TypeId::I32 | TypeId::U32 => Some(V128Lane::I32x4),
                        TypeId::I64 | TypeId::U64 => Some(V128Lane::I64x2),
                        TypeId::I16 | TypeId::U16 => Some(V128Lane::I16x8),
                        TypeId::I8 | TypeId::U8 => Some(V128Lane::I8x16),
                        _ => None,
                    };
                    let v128_ok = sz >= 16
                        && sz % 16 == 0
                        && (!matches!(op, PolyMathOp::Fma | PolyMathOp::Lerp) || lane_ty.is_float())
                        && !matches!(op, PolyMathOp::Sign);
                    if v128_ok {
                        if let Some(vlane) = vlane {
                            let vty = IrType::V128(vlane);
                            let mut ptrs = Vec::with_capacity(exprs.len());
                            for ex in exprs {
                                ptrs.push(self.lower_expr(ex));
                            }
                            let unsigned = lane_ty.is_unsigned_int();
                            let slot = self.ir.new_slot(sz, al.max(16));
                            let dst = self
                                .ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                            for c in 0..(sz / 16) as i32 {
                                let off = c * 16;
                                let mut vvals = [ValueId::NONE; 3];
                                for (k, &p) in ptrs.iter().enumerate() {
                                    vvals[k] = self.ir.push_inst(
                                        self.cur_bb,
                                        vty,
                                        Op::VLoad { ptr: p, offset: off },
                                    );
                                }
                                let vres = match op {
                                    PolyMathOp::Min => self.ir.push_inst(
                                        self.cur_bb,
                                        vty,
                                        Op::VMin(vvals[0], vvals[1], unsigned),
                                    ),
                                    PolyMathOp::Max => self.ir.push_inst(
                                        self.cur_bb,
                                        vty,
                                        Op::VMax(vvals[0], vvals[1], unsigned),
                                    ),
                                    PolyMathOp::Abs => {
                                        self.ir.push_inst(self.cur_bb, vty, Op::VAbs(vvals[0]))
                                    }
                                    PolyMathOp::Clamp => {
                                        let lo = self.ir.push_inst(
                                            self.cur_bb,
                                            vty,
                                            Op::VMax(vvals[0], vvals[1], unsigned),
                                        );
                                        self.ir.push_inst(
                                            self.cur_bb,
                                            vty,
                                            Op::VMin(lo, vvals[2], unsigned),
                                        )
                                    }
                                    PolyMathOp::Fma => self.ir.push_inst(
                                        self.cur_bb,
                                        vty,
                                        Op::VFma(vvals[0], vvals[1], vvals[2]),
                                    ),
                                    PolyMathOp::Lerp => {
                                        let diff = self.ir.push_inst(
                                            self.cur_bb,
                                            vty,
                                            Op::VSub(vvals[1], vvals[0]),
                                        );
                                        self.ir.push_inst(
                                            self.cur_bb,
                                            vty,
                                            Op::VFma(diff, vvals[2], vvals[0]),
                                        )
                                    }
                                    PolyMathOp::Sign => unreachable!(),
                                };
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::VStore {
                                        ptr: dst,
                                        offset: off,
                                        val: vres,
                                    },
                                );
                            }
                            return dst;
                        }
                    }
                }
                let mut vals: Vec<ValueId> = Vec::with_capacity(exprs.len());
                for ex in exprs {
                    let v = self.lower_expr(ex);
                    vals.push(self.coerce_value(v, ty));
                }
                let op_ir_ty = lower_scalar_type(self.index, ty);
                match op {
                    PolyMathOp::Min => self.emit_poly_min(vals[0], vals[1], ty, op_ir_ty),
                    PolyMathOp::Max => self.emit_poly_max(vals[0], vals[1], ty, op_ir_ty),
                    PolyMathOp::Abs => self.emit_poly_abs(vals[0], ty, op_ir_ty),
                    PolyMathOp::Clamp => {
                        let lo_clamped = self.emit_poly_max(vals[0], vals[1], ty, op_ir_ty);
                        self.emit_poly_min(lo_clamped, vals[2], ty, op_ir_ty)
                    }
                    PolyMathOp::Fma => self.ir.push_inst(
                        self.cur_bb,
                        op_ir_ty,
                        Op::FFma(vals[0], vals[1], vals[2]),
                    ),
                    PolyMathOp::Lerp => {
                        if ty.is_float() {
                            let diff = self.ir.push_inst(self.cur_bb, op_ir_ty, Op::FSub(vals[1], vals[0]));
                            self.ir.push_inst(self.cur_bb, op_ir_ty, Op::FFma(diff, vals[2], vals[0]))
                        } else {
                            let diff = self.ir.push_inst(self.cur_bb, op_ir_ty, Op::Sub(vals[1], vals[0]));
                            let prod = self.ir.push_inst(self.cur_bb, op_ir_ty, Op::Mul(diff, vals[2]));
                            self.ir.push_inst(self.cur_bb, op_ir_ty, Op::Add(vals[0], prod))
                        }
                    }
                    PolyMathOp::Sign => self.emit_poly_sign(vals[0], ty, op_ir_ty),
                }
            }
            ResolvedCall::UfcsMathSinCos(receiver) => {
                let xv = self.lower_expr(receiver);
                let x64 = self.coerce_value(xv, TypeId::F64);
                let elem_ty = match &self.tmeta(ty).kind {
                    TypeKind::Tuple(elems) if !elems.is_empty() => elems[0],
                    _ => TypeId::F64,
                };
                let r1 = self.ir.push_args(&[x64]);
                let s64 = self.ir.push_inst(
                    self.cur_bb,
                    IrType::F64,
                    Op::CallRuntime {
                        func: RuntimeFn::MathSin,
                        args: r1,
                    },
                );
                let r2 = self.ir.push_args(&[x64]);
                let c64 = self.ir.push_inst(
                    self.cur_bb,
                    IrType::F64,
                    Op::CallRuntime {
                        func: RuntimeFn::MathCos,
                        args: r2,
                    },
                );
                let sv = self.coerce_value(s64, elem_ty);
                let cv = self.coerce_value(c64, elem_ty);
                let esz = self.tmeta(elem_ty).size.max(4);
                let slot = self.ir.new_slot(esz * 2, esz);
                let sp = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: 0,
                        val: sv,
                    },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: esz as i32,
                        val: cv,
                    },
                );
                sp
            }
            ResolvedCall::UfcsRuntime { func: rt, receiver } => {
                self.emit_runtime_call_f32_compat(rt, Some(receiver), call_args, ir_ty)
            }
            ResolvedCall::Runtime(rt) => {
                self.emit_runtime_call_f32_compat(rt, None, call_args, ir_ty)
            }
            ResolvedCall::BuiltinPrint { newline } => {
                self.emit_print_args(call_args, newline);
                ValueId::NONE
            }
            ResolvedCall::BuiltinFormat => {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime {
                        func: RuntimeFn::FmtBegin,
                        args: ArgRange::EMPTY,
                    },
                );
                self.emit_print_args(call_args, false);
                let slot = self.ir.new_slot(24, 8);
                let sp = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let r = self.ir.push_args(&[sp]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime {
                        func: RuntimeFn::FmtEndString,
                        args: r,
                    },
                );
                sp
            }
            ResolvedCall::BuiltinFmt => {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime {
                        func: RuntimeFn::FmtBegin,
                        args: ArgRange::EMPTY,
                    },
                );
                for a in call_args {
                    self.emit_fmt_val(a.expr, "");
                }
                let slot = self.ir.new_slot(24, 8);
                let sp = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let r = self.ir.push_args(&[sp]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime {
                        func: RuntimeFn::FmtEndString,
                        args: r,
                    },
                );
                sp
            }
            ResolvedCall::StringStatic(op) => match op {
                StringOp::New => {
                    let slot = self.ir.new_slot(24, 8);
                    let sp = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    let r = self.ir.push_args(&[sp]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::VecNew,
                            args: r,
                        },
                    );
                    sp
                }
                StringOp::WithCapacity => {
                    let slot = self.ir.new_slot(24, 8);
                    let sp = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    let r0 = self.ir.push_args(&[sp]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::VecNew,
                            args: r0,
                        },
                    );
                    let cap = self.lower_expr(call_args[0].expr);
                    let cap64 = self.coerce_value(cap, TypeId::U64);
                    let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                    let r1 = self.ir.push_args(&[sp, one, cap64]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::VecReserve,
                            args: r1,
                        },
                    );
                    sp
                }
                StringOp::FromStr => {
                    let src_p = self.lower_expr(call_args[0].expr);
                    let slot = self.ir.new_slot(24, 8);
                    let sp = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    let r0 = self.ir.push_args(&[sp]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::VecNew,
                            args: r0,
                        },
                    );
                    let dptr = self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::Load {
                            ptr: src_p,
                            offset: 0,
                        },
                    );
                    let dlen = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load {
                            ptr: src_p,
                            offset: 8,
                        },
                    );
                    let r1 = self.ir.push_args(&[sp, dptr, dlen]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::StringPushStr,
                            args: r1,
                        },
                    );
                    sp
                }
                StringOp::FromUtf8 => {
                    let bytes_p = self.lower_expr(call_args[0].expr);
                    let r_chk = self.ir.push_args(&[bytes_p]);
                    let ok_flag = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I8,
                        Op::CallRuntime {
                            func: RuntimeFn::StringFromUtf8,
                            args: r_chk,
                        },
                    );
                    // Result[String, i32]: tag at 0 (0=Ok, 1=Err), payload at offset 8 (align 8), total 32 bytes.
                    let slot = self.ir.new_slot(32, 8);
                    let res_p = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    let ok_bb = self.ir.create_block(&[]);
                    let err_bb = self.ir.create_block(&[]);
                    let done_bb = self.ir.create_block(&[]);
                    self.ir.set_term(
                        self.cur_bb,
                        Term::BrIf {
                            cond: ok_flag,
                            then_bb: ok_bb,
                            then_args: ArgRange::EMPTY,
                            else_bb: err_bb,
                            else_args: ArgRange::EMPTY,
                        },
                    );
                    self.cur_bb = ok_bb;
                    self.ir.begin_block(ok_bb);
                    let tag_ok = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: res_p,
                            offset: 0,
                            val: tag_ok,
                        },
                    );
                    let off8 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(8));
                    let dst_p = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(res_p, off8));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Memcpy {
                            dst: dst_p,
                            src: bytes_p,
                            size: 24,
                        },
                    );
                    self.ir.set_term(
                        self.cur_bb,
                        Term::Br {
                            target: done_bb,
                            args: ArgRange::EMPTY,
                        },
                    );
                    self.cur_bb = err_bb;
                    self.ir.begin_block(err_bb);
                    // Drop the invalid Vec[u8] buffer before returning Err(1).
                    let one_sz = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                    let r_drop = self.ir.push_args(&[bytes_p, one_sz]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::VecDrop,
                            args: r_drop,
                        },
                    );
                    let tag_err = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: res_p,
                            offset: 0,
                            val: tag_err,
                        },
                    );
                    let err_code = self.ir.push_inst(self.cur_bb, IrType::I32, Op::ConstInt(1));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: res_p,
                            offset: 8,
                            val: err_code,
                        },
                    );
                    self.ir.set_term(
                        self.cur_bb,
                        Term::Br {
                            target: done_bb,
                            args: ArgRange::EMPTY,
                        },
                    );
                    self.cur_bb = done_bb;
                    self.ir.begin_block(done_bb);
                    res_p
                }
                _ => ValueId::NONE,
            },
            ResolvedCall::StrMethod { recv, op } => {
                let sp = self.lower_expr(recv);
                let a_ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: sp, offset: 0 });
                let a_len = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: sp, offset: 8 });
                match op {
                    StrOp::Hash => {
                        let args = self.ir.push_args(&[a_ptr, a_len]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::CallRuntime {
                                func: RuntimeFn::StrHash,
                                args,
                            },
                        )
                    }
                    StrOp::CmpIgnoreAsciiCase | StrOp::EqIgnoreAsciiCase => {
                        let bp = self.lower_expr(call_args[0].expr);
                        let b_ptr = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: bp, offset: 0 });
                        let b_len = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: bp, offset: 8 });
                        let args = self.ir.push_args(&[a_ptr, a_len, b_ptr, b_len]);
                        let cmp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I32,
                            Op::CallRuntime {
                                func: RuntimeFn::StrCmpCi,
                                args,
                            },
                        );
                        if matches!(op, StrOp::EqIgnoreAsciiCase) {
                            let z = self.ir.push_inst(self.cur_bb, IrType::I32, Op::ConstInt(0));
                            self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, cmp, z))
                        } else {
                            cmp
                        }
                    }
                }
            }
            ResolvedCall::AsciiMethod { recv, op } => {
                let v = self.lower_expr(recv);
                let (lo, hi) = match op {
                    AsciiOp::ToAsciiLower => (b'A' as i64, b'Z' as i64),
                    AsciiOp::ToAsciiUpper => (b'a' as i64, b'z' as i64),
                };
                let lo_v = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(lo));
                let hi_v = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(hi));
                let mask_v = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(32));
                let ge = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Uge, v, lo_v));
                let le = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ule, v, hi_v));
                let in_range = self.ir.push_inst(self.cur_bb, IrType::I8, Op::And(ge, le));
                let flipped = self.ir.push_inst(self.cur_bb, IrType::I8, Op::Xor(v, mask_v));
                self.emit_select(in_range, flipped, v, IrType::I8)
            }
            ResolvedCall::StringMethod { recv, op } => {
                let sp = self.lower_expr(recv);
                match op {
                    StringOp::Len => {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: sp, offset: 8 })
                    }
                    StringOp::Cap => self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load {
                            ptr: sp,
                            offset: 16,
                        },
                    ),
                    StringOp::IsEmpty => {
                        let l = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: sp, offset: 8 },
                        );
                        let z = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                        self.ir
                            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, l, z))
                    }
                    StringOp::PushStr => {
                        let arg_p = self.lower_expr(call_args[0].expr);
                        let dptr = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load {
                                ptr: arg_p,
                                offset: 0,
                            },
                        );
                        let dlen = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load {
                                ptr: arg_p,
                                offset: 8,
                            },
                        );
                        let r = self.ir.push_args(&[sp, dptr, dlen]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::StringPushStr,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    StringOp::Push => {
                        let ev = self.lower_expr(call_args[0].expr);
                        let ev = self.coerce_value(ev, TypeId::U8);
                        let ep = self.spill_scalar_to_temp(ev, TypeId::U8);
                        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                        let r = self.ir.push_args(&[sp, one, ep]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecPush,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    StringOp::Pop => {
                        let om = self.tmeta(ty).clone();
                        let slot = self.ir.new_slot(om.size.max(1), om.align);
                        let opt_ptr =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let p_off = align_up(1, om.align) as i64;
                        let off_v =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(p_off));
                        let out_p =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(opt_ptr, off_v));
                        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                        let r = self.ir.push_args(&[sp, one, out_p]);
                        let tag = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::CallRuntime {
                                func: RuntimeFn::VecPop,
                                args: r,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: opt_ptr,
                                offset: 0,
                                val: tag,
                            },
                        );
                        opt_ptr
                    }
                    StringOp::Truncate => {
                        let n = self.lower_expr(call_args[0].expr);
                        let n64 = self.coerce_value(n, TypeId::U64);
                        let cur_len = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: sp, offset: 8 },
                        );
                        let lt = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ult, n64, cur_len),
                        );
                        let new_len = self.emit_select(lt, n64, cur_len, IrType::I64);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: sp,
                                offset: 8,
                                val: new_len,
                            },
                        );
                        ValueId::NONE
                    }
                    StringOp::PushFmt => {
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::FmtBegin,
                                args: ArgRange::EMPTY,
                            },
                        );
                        self.emit_print_args(call_args, false);
                        let r = self.ir.push_args(&[sp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::FmtEndPush,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    StringOp::Reserve => {
                        let n = self.lower_expr(call_args[0].expr);
                        let n64 = self.coerce_value(n, TypeId::U64);
                        let cur_len = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: sp, offset: 8 },
                        );
                        let want =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I64, Op::Add(cur_len, n64));
                        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                        let r = self.ir.push_args(&[sp, one, want]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecReserve,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    StringOp::Clear => {
                        let r = self.ir.push_args(&[sp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecClear,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    StringOp::AsStr | StringOp::AsBytes => {
                        let slot = self.ir.new_slot(16, 8);
                        let out_p = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Memcpy {
                                dst: out_p,
                                src: sp,
                                size: 16,
                            },
                        );
                        out_p
                    }
                    StringOp::IntoBytes => {
                        let slot = self.ir.new_slot(24, 8);
                        let out_p = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Memcpy {
                                dst: out_p,
                                src: sp,
                                size: 24,
                            },
                        );
                        out_p
                    }
                    _ => ValueId::NONE,
                }
            }
            ResolvedCall::BuiltinDebug => {
                self.emit_debug_expr(call_args[0].expr, self.ast.expr(eid).span)
            }
            ResolvedCall::UfcsDebug(recv) => self.emit_debug_expr(recv, self.ast.expr(eid).span),
            ResolvedCall::BuiltinAssert => {
                self.lower_assert(call_args, self.ast.expr(eid).span);
                ValueId::NONE
            }
            ResolvedCall::ContainerInit(ctid) => match self.tmeta(ctid).kind.clone() {
                TypeKind::Vec(_) => {
                    let slot = self.ir.new_slot(24, 8);
                    let p = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    let r = self.ir.push_args(&[p]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::VecNew,
                            args: r,
                        },
                    );
                    p
                }
                TypeKind::Map(kty, vty) => {
                    let ks = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::ConstInt(self.tmeta(kty).size.max(1) as i64),
                    );
                    let vs = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::ConstInt(self.tmeta(vty).size.max(1) as i64),
                    );
                    let flags_bits = (if kty == TypeId::STRING { 1i64 } else { 0i64 })
                        | (if vty == TypeId::STRING { 2i64 } else { 0i64 });
                    let flags = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(flags_bits));
                    let r = self.ir.push_args(&[ks, vs, flags]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::CallRuntime {
                            func: RuntimeFn::MapNew,
                            args: r,
                        },
                    )
                }
                TypeKind::Region => {
                    let cap = if let Some(a) = call_args.first() {
                        let v = self.lower_expr(a.expr);
                        self.coerce_value(v, TypeId::U64)
                    } else {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(65536))
                    };
                    let r = self.ir.push_args(&[cap]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::CallRuntime {
                            func: RuntimeFn::RegionNew,
                            args: r,
                        },
                    )
                }
                TypeKind::Table(tm) => {
                    let mut sizes_bytes = Vec::with_capacity(tm.cols.len() * 4);
                    for c in &tm.cols {
                        sizes_bytes.extend_from_slice(&c.elem_size.max(1).to_le_bytes());
                    }
                    let data_id = DataId(self.rodata.len() as u32);
                    self.rodata.push(sizes_bytes);
                    let n = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I32,
                        Op::ConstInt(tm.cols.len() as i64),
                    );
                    let sp = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(data_id));
                    let cap = if let Some(a) = call_args.first() {
                        let v = self.lower_expr(a.expr);
                        self.coerce_value(v, TypeId::U32)
                    } else {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I32, Op::ConstInt(16))
                    };
                    let r = self.ir.push_args(&[n, sp, cap]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::CallRuntime {
                            func: RuntimeFn::TableNew,
                            args: r,
                        },
                    )
                }
                TypeKind::Atomic(elem_ty) => {
                    let is_64 = matches!(elem_ty, TypeId::I64 | TypeId::U64 | TypeId::F64);
                    let init_v = self.lower_expr(call_args[0].expr);
                    let init_v = self.coerce_value(init_v, elem_ty);
                    let packed = self.atomic_pack_val(init_v, elem_ty);
                    let r = self.ir.push_args(&[packed]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::CallRuntime {
                            func: if is_64 {
                                RuntimeFn::AtomicNew64
                            } else {
                                RuntimeFn::AtomicNew32
                            },
                            args: r,
                        },
                    )
                }
                TypeKind::GpuBuffer(elem) => {
                    let g_expr = call_args[0].expr;
                    let g_ty = self.typed.expr_types[g_expr.0 as usize];
                    let gv = self.lower_expr(g_expr);
                    let handle = if g_ty.is_int() {
                        self.coerce_value(gv, TypeId::I64)
                    } else {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: gv, offset: 0 })
                    };
                    let em = self.tmeta(elem);
                    let esz = em.size.max(1) as i64;
                    let ealign = em.align.max(16) as i64;
                    let esz_v = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                    let align_v = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(ealign));
                    let meta_slot = self.ir.new_slot(24, 8);
                    let meta_ptr =
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(meta_slot));

                    let arg1 = call_args[1].expr;
                    let arg1_ty = self.typed.expr_types[arg1.0 as usize];
                    let elem_count = if arg1_ty.is_int() {
                        let c = self.lower_expr(arg1);
                        let c64 = self.coerce_value(c, TypeId::U64);
                        let byte_len =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I64, Op::Mul(c64, esz_v));
                        let r = self.ir.push_args(&[handle, byte_len, align_v, meta_ptr]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I32,
                            Op::CallRuntime {
                                func: RuntimeFn::GpuBufferAlloc,
                                args: r,
                            },
                        );
                        c64
                    } else {
                        let (data_ptr, c64) = match self.tmeta(arg1_ty).kind {
                            TypeKind::Array { len, .. } => {
                                let p = self.lower_expr(arg1);
                                let l = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I64,
                                    Op::ConstInt(len as i64),
                                );
                                (p, l)
                            }
                            _ => {
                                let sp = self.lower_expr(arg1);
                                let p = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Load { ptr: sp, offset: 0 },
                                );
                                let l = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I64,
                                    Op::Load { ptr: sp, offset: 8 },
                                );
                                (p, l)
                            }
                        };
                        let byte_len =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I64, Op::Mul(c64, esz_v));
                        let r = self
                            .ir
                            .push_args(&[handle, byte_len, align_v, data_ptr, meta_ptr]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I32,
                            Op::CallRuntime {
                                func: RuntimeFn::GpuBufferAllocInit,
                                args: r,
                            },
                        );
                        c64
                    };

                    // Pack 32-byte GpuBuffer[T]: { block: u32 @ 0, _pad: u32 @ 4, len: u64 @ 8, gpu: u64 @ 16, cpu: u64 @ 24 }
                    let out_slot = self.ir.new_slot(32, 8);
                    let out_ptr =
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(out_slot));
                    let block64 = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load {
                            ptr: meta_ptr,
                            offset: 0,
                        },
                    );
                    let block32 = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I32, Op::Trunc(block64));
                    let gpu_addr = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load {
                            ptr: meta_ptr,
                            offset: 8,
                        },
                    );
                    let cpu_addr = self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load {
                            ptr: meta_ptr,
                            offset: 16,
                        },
                    );
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: out_ptr,
                            offset: 0,
                            val: block32,
                        },
                    );
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: out_ptr,
                            offset: 8,
                            val: elem_count,
                        },
                    );
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: out_ptr,
                            offset: 16,
                            val: gpu_addr,
                        },
                    );
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: out_ptr,
                            offset: 24,
                            val: cpu_addr,
                        },
                    );
                    out_ptr
                }
                _ => ValueId::NONE,
            },
            ResolvedCall::VecMethod { recv, elem_ty, op } => {
                let vp = self.lower_expr(recv);
                let esz = self.tmeta(elem_ty).size.max(1) as i64;
                match op {
                    VecOp::Push => {
                        let ev = self.lower_expr(call_args[0].expr);
                        let ev = self.coerce_value(ev, elem_ty);
                        let is_scalar = matches!(self.tmeta(elem_ty).kind, TypeKind::Primitive)
                            && ev != ValueId::NONE
                            && !matches!(self.ir.val_ty(ev), IrType::Void | IrType::V128(_));
                        if is_scalar {
                            // Inline fast path: if len < cap { ptr[len] = ev; len += 1; }
                            // Cold path calls `rt_vec_push` to grow capacity.
                            let len_v = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I64,
                                Op::Load { ptr: vp, offset: 8 },
                            );
                            let cap_v = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I64,
                                Op::Load {
                                    ptr: vp,
                                    offset: 16,
                                },
                            );
                            let has_room = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I8,
                                Op::ICmp(ICmpCond::Ult, len_v, cap_v),
                            );
                            let fast_bb = self.ir.create_block(&[]);
                            let grow_bb = self.ir.create_block(&[]);
                            let done_bb = self.ir.create_block(&[]);
                            self.ir.set_term(
                                self.cur_bb,
                                Term::BrIf {
                                    cond: has_room,
                                    then_bb: fast_bb,
                                    then_args: ArgRange::EMPTY,
                                    else_bb: grow_bb,
                                    else_args: ArgRange::EMPTY,
                                },
                            );

                            self.ir.begin_block(fast_bb);
                            self.cur_bb = fast_bb;
                            let data_ptr = self.ir.push_inst(
                                self.cur_bb,
                                IrType::Ptr,
                                Op::Load { ptr: vp, offset: 0 },
                            );
                            let dst_ptr = if esz == 1 {
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(data_ptr, len_v))
                            } else {
                                let esz_c = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I64,
                                    Op::ConstInt(esz),
                                );
                                let byte_off = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I64,
                                    Op::Mul(len_v, esz_c),
                                );
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Add(data_ptr, byte_off),
                                )
                            };
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: dst_ptr,
                                    offset: 0,
                                    val: ev,
                                },
                            );
                            let one = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I64,
                                Op::ConstInt(1),
                            );
                            let new_len = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I64,
                                Op::Add(len_v, one),
                            );
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: vp,
                                    offset: 8,
                                    val: new_len,
                                },
                            );
                            self.ir.set_term(
                                self.cur_bb,
                                Term::Br {
                                    target: done_bb,
                                    args: ArgRange::EMPTY,
                                },
                            );

                            self.ir.begin_block(grow_bb);
                            self.cur_bb = grow_bb;
                            let ep = self.spill_scalar_to_temp(ev, elem_ty);
                            let eszv = self
                                .ir
                                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                            let r = self.ir.push_args(&[vp, eszv, ep]);
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::CallRuntime {
                                    func: RuntimeFn::VecPush,
                                    args: r,
                                },
                            );
                            self.ir.set_term(
                                self.cur_bb,
                                Term::Br {
                                    target: done_bb,
                                    args: ArgRange::EMPTY,
                                },
                            );

                            self.ir.begin_block(done_bb);
                            self.cur_bb = done_bb;
                        } else {
                            let ep = self.spill_scalar_to_temp(ev, elem_ty);
                            let eszv = self
                                .ir
                                .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                            let r = self.ir.push_args(&[vp, eszv, ep]);
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::CallRuntime {
                                    func: RuntimeFn::VecPush,
                                    args: r,
                                },
                            );
                        }
                        ValueId::NONE
                    }
                    VecOp::Pop => {
                        let om = self.tmeta(ty).clone();
                        let slot = self.ir.new_slot(om.size.max(1), om.align);
                        let opt_ptr =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let p_off = align_up(1, om.align) as i64;
                        let off_v =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(p_off));
                        let out_p =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(opt_ptr, off_v));
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let r = self.ir.push_args(&[vp, eszv, out_p]);
                        let tag = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::CallRuntime {
                                func: RuntimeFn::VecPop,
                                args: r,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: opt_ptr,
                                offset: 0,
                                val: tag,
                            },
                        );
                        opt_ptr
                    }
                    VecOp::Insert => {
                        let iv = self.lower_expr(call_args[0].expr);
                        let i64v = self.coerce_value(iv, TypeId::U64);
                        let ev = self.lower_expr(call_args[1].expr);
                        let ev = self.coerce_value(ev, elem_ty);
                        let ep = self.spill_scalar_to_temp(ev, elem_ty);
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let r = self.ir.push_args(&[vp, eszv, i64v, ep]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecInsert,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    VecOp::Remove => {
                        let iv = self.lower_expr(call_args[0].expr);
                        let i64v = self.coerce_value(iv, TypeId::U64);
                        let em = self.tmeta(elem_ty).clone();
                        let slot = self.ir.new_slot(em.size.max(1), em.align);
                        let out_p = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let r = self.ir.push_args(&[vp, eszv, i64v, out_p]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecRemove,
                                args: r,
                            },
                        );
                        let sty = self.scalar_ty(elem_ty);
                        if sty != IrType::Ptr
                            || matches!(
                                self.tmeta(elem_ty).kind,
                                TypeKind::Ptr(_) | TypeKind::FnPtr(_)
                            )
                        {
                            self.ir
                                .push_inst(self.cur_bb, sty, Op::Load { ptr: out_p, offset: 0 })
                        } else {
                            out_p
                        }
                    }
                    VecOp::SwapRemove => {
                        let iv = self.lower_expr(call_args[0].expr);
                        self.emit_vec_swap_remove(vp, iv, elem_ty, esz)
                    }
                    VecOp::Retain => {
                        let pred = self.lower_expr(call_args[0].expr);
                        self.emit_vec_retain(vp, pred, elem_ty, esz)
                    }
                    VecOp::RemoveFirst => {
                        let pred = self.lower_expr(call_args[0].expr);
                        self.emit_vec_remove_first(vp, pred, elem_ty, esz)
                    }
                    VecOp::IndexOf | VecOp::Contains => {
                        let needle = self.lower_expr(call_args[0].expr);
                        let needle = self.coerce_value(needle, elem_ty);
                        let dp = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: vp, offset: 0 });
                        let len = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: vp, offset: 8 });
                        let opt_ty = if matches!(op, VecOp::IndexOf) { Some(ty) } else { None };
                        self.emit_slice_find(dp, len, needle, elem_ty, opt_ty)
                    }
                    VecOp::Position | VecOp::Any | VecOp::All | VecOp::Count | VecOp::Find => {
                        let pred = self.lower_expr(call_args[0].expr);
                        let dp = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: vp, offset: 0 });
                        let len = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: vp, offset: 8 });
                        let kind = match op {
                            VecOp::Position => SlicePredKind::Position,
                            VecOp::Any => SlicePredKind::Any,
                            VecOp::All => SlicePredKind::All,
                            VecOp::Count => SlicePredKind::Count,
                            VecOp::Find => SlicePredKind::Find,
                            _ => unreachable!(),
                        };
                        self.emit_slice_pred_op(dp, len, pred, elem_ty, ty, kind)
                    }
                    VecOp::Len => {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: vp, offset: 8 })
                    }
                    VecOp::Clear => {
                        if !self.tmeta(elem_ty).is_copy {
                            let data_ptr = self.ir.push_inst(
                                self.cur_bb,
                                IrType::Ptr,
                                Op::Load { ptr: vp, offset: 0 },
                            );
                            let len = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I64,
                                Op::Load { ptr: vp, offset: 8 },
                            );
                            self.emit_drop_contiguous_elements(data_ptr, len, elem_ty);
                        }
                        let r = self.ir.push_args(&[vp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecClear,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    VecOp::Reserve => {
                        let nv = self.lower_expr(call_args[0].expr);
                        let n64 = self.coerce_value(nv, TypeId::U64);
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let r = self.ir.push_args(&[vp, eszv, n64]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecReserve,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    VecOp::Resize => {
                        let nv = self.lower_expr(call_args[0].expr);
                        let n64 = self.coerce_value(nv, TypeId::U64);
                        let fv = self.lower_expr(call_args[1].expr);
                        let fv = self.coerce_value(fv, elem_ty);
                        let fp = self.spill_scalar_to_temp(fv, elem_ty);
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let r = self.ir.push_args(&[vp, eszv, n64, fp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecResize,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    VecOp::SortBy => {
                        let cmp_v = self.lower_expr(call_args[0].expr);
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let sk_v = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(self.elem_scalar_kind(elem_ty)));
                        let r = self.ir.push_args(&[vp, eszv, cmp_v, sk_v]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecSortBy,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    VecOp::Sort => {
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let pk_v = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(Self::ord_prim_kind(elem_ty)));
                        let r = self.ir.push_args(&[vp, eszv, pk_v]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecSort,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    VecOp::SortByKey(key_ty) => {
                        let key_v = self.lower_expr(call_args[0].expr);
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let sk_v = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(self.elem_scalar_kind(elem_ty)));
                        let pk_v = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(Self::ord_prim_kind(key_ty)));
                        let r = self.ir.push_args(&[vp, eszv, key_v, sk_v, pk_v]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecSortByKey,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    VecOp::AsPtr | VecOp::AsMutPtr => self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::Load { ptr: vp, offset: 0 },
                    ),
                    VecOp::AsSlice => {
                        // NeoVec layout starts with `{ ptr: *mut u8, len: u64 }` — identical to Slice!
                        let slot = self.ir.new_slot(16, 8);
                        let sp = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: vp, offset: 0 },
                        );
                        let ln = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: vp, offset: 8 },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: sp,
                                offset: 0,
                                val: dp,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: sp,
                                offset: 8,
                                val: ln,
                            },
                        );
                        sp
                    }
                    VecOp::GetUnchecked => {
                        let iv = self.lower_expr(call_args[0].expr);
                        let i64v = self.coerce_value(iv, TypeId::U64);
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: vp, offset: 0 },
                        );
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let off = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Mul(i64v, eszv));
                        let ep = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, off));
                        let sty = self.scalar_ty(elem_ty);
                        if sty != IrType::Ptr
                            || matches!(
                                self.tmeta(elem_ty).kind,
                                TypeKind::Ptr(_) | TypeKind::FnPtr(_)
                            )
                        {
                            self.ir.push_inst(self.cur_bb, sty, Op::Load { ptr: ep, offset: 0 })
                        } else {
                            ep
                        }
                    }
                    VecOp::SetUnchecked => {
                        let iv = self.lower_expr(call_args[0].expr);
                        let i64v = self.coerce_value(iv, TypeId::U64);
                        let val = self.lower_expr(call_args[1].expr);
                        let val = self.coerce_value(val, elem_ty);
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: vp, offset: 0 },
                        );
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let off = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Mul(i64v, eszv));
                        let ep = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, off));
                        let sty = self.scalar_ty(elem_ty);
                        if sty != IrType::Ptr
                            || matches!(
                                self.tmeta(elem_ty).kind,
                                TypeKind::Ptr(_) | TypeKind::FnPtr(_)
                            )
                        {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store { ptr: ep, offset: 0, val },
                            );
                        } else {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Memcpy { dst: ep, src: val, size: esz as u32 },
                            );
                        }
                        ValueId::NONE
                    }
                }
            }
            ResolvedCall::MapMethod {
                recv,
                key_ty,
                val_ty,
                op,
            } => {
                let mp = self.lower_expr(recv);
                match op {
                    MapOp::Insert => {
                        let arg0_ty = self.typed.expr_types[call_args[0].expr.0 as usize];
                        let eff_key_ty = if key_ty == TypeId::STRING && arg0_ty == TypeId::STR {
                            TypeId::STR
                        } else {
                            key_ty
                        };
                        let kv = self.lower_expr(call_args[0].expr);
                        let kv = self.coerce_value(kv, eff_key_ty);
                        let kp = self.spill_scalar_to_temp(kv, eff_key_ty);
                        let vv = self.lower_expr(call_args[1].expr);
                        let vv = self.coerce_value(vv, val_ty);
                        let vp = self.spill_scalar_to_temp(vv, val_ty);
                        let r = self.ir.push_args(&[mp, kp, vp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::MapInsert,
                                args: r,
                            },
                        );
                        if key_ty == TypeId::STRING && arg0_ty == TypeId::STRING {
                            // Key bytes were copied into the map's string arena; release the moved String buffer.
                            let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                            let rd = self.ir.push_args(&[kp, one]);
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::CallRuntime {
                                    func: RuntimeFn::VecDrop,
                                    args: rd,
                                },
                            );
                        }
                        ValueId::NONE
                    }
                    MapOp::Get => {
                        let arg0_ty = self.typed.expr_types[call_args[0].expr.0 as usize];
                        let eff_key_ty = if key_ty == TypeId::STRING && arg0_ty == TypeId::STR {
                            TypeId::STR
                        } else {
                            key_ty
                        };
                        let kv = self.lower_expr(call_args[0].expr);
                        let kv = self.coerce_value(kv, eff_key_ty);
                        let kp = self.spill_scalar_to_temp(kv, eff_key_ty);
                        let om = self.tmeta(ty).clone();
                        let slot = self.ir.new_slot(om.size.max(1), om.align);
                        let opt_ptr =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let p_off = align_up(1, om.align) as i64;
                        let off_v =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(p_off));
                        let out_p =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(opt_ptr, off_v));
                        let r = self.ir.push_args(&[mp, kp, out_p]);
                        let tag = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::CallRuntime {
                                func: RuntimeFn::MapGet,
                                args: r,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: opt_ptr,
                                offset: 0,
                                val: tag,
                            },
                        );
                        opt_ptr
                    }
                    MapOp::Contains => {
                        let arg0_ty = self.typed.expr_types[call_args[0].expr.0 as usize];
                        let eff_key_ty = if key_ty == TypeId::STRING && arg0_ty == TypeId::STR {
                            TypeId::STR
                        } else {
                            key_ty
                        };
                        let kv = self.lower_expr(call_args[0].expr);
                        let kv = self.coerce_value(kv, eff_key_ty);
                        let kp = self.spill_scalar_to_temp(kv, eff_key_ty);
                        let r = self.ir.push_args(&[mp, kp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::CallRuntime {
                                func: RuntimeFn::MapContains,
                                args: r,
                            },
                        )
                    }
                    MapOp::Remove => {
                        let arg0_ty = self.typed.expr_types[call_args[0].expr.0 as usize];
                        let eff_key_ty = if key_ty == TypeId::STRING && arg0_ty == TypeId::STR {
                            TypeId::STR
                        } else {
                            key_ty
                        };
                        let kv = self.lower_expr(call_args[0].expr);
                        let kv = self.coerce_value(kv, eff_key_ty);
                        let kp = self.spill_scalar_to_temp(kv, eff_key_ty);
                        let r = self.ir.push_args(&[mp, kp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::CallRuntime {
                                func: RuntimeFn::MapRemove,
                                args: r,
                            },
                        )
                    }
                    MapOp::Len => {
                        let r = self.ir.push_args(&[mp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::CallRuntime {
                                func: RuntimeFn::MapLen,
                                args: r,
                            },
                        )
                    }
                }
            }
            ResolvedCall::RegionMethod { recv, op } => {
                let rp = self.lower_expr(recv);
                match op {
                    RegionOp::Checkpoint => {
                        let r = self.ir.push_args(&[rp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::CallRuntime {
                                func: RuntimeFn::RegionCheckpoint,
                                args: r,
                            },
                        )
                    }
                    RegionOp::Alloc(elem_ty) => {
                        let len_v = self.lower_expr(call_args[0].expr);
                        let len64 = self.coerce_value(len_v, TypeId::U64);
                        let em = self.tmeta(elem_ty);
                        let esz = em.size.max(1) as i64;
                        let ealign = em.align.max(1) as i64;
                        let esz_v = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let total_bytes = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(len64, esz_v));
                        let align_v = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(ealign));
                        let r = self.ir.push_args(&[rp, total_bytes, align_v]);
                        let data_ptr = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::CallRuntime {
                                func: RuntimeFn::RegionAlloc,
                                args: r,
                            },
                        );
                        let slot = self.ir.new_slot(16, 8);
                        let slice_p = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store { ptr: slice_p, offset: 0, val: data_ptr },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store { ptr: slice_p, offset: 8, val: len64 },
                        );
                        slice_p
                    }
                    RegionOp::Format => {
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::FmtBegin,
                                args: ArgRange::EMPTY,
                            },
                        );
                        self.emit_print_args(call_args, false);
                        let slot = self.ir.new_slot(16, 8);
                        let out_p = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let r = self.ir.push_args(&[rp, out_p]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::FmtEndRegion,
                                args: r,
                            },
                        );
                        out_p
                    }
                }
            }
            ResolvedCall::GpuPtrMethod { recv, elem_ty, op } => {
                let pv = self.lower_expr(recv);
                match op {
                    GpuPtrOp::Addr | GpuPtrOp::AsRw | GpuPtrOp::AsRo => pv,
                    GpuPtrOp::AtomicAdd
                    | GpuPtrOp::AtomicSub
                    | GpuPtrOp::AtomicMin
                    | GpuPtrOp::AtomicMax
                    | GpuPtrOp::AtomicAnd
                    | GpuPtrOp::AtomicOr
                    | GpuPtrOp::AtomicXor
                    | GpuPtrOp::AtomicExchange
                    | GpuPtrOp::AtomicCas => pv,
                    GpuPtrOp::Add => {
                        let cnt = self.lower_expr(call_args[0].expr);
                        let cnt64 = self.coerce_value(cnt, TypeId::U64);
                        let esz = self.tmeta(elem_ty).size.max(1) as i64;
                        let esz_v = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let byte_off =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I64, Op::Mul(cnt64, esz_v));
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Add(pv, byte_off))
                    }
                }
            }
            ResolvedCall::GpuSliceMethod { recv, op, .. } => {
                let sp = self.lower_expr(recv);
                match op {
                    GpuSliceOp::AsRo => {
                        let slot = self.ir.new_slot(16, 8);
                        let out = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let p = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: sp, offset: 0 },
                        );
                        let l = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: sp, offset: 8 },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: out,
                                offset: 0,
                                val: p,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: out,
                                offset: 8,
                                val: l,
                            },
                        );
                        out
                    }
                    GpuSliceOp::Len => self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load { ptr: sp, offset: 8 },
                    ),
                    GpuSliceOp::Ptr => self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load { ptr: sp, offset: 0 },
                    ),
                }
            }
            ResolvedCall::GpuBufferMethod { recv, elem_ty, op } => {
                let bp = self.lower_expr(recv);
                let esz = self.tmeta(elem_ty).size.max(1) as i64;
                match op {
                    GpuBufferOp::Ptr | GpuBufferOp::PtrRw => self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load {
                            ptr: bp,
                            offset: 16,
                        },
                    ),
                    GpuBufferOp::Len => self.ir.push_inst(
                        self.cur_bb,
                        IrType::I64,
                        Op::Load { ptr: bp, offset: 8 },
                    ),
                    GpuBufferOp::Block => self.ir.push_inst(
                        self.cur_bb,
                        IrType::I32,
                        Op::Load { ptr: bp, offset: 0 },
                    ),
                    GpuBufferOp::Slice | GpuBufferOp::SliceRw => {
                        let slot = self.ir.new_slot(16, 8);
                        let out = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let gpu_addr = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load {
                                ptr: bp,
                                offset: 16,
                            },
                        );
                        let len = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: bp, offset: 8 },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: out,
                                offset: 0,
                                val: gpu_addr,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: out,
                                offset: 8,
                                val: len,
                            },
                        );
                        out
                    }
                    GpuBufferOp::Write => {
                        let cpu_addr = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load {
                                ptr: bp,
                                offset: 24,
                            },
                        );
                        let off = self.lower_expr(call_args[0].expr);
                        let off64 = self.coerce_value(off, TypeId::U64);
                        let esz_v = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let byte_off =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I64, Op::Mul(off64, esz_v));
                        let data_expr = call_args[1].expr;
                        let data_ty = self.typed.expr_types[data_expr.0 as usize];
                        let (data_ptr, cnt64) = match self.tmeta(data_ty).kind {
                            TypeKind::Array { len, .. } => {
                                let p = self.lower_expr(data_expr);
                                let l = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I64,
                                    Op::ConstInt(len as i64),
                                );
                                (p, l)
                            }
                            _ => {
                                let sp = self.lower_expr(data_expr);
                                let p = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Load { ptr: sp, offset: 0 },
                                );
                                let l = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I64,
                                    Op::Load { ptr: sp, offset: 8 },
                                );
                                (p, l)
                            }
                        };
                        let byte_len =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I64, Op::Mul(cnt64, esz_v));
                        let r = self.ir.push_args(&[cpu_addr, byte_off, data_ptr, byte_len]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::GpuBufferWrite,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    GpuBufferOp::Read => {
                        let len = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: bp, offset: 8 },
                        );
                        let cpu_addr = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load {
                                ptr: bp,
                                offset: 24,
                            },
                        );
                        let esz_v = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let byte_len =
                            self.ir
                                .push_inst(self.cur_bb, IrType::I64, Op::Mul(len, esz_v));
                        let vec_slot = self.ir.new_slot(24, 8);
                        let vp =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(vec_slot));
                        let r_new = self.ir.push_args(&[vp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecNew,
                                args: r_new,
                            },
                        );
                        let r_res = self.ir.push_args(&[vp, esz_v, len]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecReserve,
                                args: r_res,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: vp,
                                offset: 8,
                                val: len,
                            },
                        );
                        let dst_ptr = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: vp, offset: 0 },
                        );
                        let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                        let r_rd = self.ir.push_args(&[cpu_addr, zero, dst_ptr, byte_len]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::GpuBufferRead,
                                args: r_rd,
                            },
                        );
                        vp
                    }
                    GpuBufferOp::Free => {
                        let g_expr = call_args[0].expr;
                        let g_ty = self.typed.expr_types[g_expr.0 as usize];
                        let gv = self.lower_expr(g_expr);
                        let handle = if g_ty.is_int() {
                            self.coerce_value(gv, TypeId::I64)
                        } else {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::I64,
                                Op::Load { ptr: gv, offset: 0 },
                            )
                        };
                        let block = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I32,
                            Op::Load { ptr: bp, offset: 0 },
                        );
                        let r = self.ir.push_args(&[handle, block]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::GpuBufferFree,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                }
            }
            ResolvedCall::GpuShaderCompile { recv, fn_id } => {
                let g_ty = self.typed.expr_types[recv.0 as usize];
                let gv = self.lower_expr(recv);
                let handle = if g_ty.is_int() {
                    self.coerce_value(gv, TypeId::I64)
                } else {
                    self.ir
                        .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: gv, offset: 0 })
                };
                let sig = &self.index.fns[fn_id.0 as usize];
                let entry_name = self.index.interner.resolve(sig.name);
                let compiled = &self
                    .index
                    .gpu_shaders
                    .iter()
                    .find(|(f, _)| *f == fn_id)
                    .expect("missing compiled GPU shader")
                    .1;
                let (shader_bytes, rt_fn) = match compiled {
                    crate::sema::CompiledShader::Msl(s) => (s.as_bytes(), RuntimeFn::GpuShaderMsl),
                    crate::sema::CompiledShader::Spirv(b) => {
                        (b.as_slice(), RuntimeFn::GpuShaderSpirv)
                    }
                };
                let entry_id = DataId(self.rodata.len() as u32);
                self.rodata.push(entry_name.as_bytes().to_vec());
                let shader_id = DataId(self.rodata.len() as u32);
                self.rodata.push(shader_bytes.to_vec());

                let (stage_num, wg_x, wg_y, wg_z): (u64, u64, u64, u64) = match sig.gpu_stage {
                    Some(GpuStage::Compute([x, y, z])) => (0, x as u64, y as u64, z as u64),
                    Some(GpuStage::Vertex) => (1, 1, 1, 1),
                    Some(GpuStage::Fragment) => (2, 1, 1, 1),
                    Some(GpuStage::Helper) | None => (0, 1, 1, 1),
                };
                let packed = ((stage_num & 0xFFFF) << 48)
                    | ((wg_z & 0xFFFF) << 32)
                    | ((wg_y & 0xFFFF) << 16)
                    | (wg_x & 0xFFFF);

                let entry_ptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(entry_id));
                let entry_len = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    Op::ConstInt(entry_name.len() as i64),
                );
                let shader_ptr =
                    self.ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(shader_id));
                let shader_len = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    Op::ConstInt(shader_bytes.len() as i64),
                );
                let packed_v =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(packed as i64));
                let r = self.ir.push_args(&[
                    handle, entry_ptr, entry_len, shader_ptr, shader_len, packed_v,
                ]);
                let id32 = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I32,
                    Op::CallRuntime {
                        func: rt_fn,
                        args: r,
                    },
                );
                // Pack into 4-byte `GpuShader { id: u32 }` slot (or scalar if u32).
                if self.typed.is_scalar_ir(self.index, ty) {
                    id32
                } else {
                    let slot = self.ir.new_slot(4, 4);
                    let out = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: out,
                            offset: 0,
                            val: id32,
                        },
                    );
                    out
                }
            }
            ResolvedCall::GpuIntrinsic(_) | ResolvedCall::GpuTexMethod { .. } => ValueId::NONE,
            ResolvedCall::SliceMethod { recv, elem_ty, op } => {
                let sp = self.lower_expr(recv);
                match op {
                    SliceOp::Len => {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: sp, offset: 8 })
                    }
                    SliceOp::AsPtr | SliceOp::AsMutPtr => {
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: sp, offset: 0 })
                    }
                    SliceOp::GetUnchecked => {
                        let iv = self.lower_expr(call_args[0].expr);
                        let i64v = self.coerce_value(iv, TypeId::U64);
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: sp, offset: 0 },
                        );
                        let esz = self.tmeta(elem_ty).size.max(1) as i64;
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let off = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Mul(i64v, eszv));
                        let ep = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, off));
                        let sty = self.scalar_ty(elem_ty);
                        if sty != IrType::Ptr
                            || matches!(
                                self.tmeta(elem_ty).kind,
                                TypeKind::Ptr(_) | TypeKind::FnPtr(_)
                            )
                        {
                            self.ir.push_inst(self.cur_bb, sty, Op::Load { ptr: ep, offset: 0 })
                        } else {
                            ep
                        }
                    }
                    SliceOp::SetUnchecked => {
                        let iv = self.lower_expr(call_args[0].expr);
                        let i64v = self.coerce_value(iv, TypeId::U64);
                        let val = self.lower_expr(call_args[1].expr);
                        let val = self.coerce_value(val, elem_ty);
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: sp, offset: 0 },
                        );
                        let esz = self.tmeta(elem_ty).size.max(1) as i64;
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let off = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Mul(i64v, eszv));
                        let ep = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, off));
                        let sty = self.scalar_ty(elem_ty);
                        if sty != IrType::Ptr
                            || matches!(
                                self.tmeta(elem_ty).kind,
                                TypeKind::Ptr(_) | TypeKind::FnPtr(_)
                            )
                        {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store { ptr: ep, offset: 0, val },
                            );
                        } else {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Memcpy { dst: ep, src: val, size: esz as u32 },
                            );
                        }
                        ValueId::NONE
                    }
                    SliceOp::IndexOf | SliceOp::Contains => {
                        let needle = self.lower_expr(call_args[0].expr);
                        let needle = self.coerce_value(needle, elem_ty);
                        let dp = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: sp, offset: 0 });
                        let len = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: sp, offset: 8 });
                        let opt_ty = if matches!(op, SliceOp::IndexOf) { Some(ty) } else { None };
                        self.emit_slice_find(dp, len, needle, elem_ty, opt_ty)
                    }
                    SliceOp::Position | SliceOp::Any | SliceOp::All | SliceOp::Count | SliceOp::Find => {
                        let pred = self.lower_expr(call_args[0].expr);
                        let dp = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: sp, offset: 0 });
                        let len = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: sp, offset: 8 });
                        let kind = match op {
                            SliceOp::Position => SlicePredKind::Position,
                            SliceOp::Any => SlicePredKind::Any,
                            SliceOp::All => SlicePredKind::All,
                            SliceOp::Count => SlicePredKind::Count,
                            SliceOp::Find => SlicePredKind::Find,
                            _ => unreachable!(),
                        };
                        self.emit_slice_pred_op(dp, len, pred, elem_ty, ty, kind)
                    }
                    SliceOp::AsBytes => {
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: sp, offset: 0 },
                        );
                        let ln = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: sp, offset: 8 },
                        );
                        let esz = self.tmeta(elem_ty).size as i64;
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let blen = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Mul(ln, eszv));
                        let slot = self.ir.new_slot(16, 8);
                        let out = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: out,
                                offset: 0,
                                val: dp,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: out,
                                offset: 8,
                                val: blen,
                            },
                        );
                        out
                    }
                    SliceOp::Fill => {
                        let val = self.lower_expr(call_args[0].expr);
                        let val = self.coerce_value(val, elem_ty);
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: sp, offset: 0 },
                        );
                        let ln = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: sp, offset: 8 },
                        );
                        let esz = self.tmeta(elem_ty).size.max(1) as i64;
                        let hdr = self.ir.create_block(&[IrType::I64]);
                        let body_bb = self.ir.create_block(&[]);
                        let exit_bb = self.ir.create_block(&[]);
                        let z = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                        let a0 = self.ir.push_args(&[z]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: hdr,
                                args: a0,
                            },
                        );
                        self.cur_bb = hdr;
                        self.ir.begin_block(hdr);
                        let ci = self.ir.block_param(hdr, 0);
                        let cond = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ult, ci, ln),
                        );
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond,
                                then_bb: body_bb,
                                then_args: ArgRange::EMPTY,
                                else_bb: exit_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = body_bb;
                        self.ir.begin_block(body_bb);
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let off = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Mul(ci, eszv));
                        let ep = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, off));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: ep,
                                offset: 0,
                                val,
                            },
                        );
                        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                        let ni = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Add(ci, one));
                        let ba = self.ir.push_args(&[ni]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: hdr,
                                args: ba,
                            },
                        );
                        self.cur_bb = exit_bb;
                        self.ir.begin_block(exit_bb);
                        ValueId::NONE
                    }
                    SliceOp::CopyFrom => {
                        let src_sp = self.lower_expr(call_args[0].expr);
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: sp, offset: 0 },
                        );
                        let src_dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load {
                                ptr: src_sp,
                                offset: 0,
                            },
                        );
                        let ln = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load {
                                ptr: src_sp,
                                offset: 8,
                            },
                        );
                        let esz = self.tmeta(elem_ty).size.max(1) as i64;
                        let hdr = self.ir.create_block(&[IrType::I64]);
                        let body_bb = self.ir.create_block(&[]);
                        let exit_bb = self.ir.create_block(&[]);
                        let z = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                        let a0 = self.ir.push_args(&[z]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: hdr,
                                args: a0,
                            },
                        );
                        self.cur_bb = hdr;
                        self.ir.begin_block(hdr);
                        let ci = self.ir.block_param(hdr, 0);
                        let cond = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ult, ci, ln),
                        );
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond,
                                then_bb: body_bb,
                                then_args: ArgRange::EMPTY,
                                else_bb: exit_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = body_bb;
                        self.ir.begin_block(body_bb);
                        let eszv = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let off = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Mul(ci, eszv));
                        let ep_d = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, off));
                        let ep_s =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(src_dp, off));
                        let v = self.ir.push_inst(
                            self.cur_bb,
                            self.scalar_ty(elem_ty),
                            Op::Load {
                                ptr: ep_s,
                                offset: 0,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: ep_d,
                                offset: 0,
                                val: v,
                            },
                        );
                        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                        let ni = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Add(ci, one));
                        let ba = self.ir.push_args(&[ni]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::Br {
                                target: hdr,
                                args: ba,
                            },
                        );
                        self.cur_bb = exit_bb;
                        self.ir.begin_block(exit_bb);
                        ValueId::NONE
                    }
                    SliceOp::SplitAt => {
                        let mid = self.lower_expr(call_args[0].expr);
                        let dp = self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::Load { ptr: sp, offset: 0 },
                        );
                        let len = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Load { ptr: sp, offset: 8 },
                        );
                        // Bounds check: mid <= len (unsigned)
                        let oob = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ugt, mid, len),
                        );
                        let (trap_bb, trap_args) = self.get_bounds_trap_bb_vals(mid, len);
                        let ok_bb = self.ir.create_block(&[]);
                        self.ir.set_term(
                            self.cur_bb,
                            Term::BrIf {
                                cond: oob,
                                then_bb: trap_bb,
                                then_args: trap_args,
                                else_bb: ok_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        self.cur_bb = ok_bb;
                        self.ir.begin_block(ok_bb);

                        let esz = self.tmeta(elem_ty).size as i64;
                        let eszv = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                        let byte_off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(mid, eszv));
                        let right_dp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, byte_off));
                        let right_len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Sub(len, mid));

                        let slot = self.ir.new_slot(32, 8);
                        let out_p = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store { ptr: out_p, offset: 0, val: dp },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store { ptr: out_p, offset: 8, val: mid },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store { ptr: out_p, offset: 16, val: right_dp },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store { ptr: out_p, offset: 24, val: right_len },
                        );
                        out_p
                    }
                }
            }
            ResolvedCall::TableMethod { recv, tbl_ty, op } => {
                let tp = self.lower_expr(recv);
                let tm = match self.tmeta(tbl_ty).kind.clone() {
                    TypeKind::Table(tm) => tm,
                    _ => return ValueId::NONE,
                };
                match op {
                    TableOp::Push | TableOp::Spawn => {
                        let row_v = self.lower_expr(call_args[0].expr);
                        let row_p = self.spill_scalar_to_temp(row_v, tm.row_ty);
                        let mut off_bytes = Vec::with_capacity(tm.cols.len() * 4);
                        for c in &tm.cols {
                            off_bytes.extend_from_slice(&c.struct_offset.to_le_bytes());
                        }
                        let data_id = DataId(self.rodata.len() as u32);
                        self.rodata.push(off_bytes);
                        let off_p =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(data_id));
                        let r = self.ir.push_args(&[tp, row_p, off_p]);
                        if op == TableOp::Push {
                            // Inline fast path: if count < capacity, scatter columns directly and bump count.
                            let count_v = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I32,
                                Op::Load { ptr: tp, offset: 0 },
                            );
                            let cap_v = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I32,
                                Op::Load { ptr: tp, offset: 4 },
                            );
                            let has_room = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I8,
                                Op::ICmp(ICmpCond::Ult, count_v, cap_v),
                            );
                            let fast_bb = self.ir.create_block(&[]);
                            let grow_bb = self.ir.create_block(&[]);
                            let done_bb = self.ir.create_block(&[IrType::I32]);
                            self.ir.set_term(
                                self.cur_bb,
                                Term::BrIf {
                                    cond: has_room,
                                    then_bb: fast_bb,
                                    then_args: ArgRange::EMPTY,
                                    else_bb: grow_bb,
                                    else_args: ArgRange::EMPTY,
                                },
                            );

                            self.ir.begin_block(fast_bb);
                            self.cur_bb = fast_bb;
                            let idx64 =
                                self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(count_v));
                            for (ci, col) in tm.cols.iter().enumerate() {
                                let col_ptr = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Load {
                                        ptr: tp,
                                        offset: crate::runtime::TABLE_COL_PTRS_OFFSET as i32
                                            + (ci as i32) * 8,
                                    },
                                );
                                let esz = self.tmeta(col.ty).size.max(1) as i64;
                                let esz_v = self
                                    .ir
                                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                                let byte_off = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::I64,
                                    Op::Mul(idx64, esz_v),
                                );
                                let dst_p = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Add(col_ptr, byte_off),
                                );
                                let sty = self.scalar_ty(col.ty);
                                if sty != IrType::Ptr
                                    || matches!(self.tmeta(col.ty).kind, TypeKind::Ptr(_))
                                {
                                    let val = self.ir.push_inst(
                                        self.cur_bb,
                                        sty,
                                        Op::Load {
                                            ptr: row_p,
                                            offset: col.struct_offset as i32,
                                        },
                                    );
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::Store {
                                            ptr: dst_p,
                                            offset: 0,
                                            val,
                                        },
                                    );
                                } else {
                                    let src_off = self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::I64,
                                        Op::ConstInt(col.struct_offset as i64),
                                    );
                                    let src_p = self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Ptr,
                                        Op::Add(row_p, src_off),
                                    );
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::Memcpy {
                                            dst: dst_p,
                                            src: src_p,
                                            size: esz as u32,
                                        },
                                    );
                                }
                            }
                            let one = self.ir.push_inst(self.cur_bb, IrType::I32, Op::ConstInt(1));
                            let next_cnt = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I32,
                                Op::Add(count_v, one),
                            );
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: tp,
                                    offset: 0,
                                    val: next_cnt,
                                },
                            );
                            let fast_args = self.ir.push_args(&[count_v]);
                            self.ir.set_term(
                                self.cur_bb,
                                Term::Br {
                                    target: done_bb,
                                    args: fast_args,
                                },
                            );

                            self.ir.begin_block(grow_bb);
                            self.cur_bb = grow_bb;
                            let slow_idx = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I32,
                                Op::CallRuntime {
                                    func: RuntimeFn::TablePushRow,
                                    args: r,
                                },
                            );
                            let slow_args = self.ir.push_args(&[slow_idx]);
                            self.ir.set_term(
                                self.cur_bb,
                                Term::Br {
                                    target: done_bb,
                                    args: slow_args,
                                },
                            );

                            self.ir.begin_block(done_bb);
                            self.cur_bb = done_bb;
                            self.ir.block_param(done_bb, 0)
                        } else {
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::I64,
                                Op::CallRuntime {
                                    func: RuntimeFn::TableSpawnRow,
                                    args: r,
                                },
                            )
                        }
                    }
                    TableOp::Destroy => {
                        let hv = self.lower_expr(call_args[0].expr);
                        let h64 = self.coerce_value(hv, TypeId::U64);
                        let r = self.ir.push_args(&[tp, h64]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::CallRuntime {
                                func: RuntimeFn::TableDestroyHandle,
                                args: r,
                            },
                        )
                    }
                    TableOp::SwapRemove => {
                        let rv = self.lower_expr(call_args[0].expr);
                        let r64 = self.coerce_value(rv, TypeId::U64);
                        let r = self.ir.push_args(&[tp, r64]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::CallRuntime {
                                func: RuntimeFn::TableSwapRemove,
                                args: r,
                            },
                        )
                    }
                    TableOp::Clear => {
                        let r = self.ir.push_args(&[tp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::TableClear,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    TableOp::Reserve => {
                        let nv = self.lower_expr(call_args[0].expr);
                        let n32 = self.coerce_value(nv, TypeId::U32);
                        let r = self.ir.push_args(&[tp, n32]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::TableReserve,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    TableOp::Append => {
                        let src_t = self.lower_expr(call_args[0].expr);
                        let r = self.ir.push_args(&[tp, src_t]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::TableAppend,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    TableOp::Get => {
                        let iv = self.lower_expr(call_args[0].expr);
                        let iv64 = self.coerce_value(iv, TypeId::U64);
                        let rm = self.tmeta(tm.row_ty).clone();
                        let slot = self.ir.new_slot(rm.size.max(1), rm.align);
                        let dst = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        self.emit_table_gather_row(tp, iv64, &tm, dst);
                        dst
                    }
                    TableOp::Set => {
                        let iv = self.lower_expr(call_args[0].expr);
                        let iv64 = self.coerce_value(iv, TypeId::U64);
                        let rv = self.lower_expr(call_args[1].expr);
                        let rp = self.spill_scalar_to_temp(rv, tm.row_ty);
                        for (ci, col) in tm.cols.iter().enumerate() {
                            let col_ptr = self.emit_col_ptr(tp, ci, false);
                            let esz = col.elem_size.max(1) as i64;
                            let eszv =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                            let off =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::I64, Op::Mul(iv64, eszv));
                            let dst =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(col_ptr, off));
                            let fv = self.ir.push_inst(
                                self.cur_bb,
                                self.scalar_ty(col.ty),
                                Op::Load {
                                    ptr: rp,
                                    offset: col.struct_offset as i32,
                                },
                            );
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: dst,
                                    offset: 0,
                                    val: fv,
                                },
                            );
                        }
                        ValueId::NONE
                    }
                    TableOp::Count => {
                        self.ir
                            .push_inst(self.cur_bb, IrType::I32, Op::Load { ptr: tp, offset: 0 })
                    }
                    TableOp::Row => {
                        let iv64 = self.coerce_index_u64(call_args[0].expr);
                        let cnt32 = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I32, Op::Load { ptr: tp, offset: 0 });
                        let cnt64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(cnt32));
                        let ok = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Ult, iv64, cnt64),
                        );
                        let slot = self.ir.new_slot(16, 8);
                        let opt_ptr =
                            self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: opt_ptr,
                                offset: 0,
                                val: ok,
                            },
                        );
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: opt_ptr,
                                offset: 8,
                                val: iv64,
                            },
                        );
                        opt_ptr
                    }
                    TableOp::RowAssert => {
                        let iv64 = self.coerce_index_u64(call_args[0].expr);
                        self.emit_count_bounds_check(tp, iv64);
                        iv64
                    }
                }
            }
            ResolvedCall::AtomicMethod { recv, elem_ty, op } => {
                let ap = self.lower_expr(recv);
                let is_64 = matches!(elem_ty, TypeId::I64 | TypeId::U64 | TypeId::F64);
                let raw_ir_ty = if is_64 { IrType::I64 } else { IrType::I32 };
                match op {
                    AtomicOp::Load => {
                        let ord = self.lower_expr(call_args[0].expr);
                        let r = self.ir.push_args(&[ap, ord]);
                        let raw = self.ir.push_inst(
                            self.cur_bb,
                            raw_ir_ty,
                            Op::CallRuntime {
                                func: if is_64 {
                                    RuntimeFn::AtomicLoad64
                                } else {
                                    RuntimeFn::AtomicLoad32
                                },
                                args: r,
                            },
                        );
                        self.atomic_unpack_val(raw, elem_ty)
                    }
                    AtomicOp::Store => {
                        let val = self.lower_expr(call_args[0].expr);
                        let val = self.coerce_value(val, elem_ty);
                        let packed = self.atomic_pack_val(val, elem_ty);
                        let ord = self.lower_expr(call_args[1].expr);
                        let r = self.ir.push_args(&[ap, packed, ord]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: if is_64 {
                                    RuntimeFn::AtomicStore64
                                } else {
                                    RuntimeFn::AtomicStore32
                                },
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    AtomicOp::Swap => {
                        let val = self.lower_expr(call_args[0].expr);
                        let val = self.coerce_value(val, elem_ty);
                        let packed = self.atomic_pack_val(val, elem_ty);
                        let ord = self.lower_expr(call_args[1].expr);
                        let r = self.ir.push_args(&[ap, packed, ord]);
                        let raw = self.ir.push_inst(
                            self.cur_bb,
                            raw_ir_ty,
                            Op::CallRuntime {
                                func: if is_64 {
                                    RuntimeFn::AtomicSwap64
                                } else {
                                    RuntimeFn::AtomicSwap32
                                },
                                args: r,
                            },
                        );
                        self.atomic_unpack_val(raw, elem_ty)
                    }
                    AtomicOp::FetchAdd | AtomicOp::FetchSub => {
                        let delta = self.lower_expr(call_args[0].expr);
                        let delta = self.coerce_value(delta, elem_ty);
                        let packed = self.atomic_pack_val(delta, elem_ty);
                        let ord = self.lower_expr(call_args[1].expr);
                        let r = self.ir.push_args(&[ap, packed, ord]);
                        let func = match (op, elem_ty) {
                            (AtomicOp::FetchAdd, TypeId::F32) => RuntimeFn::AtomicFetchAddF32,
                            (AtomicOp::FetchSub, TypeId::F32) => RuntimeFn::AtomicFetchSubF32,
                            (AtomicOp::FetchAdd, TypeId::F64) => RuntimeFn::AtomicFetchAddF64,
                            (AtomicOp::FetchSub, TypeId::F64) => RuntimeFn::AtomicFetchSubF64,
                            (AtomicOp::FetchAdd, _) if is_64 => RuntimeFn::AtomicFetchAdd64,
                            (AtomicOp::FetchSub, _) if is_64 => RuntimeFn::AtomicFetchSub64,
                            (AtomicOp::FetchAdd, _) => RuntimeFn::AtomicFetchAdd32,
                            _ => RuntimeFn::AtomicFetchSub32,
                        };
                        let raw = self.ir.push_inst(
                            self.cur_bb,
                            raw_ir_ty,
                            Op::CallRuntime { func, args: r },
                        );
                        self.atomic_unpack_val(raw, elem_ty)
                    }
                    AtomicOp::CompareExchange => {
                        let exp = self.lower_expr(call_args[0].expr);
                        let exp = self.coerce_value(exp, elem_ty);
                        let exp_p = self.atomic_pack_val(exp, elem_ty);
                        let newv = self.lower_expr(call_args[1].expr);
                        let newv = self.coerce_value(newv, elem_ty);
                        let new_p = self.atomic_pack_val(newv, elem_ty);
                        let succ = self.lower_expr(call_args[2].expr);
                        let fail = self.lower_expr(call_args[3].expr);
                        let r = self.ir.push_args(&[ap, exp_p, new_p, succ, fail]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::CallRuntime {
                                func: if is_64 {
                                    RuntimeFn::AtomicCas64
                                } else {
                                    RuntimeFn::AtomicCas32
                                },
                                args: r,
                            },
                        )
                    }
                    AtomicOp::Share => {
                        let r = self.ir.push_args(&[ap]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::CallRuntime {
                                func: if is_64 {
                                    RuntimeFn::AtomicShare64
                                } else {
                                    RuntimeFn::AtomicShare32
                                },
                                args: r,
                            },
                        )
                    }
                    AtomicOp::Wait => {
                        let exp = self.lower_expr(call_args[0].expr);
                        let exp = self.coerce_value(exp, TypeId::U32);
                        let r = self.ir.push_args(&[ap, exp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::AtomicWait32,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    AtomicOp::NotifyOne => {
                        let r = self.ir.push_args(&[ap]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::AtomicNotifyOne32,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    AtomicOp::NotifyAll => {
                        let r = self.ir.push_args(&[ap]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::AtomicNotifyAll32,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    AtomicOp::RawPtr => ap,
                    AtomicOp::WakeFn => {
                        let r = self.ir.push_args(&[]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::CallRuntime {
                                func: RuntimeFn::AtomicWake32Fn,
                                args: r,
                            },
                        )
                    }
                }
            }
            ResolvedCall::RingBufferInit { elem_ty, .. } => {
                let (em_size, em_align) = {
                    let em = self.tmeta(elem_ty);
                    (em.size.max(1) as i64, em.align.max(1) as i64)
                };
                let esz = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(em_size));
                let ealign = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(em_align));
                let cap_v = self.lower_expr(call_args[0].expr);
                let cap_v = self.coerce_value(cap_v, TypeId::U64);
                let r = self.ir.push_args(&[esz, ealign, cap_v]);
                let rb_ptr = self.ir.push_inst(
                    self.cur_bb,
                    IrType::Ptr,
                    Op::CallRuntime {
                        func: RuntimeFn::RingNew,
                        args: r,
                    },
                );
                let tup_ptr = dest.map(|(p, _)| p).unwrap_or_else(|| {
                    let slot = self.ir.new_slot(16, 8);
                    self.ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                });
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: tup_ptr,
                        offset: 0,
                        val: rb_ptr,
                    },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: tup_ptr,
                        offset: 8,
                        val: rb_ptr,
                    },
                );
                tup_ptr
            }
            ResolvedCall::RingMethod { recv, op, .. } => {
                let rp = self.lower_expr(recv);
                match op {
                    RingOp::WriteSlice => {
                        let max_v = self.lower_expr(call_args[0].expr);
                        let max_v = self.coerce_value(max_v, TypeId::U64);
                        let slot = self.ir.new_slot(16, 8);
                        let sp = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let r = self.ir.push_args(&[rp, max_v, sp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::RingWriteBegin,
                                args: r,
                            },
                        );
                        sp
                    }
                    RingOp::ReadSlice => {
                        let max_v = self.lower_expr(call_args[0].expr);
                        let max_v = self.coerce_value(max_v, TypeId::U64);
                        let slot = self.ir.new_slot(16, 8);
                        let sp = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                        let r = self.ir.push_args(&[rp, max_v, sp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::RingReadBegin,
                                args: r,
                            },
                        );
                        sp
                    }
                    RingOp::Commit => {
                        let n_v = self.lower_expr(call_args[0].expr);
                        let n_v = self.coerce_value(n_v, TypeId::U64);
                        let r = self.ir.push_args(&[rp, n_v]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::RingWriteCommitSet,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    RingOp::Consume => {
                        let n_v = self.lower_expr(call_args[0].expr);
                        let n_v = self.coerce_value(n_v, TypeId::U64);
                        let r = self.ir.push_args(&[rp, n_v]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::RingReadConsumeSet,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    RingOp::AvailableWrite => {
                        let r = self.ir.push_args(&[rp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::CallRuntime {
                                func: RuntimeFn::RingAvailableWrite,
                                args: r,
                            },
                        )
                    }
                    RingOp::AvailableRead => {
                        let r = self.ir.push_args(&[rp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::CallRuntime {
                                func: RuntimeFn::RingAvailableRead,
                                args: r,
                            },
                        )
                    }
                    RingOp::Capacity => {
                        let r = self.ir.push_args(&[rp]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::CallRuntime {
                                func: RuntimeFn::RingCapacity,
                                args: r,
                            },
                        )
                    }
                }
            }
            ResolvedCall::TripleBufferInit { container_ty, .. } => {
                let tb_ptr = match self.tmeta(container_ty).kind.clone() {
                    TypeKind::Vec(elem_ty) => {
                        let esz = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::ConstInt(self.tmeta(elem_ty).size.max(1) as i64),
                        );
                        let r = self.ir.push_args(&[esz]);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::CallRuntime {
                                func: RuntimeFn::TripleNewVec,
                                args: r,
                            },
                        )
                    }
                    TypeKind::Table(tm) => {
                        let mut sizes_bytes = Vec::with_capacity(tm.cols.len() * 4);
                        for c in &tm.cols {
                            sizes_bytes.extend_from_slice(&c.elem_size.max(1).to_le_bytes());
                        }
                        let data_id = DataId(self.rodata.len() as u32);
                        self.rodata.push(sizes_bytes);
                        let n = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I32,
                            Op::ConstInt(tm.cols.len() as i64),
                        );
                        let sp = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(data_id));
                        let cap = if let Some(a) = call_args.first() {
                            let v = self.lower_expr(a.expr);
                            self.coerce_value(v, TypeId::U32)
                        } else {
                            self.ir
                                .push_inst(self.cur_bb, IrType::I32, Op::ConstInt(16))
                        };
                        let mut tables = [ValueId::NONE; 3];
                        for slot in &mut tables {
                            let r = self.ir.push_args(&[n, sp, cap]);
                            *slot = self.ir.push_inst(
                                self.cur_bb,
                                IrType::Ptr,
                                Op::CallRuntime {
                                    func: RuntimeFn::TableNew,
                                    args: r,
                                },
                            );
                        }
                        let r = self.ir.push_args(&tables);
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Ptr,
                            Op::CallRuntime {
                                func: RuntimeFn::TripleNewTable,
                                args: r,
                            },
                        )
                    }
                    _ => self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(0)),
                };
                let tup_ptr = dest.map(|(p, _)| p).unwrap_or_else(|| {
                    let slot = self.ir.new_slot(16, 8);
                    self.ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                });
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: tup_ptr,
                        offset: 0,
                        val: tb_ptr,
                    },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: tup_ptr,
                        offset: 8,
                        val: tb_ptr,
                    },
                );
                tup_ptr
            }
            ResolvedCall::TripleMethod { recv, op, .. } => {
                let tp = self.lower_expr(recv);
                let r = self.ir.push_args(&[tp]);
                match op {
                    TripleOp::Back => self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::CallRuntime {
                            func: RuntimeFn::TripleBackPtr,
                            args: r,
                        },
                    ),
                    TripleOp::Front => self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::CallRuntime {
                            func: RuntimeFn::TripleFrontPtr,
                            args: r,
                        },
                    ),
                    TripleOp::Publish => {
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::TriplePublish,
                                args: r,
                            },
                        );
                        ValueId::NONE
                    }
                    TripleOp::Swap => self.ir.push_inst(
                        self.cur_bb,
                        IrType::I8,
                        Op::CallRuntime {
                            func: RuntimeFn::TripleSwap,
                            args: r,
                        },
                    ),
                }
            }
            ResolvedCall::SliceFromRawParts { .. } => {
                let ptr_v = self.lower_expr(call_args[0].expr);
                let len_v = self.lower_expr(call_args[1].expr);
                let len_64 = self.coerce_value(len_v, TypeId::U64);
                let slot = self.ir.new_slot(16, 8);
                let sp = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: 0,
                        val: ptr_v,
                    },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sp,
                        offset: 8,
                        val: len_64,
                    },
                );
                sp
            }
            ResolvedCall::MathSinCos => {
                let xv = self.lower_expr(call_args[0].expr);
                let x64 = self.coerce_value(xv, TypeId::F64);
                let r = self.ir.push_args(&[x64]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::F64,
                    Op::CallRuntime {
                        func: RuntimeFn::MathSin,
                        args: r,
                    },
                )
            }
            ResolvedCall::SetOverride { .. }
            | ResolvedCall::SetSpreadOverride { .. }
            | ResolvedCall::DirectFn(_)
            | ResolvedCall::UfcsFn { .. } => {
                // Walk any `set` builder override chain back to the root `DirectFn` / `UfcsFn` call!
                // Fast-path: 99.9% of calls have 0 overrides (zero heap alloc!).
                #[derive(Clone, Copy)]
                enum SetOv {
                    Field(u16, Option<ExprId>),
                    Spread { alias: SymId, expr: ExprId },
                }
                let mut ov_arr = [SetOv::Field(0, None); 8];
                let mut ov_len = 0usize;
                let mut ov_extra: Vec<SetOv> = Vec::new();
                let mut cur_eid = eid;
                let (target_fid, ufcs_recv, root_args_range) = loop {
                    match self.typed.call_targets[cur_eid.0 as usize] {
                        ResolvedCall::SetOverride {
                            field_idx,
                            base_expr,
                            ..
                        } => {
                            if let ExprKind::Call { args: a_r, .. } = self.ast.expr(cur_eid).kind {
                                let arg_expr = if a_r.len > 0 {
                                    Some(self.ast.call_args[a_r.start as usize].expr)
                                } else {
                                    None
                                };
                                let entry = SetOv::Field(field_idx, arg_expr);
                                if ov_len < 8 {
                                    ov_arr[ov_len] = entry;
                                    ov_len += 1;
                                } else {
                                    ov_extra.push(entry);
                                }
                            }
                            cur_eid = base_expr;
                        }
                        ResolvedCall::SetSpreadOverride {
                            spread_alias,
                            base_expr,
                            ..
                        } => {
                            if let ExprKind::Call { args: a_r, .. } = self.ast.expr(cur_eid).kind {
                                if a_r.len > 0 {
                                    let entry = SetOv::Spread {
                                        alias: spread_alias,
                                        expr: self.ast.call_args[a_r.start as usize].expr,
                                    };
                                    if ov_len < 8 {
                                        ov_arr[ov_len] = entry;
                                        ov_len += 1;
                                    } else {
                                        ov_extra.push(entry);
                                    }
                                }
                            }
                            cur_eid = base_expr;
                        }
                        ResolvedCall::DirectFn(fid) => {
                            let r = match self.ast.expr(cur_eid).kind {
                                ExprKind::Call { args: a_r, .. } => a_r,
                                _ => IdRange::EMPTY,
                            };
                            let resolved_fid = if self.index.fns[fid.0 as usize].kind == crate::ast::FnKind::Kernel {
                                self.index.resolve_kernel_target(fid, self.target_arch, self.enable_avx2)
                            } else {
                                fid
                            };
                            break (resolved_fid, None, r);
                        }
                        ResolvedCall::UfcsFn { fid, receiver } => {
                            let r = match self.ast.expr(cur_eid).kind {
                                ExprKind::Call { args: a_r, .. } => a_r,
                                _ => IdRange::EMPTY,
                            };
                            break (fid, Some(receiver), r);
                        }
                        _ => return ValueId::NONE,
                    }
                };
                if ov_len > 1 {
                    ov_arr[..ov_len].reverse();
                }
                if !ov_extra.is_empty() {
                    ov_extra.reverse();
                }

                let target_sig = &self.index.fns[target_fid.0 as usize];
                let uses_sret = fn_uses_sret(self.index, target_sig.ret_ty);
                let rstart = root_args_range.start as usize;
                let rlen = root_args_range.len as usize;
                let vm = self.vals_buf.len();
                let sret_val = if uses_sret {
                    let p = if let Some((dp, dt)) = dest {
                        if dt == target_sig.ret_ty {
                            dp
                        } else {
                            let m = self.index.type_meta(target_sig.ret_ty);
                            let slot = self.ir.new_slot(m.size.max(1), m.align);
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                        }
                    } else {
                        let m = self.index.type_meta(target_sig.ret_ty);
                        let slot = self.ir.new_slot(m.size.max(1), m.align);
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                    };
                    self.vals_buf.push(p);
                    Some(p)
                } else {
                    None
                };

                let total_req = rlen + usize::from(ufcs_recv.is_some());
                let n_recv = usize::from(ufcs_recv.is_some());
                for i in 0..total_req {
                    let aexpr = if i == 0 && ufcs_recv.is_some() {
                        ufcs_recv.unwrap()
                    } else {
                        self.ast.call_args[rstart + (i - n_recv)].expr
                    };
                    if let Some(p) = target_sig.params.get(i) {
                        let a_ty = self.typed.expr_types[aexpr.0 as usize];
                        let v = self.lower_expr(aexpr);
                        // Zero-monomorphization `Table[T]` -> `view`, `view` -> narrower `view`, `[T, N]` -> `[T]`, and `Vec[T]` -> `[T]` coercion!
                        let v = if let (TypeKind::Array { len, .. }, TypeKind::Slice { .. }) =
                            (&self.tmeta(a_ty).kind, &self.tmeta(p.ty).kind)
                        {
                            let len = *len;
                            self.emit_array_to_slice(v, len)
                        } else if matches!(self.tmeta(a_ty).kind, TypeKind::Vec(_))
                            && matches!(self.tmeta(p.ty).kind, TypeKind::Slice { .. })
                        {
                            self.emit_vec_to_slice(v)
                        } else if matches!(self.tmeta(a_ty).kind, TypeKind::Table(_))
                            && matches!(self.tmeta(p.ty).kind, TypeKind::View(_))
                        {
                            let (TypeKind::Table(tm), TypeKind::View(vm_meta)) =
                                (self.tmeta(a_ty).kind.clone(), self.tmeta(p.ty).kind.clone())
                            else {
                                unreachable!()
                            };
                            let slot_sz = (8 + vm_meta.columns.len() * 8) as u32;
                            let slot = self.ir.new_slot(slot_sz, 8);
                            let vp =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                            let cnt = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I32,
                                Op::Load { ptr: v, offset: 0 },
                            );
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: vp,
                                    offset: 0,
                                    val: cnt,
                                },
                            );
                            for (vi, vcol) in vm_meta.columns.iter().enumerate() {
                                let ci = tm
                                    .cols
                                    .iter()
                                    .position(|c| c.path == vcol.path)
                                    .unwrap_or(0);
                                let cp = self.emit_col_ptr(v, ci, false);
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store {
                                        ptr: vp,
                                        offset: 8 + (vi as i32) * 8,
                                        val: cp,
                                    },
                                );
                            }
                            vp
                        } else if a_ty != p.ty
                            && matches!(self.tmeta(a_ty).kind, TypeKind::View(_))
                            && matches!(self.tmeta(p.ty).kind, TypeKind::View(_))
                        {
                            let (TypeKind::View(src_vm), TypeKind::View(dst_vm)) =
                                (self.tmeta(a_ty).kind.clone(), self.tmeta(p.ty).kind.clone())
                            else {
                                unreachable!()
                            };
                            let slot_sz = (8 + dst_vm.columns.len() * 8) as u32;
                            let slot = self.ir.new_slot(slot_sz, 8);
                            let vp =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                            let cnt = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I32,
                                Op::Load { ptr: v, offset: 0 },
                            );
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: vp,
                                    offset: 0,
                                    val: cnt,
                                },
                            );
                            for (di, dcol) in dst_vm.columns.iter().enumerate() {
                                let si = src_vm
                                    .columns
                                    .iter()
                                    .position(|c| c.path == dcol.path)
                                    .unwrap_or(0);
                                let cp = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Load {
                                        ptr: v,
                                        offset: 8 + (si as i32) * 8,
                                    },
                                );
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store {
                                        ptr: vp,
                                        offset: 8 + (di as i32) * 8,
                                        val: cp,
                                    },
                                );
                            }
                            vp
                        } else {
                            self.coerce_value(v, p.ty)
                        };
                        self.vals_buf.push(v);
                    }
                }

                // Append `set` parameters: evaluate overrides strictly left-to-right in call-chain
                // order (`items.fn.set.lowering`), passing plain `set` fields directly and each
                // `set ..Struct as alias` spread group as a single `Ptr` parameter.
                let n_set = target_sig.set_fields.len();
                let prev_set_orig = self.ir.cur_origin;
                if n_set > 0 {
                    if self.ir.record_meta {
                        self.ir.cur_origin = crate::link::OriginTag::SetMarshal;
                    }
                    #[derive(Clone, Copy)]
                    enum EvalOv {
                        Field(u16, ValueId, Option<u64>),
                        Spread(SymId, ValueId),
                    }
                    let total_ov = ov_extra.len() + ov_len;
                    let mut eval_arr = [EvalOv::Field(0, ValueId::NONE, None); 8];
                    let mut eval_vec: Vec<EvalOv> = if total_ov > 8 {
                        Vec::with_capacity(total_ov)
                    } else {
                        Vec::new()
                    };
                    let mut eval_len = 0usize;
                    for &ov in ov_extra.iter().chain(ov_arr[..ov_len].iter()) {
                        let eov = match ov {
                            SetOv::Field(fidx, ov_expr) => {
                                let sf = &target_sig.set_fields[fidx as usize];
                                let v = match ov_expr {
                                    Some(e) => {
                                        let e_ty = self.typed.expr_types[e.0 as usize];
                                        if let TypeKind::Option(inner_ty) = self.tmeta(sf.ty).kind {
                                            if e_ty != sf.ty {
                                                self.emit_tagged_value(sf.ty, 1, e, inner_ty)
                                            } else {
                                                let raw = self.lower_expr(e);
                                                self.coerce_value(raw, sf.ty)
                                            }
                                        } else {
                                            let raw = self.lower_expr(e);
                                            self.coerce_value(raw, sf.ty)
                                        }
                                    }
                                    None => self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1)),
                                };
                                let cbits = self.ir.insts.last().and_then(|inst| {
                                    if inst.dst == v {
                                        match inst.op {
                                            Op::ConstInt(c) => Some(c as u64),
                                            Op::ConstFloat(bits) => Some(bits),
                                            _ => None,
                                        }
                                    } else {
                                        None
                                    }
                                });
                                EvalOv::Field(fidx, v, cbits)
                            }
                            SetOv::Spread {
                                alias,
                                expr: sp_expr,
                                ..
                            } => {
                                let sptr = self.lower_expr(sp_expr);
                                EvalOv::Spread(alias, sptr)
                            }
                        };
                        if total_ov > 8 {
                            eval_vec.push(eov);
                        } else {
                            eval_arr[eval_len] = eov;
                            eval_len += 1;
                        }
                    }
                    let eval_ovs: &[EvalOv] = if total_ov > 8 {
                        &eval_vec
                    } else {
                        &eval_arr[..eval_len]
                    };

                    let mut si = 0usize;
                    while si < n_set {
                        let sf = &target_sig.set_fields[si];
                        if let (Some(alias), Some(stid)) = (sf.spread_alias, sf.spread_struct) {
                            let group_start = si;
                            while si < n_set
                                && target_sig.set_fields[si].spread_alias == Some(alias)
                            {
                                si += 1;
                            }
                            let group_end = si;

                            // Find the last Spread override for this alias (if any) and whether any
                            // Field override for this group appears after it.
                            let mut last_spread: Option<(usize, ValueId)> = None;
                            let mut has_field_after = false;
                            for (oi, eov) in eval_ovs.iter().enumerate() {
                                match *eov {
                                    EvalOv::Spread(a, sp) if a == alias => {
                                        last_spread = Some((oi, sp));
                                        has_field_after = false;
                                    }
                                    EvalOv::Field(fidx, _, _)
                                        if (fidx as usize) >= group_start
                                            && (fidx as usize) < group_end =>
                                    {
                                        has_field_after = true;
                                    }
                                    _ => {}
                                }
                            }

                            if let Some((_, sp)) = last_spread {
                                if !has_field_after {
                                    // Pure `.style(x)` with no later field overrides: pass pointer directly!
                                    self.vals_buf.push(sp);
                                    continue;
                                }
                            }

                            let m = self.index.type_meta(stid);
                            let sz = m.size;
                            let al = m.align;
                            let fields_meta = match &m.kind {
                                TypeKind::Struct(sm) => sm.fields.as_slice(),
                                _ => &[],
                            };

                            // Single unified `.rodata` packing path for `last_spread.is_none()`:
                            // packs defaults + any constant scalar overrides into `.rodata`.
                            let mut rodata_baked = false;
                            let mut rodata_id = DataId(u32::MAX);
                            let mut rodata_all_zero = false;
                            if last_spread.is_none() && sz > 0 && sz <= 1024 {
                                let all_defaults_zero = (group_start..group_end).all(|gi| {
                                    self.const_val_is_zero(target_sig.set_fields[gi].default_val)
                                });
                                let mut any_nonzero_const_ov = false;
                                let mut any_dyn_ov = false;
                                if all_defaults_zero {
                                    for eov in eval_ovs {
                                        if let EvalOv::Field(fidx, _, cbits) = *eov {
                                            let gi = fidx as usize;
                                            if gi >= group_start && gi < group_end {
                                                match cbits {
                                                    Some(0) => {}
                                                    Some(_) => any_nonzero_const_ov = true,
                                                    None => any_dyn_ov = true,
                                                }
                                            }
                                        }
                                    }
                                }
                                if all_defaults_zero && !any_nonzero_const_ov && any_dyn_ov {
                                    rodata_baked = true;
                                    rodata_all_zero = true;
                                } else {
                                let mut packed = [0u8; 1024];
                                let mut ok = true;
                                for (fi, gi) in (group_start..group_end).enumerate() {
                                    let sfield = &target_sig.set_fields[gi];
                                    if let Some(fmeta) = fields_meta
                                        .get(fi)
                                        .filter(|f| f.name == sfield.name)
                                        .or_else(|| {
                                            fields_meta
                                                .iter()
                                                .find(|f| f.name == sfield.name)
                                        })
                                    {
                                        let off = fmeta.offset as usize;
                                        let fsz =
                                            self.index.type_meta(fmeta.ty).size as usize;
                                        if !self.try_pack_const_bytes(
                                            sfield.default_val,
                                            fmeta.ty,
                                            &mut packed[off..off + fsz],
                                        ) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok {
                                    rodata_baked = true;
                                    let mut has_dynamic_ov = false;
                                    for (oi, eov) in eval_ovs.iter().enumerate() {
                                        let EvalOv::Field(fidx, _, cbits) = *eov else {
                                            continue;
                                        };
                                        let gi = fidx as usize;
                                        if gi < group_start || gi >= group_end {
                                            continue;
                                        }
                                        if eval_ovs[oi + 1..].iter().any(|later| {
                                            matches!(*later, EvalOv::Field(lf, _, _) if lf == fidx)
                                        }) {
                                            continue;
                                        }
                                        let sfield = &target_sig.set_fields[gi];
                                        let fi = gi - group_start;
                                        let mut baked = false;
                                        if let (Some(bits), Some(fmeta)) = (
                                            cbits,
                                            fields_meta
                                                .get(fi)
                                                .filter(|f| f.name == sfield.name)
                                                .or_else(|| {
                                                    fields_meta
                                                        .iter()
                                                        .find(|f| f.name == sfield.name)
                                                }),
                                        ) {
                                            if self.index.is_scalar_ir(fmeta.ty) {
                                                let fsz =
                                                    self.index.type_meta(fmeta.ty).size as usize;
                                                let off = fmeta.offset as usize;
                                                if matches!(fsz, 1 | 2 | 4 | 8)
                                                    && off + fsz <= sz as usize
                                                {
                                                    let le = bits.to_le_bytes();
                                                    packed[off..off + fsz]
                                                        .copy_from_slice(&le[..fsz]);
                                                    baked = true;
                                                }
                                            }
                                        }
                                        if !baked {
                                            has_dynamic_ov = true;
                                        }
                                    }

                                    let bytes = &packed[..sz as usize];
                                    rodata_all_zero = bytes.iter().all(|&b| b == 0);
                                    if !has_dynamic_ov || !rodata_all_zero {
                                        // Bounded O(1) tail dedup against recent `.rodata` blobs.
                                        for (ri, existing) in
                                            self.rodata.iter().enumerate().rev().take(64)
                                        {
                                            if existing.len() == bytes.len()
                                                && existing.as_slice() == bytes
                                            {
                                                rodata_id = DataId(ri as u32);
                                                break;
                                            }
                                        }
                                        if rodata_id.0 == u32::MAX {
                                            rodata_id = DataId(self.rodata.len() as u32);
                                            self.rodata.push(bytes.to_vec());
                                        }
                                    }
                                    if !has_dynamic_ov {
                                        // All defaults + overrides are constant: pass `.rodata` pointer directly!
                                        let dptr = self.ir.push_inst(
                                            self.cur_bb,
                                            IrType::Ptr,
                                            Op::DataAddr(rodata_id),
                                        );
                                        self.vals_buf.push(dptr);
                                        continue;
                                    }
                                }
                                }
                            }

                            let slot = self.ir.new_slot(sz.max(1), al);
                            let buf =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));

                            let start_oi = if let Some((oi, sp)) = last_spread {
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Memcpy {
                                        dst: buf,
                                        src: sp,
                                        size: sz,
                                    },
                                );
                                oi + 1
                            } else if rodata_baked {
                                if rodata_all_zero {
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::MemZero { dst: buf, size: sz },
                                    );
                                } else {
                                    let dptr = self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Ptr,
                                        Op::DataAddr(rodata_id),
                                    );
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::Memcpy {
                                            dst: buf,
                                            src: dptr,
                                            size: sz,
                                        },
                                    );
                                }
                                0
                            } else {
                                if sz >= 32 {
                                    self.ir.push_inst(
                                        self.cur_bb,
                                        IrType::Void,
                                        Op::MemZero { dst: buf, size: sz },
                                    );
                                }
                                for (fi, gi) in (group_start..group_end).enumerate() {
                                    let sfield = &target_sig.set_fields[gi];
                                    if sz >= 32 && self.const_val_is_zero(sfield.default_val) {
                                        continue;
                                    }
                                    if let Some(fmeta) = fields_meta
                                        .get(fi)
                                        .filter(|f| f.name == sfield.name)
                                        .or_else(|| {
                                            fields_meta.iter().find(|f| f.name == sfield.name)
                                        })
                                    {
                                        if self.index.is_scalar_ir(fmeta.ty) {
                                            let v = self
                                                .emit_const_val(sfield.default_val, fmeta.ty);
                                            self.ir.push_inst(
                                                self.cur_bb,
                                                IrType::Void,
                                                Op::Store {
                                                    ptr: buf,
                                                    offset: fmeta.offset as i32,
                                                    val: v,
                                                },
                                            );
                                        } else {
                                            let dst_p = if fmeta.offset == 0 {
                                                buf
                                            } else {
                                                let off_v = self.ir.push_inst(
                                                    self.cur_bb,
                                                    IrType::Ptr,
                                                    Op::ConstInt(fmeta.offset as i64),
                                                );
                                                self.ir.push_inst(
                                                    self.cur_bb,
                                                    IrType::Ptr,
                                                    Op::Add(buf, off_v),
                                                )
                                            };
                                            self.emit_const_val_into(
                                                sfield.default_val,
                                                fmeta.ty,
                                                Some(dst_p),
                                            );
                                        }
                                    }
                                }
                                0
                            };

                            for (rel_oi, eov) in eval_ovs[start_oi..].iter().enumerate() {
                                if let EvalOv::Field(fidx, val, cbits) = *eov {
                                    let gi = fidx as usize;
                                    if gi >= group_start && gi < group_end {
                                        if rodata_baked
                                            && eval_ovs[start_oi + rel_oi + 1..].iter().any(|l| {
                                                matches!(*l, EvalOv::Field(lf, _, _) if lf == fidx)
                                            })
                                        {
                                            continue;
                                        }
                                        let sfield = &target_sig.set_fields[gi];
                                        let fi = gi - group_start;
                                        if let Some(fmeta) = fields_meta
                                            .get(fi)
                                            .filter(|f| f.name == sfield.name)
                                            .or_else(|| {
                                                fields_meta.iter().find(|f| f.name == sfield.name)
                                            })
                                        {
                                            if self.index.is_scalar_ir(fmeta.ty) {
                                                let fsz =
                                                    self.index.type_meta(fmeta.ty).size as usize;
                                                if rodata_baked
                                                    && cbits.is_some()
                                                    && matches!(fsz, 1 | 2 | 4 | 8)
                                                    && (fmeta.offset as usize) + fsz <= sz as usize
                                                {
                                                    continue;
                                                }
                                                self.ir.push_inst(
                                                    self.cur_bb,
                                                    IrType::Void,
                                                    Op::Store {
                                                        ptr: buf,
                                                        offset: fmeta.offset as i32,
                                                        val,
                                                    },
                                                );
                                            } else {
                                                let dst_p = if fmeta.offset == 0 {
                                                    buf
                                                } else {
                                                    let off_v = self.ir.push_inst(
                                                        self.cur_bb,
                                                        IrType::Ptr,
                                                        Op::ConstInt(fmeta.offset as i64),
                                                    );
                                                    self.ir.push_inst(
                                                        self.cur_bb,
                                                        IrType::Ptr,
                                                        Op::Add(buf, off_v),
                                                    )
                                                };
                                                self.ir.push_inst(
                                                    self.cur_bb,
                                                    IrType::Void,
                                                    Op::Memcpy {
                                                        dst: dst_p,
                                                        src: val,
                                                        size: self.index.type_meta(fmeta.ty).size,
                                                    },
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            self.vals_buf.push(buf);
                        } else {
                            let mut sv = ValueId::NONE;
                            for eov in eval_ovs {
                                if let EvalOv::Field(fidx, val, _) = *eov {
                                    if fidx as usize == si {
                                        sv = val;
                                    }
                                }
                            }
                            if sv == ValueId::NONE {
                                sv = self.emit_const_val(sf.default_val, sf.ty);
                            }
                            self.vals_buf.push(sv);
                            si += 1;
                        }
                    }
                }

                self.ir.cur_origin = prev_set_orig;

                let call_ret_ty = if target_sig.ret_ty == TypeId::VOID
                    || target_sig.ret_ty == TypeId::ERROR
                    || target_sig.ret_ty == TypeId::NEVER
                    || uses_sret
                {
                    IrType::Void
                } else if let TypeKind::Tuple(elems) = &self.index.type_meta(target_sig.ret_ty).kind
                {
                    elems
                        .first()
                        .map(|&e| self.scalar_ty(e))
                        .unwrap_or(IrType::Void)
                } else {
                    self.scalar_ty(target_sig.ret_ty)
                };
                let range = self.ir.push_args(&self.vals_buf[vm..]);
                self.vals_buf.truncate(vm);
                let res = self.ir.push_inst(
                    self.cur_bb,
                    call_ret_ty,
                    Op::Call {
                        target_fn: target_fid.0,
                        args: range,
                        call_conv: CallConv::Default,
                    },
                );
                sret_val.unwrap_or(res)
            }
            ResolvedCall::IndirectFn { callee, fn_ty } => {
                let TypeKind::FnPtr(fp) = self.tmeta(fn_ty).kind.clone() else {
                    return ValueId::NONE;
                };
                let callee_val = self.lower_expr(callee);
                let ret_ty = fp.ret;
                let uses_sret = if (ret_ty.0 as usize) < self.index.types.len() {
                    fn_uses_sret(self.index, ret_ty)
                } else {
                    !self.typed.is_scalar_ir(self.index, ret_ty)
                        && !matches!(self.tmeta(ret_ty).kind, TypeKind::Tuple(_))
                };
                let vm = self.vals_buf.len();
                let sret_val = if uses_sret {
                    let p = if let Some((dp, dt)) = dest {
                        if dt == ret_ty {
                            dp
                        } else {
                            let m = self.tmeta(ret_ty);
                            let slot = self.ir.new_slot(m.size.max(1), m.align);
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                        }
                    } else {
                        let m = self.tmeta(ret_ty);
                        let slot = self.ir.new_slot(m.size.max(1), m.align);
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                    };
                    self.vals_buf.push(p);
                    Some(p)
                } else {
                    None
                };

                let rstart = args.start as usize;
                let rlen = args.len as usize;
                for i in 0..rlen {
                    let aexpr = self.ast.call_args[rstart + i].expr;
                    if let Some(&(_, pty)) = fp.params.get(i) {
                        let a_ty = self.typed.expr_types[aexpr.0 as usize];
                        let v = self.lower_expr(aexpr);
                        let v = if let (TypeKind::Array { len, .. }, TypeKind::Slice { .. }) =
                            (&self.tmeta(a_ty).kind, &self.tmeta(pty).kind)
                        {
                            let len = *len;
                            self.emit_array_to_slice(v, len)
                        } else if matches!(self.tmeta(a_ty).kind, TypeKind::Vec(_))
                            && matches!(self.tmeta(pty).kind, TypeKind::Slice { .. })
                        {
                            self.emit_vec_to_slice(v)
                        } else if matches!(self.tmeta(a_ty).kind, TypeKind::Table(_))
                            && matches!(self.tmeta(pty).kind, TypeKind::View(_))
                        {
                            let (TypeKind::Table(tm), TypeKind::View(vm_meta)) =
                                (self.tmeta(a_ty).kind.clone(), self.tmeta(pty).kind.clone())
                            else {
                                unreachable!()
                            };
                            let slot_sz = (8 + vm_meta.columns.len() * 8) as u32;
                            let slot = self.ir.new_slot(slot_sz, 8);
                            let vp =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                            let cnt = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I32,
                                Op::Load { ptr: v, offset: 0 },
                            );
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: vp,
                                    offset: 0,
                                    val: cnt,
                                },
                            );
                            for (vi, vcol) in vm_meta.columns.iter().enumerate() {
                                let ci = tm
                                    .cols
                                    .iter()
                                    .position(|c| c.path == vcol.path)
                                    .unwrap_or(0);
                                let cp = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Load {
                                        ptr: v,
                                        offset: 16 + (ci as i32) * 8,
                                    },
                                );
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store {
                                        ptr: vp,
                                        offset: 8 + (vi as i32) * 8,
                                        val: cp,
                                    },
                                );
                            }
                            vp
                        } else if matches!(self.tmeta(a_ty).kind, TypeKind::View(_))
                            && matches!(self.tmeta(pty).kind, TypeKind::View(_))
                            && a_ty != pty
                        {
                            let (TypeKind::View(src_vm), TypeKind::View(dst_vm)) =
                                (self.tmeta(a_ty).kind.clone(), self.tmeta(pty).kind.clone())
                            else {
                                unreachable!()
                            };
                            let slot_sz = (8 + dst_vm.columns.len() * 8) as u32;
                            let slot = self.ir.new_slot(slot_sz, 8);
                            let vp =
                                self.ir
                                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                            let cnt = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I32,
                                Op::Load { ptr: v, offset: 0 },
                            );
                            self.ir.push_inst(
                                self.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: vp,
                                    offset: 0,
                                    val: cnt,
                                },
                            );
                            for (di, dcol) in dst_vm.columns.iter().enumerate() {
                                let si = src_vm
                                    .columns
                                    .iter()
                                    .position(|c| c.path == dcol.path)
                                    .unwrap_or(0);
                                let cp = self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Ptr,
                                    Op::Load {
                                        ptr: v,
                                        offset: 8 + (si as i32) * 8,
                                    },
                                );
                                self.ir.push_inst(
                                    self.cur_bb,
                                    IrType::Void,
                                    Op::Store {
                                        ptr: vp,
                                        offset: 8 + (di as i32) * 8,
                                        val: cp,
                                    },
                                );
                            }
                            vp
                        } else {
                            self.coerce_value(v, pty)
                        };
                        self.vals_buf.push(v);
                    }
                }

                let call_ret_ty = if ret_ty == TypeId::VOID
                    || ret_ty == TypeId::ERROR
                    || ret_ty == TypeId::NEVER
                    || uses_sret
                {
                    IrType::Void
                } else if let TypeKind::Tuple(elems) = &self.tmeta(ret_ty).kind {
                    elems
                        .first()
                        .map(|&e| self.scalar_ty(e))
                        .unwrap_or(IrType::Void)
                } else {
                    self.scalar_ty(ret_ty)
                };
                let range = self.ir.push_args(&self.vals_buf[vm..]);
                self.vals_buf.truncate(vm);
                let res = self.ir.push_inst(
                    self.cur_bb,
                    call_ret_ty,
                    Op::CallIndirect {
                        callee: callee_val,
                        args: range,
                    },
                );
                sret_val.unwrap_or(res)
            }
            ResolvedCall::CursorInit { recv, .. } => {
                let sptr = self.lower_expr(recv);
                let dst = match dest {
                    Some((dp, _)) => dp,
                    None => {
                        let slot = self.ir.new_slot(16, 8);
                        self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot))
                    }
                };
                let dptr = self.ir.push_inst(
                    self.cur_bb,
                    IrType::Ptr,
                    Op::Load { ptr: sptr, offset: 0 },
                );
                let len = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    Op::Load { ptr: sptr, offset: 8 },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store { ptr: dst, offset: 0, val: dptr },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store { ptr: dst, offset: 8, val: len },
                );
                dst
            }
            ResolvedCall::CursorAdvance { recv, elem_ty } => {
                let esz = self.tmeta(elem_ty).size.max(1) as i64;
                let n_raw = self.lower_expr(call_args[0].expr);
                let n = self.coerce_value(n_raw, TypeId::I64);
                let byte_delta = if let ExprKind::Int(k) = self.ast.expr(call_args[0].expr).kind {
                    self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt((k as i64) * esz))
                } else {
                    let esz_v = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                    self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(n, esz_v))
                };
                if let Some(lid) = self.typed.expr_locals[recv.0 as usize] {
                    let cur_p = self.local_vals[lid.0 as usize];
                    let cur_rem = self.cursor_rems[lid.0 as usize];
                    let new_p = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(cur_p, byte_delta));
                    let new_rem = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Sub(cur_rem, n));
                    self.local_vals[lid.0 as usize] = new_p;
                    self.cursor_rems[lid.0 as usize] = new_rem;
                }
                ValueId::NONE
            }
            ResolvedCall::AsmIntrinsic(op) => {
                self.lower_asm_intrinsic(op, call_args, ir_ty, dest)
            }
            ResolvedCall::RowsMut { .. } | ResolvedCall::FmtMod { .. } | ResolvedCall::None => ValueId::NONE,
        }
    }

    fn lower_asm_intrinsic(
        &mut self,
        op: crate::asm_verify::AsmIntrinsic,
        call_args: &[CallArg],
        ir_ty: IrType,
        _dest: Option<(ValueId, TypeId)>,
    ) -> ValueId {
        use crate::asm_verify::AsmIntrinsic as AI;
        let const_i32 = |this: &Self, e: ExprId| -> i32 {
            if let Some(ConstVal::Int(n)) = this.typed.expr_consts.get(e.0 as usize).copied().flatten() {
                return n as i32;
            }
            match this.ast.expr(e).kind {
                ExprKind::Int(v) => v as i32,
                _ => 0,
            }
        };
        let load_cur_ptr = |this: &mut Self, e: ExprId| -> ValueId {
            if let Some(lid) = this.typed.expr_locals[e.0 as usize] {
                this.local_vals[lid.0 as usize]
            } else {
                let cptr = this.lower_expr(e);
                this.ir
                    .push_inst(this.cur_bb, IrType::Ptr, Op::Load { ptr: cptr, offset: 0 })
            }
        };

        match op {
            AI::X86Sfence => {
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::StoreFence);
                ValueId::NONE
            }
            // Scalar loads
            AI::Arm64LdrU8 | AI::X86LdrU8 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                self.ir.push_inst(self.cur_bb, IrType::I8, Op::Load { ptr: p, offset: off })
            }
            AI::Arm64LdrU32 | AI::X86LdrU32 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                self.ir.push_inst(self.cur_bb, IrType::I32, Op::Load { ptr: p, offset: off })
            }
            AI::Arm64LdrF32 | AI::X86LdrF32 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                self.ir.push_inst(self.cur_bb, IrType::F32, Op::Load { ptr: p, offset: off })
            }
            AI::Arm64LdrU64 | AI::X86LdrU64 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                self.ir.push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: p, offset: off })
            }
            // Scalar stores
            AI::Arm64StrU8 | AI::X86StrU8 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                let v = self.lower_expr(call_args[2].expr);
                let v = self.coerce_value(v, TypeId::U8);
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: p, offset: off, val: v });
                ValueId::NONE
            }
            AI::Arm64StrU32 | AI::X86StrU32 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                let v = self.lower_expr(call_args[2].expr);
                let v = self.coerce_value(v, TypeId::U32);
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: p, offset: off, val: v });
                ValueId::NONE
            }
            AI::Arm64StrF32 | AI::X86StrF32 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                let v = self.lower_expr(call_args[2].expr);
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: p, offset: off, val: v });
                ValueId::NONE
            }
            AI::Arm64StrU64 | AI::X86StrU64 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                let v = self.lower_expr(call_args[2].expr);
                let v = self.coerce_value(v, TypeId::U64);
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: p, offset: off, val: v });
                ValueId::NONE
            }
            // Scalar float math
            AI::Arm64FabsF32 => {
                let x = self.lower_expr(call_args[0].expr);
                self.ir.push_inst(self.cur_bb, IrType::F32, Op::FAbs(x))
            }
            AI::Arm64FsqrtF32 => {
                let x = self.lower_expr(call_args[0].expr);
                self.ir.push_inst(self.cur_bb, IrType::F32, Op::FSqrt(x))
            }
            AI::Arm64FmaddF32 => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                let c = self.lower_expr(call_args[2].expr);
                self.ir.push_inst(self.cur_bb, IrType::F32, Op::FFma(a, b, c))
            }
            AI::Arm64FmaxnmF32 => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, IrType::F32, Op::FMax(a, b))
            }
            AI::Arm64FminnmF32 => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, IrType::F32, Op::FMin(a, b))
            }
            AI::Arm64CselU32 | AI::Arm64CselI32 => {
                let c = self.lower_expr(call_args[0].expr);
                let a = self.lower_expr(call_args[1].expr);
                let b = self.lower_expr(call_args[2].expr);
                self.ir.push_inst(self.cur_bb, IrType::I32, Op::Select { cond: c, a, b })
            }
            AI::Arm64CselF32 => {
                let c = self.lower_expr(call_args[0].expr);
                let a = self.lower_expr(call_args[1].expr);
                let b = self.lower_expr(call_args[2].expr);
                let ab = self.ir.push_inst(self.cur_bb, IrType::I32, Op::BitCast(a));
                let bb = self.ir.push_inst(self.cur_bb, IrType::I32, Op::BitCast(b));
                let sel = self.ir.push_inst(self.cur_bb, IrType::I32, Op::Select { cond: c, a: ab, b: bb });
                self.ir.push_inst(self.cur_bb, IrType::F32, Op::BitCast(sel))
            }

            // Vector loads (V128 & V256)
            AI::NeonLd1U8
            | AI::NeonLd1U32
            | AI::NeonLd1F32
            | AI::SseMovdquLoadU8
            | AI::SseMovdquLoadU32
            | AI::SseMovdquLoadF32
            | AI::Avx2VmovdquLoadU8
            | AI::Avx2VmovdquLoadU32
            | AI::Avx2VmovdquLoadF32 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VLoad { ptr: p, offset: off })
            }
            // Vector stores (V128 & V256)
            AI::NeonSt1U8
            | AI::NeonSt1U32
            | AI::NeonSt1F32
            | AI::SseMovdquStoreU8
            | AI::SseMovdquStoreU32
            | AI::SseMovdquStoreF32
            | AI::Avx2VmovdquStoreU8
            | AI::Avx2VmovdquStoreU32
            | AI::Avx2VmovdquStoreF32 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                let v = self.lower_expr(call_args[2].expr);
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::VStore { ptr: p, offset: off, val: v });
                ValueId::NONE
            }
            // Non-temporal streaming stores
            AI::SseMovntdqStoreU32 | AI::Avx2VmovntdqStoreU32 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                let v = self.lower_expr(call_args[2].expr);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::VStreamStore { ptr: p, offset: off, val: v, aligned: false },
                );
                ValueId::NONE
            }
            AI::NeonStnpU32 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                let v0 = self.lower_expr(call_args[2].expr);
                let v1 = self.lower_expr(call_args[3].expr);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::VStreamStore { ptr: p, offset: off, val: v0, aligned: true },
                );
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::VStreamStore { ptr: p, offset: off + 16, val: v1, aligned: true },
                );
                ValueId::NONE
            }
            // ARM64 ld4 / st4 (64 bytes RGBA de-interleave / re-interleave)
            AI::NeonLd4U8 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::V128(V128Lane::I8x16),
                    Op::Arm64Ld4U8 { ptr: p, offset: off },
                )
            }
            AI::NeonSt4U8 => {
                let p = load_cur_ptr(self, call_args[0].expr);
                let off = const_i32(self, call_args[1].expr);
                let v0 = self.lower_expr(call_args[2].expr);
                let v1 = self.lower_expr(call_args[3].expr);
                let v2 = self.lower_expr(call_args[4].expr);
                let v3 = self.lower_expr(call_args[5].expr);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Arm64St4U8 { ptr: p, offset: off, v0, v1, v2, v3 },
                );
                ValueId::NONE
            }
            // Splats
            AI::NeonDupU8
            | AI::NeonDupU16
            | AI::NeonDupU32
            | AI::NeonDupF32
            | AI::SseSet1U8
            | AI::SseSet1U32
            | AI::SseSet1F32
            | AI::Avx2Vpbroadcastb
            | AI::Avx2Vpbroadcastd
            | AI::Avx2Vbroadcastss => {
                let v = self.lower_expr(call_args[0].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VSplat(v))
            }
            AI::NeonConstF32x4 => {
                let slot = self.ir.new_slot(16, 16);
                let sptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                for i in 0..4 {
                    let v = self.lower_expr(call_args[i].expr);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store { ptr: sptr, offset: (i * 4) as i32, val: v },
                    );
                }
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VLoad { ptr: sptr, offset: 0 })
            }
            AI::NeonLaneF32 | AI::NeonLaneU32 => {
                let v = self.lower_expr(call_args[0].expr);
                let idx = const_i32(self, call_args[1].expr).clamp(0, 3);
                let slot = self.ir.new_slot(16, 16);
                let sptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::VStore { ptr: sptr, offset: 0, val: v });
                let lane_ty = if matches!(op, AI::NeonLaneF32) { IrType::F32 } else { IrType::I32 };
                self.ir.push_inst(self.cur_bb, lane_ty, Op::Load { ptr: sptr, offset: idx * 4 })
            }
            // Vector ALU
            AI::NeonAddU32 | AI::SsePaddd | AI::Avx2Vpaddd | AI::NeonFaddF32 | AI::SseAddps | AI::Avx2Vaddps => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VAdd(a, b))
            }
            AI::NeonSubU32 | AI::SsePsubd | AI::Avx2Vpsubd | AI::NeonFsubF32 | AI::SseSubps | AI::Avx2Vsubps => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VSub(a, b))
            }
            AI::NeonMulU32 | AI::SsePmulld | AI::Avx2Vpmulld | AI::NeonFmulF32 | AI::SseMulps | AI::Avx2Vmulps => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VMul(a, b))
            }
            AI::NeonFdivF32 => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VDiv(a, b))
            }
            AI::NeonAndU32 | AI::SsePand | AI::Avx2Vpand => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VAnd(a, b))
            }
            AI::NeonOrU32 | AI::SsePor | AI::Avx2Vpor => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VOr(a, b))
            }
            AI::NeonXorU32 | AI::SsePxor | AI::Avx2Vpxor => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VXor(a, b))
            }
            AI::NeonShrU32Imm | AI::SsePsrldImm | AI::Avx2VpsrldImm => {
                let a = self.lower_expr(call_args[0].expr);
                let sh = const_i32(self, call_args[1].expr).clamp(0, 31) as u8;
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VLShrImm(a, sh))
            }
            AI::NeonShlU32Imm | AI::SsePslldImm | AI::Avx2VpslldImm => {
                let a = self.lower_expr(call_args[0].expr);
                let sh = const_i32(self, call_args[1].expr).clamp(0, 31) as u8;
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VShlImm(a, sh))
            }
            AI::NeonCmeqU8 | AI::SsePcmpeqb | AI::Avx2Vpcmpeqb => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VCmp(ICmpCond::Eq, a, b))
            }
            AI::NeonTblU8 | AI::SsePshufb => {
                let lut = self.lower_expr(call_args[0].expr);
                let idx = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VPermuteU8 { lut, idx, bounded: true })
            }
            AI::SsePmovmskb | AI::Avx2Vpmovmskb => {
                let a = self.lower_expr(call_args[0].expr);
                self.ir.push_inst(self.cur_bb, IrType::I32, Op::VMoveMask(a))
            }
            AI::NeonUmlalLoU8 => {
                let acc = self.lower_expr(call_args[0].expr);
                let a = self.lower_expr(call_args[1].expr);
                let b = self.lower_expr(call_args[2].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::Arm64UmlalLoU8 { acc, a, b })
            }
            AI::NeonUmlalHiU8 => {
                let acc = self.lower_expr(call_args[0].expr);
                let a = self.lower_expr(call_args[1].expr);
                let b = self.lower_expr(call_args[2].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::Arm64UmlalHiU8 { acc, a, b })
            }
            AI::NeonShrnLoU16 => {
                let src = self.lower_expr(call_args[0].expr);
                let shift = const_i32(self, call_args[1].expr).clamp(1, 8) as u8;
                self.ir.push_inst(self.cur_bb, ir_ty, Op::Arm64ShrnLoU16 { src, shift })
            }
            AI::NeonShrnHiU16 => {
                let lo = self.lower_expr(call_args[0].expr);
                let src = self.lower_expr(call_args[1].expr);
                let shift = const_i32(self, call_args[2].expr).clamp(1, 8) as u8;
                self.ir.push_inst(self.cur_bb, ir_ty, Op::Arm64ShrnHiU16 { lo, src, shift })
            }
            AI::NeonFabsF32 => {
                let a = self.lower_expr(call_args[0].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VAbs(a))
            }
            AI::NeonFsqrtF32 | AI::SseSqrtps | AI::Avx2Vsqrtps => {
                let a = self.lower_expr(call_args[0].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VSqrt(a))
            }
            AI::NeonFmaxnmF32 | AI::SseMaxps | AI::Avx2Vmaxps => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VMax(a, b, false))
            }
            AI::NeonFminnmF32 | AI::SseMinps | AI::Avx2Vminps => {
                let a = self.lower_expr(call_args[0].expr);
                let b = self.lower_expr(call_args[1].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VMin(a, b, false))
            }
            AI::NeonFmlaF32 | AI::Avx2Vfmadd231ps => {
                let acc = self.lower_expr(call_args[0].expr);
                let a = self.lower_expr(call_args[1].expr);
                let b = self.lower_expr(call_args[2].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VFma(a, b, acc))
            }
            AI::NeonFcvtzsI32 | AI::SseCvttps2dq | AI::Avx2Vcvttps2dq => {
                let a = self.lower_expr(call_args[0].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VCast { val: a, signed: true })
            }
            AI::NeonFcvtzuU32 => {
                let a = self.lower_expr(call_args[0].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VCast { val: a, signed: false })
            }
            AI::NeonScvtfF32 => {
                let a = self.lower_expr(call_args[0].expr);
                self.ir.push_inst(self.cur_bb, ir_ty, Op::VCast { val: a, signed: true })
            }
        }
    }

    fn emit_tagged_value(
        &mut self,
        container_ty: TypeId,
        tag: i64,
        val_expr: ExprId,
        payload_ty: TypeId,
    ) -> ValueId {
        let (size, align) = {
            let meta = self.tmeta(container_ty);
            (meta.size.max(1), meta.align)
        };
        let slot = self.ir.new_slot(size, align);
        let ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
        let tv = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(tag));
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr,
                offset: 0,
                val: tv,
            },
        );
        let v = self.lower_expr(val_expr);
        let v = self.coerce_value(v, payload_ty);
        let p_off = align_up(1, align) as i32;
        if self.typed.is_scalar_ir(self.index, payload_ty) {
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr,
                    offset: p_off,
                    val: v,
                },
            );
        } else {
            let off_v = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(p_off as i64));
            let dst = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v));
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Memcpy {
                    dst,
                    src: v,
                    size: self.index.type_meta(payload_ty).size,
                },
            );
        }
        ptr
    }

    fn lower_error_prop(
        &mut self,
        inner: ExprId,
        override_err: Option<ExprId>,
        ok_ty: TypeId,
    ) -> ValueId {
        let ity = self.typed.expr_types[inner.0 as usize];
        let ptr = self.lower_expr(inner);
        let meta = self.index.type_meta(ity);
        let is_option = matches!(meta.kind, TypeKind::Option(_));
        let ok_tag = if is_option { 1i64 } else { 0i64 };
        let tag = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::Load { ptr, offset: 0 });
        let ok_c = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(ok_tag));
        let is_ok = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, tag, ok_c));

        let ok_bb = self.ir.create_block(&[]);
        let err_bb = self.ir.create_block(&[]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: is_ok,
                then_bb: ok_bb,
                then_args: ArgRange::EMPTY,
                else_bb: err_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        // Error path: run LIFO cleanups and return Err / None!
        self.cur_bb = err_bb;
        self.terminated = false;
        self.ir.begin_block(err_bb);
        if let Some(sret) = self.sret_ptr {
            let sig = &self.index.fns[self.ir.fn_id as usize];
            let ret_meta = self.index.type_meta(sig.ret_ty);
            if let Some(ov_expr) = override_err {
                let err_ty = match ret_meta.kind {
                    TypeKind::Result(_, e) => e,
                    _ => TypeId::I32,
                };
                let one = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sret,
                        offset: 0,
                        val: one,
                    },
                );
                let ov_v = self.lower_expr(ov_expr);
                let ov_v = self.coerce_value(ov_v, err_ty);
                let p_off = align_up(1, ret_meta.align) as i32;
                if self.index.is_scalar_ir(err_ty) {
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: sret,
                            offset: p_off,
                            val: ov_v,
                        },
                    );
                } else {
                    let off_v =
                        self.ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(p_off as i64));
                    let dst_p = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(sret, off_v));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Memcpy {
                            dst: dst_p,
                            src: ov_v,
                            size: self.index.type_meta(err_ty).size,
                        },
                    );
                }
            } else if is_option {
                // Option.None tag = 0 (safe even when Option[T] and Option[U] differ in size).
                let zero = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sret,
                        offset: 0,
                        val: zero,
                    },
                );
            } else {
                // Result.Err(err): copy tag = 1 and the E payload (safe even when T and U differ).
                let one = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: sret,
                        offset: 0,
                        val: one,
                    },
                );
                if let TypeKind::Result(_, err_ty) = meta.kind {
                    let err_size = self.index.type_meta(err_ty).size;
                    if err_size > 0 {
                        let src_off = align_up(1, meta.align) as i64;
                        let dst_off = align_up(1, ret_meta.align) as i64;
                        let s_v =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(src_off));
                        let src_p = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, s_v));
                        let d_v =
                            self.ir
                                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(dst_off));
                        let dst_p = self
                            .ir
                            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(sret, d_v));
                        self.ir.push_inst(
                            self.cur_bb,
                            IrType::Void,
                            Op::Memcpy {
                                dst: dst_p,
                                src: src_p,
                                size: err_size,
                            },
                        );
                    }
                }
            }
        }
        self.emit_cleanups_to(0);
        self.ir.set_term(self.cur_bb, Term::Ret(ArgRange::EMPTY));

        // Success path: unwrap payload
        self.cur_bb = ok_bb;
        self.terminated = false;
        self.ir.begin_block(ok_bb);
        let p_off = align_up(1, meta.align) as i32;
        if self.index.is_scalar_ir(ok_ty) {
            self.ir.push_inst(
                self.cur_bb,
                lower_scalar_type(self.index, ok_ty),
                Op::Load { ptr, offset: p_off },
            )
        } else {
            let off_v = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(p_off as i64));
            self.ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v))
        }
    }

    fn lower_or_else(&mut self, inner: ExprId, fallback: ExprId, ok_ty: TypeId) -> ValueId {
        let ity = self.typed.expr_types[inner.0 as usize];
        let ptr = self.lower_expr(inner);
        let meta = self.tmeta(ity).clone();
        let is_option = matches!(meta.kind, TypeKind::Option(_));
        let ok_tag = if is_option { 1i64 } else { 0i64 };
        let tag = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::Load { ptr, offset: 0 });
        let ok_c = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(ok_tag));
        let is_ok = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, tag, ok_c));

        let ok_ir = self.scalar_ty(ok_ty);
        let ok_bb = self.ir.create_block(&[]);
        let fb_bb = self.ir.create_block(&[]);
        let join_bb = self.ir.create_block(&[ok_ir]);

        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: is_ok,
                then_bb: ok_bb,
                then_args: ArgRange::EMPTY,
                else_bb: fb_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.cur_bb = ok_bb;
        self.terminated = false;
        self.ir.begin_block(ok_bb);
        let p_off = align_up(1, meta.align) as i32;
        let ok_v = if self.index.is_scalar_ir(ok_ty) {
            self.ir
                .push_inst(self.cur_bb, ok_ir, Op::Load { ptr, offset: p_off })
        } else {
            let off_v = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(p_off as i64));
            self.ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v))
        };
        let a1 = self.ir.push_args(&[ok_v]);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: join_bb,
                args: a1,
            },
        );

        self.cur_bb = fb_bb;
        self.terminated = false;
        self.ir.begin_block(fb_bb);
        let fv = self.lower_expr(fallback);
        let fv = self.coerce_value(fv, ok_ty);
        let a2 = self.ir.push_args(&[fv]);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: join_bb,
                args: a2,
            },
        );

        self.cur_bb = join_bb;
        self.terminated = false;
        self.ir.begin_block(join_bb);
        self.ir.block_param(join_bb, 0)
    }

    fn lower_or_else_block(&mut self, inner: ExprId, stmts: IdRange, ok_ty: TypeId) -> ValueId {
        let ity = self.typed.expr_types[inner.0 as usize];
        let ptr = self.lower_expr(inner);
        let meta = self.tmeta(ity).clone();
        let is_option = matches!(meta.kind, TypeKind::Option(_));
        let ok_tag = if is_option { 1i64 } else { 0i64 };
        let tag = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::Load { ptr, offset: 0 });
        let ok_c = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(ok_tag));
        let is_ok = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, tag, ok_c));

        let ok_ir = if ok_ty == TypeId::VOID || ok_ty == TypeId::NEVER {
            IrType::Void
        } else {
            self.scalar_ty(ok_ty)
        };
        let has_val = ok_ir != IrType::Void;

        // Collect outer locals mutated inside the `or else` block so `join_bb` merges them in valid SSA form.
        let mut_mark = self.mutated_buf.len();
        let mut mask = 0u64;
        self.collect_assigned_locals_mask(stmts, &mut mask);
        let mut_end = self.finalize_mutated_from_mask(mut_mark, mask, None);

        let saved_mark = self.saved_locals_stack.len();
        for i in mut_mark..mut_end {
            let l = self.mutated_buf[i];
            self.saved_locals_stack.push(self.local_vals[l.0 as usize]);
        }

        let tys_mark = self.tys_buf.len();
        if has_val {
            self.tys_buf.push(ok_ir);
        }
        for i in mut_mark..mut_end {
            let l = self.mutated_buf[i];
            self.tys_buf
                .push(self.scalar_ty(self.typed.locals[l.0 as usize].ty));
        }

        let ok_bb = self.ir.create_block(&[]);
        let fb_bb = self.ir.create_block(&[]);
        let join_bb = self.ir.create_block(&self.tys_buf[tys_mark..]);
        self.tys_buf.truncate(tys_mark);

        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: is_ok,
                then_bb: ok_bb,
                then_args: ArgRange::EMPTY,
                else_bb: fb_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.cur_bb = ok_bb;
        self.terminated = false;
        self.ir.begin_block(ok_bb);
        let p_off = align_up(1, meta.align) as i32;
        let vals_mark = self.vals_buf.len();
        if has_val {
            let ok_v = if self.index.is_scalar_ir(ok_ty) {
                self.ir
                    .push_inst(self.cur_bb, ok_ir, Op::Load { ptr, offset: p_off })
            } else {
                let off_v = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(p_off as i64));
                self.ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(ptr, off_v))
            };
            self.vals_buf.push(ok_v);
        }
        for idx in 0..(mut_end - mut_mark) {
            self.vals_buf
                .push(self.saved_locals_stack[saved_mark + idx]);
        }
        let a1 = self.ir.push_args(&self.vals_buf[vals_mark..]);
        self.vals_buf.truncate(vals_mark);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: join_bb,
                args: a1,
            },
        );

        let saved_live = if !self.cleanups.is_empty() {
            Some(self.local_live.clone())
        } else {
            None
        };
        self.cur_bb = fb_bb;
        self.terminated = false;
        self.ir.begin_block(fb_bb);
        let fb_val = self.lower_block(stmts, false);
        if !self.terminated {
            let vals_mark = self.vals_buf.len();
            if has_val {
                let fv = fb_val
                    .unwrap_or_else(|| self.ir.push_inst(self.cur_bb, ok_ir, Op::ConstInt(0)));
                let fv = self.coerce_value(fv, ok_ty);
                self.vals_buf.push(fv);
            }
            for i in mut_mark..mut_end {
                let l = self.mutated_buf[i];
                self.vals_buf.push(self.local_vals[l.0 as usize]);
            }
            let a2 = self.ir.push_args(&self.vals_buf[vals_mark..]);
            self.vals_buf.truncate(vals_mark);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: join_bb,
                    args: a2,
                },
            );
        }
        if let Some(live) = saved_live {
            self.local_live.copy_from_slice(&live);
        }

        self.cur_bb = join_bb;
        self.terminated = false;
        self.ir.begin_block(join_bb);
        let param_base = usize::from(has_val);
        for (idx, i) in (mut_mark..mut_end).enumerate() {
            let l = self.mutated_buf[i];
            self.local_vals[l.0 as usize] = self.ir.block_param(join_bb, param_base + idx);
        }
        self.saved_locals_stack.truncate(saved_mark);
        self.mutated_buf.truncate(mut_mark);
        if !has_val {
            ValueId::NONE
        } else {
            self.ir.block_param(join_bb, 0)
        }
    }

    fn collect_pat_locals(&self, pid: PatId, out: &mut Vec<LocalId>) {
        let pat = self.ast.pat(pid);
        match pat.kind {
            PatKind::Ident(sym) => {
                if self.interner.resolve_sym(sym) == "None"
                    || self.typed.pat_consts[pid.0 as usize].is_some()
                {
                    return;
                }
                if let Some((idx, _)) = self
                    .typed
                    .locals
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, l)| l.name == sym && l.span == pat.span)
                {
                    out.push(LocalId(idx as u32));
                }
            }
            PatKind::Call(_, _, sub_range) | PatKind::Tuple(sub_range) => {
                let sstart = sub_range.start as usize;
                let slen = sub_range.len as usize;
                for i in 0..slen {
                    self.collect_pat_locals(self.ast.pat_ids[sstart + i], out);
                }
            }
            PatKind::Or(alts) => {
                if alts.len > 0 {
                    self.collect_pat_locals(self.ast.pat_ids[alts.start as usize], out);
                }
            }
            _ => {}
        }
    }

    fn collect_expr_is_locals(&self, eid: ExprId, out: &mut Vec<LocalId>) {
        match &self.ast.expr(eid).kind {
            ExprKind::Is { pat, .. } => self.collect_pat_locals(*pat, out),
            ExprKind::Binary(BinOp::And, lhs, rhs) => {
                self.collect_expr_is_locals(*lhs, out);
                self.collect_expr_is_locals(*rhs, out);
            }
            ExprKind::Paren(inner) => self.collect_expr_is_locals(*inner, out),
            _ => {}
        }
    }

    fn zero_val_for_ir_ty(&mut self, ir_ty: IrType) -> ValueId {
        match ir_ty {
            IrType::F32 | IrType::F64 => {
                self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstFloat(0))
            }
            _ => self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(0)),
        }
    }

    fn lower_is(&mut self, scrutinee: ExprId, pat: PatId) -> ValueId {
        let sty = self.typed.expr_types[scrutinee.0 as usize];
        let sval = self.lower_expr(scrutinee);
        let cond = self.emit_pat_cond(pat, sval, sty);
        let mut bound = Vec::new();
        self.collect_pat_locals(pat, &mut bound);
        if bound.is_empty() {
            return cond;
        }

        for &lid in &bound {
            self.ensure_drop_flag_zero(lid);
        }

        let bind_bb = self.ir.create_block(&[]);
        let mut join_tys = Vec::with_capacity(1 + bound.len());
        join_tys.push(IrType::I8);
        for &lid in &bound {
            join_tys.push(self.scalar_ty(self.typed.locals[lid.0 as usize].ty));
        }
        let join_bb = self.ir.create_block(&join_tys);

        let mut false_vals = Vec::with_capacity(1 + bound.len());
        false_vals.push(self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0)));
        for &jt in &join_tys[1..] {
            false_vals.push(self.zero_val_for_ir_ty(jt));
        }
        let false_args = self.ir.push_args(&false_vals);

        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond,
                then_bb: bind_bb,
                then_args: ArgRange::EMPTY,
                else_bb: join_bb,
                else_args: false_args,
            },
        );

        self.cur_bb = bind_bb;
        self.terminated = false;
        self.ir.begin_block(bind_bb);
        self.emit_pat_bindings(pat, sval, sty);
        let mut true_vals = Vec::with_capacity(1 + bound.len());
        true_vals.push(self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1)));
        for &lid in &bound {
            true_vals.push(self.local_vals[lid.0 as usize]);
        }
        let true_args = self.ir.push_args(&true_vals);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: join_bb,
                args: true_args,
            },
        );

        self.cur_bb = join_bb;
        self.terminated = false;
        self.ir.begin_block(join_bb);
        for (i, &lid) in bound.iter().enumerate() {
            self.local_vals[lid.0 as usize] = self.ir.block_param(join_bb, 1 + i);
        }
        self.ir.block_param(join_bb, 0)
    }

    fn lower_match(&mut self, scrutinee: ExprId, arms: IdRange, result_ty: TypeId) -> ValueId {
        let sty = self.typed.expr_types[scrutinee.0 as usize];
        let sval = self.lower_expr(scrutinee);
        let astart = arms.start as usize;
        let alen = arms.len as usize;
        let yield_ir = self.scalar_ty(result_ty);
        let produces = yield_ir != IrType::Void;

        // Collect all outer locals mutated in any match arm (zero-alloc via `mutated_buf`).
        let mut_mark = self.mutated_buf.len();
        let mut mask = 0u64;
        for ai in 0..alen {
            let arm = self.ast.match_arms[astart + ai];
            self.collect_assigned_locals_mask(arm.body, &mut mask);
        }
        let mut_end = self.finalize_mutated_from_mask(mut_mark, mask, None);

        let tys_mark = self.tys_buf.len();
        for i in mut_mark..mut_end {
            let lid = self.mutated_buf[i];
            self.tys_buf
                .push(self.scalar_ty(self.typed.locals[lid.0 as usize].ty));
        }
        if produces {
            self.tys_buf.push(yield_ir);
        }
        let join_bb = self.ir.create_block(&self.tys_buf[tys_mark..]);
        self.tys_buf.truncate(tys_mark);

        let save_mark = self.saved_locals_stack.len();
        self.saved_locals_stack.extend_from_slice(self.local_vals);
        let saved_live = if !self.cleanups.is_empty() {
            Some(self.local_live.clone())
        } else {
            None
        };
        let mut fell_live: Option<Vec<bool>> = None;
        let n_locals = self.local_vals.len();
        let mut any_fell_through = false;

        for ai in 0..alen {
            let arm = self.ast.match_arms[astart + ai];
            let is_last = ai + 1 == alen;
            let arm_bb = self.ir.create_block(&[]);
            let next_bb = self.ir.create_block(&[]);

            let pat_ok = self.emit_pat_cond(arm.pat, sval, sty);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: pat_ok,
                    then_bb: arm_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb: next_bb,
                    else_args: ArgRange::EMPTY,
                },
            );

            self.local_vals
                .copy_from_slice(&self.saved_locals_stack[save_mark..save_mark + n_locals]);
            if let Some(ref live) = saved_live {
                self.local_live.copy_from_slice(live);
            }
            self.cur_bb = arm_bb;
            self.terminated = false;
            self.ir.begin_block(arm_bb);
            let arm_cleanup_mark = self.cleanups.len();
            self.emit_pat_bindings(arm.pat, sval, sty);

            if let Some(guard) = arm.guard {
                let gv = self.lower_expr(guard);
                let body_bb = self.ir.create_block(&[]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: gv,
                        then_bb: body_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: next_bb,
                        else_args: ArgRange::EMPTY,
                    },
                );
                self.cur_bb = body_bb;
                self.ir.begin_block(body_bb);
            }

            let val = self.lower_block(arm.body, false);
            if !self.terminated {
                self.emit_cleanups_to(arm_cleanup_mark);
                self.cleanups.truncate(arm_cleanup_mark);
                any_fell_through = true;
                if saved_live.is_some() && fell_live.is_none() {
                    fell_live = Some(self.local_live.clone());
                }
                let vm = self.vals_buf.len();
                for i in mut_mark..mut_end {
                    let lid = self.mutated_buf[i];
                    self.vals_buf.push(self.local_vals[lid.0 as usize]);
                }
                if produces {
                    let v = self.coerce_value(val.unwrap(), result_ty);
                    self.vals_buf.push(v);
                }
                let args = self.ir.push_args(&self.vals_buf[vm..]);
                self.vals_buf.truncate(vm);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: join_bb,
                        args,
                    },
                );
            } else {
                self.cleanups.truncate(arm_cleanup_mark);
            }

            self.cur_bb = next_bb;
            self.terminated = false;
            self.ir.begin_block(next_bb);
            if is_last {
                self.ir.set_term(next_bb, Term::Unreachable);
            }
        }

        self.local_vals
            .copy_from_slice(&self.saved_locals_stack[save_mark..save_mark + n_locals]);
        self.saved_locals_stack.truncate(save_mark);
        if let Some(live) = fell_live {
            self.local_live.copy_from_slice(&live);
        } else if let Some(live) = saved_live {
            self.local_live.copy_from_slice(&live);
        }
        self.cur_bb = join_bb;
        self.ir.begin_block(join_bb);
        if !any_fell_through {
            self.mutated_buf.truncate(mut_mark);
            self.ir.set_term(join_bb, Term::Unreachable);
            self.terminated = true;
            return ValueId::NONE;
        }
        self.terminated = false;
        let num_mut = mut_end - mut_mark;
        for (idx, i) in (mut_mark..mut_end).enumerate() {
            let lid = self.mutated_buf[i];
            self.local_vals[lid.0 as usize] = self.ir.block_param(join_bb, idx);
        }
        self.mutated_buf.truncate(mut_mark);
        if produces {
            self.ir.block_param(join_bb, num_mut)
        } else {
            ValueId::NONE
        }
    }

    fn pat_needs_cond(&self, pid: PatId) -> bool {
        if self.typed.pat_consts[pid.0 as usize].is_some() {
            return true;
        }
        match self.ast.pat(pid).kind {
            PatKind::Wildcard => false,
            PatKind::Ident(sym) => self.interner.resolve_sym(sym) == "None",
            PatKind::Tuple(sub_range) => self.ast.pat_ids[sub_range.as_usize()]
                .iter()
                .any(|&sp| self.pat_needs_cond(sp)),
            _ => true,
        }
    }

    fn emit_pat_cond(&mut self, pid: PatId, sval: ValueId, sty: TypeId) -> ValueId {
        if let Some(cv) = self.typed.pat_consts[pid.0 as usize] {
            return match cv {
                ConstVal::Int(v) => {
                    let s_ir = lower_scalar_type(self.index, sty);
                    let c = self.ir.push_inst(self.cur_bb, s_ir, Op::ConstInt(v));
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, sval, c))
                }
                ConstVal::Bool(b) => {
                    let c = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(b as i64));
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, sval, c))
                }
                ConstVal::Float(f) => {
                    let s_ir = lower_scalar_type(self.index, sty);
                    let bits = if s_ir == IrType::F32 {
                        (f as f32).to_bits() as u64
                    } else {
                        f.to_bits()
                    };
                    let c = self.ir.push_inst(self.cur_bb, s_ir, Op::ConstFloat(bits));
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::FCmp(FCmpCond::Eq, sval, c))
                }
                _ => self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1)),
            };
        }
        let pat = self.ast.pat(pid).clone();
        match pat.kind {
            PatKind::Wildcard => {
                self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1))
            }
            PatKind::Ident(sym) => {
                if self.interner.resolve_sym(sym) == "None" {
                    self.emit_variant_tag_check(sym, sval, sty)
                } else {
                    self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1))
                }
            }
            PatKind::Bool(b) => {
                let c = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(b as i64));
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, sval, c))
            }
            PatKind::Int(lo, None) => {
                let s_ir = lower_scalar_type(self.index, sty);
                let c = self
                    .ir
                    .push_inst(self.cur_bb, s_ir, Op::ConstInt(lo as i64));
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, sval, c))
            }
            PatKind::Int(lo, Some(hi)) => {
                let s_ir = lower_scalar_type(self.index, sty);
                let clo = self
                    .ir
                    .push_inst(self.cur_bb, s_ir, Op::ConstInt(lo as i64));
                let chi = self
                    .ir
                    .push_inst(self.cur_bb, s_ir, Op::ConstInt(hi as i64));
                let ge =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Sge, sval, clo));
                let lt =
                    self.ir
                        .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Slt, sval, chi));
                self.ir.push_inst(self.cur_bb, IrType::I8, Op::And(ge, lt))
            }
            PatKind::Qualified(_, vname) => self.emit_variant_tag_check(vname, sval, sty),
            PatKind::Call(first, second, sub_range) => {
                let vname = second.unwrap_or(first);
                let tag_ok = self.emit_variant_tag_check(vname, sval, sty);
                let sstart = sub_range.start as usize;
                let slen = sub_range.len as usize;
                let has_sub_check = (0..slen).any(|i| self.pat_needs_cond(self.ast.pat_ids[sstart + i]));
                if !has_sub_check {
                    return tag_ok;
                }
                let vstr = self.interner.resolve_sym(vname);
                let mut fields_arr = [(0i32, TypeId::ERROR); 8];
                let mut fields_len = 0usize;
                let meta = self.tmeta(sty);
                match &meta.kind {
                    TypeKind::Option(inner) if vstr == "Some" => {
                        fields_arr[0] = (align_up(1, meta.align) as i32, *inner);
                        fields_len = 1;
                    }
                    TypeKind::Result(ok, err) => {
                        let pty = if vstr == "Ok" { *ok } else { *err };
                        fields_arr[0] = (align_up(1, meta.align) as i32, pty);
                        fields_len = 1;
                    }
                    TypeKind::Enum(em) => {
                        if let Some(v) = em.variants.iter().find(|v| v.name == vname) {
                            let base_off = em.payload_offset;
                            fields_len = v.payload.len().min(slen).min(8);
                            for i in 0..fields_len {
                                fields_arr[i] =
                                    ((base_off + v.payload_offsets[i]) as i32, v.payload[i]);
                            }
                        }
                    }
                    _ => {}
                }
                if fields_len == 0 {
                    return tag_ok;
                }
                let sub_bb = self.ir.create_block(&[]);
                let join_bb = self.ir.create_block(&[IrType::I8]);
                let z = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                let z_args = self.ir.push_args(&[z]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: tag_ok,
                        then_bb: sub_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: join_bb,
                        else_args: z_args,
                    },
                );
                self.cur_bb = sub_bb;
                self.terminated = false;
                self.ir.begin_block(sub_bb);
                let mut acc = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
                for i in 0..fields_len {
                    let sp = self.ast.pat_ids[sstart + i];
                    let (off, pt) = fields_arr[i];
                    let pv = self.load_field_val(sval, off, pt);
                    let sc = self.emit_pat_cond(sp, pv, pt);
                    acc = self.ir.push_inst(self.cur_bb, IrType::I8, Op::And(acc, sc));
                }
                let a_args = self.ir.push_args(&[acc]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: join_bb,
                        args: a_args,
                    },
                );
                self.cur_bb = join_bb;
                self.terminated = false;
                self.ir.begin_block(join_bb);
                self.ir.block_param(join_bb, 0)
            }
            PatKind::Tuple(sub_range) => {
                let sstart = sub_range.start as usize;
                let slen = sub_range.len as usize;
                let mut fields_arr = [(0i32, TypeId::ERROR); 16];
                let mut fields_len = 0usize;
                if let TypeKind::Tuple(elems) = &self.tmeta(sty).kind {
                    let mut off = 0u32;
                    let n = elems.len().min(slen).min(16);
                    let mut elem_tys = [TypeId::ERROR; 16];
                    elem_tys[..n].copy_from_slice(&elems[..n]);
                    for i in 0..n {
                        let m = self.tmeta(elem_tys[i]);
                        off = align_up(off, m.align);
                        fields_arr[i] = (off as i32, elem_tys[i]);
                        off += m.size;
                    }
                    fields_len = n;
                }
                let mut acc = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
                for i in 0..fields_len {
                    let sp = self.ast.pat_ids[sstart + i];
                    if self.pat_needs_cond(sp) {
                        let (off, pt) = fields_arr[i];
                        let pv = self.load_field_val(sval, off, pt);
                        let sc = self.emit_pat_cond(sp, pv, pt);
                        acc = self.ir.push_inst(self.cur_bb, IrType::I8, Op::And(acc, sc));
                    }
                }
                acc
            }
            PatKind::Or(alts) => {
                let alt_ids: Vec<PatId> = self.ast.pat_ids[alts.as_usize()].to_vec();
                let mut acc = self.emit_pat_cond(alt_ids[0], sval, sty);
                for &ap in &alt_ids[1..] {
                    let c = self.emit_pat_cond(ap, sval, sty);
                    acc = self.ir.push_inst(self.cur_bb, IrType::I8, Op::Or(acc, c));
                }
                acc
            }
            PatKind::Str(_) => self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1)),
        }
    }

    fn emit_variant_tag_check(&mut self, vname: SymId, sval: ValueId, sty: TypeId) -> ValueId {
        let vstr = self.interner.resolve_sym(vname);
        enum TagCheck {
            MemI8(i64),
            MemI32(i64),
            Scalar(IrType, i64),
            AlwaysTrue,
        }
        let check = match &self.tmeta(sty).kind {
            TypeKind::Option(_) => TagCheck::MemI8(if vstr == "Some" { 1 } else { 0 }),
            TypeKind::Result(..) => TagCheck::MemI8(if vstr == "Ok" { 0 } else { 1 }),
            TypeKind::Enum(em) => {
                let expected = em
                    .variants
                    .iter()
                    .find(|v| v.name == vname)
                    .map(|v| v.tag)
                    .unwrap_or(0);
                if em.has_payload {
                    TagCheck::MemI32(expected)
                } else {
                    TagCheck::Scalar(lower_scalar_type(self.index, em.repr_ty), expected)
                }
            }
            _ => TagCheck::AlwaysTrue,
        };
        match check {
            TagCheck::MemI8(expected) => {
                let tag = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::Load {
                        ptr: sval,
                        offset: 0,
                    },
                );
                let ec = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ConstInt(expected));
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, tag, ec))
            }
            TagCheck::MemI32(expected) => {
                let tag = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I32,
                    Op::Load {
                        ptr: sval,
                        offset: 0,
                    },
                );
                let ec = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I32, Op::ConstInt(expected));
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, tag, ec))
            }
            TagCheck::Scalar(r_ir, expected) => {
                let ec = self.ir.push_inst(self.cur_bb, r_ir, Op::ConstInt(expected));
                self.ir
                    .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, sval, ec))
            }
            TagCheck::AlwaysTrue => self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1)),
        }
    }

    fn emit_pat_bindings(&mut self, pid: PatId, sval: ValueId, sty: TypeId) {
        let pat = self.ast.pat(pid).clone();
        match pat.kind {
            PatKind::Ident(sym) => {
                if self.typed.pat_consts[pid.0 as usize].is_some() {
                    return;
                }
                if let Some((idx, loc)) = self
                    .typed
                    .locals
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, l)| l.name == sym && l.span == pat.span)
                {
                    self.local_vals[idx] = sval;
                    self.local_live[idx] = true;
                    if !loc.is_borrowed() && !self.tmeta(loc.ty).is_copy {
                        self.register_local_drop(LocalId(idx as u32));
                    }
                }
            }
            PatKind::Tuple(sub_range) => {
                let sstart = sub_range.start as usize;
                let slen = sub_range.len as usize;
                let mut fields_arr = [(0i32, TypeId::ERROR); 16];
                let mut fields_len = 0usize;
                if let TypeKind::Tuple(elems) = &self.tmeta(sty).kind {
                    let mut off = 0u32;
                    let n = elems.len().min(slen).min(16);
                    let mut elem_tys = [TypeId::ERROR; 16];
                    elem_tys[..n].copy_from_slice(&elems[..n]);
                    for i in 0..n {
                        let m = self.tmeta(elem_tys[i]);
                        off = align_up(off, m.align);
                        fields_arr[i] = (off as i32, elem_tys[i]);
                        off += m.size;
                    }
                    fields_len = n;
                }
                for i in 0..fields_len {
                    let sp = self.ast.pat_ids[sstart + i];
                    let (off, pt) = fields_arr[i];
                    let pv = self.load_field_val(sval, off, pt);
                    self.emit_pat_bindings(sp, pv, pt);
                }
            }
            PatKind::Call(first, second, sub_range) => {
                let vname_sym = second.unwrap_or(first);
                let vstr = self.interner.resolve_sym(vname_sym);
                let sstart = sub_range.start as usize;
                let slen = sub_range.len as usize;
                if slen == 0 {
                    return;
                }
                let mut fields_arr = [(0i32, TypeId::ERROR); 8];
                let mut fields_len = 0usize;
                let meta = self.tmeta(sty);
                match &meta.kind {
                    TypeKind::Option(inner) if vstr == "Some" => {
                        fields_arr[0] = (align_up(1, meta.align) as i32, *inner);
                        fields_len = 1;
                    }
                    TypeKind::Result(ok, err) => {
                        let pty = if vstr == "Ok" { *ok } else { *err };
                        fields_arr[0] = (align_up(1, meta.align) as i32, pty);
                        fields_len = 1;
                    }
                    TypeKind::Enum(em) => {
                        if let Some(v) = em.variants.iter().find(|v| v.name == vname_sym) {
                            let base_off = em.payload_offset;
                            fields_len = v.payload.len().min(slen).min(8);
                            for i in 0..fields_len {
                                fields_arr[i] =
                                    ((base_off + v.payload_offsets[i]) as i32, v.payload[i]);
                            }
                        }
                    }
                    _ => {}
                }
                for i in 0..fields_len {
                    let sp = self.ast.pat_ids[sstart + i];
                    let (off, pt) = fields_arr[i];
                    let pv = self.load_field_val(sval, off, pt);
                    self.emit_pat_bindings(sp, pv, pt);
                }
            }
            _ => {}
        }
    }

    fn load_field_val(&mut self, base_ptr: ValueId, offset: i32, ty: TypeId) -> ValueId {
        if self.typed.is_scalar_ir(self.index, ty) {
            self.ir.push_inst(
                self.cur_bb,
                self.scalar_ty(ty),
                Op::Load {
                    ptr: base_ptr,
                    offset,
                },
            )
        } else if offset == 0 {
            base_ptr
        } else {
            let off_v = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(offset as i64));
            self.ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::Add(base_ptr, off_v))
        }
    }

    /// Returns true if `expr` is pure and cannot trap (safe to evaluate eagerly for branchless CMOV).
    fn is_speculatable(&self, expr: ExprId) -> bool {
        match &self.ast.expr(expr).kind {
            ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::Bool(_)
            | ExprKind::Byte(_)
            | ExprKind::Str(_)
            | ExprKind::Ident(_) => true,
            ExprKind::Paren(inner) | ExprKind::Cast(inner, _, _) => self.is_speculatable(*inner),
            ExprKind::Field(base, _) => {
                let bty = self.typed.expr_types[base.0 as usize];
                !matches!(self.tmeta(bty).kind, TypeKind::Ptr(_)) && self.is_speculatable(*base)
            }
            ExprKind::Unary(op, inner) => {
                let safe_op = match op {
                    UnOp::Not | UnOp::BitNot => true,
                    UnOp::Neg => {
                        let ty = self.typed.expr_types[expr.0 as usize];
                        ty.is_float() || !self.check_overflow
                    }
                };
                safe_op && self.is_speculatable(*inner)
            }
            ExprKind::Binary(op, l, r) => {
                let ty = self.typed.expr_types[expr.0 as usize];
                let safe_op = match op {
                    BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
                    | BinOp::WrappingAdd
                    | BinOp::WrappingSub
                    | BinOp::WrappingMul
                    | BinOp::SaturatingAdd
                    | BinOp::SaturatingSub
                    | BinOp::SaturatingMul => true,
                    BinOp::Add | BinOp::Sub | BinOp::Mul => ty.is_float() || !self.check_overflow,
                    BinOp::Div => ty.is_float(),
                    _ => false,
                };
                safe_op && self.is_speculatable(*l) && self.is_speculatable(*r)
            }
            _ => false,
        }
    }

    fn emit_select(
        &mut self,
        cond: ValueId,
        then_val: ValueId,
        else_val: ValueId,
        ir_ty: IrType,
    ) -> ValueId {
        if matches!(
            ir_ty,
            IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64 | IrType::Ptr
        ) {
            return self.ir.push_inst(
                self.cur_bb,
                ir_ty,
                Op::Select {
                    cond,
                    a: then_val,
                    b: else_val,
                },
            );
        }
        let then_bb = self.ir.create_block(&[]);
        let else_bb = self.ir.create_block(&[]);
        let join_bb = self.ir.create_block(&[ir_ty]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond,
                then_bb,
                then_args: ArgRange::EMPTY,
                else_bb,
                else_args: ArgRange::EMPTY,
            },
        );
        self.cur_bb = then_bb;
        self.terminated = false;
        self.ir.begin_block(then_bb);
        let ta = self.ir.push_args(&[then_val]);
        self.ir.set_term(
            then_bb,
            Term::Br {
                target: join_bb,
                args: ta,
            },
        );

        self.cur_bb = else_bb;
        self.terminated = false;
        self.ir.begin_block(else_bb);
        let ea = self.ir.push_args(&[else_val]);
        self.ir.set_term(
            else_bb,
            Term::Br {
                target: join_bb,
                args: ea,
            },
        );

        self.cur_bb = join_bb;
        self.terminated = false;
        self.ir.begin_block(join_bb);
        self.ir.block_param(join_bb, 0)
    }

    fn emit_poly_min(&mut self, a: ValueId, b: ValueId, ty: TypeId, ir_ty: IrType) -> ValueId {
        if ty.is_float() {
            return self.ir.push_inst(self.cur_bb, ir_ty, Op::FMin(a, b));
        }
        let cmp = if ty.is_unsigned_int() {
            Op::ICmp(ICmpCond::Ult, a, b)
        } else {
            Op::ICmp(ICmpCond::Slt, a, b)
        };
        let cond = self.ir.push_inst(self.cur_bb, IrType::I8, cmp);
        self.emit_select(cond, a, b, ir_ty)
    }

    fn emit_poly_max(&mut self, a: ValueId, b: ValueId, ty: TypeId, ir_ty: IrType) -> ValueId {
        if ty.is_float() {
            return self.ir.push_inst(self.cur_bb, ir_ty, Op::FMax(a, b));
        }
        let cmp = if ty.is_unsigned_int() {
            Op::ICmp(ICmpCond::Ugt, a, b)
        } else {
            Op::ICmp(ICmpCond::Sgt, a, b)
        };
        let cond = self.ir.push_inst(self.cur_bb, IrType::I8, cmp);
        self.emit_select(cond, a, b, ir_ty)
    }

    fn emit_poly_abs(&mut self, x: ValueId, ty: TypeId, ir_ty: IrType) -> ValueId {
        if ty.is_unsigned_int() {
            return x;
        }
        if ty.is_float() {
            return self.ir.push_inst(self.cur_bb, ir_ty, Op::FAbs(x));
        }
        let zero = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(0));
        let cond = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Slt, x, zero));
        let neg = self.ir.push_inst(self.cur_bb, ir_ty, Op::Neg(x));
        self.emit_select(cond, neg, x, ir_ty)
    }

    fn emit_poly_sign(&mut self, x: ValueId, ty: TypeId, ir_ty: IrType) -> ValueId {
        if ty.is_float() {
            let zero = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstFloat(0));
            let one_bits = if ir_ty == IrType::F64 {
                1.0f64.to_bits()
            } else {
                1.0f32.to_bits() as u64
            };
            let neg_bits = if ir_ty == IrType::F64 {
                (-1.0f64).to_bits()
            } else {
                (-1.0f32).to_bits() as u64
            };
            let one = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstFloat(one_bits));
            let neg_one = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstFloat(neg_bits));
            let gt = self.ir.push_inst(self.cur_bb, IrType::I8, Op::FCmp(FCmpCond::Gt, x, zero));
            let lt = self.ir.push_inst(self.cur_bb, IrType::I8, Op::FCmp(FCmpCond::Lt, x, zero));
            let neg_or_zero = self.emit_select(lt, neg_one, zero, ir_ty);
            self.emit_select(gt, one, neg_or_zero, ir_ty)
        } else if ty.is_unsigned_int() {
            let zero = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(0));
            let one = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(1));
            let gt = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ugt, x, zero));
            self.emit_select(gt, one, zero, ir_ty)
        } else {
            let zero = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(0));
            let one = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(1));
            let neg_one = self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(-1));
            let gt = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Sgt, x, zero));
            let lt = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Slt, x, zero));
            let neg_or_zero = self.emit_select(lt, neg_one, zero, ir_ty);
            self.emit_select(gt, one, neg_or_zero, ir_ty)
        }
    }

    fn emit_slice_find(
        &mut self,
        data_ptr: ValueId,
        len: ValueId,
        needle: ValueId,
        elem_ty: TypeId,
        ret_option_ty: Option<TypeId>,
    ) -> ValueId {
        let esz = self.tmeta(elem_ty).size.max(1) as i64;
        let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
        let eszv = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));

        let hdr_bb = self.ir.create_block(&[IrType::I64]);
        let body_bb = self.ir.create_block(&[]);
        let step_bb = self.ir.create_block(&[]);
        let found_bb = self.ir.create_block(&[IrType::I64]);
        let not_found_bb = self.ir.create_block(&[]);
        let done_bb = if ret_option_ty.is_some() {
            self.ir.create_block(&[IrType::Ptr])
        } else {
            self.ir.create_block(&[IrType::I8])
        };

        let init_a = self.ir.push_args(&[zero]);
        self.ir.set_term(self.cur_bb, Term::Br { target: hdr_bb, args: init_a });

        self.ir.begin_block(hdr_bb);
        self.cur_bb = hdr_bb;
        let cur_i = self.ir.block_param(hdr_bb, 0);
        let in_bounds = self
            .ir
            .push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, cur_i, len));
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: in_bounds,
                then_bb: body_bb,
                then_args: ArgRange::EMPTY,
                else_bb: not_found_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(body_bb);
        self.cur_bb = body_bb;
        let off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(cur_i, eszv));
        let ep = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(data_ptr, off));

        let sty = self.scalar_ty(elem_ty);
        let eq = if elem_ty == TypeId::STR || matches!(self.tmeta(elem_ty).kind, TypeKind::String) {
            let a_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: ep, offset: 0 });
            let a_len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: ep, offset: 8 });
            let b_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: needle, offset: 0 });
            let b_len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: needle, offset: 8 });
            let cargs = self.ir.push_args(&[a_ptr, a_len, b_ptr, b_len]);
            let cmp = self.ir.push_inst(
                self.cur_bb,
                IrType::I32,
                Op::CallRuntime { func: RuntimeFn::StrCmp, args: cargs },
            );
            let z32 = self.ir.push_inst(self.cur_bb, IrType::I32, Op::ConstInt(0));
            self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, cmp, z32))
        } else if sty != IrType::Ptr
            || matches!(self.tmeta(elem_ty).kind, TypeKind::Ptr(_) | TypeKind::FnPtr(_))
        {
            let ev = self.ir.push_inst(self.cur_bb, sty, Op::Load { ptr: ep, offset: 0 });
            if elem_ty.is_float() {
                self.ir.push_inst(self.cur_bb, IrType::I8, Op::FCmp(FCmpCond::Eq, ev, needle))
            } else {
                self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, ev, needle))
            }
        } else {
            let mut acc = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
            for b in 0..esz {
                let ab = self.ir.push_inst(self.cur_bb, IrType::I8, Op::Load { ptr: ep, offset: b as i32 });
                let bb = self.ir.push_inst(self.cur_bb, IrType::I8, Op::Load { ptr: needle, offset: b as i32 });
                let beq = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Eq, ab, bb));
                acc = self.ir.push_inst(self.cur_bb, IrType::I8, Op::And(acc, beq));
            }
            acc
        };

        let found_a = self.ir.push_args(&[cur_i]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: eq,
                then_bb: found_bb,
                then_args: found_a,
                else_bb: step_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(step_bb);
        self.cur_bb = step_bb;
        let next_i = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(cur_i, one));
        let next_a = self.ir.push_args(&[next_i]);
        self.ir.set_term(self.cur_bb, Term::Br { target: hdr_bb, args: next_a });

        self.ir.begin_block(found_bb);
        self.cur_bb = found_bb;
        let found_idx = self.ir.block_param(found_bb, 0);
        let found_res = if let Some(oty) = ret_option_ty {
            let om = self.tmeta(oty).clone();
            let slot = self.ir.new_slot(om.size.max(1), om.align);
            let opt_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            let tag1 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
            self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: opt_ptr, offset: 0, val: tag1 });
            let p_off = align_up(1, om.align) as i32;
            self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: opt_ptr, offset: p_off, val: found_idx });
            opt_ptr
        } else {
            self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1))
        };
        let fa = self.ir.push_args(&[found_res]);
        self.ir.set_term(self.cur_bb, Term::Br { target: done_bb, args: fa });

        self.ir.begin_block(not_found_bb);
        self.cur_bb = not_found_bb;
        let nf_res = if let Some(oty) = ret_option_ty {
            let om = self.tmeta(oty).clone();
            let slot = self.ir.new_slot(om.size.max(1), om.align);
            let opt_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            let tag0 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
            self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: opt_ptr, offset: 0, val: tag0 });
            opt_ptr
        } else {
            self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0))
        };
        let nfa = self.ir.push_args(&[nf_res]);
        self.ir.set_term(self.cur_bb, Term::Br { target: done_bb, args: nfa });

        self.ir.begin_block(done_bb);
        self.cur_bb = done_bb;
        self.ir.block_param(done_bb, 0)
    }

    fn elem_scalar_kind(&self, elem_ty: TypeId) -> i64 {
        if !self.typed.is_scalar_ir(self.index, elem_ty) {
            return 0;
        }
        match self.scalar_ty(elem_ty) {
            IrType::I8 => 1,
            IrType::I16 => 2,
            IrType::I32 => 3,
            IrType::I64 | IrType::Ptr => 4,
            IrType::F32 => 5,
            IrType::F64 => 6,
            _ => 0,
        }
    }

    fn ord_prim_kind(ty: TypeId) -> i64 {
        match ty {
            TypeId::I8 => 1,
            TypeId::I16 => 2,
            TypeId::I32 => 3,
            TypeId::I64 => 4,
            TypeId::U8 => 5,
            TypeId::U16 => 6,
            TypeId::U32 => 7,
            TypeId::U64 => 8,
            TypeId::F32 => 9,
            TypeId::F64 => 10,
            _ => 0,
        }
    }

    fn emit_vec_swap_remove(&mut self, vp: ValueId, iv: ValueId, elem_ty: TypeId, esz: i64) -> ValueId {
        let i64v = self.coerce_value(iv, TypeId::U64);
        let len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: vp, offset: 8 });
        let in_bounds = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, i64v, len));
        let ok_bb = self.ir.create_block(&[]);
        let (trap_bb, trap_args) = self.get_bounds_trap_bb_vals(i64v, len);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: in_bounds,
                then_bb: ok_bb,
                then_args: ArgRange::EMPTY,
                else_bb: trap_bb,
                else_args: trap_args,
            },
        );

        self.ir.begin_block(ok_bb);
        self.cur_bb = ok_bb;
        let dp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: vp, offset: 0 });
        let eszv = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
        let off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(i64v, eszv));
        let ep = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, off));
        let sty = self.scalar_ty(elem_ty);
        let is_scalar = sty != IrType::Ptr
            || matches!(self.tmeta(elem_ty).kind, TypeKind::Ptr(_) | TypeKind::FnPtr(_));
        let out_val = if is_scalar {
            self.ir.push_inst(self.cur_bb, sty, Op::Load { ptr: ep, offset: 0 })
        } else {
            let em = self.tmeta(elem_ty).clone();
            let slot = self.ir.new_slot(em.size.max(1), em.align);
            let out_p = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            self.ir.push_inst(self.cur_bb, IrType::Void, Op::Memcpy { dst: out_p, src: ep, size: em.size });
            out_p
        };
        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
        let new_len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Sub(len, one));
        self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: vp, offset: 8, val: new_len });
        let need_swap = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ne, i64v, new_len));
        let swap_bb = self.ir.create_block(&[]);
        let done_bb = self.ir.create_block(&[]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: need_swap,
                then_bb: swap_bb,
                then_args: ArgRange::EMPTY,
                else_bb: done_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(swap_bb);
        self.cur_bb = swap_bb;
        let last_off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(new_len, eszv));
        let last_p = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, last_off));
        let copy_sz = self.tmeta(elem_ty).size;
        if copy_sz > 0 {
            self.ir.push_inst(self.cur_bb, IrType::Void, Op::Memcpy { dst: ep, src: last_p, size: copy_sz });
        }
        self.ir.set_term(self.cur_bb, Term::Br { target: done_bb, args: ArgRange::EMPTY });

        self.ir.begin_block(done_bb);
        self.cur_bb = done_bb;
        out_val
    }

    fn emit_vec_retain(&mut self, vp: ValueId, pred: ValueId, elem_ty: TypeId, esz: i64) -> ValueId {
        let dp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: vp, offset: 0 });
        let len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: vp, offset: 8 });
        let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
        let eszv = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));

        let hdr_bb = self.ir.create_block(&[IrType::I64, IrType::I64]);
        let body_bb = self.ir.create_block(&[]);
        let keep_bb = self.ir.create_block(&[]);
        let move_bb = self.ir.create_block(&[]);
        let keep_step_bb = self.ir.create_block(&[]);
        let drop_bb = self.ir.create_block(&[]);
        let exit_bb = self.ir.create_block(&[]);

        let init_a = self.ir.push_args(&[zero, zero]);
        self.ir.set_term(self.cur_bb, Term::Br { target: hdr_bb, args: init_a });

        self.ir.begin_block(hdr_bb);
        self.cur_bb = hdr_bb;
        let read_i = self.ir.block_param(hdr_bb, 0);
        let write_i = self.ir.block_param(hdr_bb, 1);
        let in_bounds = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, read_i, len));
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: in_bounds,
                then_bb: body_bb,
                then_args: ArgRange::EMPTY,
                else_bb: exit_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(body_bb);
        self.cur_bb = body_bb;
        let roff = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(read_i, eszv));
        let rp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, roff));
        let eval = self.load_or_gep(rp, 0, elem_ty);
        let pargs = self.ir.push_args(&[eval]);
        let keep = self.ir.push_inst(self.cur_bb, IrType::I8, Op::CallIndirect { callee: pred, args: pargs });
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: keep,
                then_bb: keep_bb,
                then_args: ArgRange::EMPTY,
                else_bb: drop_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(keep_bb);
        self.cur_bb = keep_bb;
        let need_move = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ne, write_i, read_i));
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: need_move,
                then_bb: move_bb,
                then_args: ArgRange::EMPTY,
                else_bb: keep_step_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(move_bb);
        self.cur_bb = move_bb;
        let woff = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(write_i, eszv));
        let wp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, woff));
        let copy_sz = self.tmeta(elem_ty).size;
        if copy_sz > 0 {
            self.ir.push_inst(self.cur_bb, IrType::Void, Op::Memcpy { dst: wp, src: rp, size: copy_sz });
        }
        self.ir.set_term(self.cur_bb, Term::Br { target: keep_step_bb, args: ArgRange::EMPTY });

        self.ir.begin_block(keep_step_bb);
        self.cur_bb = keep_step_bb;
        let nr = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(read_i, one));
        let nw = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(write_i, one));
        let ka = self.ir.push_args(&[nr, nw]);
        self.ir.set_term(self.cur_bb, Term::Br { target: hdr_bb, args: ka });

        self.ir.begin_block(drop_bb);
        self.cur_bb = drop_bb;
        if !self.tmeta(elem_ty).is_copy {
            let dval = self.load_or_gep(rp, 0, elem_ty);
            self.emit_drop_value(dval, elem_ty);
        }
        let nr_d = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(read_i, one));
        let da = self.ir.push_args(&[nr_d, write_i]);
        self.ir.set_term(self.cur_bb, Term::Br { target: hdr_bb, args: da });

        self.ir.begin_block(exit_bb);
        self.cur_bb = exit_bb;
        self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: vp, offset: 8, val: write_i });
        ValueId::NONE
    }

    fn emit_vec_remove_first(&mut self, vp: ValueId, pred: ValueId, elem_ty: TypeId, esz: i64) -> ValueId {
        let dp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: vp, offset: 0 });
        let len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: vp, offset: 8 });
        let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
        let eszv = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));

        let hdr_bb = self.ir.create_block(&[IrType::I64]);
        let body_bb = self.ir.create_block(&[]);
        let step_bb = self.ir.create_block(&[]);
        let found_bb = self.ir.create_block(&[]);
        let not_found_bb = self.ir.create_block(&[]);
        let done_bb = self.ir.create_block(&[IrType::I8]);

        let init_a = self.ir.push_args(&[zero]);
        self.ir.set_term(self.cur_bb, Term::Br { target: hdr_bb, args: init_a });

        self.ir.begin_block(hdr_bb);
        self.cur_bb = hdr_bb;
        let cur_i = self.ir.block_param(hdr_bb, 0);
        let in_bounds = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, cur_i, len));
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: in_bounds,
                then_bb: body_bb,
                then_args: ArgRange::EMPTY,
                else_bb: not_found_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(body_bb);
        self.cur_bb = body_bb;
        let off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(cur_i, eszv));
        let ep = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(dp, off));
        let eval = self.load_or_gep(ep, 0, elem_ty);
        let pargs = self.ir.push_args(&[eval]);
        let matched = self.ir.push_inst(self.cur_bb, IrType::I8, Op::CallIndirect { callee: pred, args: pargs });
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: matched,
                then_bb: found_bb,
                then_args: ArgRange::EMPTY,
                else_bb: step_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(step_bb);
        self.cur_bb = step_bb;
        let next_i = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(cur_i, one));
        let next_a = self.ir.push_args(&[next_i]);
        self.ir.set_term(self.cur_bb, Term::Br { target: hdr_bb, args: next_a });

        self.ir.begin_block(found_bb);
        self.cur_bb = found_bb;
        if !self.tmeta(elem_ty).is_copy {
            let dval = self.load_or_gep(ep, 0, elem_ty);
            self.emit_drop_value(dval, elem_ty);
        }
        // Delegate tail shift to rt_vec_remove with null out_ptr (bulk memmove).
        let null_p = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(0));
        let r = self.ir.push_args(&[vp, eszv, cur_i, null_p]);
        self.ir.push_inst(self.cur_bb, IrType::Void, Op::CallRuntime { func: RuntimeFn::VecRemove, args: r });
        let tv = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
        let ta = self.ir.push_args(&[tv]);
        self.ir.set_term(self.cur_bb, Term::Br { target: done_bb, args: ta });

        self.ir.begin_block(not_found_bb);
        self.cur_bb = not_found_bb;
        let fv = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
        let fa = self.ir.push_args(&[fv]);
        self.ir.set_term(self.cur_bb, Term::Br { target: done_bb, args: fa });

        self.ir.begin_block(done_bb);
        self.cur_bb = done_bb;
        self.ir.block_param(done_bb, 0)
    }

    fn emit_slice_pred_op(
        &mut self,
        data_ptr: ValueId,
        len: ValueId,
        pred: ValueId,
        elem_ty: TypeId,
        ret_ty: TypeId,
        kind: SlicePredKind,
    ) -> ValueId {
        let esz = self.tmeta(elem_ty).size.max(1) as i64;
        let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
        let eszv = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));

        let is_count = matches!(kind, SlicePredKind::Count);
        let opt_slot_info = if matches!(kind, SlicePredKind::Position | SlicePredKind::Find) {
            let om = self.tmeta(ret_ty).clone();
            let slot = self.ir.new_slot(om.size.max(1), om.align);
            let opt_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            Some((opt_ptr, align_up(1, om.align) as i32))
        } else {
            None
        };
        let zero_i8 = if is_count {
            self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0))
        } else {
            ValueId::NONE
        };

        let hdr_bb = if is_count {
            self.ir.create_block(&[IrType::I64, IrType::I64])
        } else {
            self.ir.create_block(&[IrType::I64])
        };
        let body_bb = self.ir.create_block(&[]);
        let end_bb = self.ir.create_block(&[]);

        let init_a = if is_count {
            self.ir.push_args(&[zero, zero])
        } else {
            self.ir.push_args(&[zero])
        };
        self.ir.set_term(self.cur_bb, Term::Br { target: hdr_bb, args: init_a });

        self.ir.begin_block(hdr_bb);
        self.cur_bb = hdr_bb;
        let cur_i = self.ir.block_param(hdr_bb, 0);
        let in_bounds = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, cur_i, len));
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: in_bounds,
                then_bb: body_bb,
                then_args: ArgRange::EMPTY,
                else_bb: end_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(body_bb);
        self.cur_bb = body_bb;
        let off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(cur_i, eszv));
        let ep = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(data_ptr, off));
        let eval = self.load_or_gep(ep, 0, elem_ty);
        let pargs = self.ir.push_args(&[eval]);
        let matched = self.ir.push_inst(
            self.cur_bb,
            IrType::I8,
            Op::CallIndirect { callee: pred, args: pargs },
        );

        if is_count {
            let acc = self.ir.block_param(hdr_bb, 1);
            let b = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ne, matched, zero_i8));
            let inc = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(b));
            let next_acc = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(acc, inc));
            let next_i = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(cur_i, one));
            let next_a = self.ir.push_args(&[next_i, next_acc]);
            self.ir.set_term(self.cur_bb, Term::Br { target: hdr_bb, args: next_a });

            self.ir.begin_block(end_bb);
            self.cur_bb = end_bb;
            return acc;
        }

        let step_bb = self.ir.create_block(&[]);
        let short_bb = self.ir.create_block(&[]);
        let short_on_true = !matches!(kind, SlicePredKind::All);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: matched,
                then_bb: if short_on_true { short_bb } else { step_bb },
                then_args: ArgRange::EMPTY,
                else_bb: if short_on_true { step_bb } else { short_bb },
                else_args: ArgRange::EMPTY,
            },
        );

        self.ir.begin_block(step_bb);
        self.cur_bb = step_bb;
        let next_i = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(cur_i, one));
        let next_a = self.ir.push_args(&[next_i]);
        self.ir.set_term(self.cur_bb, Term::Br { target: hdr_bb, args: next_a });

        if let Some((opt_ptr, p_off)) = opt_slot_info {
            let done_bb = self.ir.create_block(&[]);
            self.ir.begin_block(short_bb);
            self.cur_bb = short_bb;
            let tag1 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
            self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: opt_ptr, offset: 0, val: tag1 });
            if matches!(kind, SlicePredKind::Position) {
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: opt_ptr, offset: p_off, val: cur_i });
            } else if self.tmeta(elem_ty).size > 0 {
                if self.typed.is_scalar_ir(self.index, elem_ty) {
                    let ev = self.ir.push_inst(self.cur_bb, self.scalar_ty(elem_ty), Op::Load { ptr: ep, offset: 0 });
                    self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: opt_ptr, offset: p_off, val: ev });
                } else {
                    let po = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(p_off as i64));
                    let dst = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(opt_ptr, po));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Memcpy { dst, src: ep, size: self.tmeta(elem_ty).size },
                    );
                }
            }
            self.ir.set_term(self.cur_bb, Term::Br { target: done_bb, args: ArgRange::EMPTY });

            self.ir.begin_block(end_bb);
            self.cur_bb = end_bb;
            let tag0 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
            self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: opt_ptr, offset: 0, val: tag0 });
            self.ir.set_term(self.cur_bb, Term::Br { target: done_bb, args: ArgRange::EMPTY });

            self.ir.begin_block(done_bb);
            self.cur_bb = done_bb;
            opt_ptr
        } else {
            let is_any = matches!(kind, SlicePredKind::Any);
            let done_bb = self.ir.create_block(&[IrType::I8]);
            self.ir.begin_block(short_bb);
            self.cur_bb = short_bb;
            let sv = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(if is_any { 1 } else { 0 }));
            let sa = self.ir.push_args(&[sv]);
            self.ir.set_term(self.cur_bb, Term::Br { target: done_bb, args: sa });

            self.ir.begin_block(end_bb);
            self.cur_bb = end_bb;
            let ev = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(if is_any { 0 } else { 1 }));
            let ea = self.ir.push_args(&[ev]);
            self.ir.set_term(self.cur_bb, Term::Br { target: done_bb, args: ea });

            self.ir.begin_block(done_bb);
            self.cur_bb = done_bb;
            self.ir.block_param(done_bb, 0)
        }
    }

    fn find_col_mask_root(&self, expr: ExprId) -> Option<ExprId> {
        match self.ast.expr(expr).kind {
            ExprKind::Paren(inner) | ExprKind::Unary(_, inner) => self.find_col_mask_root(inner),
            ExprKind::Binary(BinOp::BitAnd | BinOp::BitOr, l, r) => {
                self.find_col_mask_root(l).or_else(|| self.find_col_mask_root(r))
            }
            ExprKind::Binary(_, l, _) => self.table_or_view_root_expr(l),
            _ => None,
        }
    }

    fn load_col_ptr_for_mask(&mut self, root_ptr: ValueId, col_idx: u16, is_view: bool) -> ValueId {
        if is_view {
            self.ir.push_inst(
                self.cur_bb,
                IrType::Ptr,
                Op::Load {
                    ptr: root_ptr,
                    offset: 8 + (col_idx as i32) * 8,
                },
            )
        } else {
            self.emit_col_ptr(root_ptr, col_idx as usize, false)
        }
    }

    fn prepare_col_mask(&mut self, expr: ExprId, root_ptr: ValueId, is_view: bool) -> LoweredColMask {
        match self.ast.expr(expr).kind {
            ExprKind::Paren(inner) => self.prepare_col_mask(inner, root_ptr, is_view),
            ExprKind::Unary(UnOp::Not | UnOp::BitNot, inner) => {
                let sub = self.prepare_col_mask(inner, root_ptr, is_view);
                LoweredColMask::Not(Box::new(sub))
            }
            ExprKind::Binary(BinOp::BitAnd, l, r) => {
                let a = self.prepare_col_mask(l, root_ptr, is_view);
                let b = self.prepare_col_mask(r, root_ptr, is_view);
                LoweredColMask::And(Box::new(a), Box::new(b))
            }
            ExprKind::Binary(BinOp::BitOr, l, r) => {
                let a = self.prepare_col_mask(l, root_ptr, is_view);
                let b = self.prepare_col_mask(r, root_ptr, is_view);
                LoweredColMask::Or(Box::new(a), Box::new(b))
            }
            ExprKind::Binary(op, l, r) => {
                let (l_col_idx, col_ty) = match self.typed.field_targets[l.0 as usize] {
                    ResolvedField::TableCol { col_idx, col_ty, .. }
                    | ResolvedField::ViewCol { col_idx, col_ty, .. } => (col_idx, col_ty),
                    _ => (0, TypeId::I64),
                };
                let esz = self.tmeta(col_ty).size.max(1) as i64;
                let esz_v = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(esz));
                let lhs_ptr = self.load_col_ptr_for_mask(root_ptr, l_col_idx, is_view);
                let rhs_col = match self.typed.field_targets[r.0 as usize] {
                    ResolvedField::TableCol { col_idx, .. }
                    | ResolvedField::ViewCol { col_idx, .. } => Some(col_idx),
                    _ => None,
                };
                if let Some(r_col_idx) = rhs_col {
                    let rhs_ptr = self.load_col_ptr_for_mask(root_ptr, r_col_idx, is_view);
                    LoweredColMask::CmpCols {
                        lhs_ptr,
                        rhs_ptr,
                        col_ty,
                        esz_v,
                        op,
                    }
                } else {
                    let rv = self.lower_expr(r);
                    let rv = self.coerce_value(rv, col_ty);
                    LoweredColMask::CmpScalar {
                        col_ptr: lhs_ptr,
                        col_ty,
                        esz_v,
                        op,
                        rhs_val: rv,
                        rhs_splat: ValueId::NONE,
                    }
                }
            }
            _ => unreachable!("invalid ColMask expr"),
        }
    }

    fn hoist_col_mask_simd_splats(&mut self, plan: &mut LoweredColMask) {
        match plan {
            LoweredColMask::CmpScalar {
                col_ty,
                rhs_val,
                rhs_splat,
                ..
            } => {
                let vty = self.col_mask_simd_vty(*col_ty);
                *rhs_splat = self.ir.push_inst(self.cur_bb, vty, Op::VSplat(*rhs_val));
            }
            LoweredColMask::CmpCols { .. } => {}
            LoweredColMask::And(a, b) | LoweredColMask::Or(a, b) => {
                self.hoist_col_mask_simd_splats(a);
                self.hoist_col_mask_simd_splats(b);
            }
            LoweredColMask::Not(sub) => self.hoist_col_mask_simd_splats(sub),
        }
    }

    fn col_mask_leaf_simd_lanes(&self, col_ty: TypeId) -> Option<u32> {
        let base = match &self.tmeta(col_ty).kind {
            TypeKind::Distinct { underlying, .. } => *underlying,
            TypeKind::RowId(_) | TypeKind::Handle(_) => TypeId::U64,
            _ => col_ty,
        };
        match base {
            TypeId::BOOL | TypeId::I8 | TypeId::U8 => Some(16),
            TypeId::I16 | TypeId::U16 => Some(8),
            TypeId::I32 | TypeId::U32 | TypeId::F32 => Some(4),
            TypeId::I64 | TypeId::U64 | TypeId::F64 => Some(2),
            _ => None,
        }
    }

    fn col_mask_uniform_simd_lanes(&self, plan: &LoweredColMask) -> Option<u32> {
        match plan {
            LoweredColMask::CmpScalar { col_ty, .. } | LoweredColMask::CmpCols { col_ty, .. } => {
                self.col_mask_leaf_simd_lanes(*col_ty)
            }
            LoweredColMask::Not(sub) => self.col_mask_uniform_simd_lanes(sub),
            LoweredColMask::And(a, b) | LoweredColMask::Or(a, b) => {
                let la = self.col_mask_uniform_simd_lanes(a)?;
                let lb = self.col_mask_uniform_simd_lanes(b)?;
                if la == lb { Some(la) } else { None }
            }
        }
    }

    fn col_mask_reduce_scalar_ty(&self, lanes: u32) -> IrType {
        match lanes {
            16 => IrType::I8,
            8 => IrType::I16,
            4 => IrType::I32,
            _ => IrType::I64,
        }
    }

    fn col_mask_simd_vty(&self, col_ty: TypeId) -> IrType {
        let base = match &self.tmeta(col_ty).kind {
            TypeKind::Distinct { underlying, .. } => *underlying,
            TypeKind::RowId(_) | TypeKind::Handle(_) => TypeId::U64,
            _ => col_ty,
        };
        match base {
            TypeId::BOOL | TypeId::I8 | TypeId::U8 => IrType::V128(V128Lane::I8x16),
            TypeId::I16 | TypeId::U16 => IrType::V128(V128Lane::I16x8),
            TypeId::I32 | TypeId::U32 => IrType::V128(V128Lane::I32x4),
            TypeId::F32 => IrType::V128(V128Lane::F32x4),
            TypeId::F64 => IrType::V128(V128Lane::F64x2),
            _ => IrType::V128(V128Lane::I64x2),
        }
    }

    fn col_mask_icmp_cond(&self, op: BinOp, col_ty: TypeId) -> ICmpCond {
        let base = match &self.tmeta(col_ty).kind {
            TypeKind::Distinct { underlying, .. } => *underlying,
            TypeKind::RowId(_) | TypeKind::Handle(_) => TypeId::U64,
            _ => col_ty,
        };
        let unsigned = base == TypeId::BOOL || base.is_unsigned_int();
        match (op, unsigned) {
            (BinOp::Eq, _) => ICmpCond::Eq,
            (BinOp::Ne, _) => ICmpCond::Ne,
            (BinOp::Lt, true) => ICmpCond::Ult,
            (BinOp::Lt, false) => ICmpCond::Slt,
            (BinOp::Le, true) => ICmpCond::Ule,
            (BinOp::Le, false) => ICmpCond::Sle,
            (BinOp::Gt, true) => ICmpCond::Ugt,
            (BinOp::Gt, false) => ICmpCond::Sgt,
            (BinOp::Ge, true) => ICmpCond::Uge,
            (BinOp::Ge, false) => ICmpCond::Sge,
            _ => ICmpCond::Eq,
        }
    }

    fn eval_col_mask_simd(&mut self, plan: &LoweredColMask, idx_v: ValueId, lanes: u32) -> ValueId {
        let mask_ty = match lanes {
            16 => IrType::V128(V128Lane::I8x16),
            8 => IrType::V128(V128Lane::I16x8),
            4 => IrType::V128(V128Lane::I32x4),
            _ => IrType::V128(V128Lane::I64x2),
        };
        match plan {
            LoweredColMask::CmpScalar {
                col_ptr,
                col_ty,
                esz_v,
                op,
                rhs_val,
                rhs_splat,
            } => {
                let off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(idx_v, *esz_v));
                let ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(*col_ptr, off));
                let vty = self.col_mask_simd_vty(*col_ty);
                let lv = self.ir.push_inst(self.cur_bb, vty, Op::VLoad { ptr, offset: 0 });
                let rv = if *rhs_splat != ValueId::NONE {
                    *rhs_splat
                } else {
                    self.ir.push_inst(self.cur_bb, vty, Op::VSplat(*rhs_val))
                };
                let cc = self.col_mask_icmp_cond(*op, *col_ty);
                self.ir.push_inst(self.cur_bb, mask_ty, Op::VCmp(cc, lv, rv))
            }
            LoweredColMask::CmpCols {
                lhs_ptr,
                rhs_ptr,
                col_ty,
                esz_v,
                op,
            } => {
                let off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(idx_v, *esz_v));
                let lp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(*lhs_ptr, off));
                let rp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(*rhs_ptr, off));
                let vty = self.col_mask_simd_vty(*col_ty);
                let lv = self.ir.push_inst(self.cur_bb, vty, Op::VLoad { ptr: lp, offset: 0 });
                let rv = self.ir.push_inst(self.cur_bb, vty, Op::VLoad { ptr: rp, offset: 0 });
                let cc = self.col_mask_icmp_cond(*op, *col_ty);
                self.ir.push_inst(self.cur_bb, mask_ty, Op::VCmp(cc, lv, rv))
            }
            LoweredColMask::And(a, b) => {
                let va = self.eval_col_mask_simd(a, idx_v, lanes);
                let vb = self.eval_col_mask_simd(b, idx_v, lanes);
                self.ir.push_inst(self.cur_bb, mask_ty, Op::VAnd(va, vb))
            }
            LoweredColMask::Or(a, b) => {
                let va = self.eval_col_mask_simd(a, idx_v, lanes);
                let vb = self.eval_col_mask_simd(b, idx_v, lanes);
                self.ir.push_inst(self.cur_bb, mask_ty, Op::VOr(va, vb))
            }
            LoweredColMask::Not(sub) => {
                let vs = self.eval_col_mask_simd(sub, idx_v, lanes);
                self.ir.push_inst(self.cur_bb, mask_ty, Op::VNot(vs))
            }
        }
    }

    fn eval_col_mask_scalar(&mut self, plan: &LoweredColMask, idx_v: ValueId) -> ValueId {
        match plan {
            LoweredColMask::CmpScalar {
                col_ptr,
                col_ty,
                esz_v,
                op,
                rhs_val,
                ..
            } => {
                let off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(idx_v, *esz_v));
                let ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(*col_ptr, off));
                self.emit_col_scalar_cmp(ptr, *rhs_val, *col_ty, *op, false)
            }
            LoweredColMask::CmpCols {
                lhs_ptr,
                rhs_ptr,
                col_ty,
                esz_v,
                op,
            } => {
                let off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(idx_v, *esz_v));
                let lp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(*lhs_ptr, off));
                let rp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(*rhs_ptr, off));
                self.emit_col_scalar_cmp(lp, rp, *col_ty, *op, true)
            }
            LoweredColMask::And(a, b) => {
                let va = self.eval_col_mask_scalar(a, idx_v);
                let vb = self.eval_col_mask_scalar(b, idx_v);
                self.ir.push_inst(self.cur_bb, IrType::I8, Op::And(va, vb))
            }
            LoweredColMask::Or(a, b) => {
                let va = self.eval_col_mask_scalar(a, idx_v);
                let vb = self.eval_col_mask_scalar(b, idx_v);
                self.ir.push_inst(self.cur_bb, IrType::I8, Op::Or(va, vb))
            }
            LoweredColMask::Not(sub) => {
                let vs = self.eval_col_mask_scalar(sub, idx_v);
                let one = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
                self.ir.push_inst(self.cur_bb, IrType::I8, Op::Xor(vs, one))
            }
        }
    }

    fn emit_col_scalar_cmp(
        &mut self,
        lhs_ptr: ValueId,
        rhs: ValueId,
        col_ty: TypeId,
        op: BinOp,
        rhs_is_ptr: bool,
    ) -> ValueId {
        if col_ty == TypeId::STR || matches!(self.tmeta(col_ty).kind, TypeKind::String) {
            let a_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: lhs_ptr, offset: 0 });
            let a_len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: lhs_ptr, offset: 8 });
            let b_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: rhs, offset: 0 });
            let b_len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: rhs, offset: 8 });
            let cargs = self.ir.push_args(&[a_ptr, a_len, b_ptr, b_len]);
            let cmp = self.ir.push_inst(
                self.cur_bb,
                IrType::I32,
                Op::CallRuntime { func: RuntimeFn::StrCmp, args: cargs },
            );
            let z32 = self.ir.push_inst(self.cur_bb, IrType::I32, Op::ConstInt(0));
            let cc = match op {
                BinOp::Eq => ICmpCond::Eq,
                BinOp::Ne => ICmpCond::Ne,
                BinOp::Lt => ICmpCond::Slt,
                BinOp::Le => ICmpCond::Sle,
                BinOp::Gt => ICmpCond::Sgt,
                BinOp::Ge => ICmpCond::Sge,
                _ => ICmpCond::Eq,
            };
            return self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(cc, cmp, z32));
        }
        let sty = self.scalar_ty(col_ty);
        let lv = self.ir.push_inst(self.cur_bb, sty, Op::Load { ptr: lhs_ptr, offset: 0 });
        let rv = if rhs_is_ptr {
            self.ir.push_inst(self.cur_bb, sty, Op::Load { ptr: rhs, offset: 0 })
        } else {
            rhs
        };
        if col_ty.is_float() {
            let fcc = match op {
                BinOp::Eq => FCmpCond::Eq,
                BinOp::Ne => FCmpCond::Ne,
                BinOp::Lt => FCmpCond::Lt,
                BinOp::Le => FCmpCond::Le,
                BinOp::Gt => FCmpCond::Gt,
                BinOp::Ge => FCmpCond::Ge,
                _ => FCmpCond::Eq,
            };
            self.ir.push_inst(self.cur_bb, IrType::I8, Op::FCmp(fcc, lv, rv))
        } else {
            let icc = self.col_mask_icmp_cond(op, col_ty);
            self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(icc, lv, rv))
        }
    }

    /// Emits a SIMD fast-skip loop over `0..cnt64` in chunks of `lanes`.
    /// When `red_op` yields a value `!= cmp_const`, branches to `trigger_bb` (or falls through to
    /// the returned scalar tail start index when `trigger_bb` is `None`).
    fn emit_col_mask_simd_skip(
        &mut self,
        plan: &LoweredColMask,
        zero: ValueId,
        cnt64: ValueId,
        lanes: u32,
        red_op: VReduceOp,
        cmp_const: i64,
        trigger_bb: Option<BlockId>,
    ) -> ValueId {
        let lv = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(lanes as i64));
        let red_ty = self.col_mask_reduce_scalar_ty(lanes);
        let cmp_val = self.ir.push_inst(self.cur_bb, red_ty, Op::ConstInt(cmp_const));
        let hdr = self.ir.create_block(&[IrType::I64]);
        let body = self.ir.create_block(&[]);
        let exit_bb = self.ir.create_block(&[]);
        let ia = self.ir.push_args(&[zero]);
        self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ia });

        self.cur_bb = hdr;
        self.ir.begin_block(hdr);
        let ci = self.ir.block_param(hdr, 0);
        let end_i = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(ci, lv));
        let ok = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ule, end_i, cnt64));
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: ok,
                then_bb: body,
                then_args: ArgRange::EMPTY,
                else_bb: exit_bb,
                else_args: ArgRange::EMPTY,
            },
        );

        self.cur_bb = body;
        self.ir.begin_block(body);
        let vm = self.eval_col_mask_simd(plan, ci, lanes);
        let rv = self.ir.push_inst(
            self.cur_bb,
            red_ty,
            Op::VReduce { op: red_op, val: vm, unsigned: true },
        );
        let triggered = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ne, rv, cmp_val));
        let ba = self.ir.push_args(&[end_i]);
        self.ir.set_term(
            self.cur_bb,
            Term::BrIf {
                cond: triggered,
                then_bb: trigger_bb.unwrap_or(exit_bb),
                then_args: ArgRange::EMPTY,
                else_bb: hdr,
                else_args: ba,
            },
        );

        self.cur_bb = exit_bb;
        self.ir.begin_block(exit_bb);
        ci
    }

    fn lower_col_mask_method(
        &mut self,
        mask_expr: ExprId,
        is_view: bool,
        op: ColMaskOp,
        ret_ty: TypeId,
    ) -> ValueId {
        let Some(root_expr) = self.find_col_mask_root(mask_expr) else {
            return ValueId::NONE;
        };
        let root_ptr = self.lower_expr(root_expr);
        let cnt32 = self.ir.push_inst(
            self.cur_bb,
            IrType::I32,
            Op::Load { ptr: root_ptr, offset: 0 },
        );
        let cnt64 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(cnt32));
        let mut plan = self.prepare_col_mask(mask_expr, root_ptr, is_view);
        let simd_lanes = self.col_mask_uniform_simd_lanes(&plan);
        let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
        let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));

        match op {
            ColMaskOp::Count => {
                // SIMD fast-path for 32-bit and 64-bit lanes (no overflow possible up to u32::MAX rows).
                let (start_i, start_acc) = if let Some(lanes @ (2 | 4)) = simd_lanes {
                    self.hoist_col_mask_simd_splats(&mut plan);
                    let vty = if lanes == 4 {
                        IrType::V128(V128Lane::I32x4)
                    } else {
                        IrType::V128(V128Lane::I64x2)
                    };
                    let sc_ty = if lanes == 4 { IrType::I32 } else { IrType::I64 };
                    let z_sc = self.ir.push_inst(self.cur_bb, sc_ty, Op::ConstInt(0));
                    let z_vec = self.ir.push_inst(self.cur_bb, vty, Op::VSplat(z_sc));
                    let lv = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(lanes as i64));
                    let hdr = self.ir.create_block(&[IrType::I64, vty]);
                    let body = self.ir.create_block(&[]);
                    let exit = self.ir.create_block(&[]);
                    let ia = self.ir.push_args(&[zero, z_vec]);
                    self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ia });

                    self.cur_bb = hdr;
                    self.ir.begin_block(hdr);
                    let ci = self.ir.block_param(hdr, 0);
                    let vacc = self.ir.block_param(hdr, 1);
                    let end_i = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(ci, lv));
                    let ok = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ule, end_i, cnt64));
                    self.ir.set_term(
                        self.cur_bb,
                        Term::BrIf {
                            cond: ok,
                            then_bb: body,
                            then_args: ArgRange::EMPTY,
                            else_bb: exit,
                            else_args: ArgRange::EMPTY,
                        },
                    );

                    self.cur_bb = body;
                    self.ir.begin_block(body);
                    let vm = self.eval_col_mask_simd(&plan, ci, lanes);
                    // True lanes are -1 (all 1s); subtracting adds +1 per matching lane.
                    let nacc = self.ir.push_inst(self.cur_bb, vty, Op::VSub(vacc, vm));
                    let ba = self.ir.push_args(&[end_i, nacc]);
                    self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ba });

                    self.cur_bb = exit;
                    self.ir.begin_block(exit);
                    let sum_sc = self.ir.push_inst(
                        self.cur_bb,
                        sc_ty,
                        Op::VReduce { op: VReduceOp::Sum, val: vacc, unsigned: true },
                    );
                    let sum64 = if lanes == 4 {
                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(sum_sc))
                    } else {
                        sum_sc
                    };
                    (ci, sum64)
                } else {
                    (zero, zero)
                };

                let hdr = self.ir.create_block(&[IrType::I64, IrType::I64]);
                let body = self.ir.create_block(&[]);
                let done = self.ir.create_block(&[]);
                let ia = self.ir.push_args(&[start_i, start_acc]);
                self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ia });

                self.cur_bb = hdr;
                self.ir.begin_block(hdr);
                let ci = self.ir.block_param(hdr, 0);
                let acc = self.ir.block_param(hdr, 1);
                let ok = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, ci, cnt64));
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: ok,
                        then_bb: body,
                        then_args: ArgRange::EMPTY,
                        else_bb: done,
                        else_args: ArgRange::EMPTY,
                    },
                );

                self.cur_bb = body;
                self.ir.begin_block(body);
                let m = self.eval_col_mask_scalar(&plan, ci);
                let inc = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(m));
                let nacc = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(acc, inc));
                let ni = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(ci, one));
                let ba = self.ir.push_args(&[ni, nacc]);
                self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ba });

                self.cur_bb = done;
                self.ir.begin_block(done);
                acc
            }
            ColMaskOp::Any | ColMaskOp::All => {
                let is_any = matches!(op, ColMaskOp::Any);
                let done = self.ir.create_block(&[IrType::I8]);
                let short_bb = self.ir.create_block(&[]);
                let end_bb = self.ir.create_block(&[]);

                let start_i = if let Some(lanes) = simd_lanes {
                    self.hoist_col_mask_simd_splats(&mut plan);
                    self.emit_col_mask_simd_skip(
                        &plan,
                        zero,
                        cnt64,
                        lanes,
                        if is_any { VReduceOp::BitOr } else { VReduceOp::BitAnd },
                        if is_any { 0 } else { -1 },
                        Some(short_bb),
                    )
                } else {
                    zero
                };

                let hdr = self.ir.create_block(&[IrType::I64]);
                let body = self.ir.create_block(&[]);
                let step = self.ir.create_block(&[]);
                let ia = self.ir.push_args(&[start_i]);
                self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ia });

                self.cur_bb = hdr;
                self.ir.begin_block(hdr);
                let ci = self.ir.block_param(hdr, 0);
                let ok = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, ci, cnt64));
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: ok,
                        then_bb: body,
                        then_args: ArgRange::EMPTY,
                        else_bb: end_bb,
                        else_args: ArgRange::EMPTY,
                    },
                );

                self.cur_bb = body;
                self.ir.begin_block(body);
                let m = self.eval_col_mask_scalar(&plan, ci);
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: m,
                        then_bb: if is_any { short_bb } else { step },
                        then_args: ArgRange::EMPTY,
                        else_bb: if is_any { step } else { short_bb },
                        else_args: ArgRange::EMPTY,
                    },
                );

                self.cur_bb = step;
                self.ir.begin_block(step);
                let ni = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(ci, one));
                let ba = self.ir.push_args(&[ni]);
                self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ba });

                self.cur_bb = short_bb;
                self.ir.begin_block(short_bb);
                let sv = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(if is_any { 1 } else { 0 }));
                let sa = self.ir.push_args(&[sv]);
                self.ir.set_term(self.cur_bb, Term::Br { target: done, args: sa });

                self.cur_bb = end_bb;
                self.ir.begin_block(end_bb);
                let ev = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(if is_any { 0 } else { 1 }));
                let ea = self.ir.push_args(&[ev]);
                self.ir.set_term(self.cur_bb, Term::Br { target: done, args: ea });

                self.cur_bb = done;
                self.ir.begin_block(done);
                self.ir.block_param(done, 0)
            }
            ColMaskOp::First => {
                let om = self.tmeta(ret_ty).clone();
                let slot = self.ir.new_slot(om.size.max(1), om.align);
                let opt_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                let p_off = align_up(1, om.align) as i32;

                let start_i = if let Some(lanes) = simd_lanes {
                    self.hoist_col_mask_simd_splats(&mut plan);
                    self.emit_col_mask_simd_skip(
                        &plan,
                        zero,
                        cnt64,
                        lanes,
                        VReduceOp::BitOr,
                        0,
                        None,
                    )
                } else {
                    zero
                };

                let hdr = self.ir.create_block(&[IrType::I64]);
                let body = self.ir.create_block(&[]);
                let step = self.ir.create_block(&[]);
                let found = self.ir.create_block(&[IrType::I64]);
                let not_found = self.ir.create_block(&[]);
                let done = self.ir.create_block(&[]);
                let ia = self.ir.push_args(&[start_i]);
                self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ia });

                self.cur_bb = hdr;
                self.ir.begin_block(hdr);
                let ci = self.ir.block_param(hdr, 0);
                let ok = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, ci, cnt64));
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: ok,
                        then_bb: body,
                        then_args: ArgRange::EMPTY,
                        else_bb: not_found,
                        else_args: ArgRange::EMPTY,
                    },
                );

                self.cur_bb = body;
                self.ir.begin_block(body);
                let m = self.eval_col_mask_scalar(&plan, ci);
                let fa = self.ir.push_args(&[ci]);
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: m,
                        then_bb: found,
                        then_args: fa,
                        else_bb: step,
                        else_args: ArgRange::EMPTY,
                    },
                );

                self.cur_bb = step;
                self.ir.begin_block(step);
                let ni = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(ci, one));
                let ba = self.ir.push_args(&[ni]);
                self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ba });

                self.cur_bb = found;
                self.ir.begin_block(found);
                let fidx = self.ir.block_param(found, 0);
                let t1 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(1));
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: opt_ptr, offset: 0, val: t1 });
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: opt_ptr, offset: p_off, val: fidx });
                self.ir.set_term(self.cur_bb, Term::Br { target: done, args: ArgRange::EMPTY });

                self.cur_bb = not_found;
                self.ir.begin_block(not_found);
                let t0 = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: opt_ptr, offset: 0, val: t0 });
                self.ir.set_term(self.cur_bb, Term::Br { target: done, args: ArgRange::EMPTY });

                self.cur_bb = done;
                self.ir.begin_block(done);
                opt_ptr
            }
            ColMaskOp::CollectIds => {
                let vslot = self.ir.new_slot(24, 8);
                let vp = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(vslot));
                let r0 = self.ir.push_args(&[vp]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime { func: RuntimeFn::VecNew, args: r0 },
                );
                let elem_slot = self.ir.new_slot(8, 8);
                let ep = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(elem_slot));
                let esz8 = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(8));

                let hdr = self.ir.create_block(&[IrType::I64]);
                let body = self.ir.create_block(&[]);
                let push_bb = self.ir.create_block(&[]);
                let fast_push_bb = self.ir.create_block(&[]);
                let slow_push_bb = self.ir.create_block(&[]);
                let step = self.ir.create_block(&[]);
                let done = self.ir.create_block(&[]);
                let ia = self.ir.push_args(&[zero]);
                self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ia });

                self.cur_bb = hdr;
                self.ir.begin_block(hdr);
                let ci = self.ir.block_param(hdr, 0);
                let ok = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, ci, cnt64));
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: ok,
                        then_bb: body,
                        then_args: ArgRange::EMPTY,
                        else_bb: done,
                        else_args: ArgRange::EMPTY,
                    },
                );

                self.cur_bb = body;
                self.ir.begin_block(body);
                let m = self.eval_col_mask_scalar(&plan, ci);
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: m,
                        then_bb: push_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: step,
                        else_args: ArgRange::EMPTY,
                    },
                );

                self.cur_bb = push_bb;
                self.ir.begin_block(push_bb);
                let cur_len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: vp, offset: 8 });
                let cur_cap = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Load { ptr: vp, offset: 16 });
                let has_cap = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ICmp(ICmpCond::Ult, cur_len, cur_cap));
                self.ir.set_term(
                    self.cur_bb,
                    Term::BrIf {
                        cond: has_cap,
                        then_bb: fast_push_bb,
                        then_args: ArgRange::EMPTY,
                        else_bb: slow_push_bb,
                        else_args: ArgRange::EMPTY,
                    },
                );

                self.cur_bb = fast_push_bb;
                self.ir.begin_block(fast_push_bb);
                let data_p = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Load { ptr: vp, offset: 0 });
                let byte_off = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Mul(cur_len, esz8));
                let dst_p = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::Add(data_p, byte_off));
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: dst_p, offset: 0, val: ci });
                let new_len = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(cur_len, one));
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: vp, offset: 8, val: new_len });
                self.ir.set_term(self.cur_bb, Term::Br { target: step, args: ArgRange::EMPTY });

                self.cur_bb = slow_push_bb;
                self.ir.begin_block(slow_push_bb);
                self.ir.push_inst(self.cur_bb, IrType::Void, Op::Store { ptr: ep, offset: 0, val: ci });
                let pargs = self.ir.push_args(&[vp, esz8, ep]);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::CallRuntime { func: RuntimeFn::VecPush, args: pargs },
                );
                self.ir.set_term(self.cur_bb, Term::Br { target: step, args: ArgRange::EMPTY });

                self.cur_bb = step;
                self.ir.begin_block(step);
                let ni = self.ir.push_inst(self.cur_bb, IrType::I64, Op::Add(ci, one));
                let ba = self.ir.push_args(&[ni]);
                self.ir.set_term(self.cur_bb, Term::Br { target: hdr, args: ba });

                self.cur_bb = done;
                self.ir.begin_block(done);
                vp
            }
        }
    }

    fn lower_short_circuit(&mut self, is_and: bool, lhs: ExprId, rhs: ExprId) -> ValueId {
        let lv = self.lower_expr(lhs);
        let mut rhs_bound = Vec::new();
        if is_and {
            self.collect_expr_is_locals(rhs, &mut rhs_bound);
            for &lid in &rhs_bound {
                self.ensure_drop_flag_zero(lid);
            }
        }
        let rhs_bb = self.ir.create_block(&[]);
        let mut join_tys = Vec::with_capacity(1 + rhs_bound.len());
        join_tys.push(IrType::I8);
        for &lid in &rhs_bound {
            join_tys.push(self.scalar_ty(self.typed.locals[lid.0 as usize].ty));
        }
        let join_bb = self.ir.create_block(&join_tys);
        let mut short_vals = Vec::with_capacity(1 + rhs_bound.len());
        short_vals.push(self.ir.push_inst(
            self.cur_bb,
            IrType::I8,
            Op::ConstInt(if is_and { 0 } else { 1 }),
        ));
        for &jt in &join_tys[1..] {
            short_vals.push(self.zero_val_for_ir_ty(jt));
        }
        let short_args = self.ir.push_args(&short_vals);
        if is_and {
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: lv,
                    then_bb: rhs_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb: join_bb,
                    else_args: short_args,
                },
            );
        } else {
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: lv,
                    then_bb: join_bb,
                    then_args: short_args,
                    else_bb: rhs_bb,
                    else_args: ArgRange::EMPTY,
                },
            );
        }
        self.cur_bb = rhs_bb;
        self.terminated = false;
        self.ir.begin_block(rhs_bb);
        let rhs_cleanup = self.cleanups.len();
        let rv = self.lower_expr(rhs);
        if !is_and && self.cleanups.len() > rhs_cleanup {
            self.emit_cleanups_to(rhs_cleanup);
            self.cleanups.truncate(rhs_cleanup);
        }
        let mut r_vals = Vec::with_capacity(1 + rhs_bound.len());
        r_vals.push(rv);
        for &lid in &rhs_bound {
            r_vals.push(self.local_vals[lid.0 as usize]);
        }
        let r_args = self.ir.push_args(&r_vals);
        self.ir.set_term(
            self.cur_bb,
            Term::Br {
                target: join_bb,
                args: r_args,
            },
        );

        self.cur_bb = join_bb;
        self.terminated = false;
        self.ir.begin_block(join_bb);
        for (i, &lid) in rhs_bound.iter().enumerate() {
            self.local_vals[lid.0 as usize] = self.ir.block_param(join_bb, 1 + i);
        }
        self.ir.block_param(join_bb, 0)
    }

    fn lower_if(
        &mut self,
        cond: ExprId,
        then_stmts: IdRange,
        else_stmts: IdRange,
        result_ty: TypeId,
    ) -> ValueId {
        let cond_cleanup_depth = self.cleanups.len();
        let cv = self.lower_expr(cond);
        let save_mark = self.saved_locals_stack.len();
        self.saved_locals_stack.extend_from_slice(self.local_vals);
        let n_locals = self.local_vals.len();
        let yield_ir = self.scalar_ty(result_ty);
        let produces_val = yield_ir != IrType::Void;

        // `collect_assigned_locals_mask` recurses into nested `else if`, so one mask
        // covers the entire flattened `if / else if / ... / else` chain.
        let mut_mark = self.mutated_buf.len();
        let mut mask = 0u64;
        self.collect_assigned_locals_mask(then_stmts, &mut mask);
        self.collect_assigned_locals_mask(else_stmts, &mut mask);
        let mut_end = self.finalize_mutated_from_mask(mut_mark, mask, Some(save_mark));

        let tys_mark = self.tys_buf.len();
        for i in mut_mark..mut_end {
            let lid = self.mutated_buf[i];
            self.tys_buf
                .push(self.scalar_ty(self.typed.locals[lid.0 as usize].ty));
        }
        if produces_val {
            self.tys_buf.push(yield_ir);
        }

        let join_bb = self.ir.create_block(&self.tys_buf[tys_mark..]);
        self.tys_buf.truncate(tys_mark);

        let saved_live = if !self.cleanups.is_empty() {
            Some(self.local_live.clone())
        } else {
            None
        };
        let mut any_fell_through = false;
        let mut last_fell_live: Option<Vec<bool>> = None;

        let mut cur_cv = cv;
        let mut cur_then = then_stmts;
        let mut cur_else = else_stmts;

        loop {
            let then_bb = self.ir.create_block(&[]);
            let else_bb = self.ir.create_block(&[]);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: cur_cv,
                    then_bb,
                    then_args: ArgRange::EMPTY,
                    else_bb,
                    else_args: ArgRange::EMPTY,
                },
            );

            self.cur_bb = then_bb;
            self.terminated = false;
            self.ir.begin_block(then_bb);
            let then_val = self.lower_block(cur_then, false);
            if !self.terminated {
                any_fell_through = true;
                if saved_live.is_some() {
                    last_fell_live = Some(self.local_live.clone());
                }
                if self.cleanups.len() > cond_cleanup_depth {
                    self.emit_cleanups_to(cond_cleanup_depth);
                }
                let vm = self.vals_buf.len();
                for i in mut_mark..mut_end {
                    let lid = self.mutated_buf[i];
                    self.vals_buf.push(self.local_vals[lid.0 as usize]);
                }
                if produces_val {
                    let tv = then_val.unwrap();
                    let then_ty = self.block_tail_ty(cur_then).unwrap_or(result_ty);
                    let cv = self.coerce_expr_value(tv, then_ty, result_ty);
                    self.vals_buf.push(cv);
                }
                let r = self.ir.push_args(&self.vals_buf[vm..]);
                self.vals_buf.truncate(vm);
                self.ir.set_term(
                    self.cur_bb,
                    Term::Br {
                        target: join_bb,
                        args: r,
                    },
                );
            }

            self.local_vals
                .copy_from_slice(&self.saved_locals_stack[save_mark..save_mark + n_locals]);
            if let Some(ref live) = saved_live {
                self.local_live.copy_from_slice(live);
            }
            self.cur_bb = else_bb;
            self.terminated = false;
            self.ir.begin_block(else_bb);
            if self.cleanups.len() > cond_cleanup_depth {
                self.emit_cleanups_to(cond_cleanup_depth);
                self.cleanups.truncate(cond_cleanup_depth);
            }

            // Flatten `else { if cond2: ... else: ... }` directly onto the same `join_bb`
            // (eliminates cascading join ladders & redundant phi copies across sibling branches).
            let next_elif = if cur_else.len == 1 {
                let esid = self.ast.stmt_ids[cur_else.start as usize];
                if let StmtKind::Expr(eeid) = self.ast.stmt(esid).kind {
                    if let ExprKind::If {
                        cond: econd,
                        then_stmts: ethen,
                        else_stmts: eelse,
                        ..
                    } = self.ast.expr(eeid).kind
                    {
                        Some((econd, ethen, eelse))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((econd, ethen, eelse)) = next_elif {
                cur_cv = self.lower_expr(econd);
                cur_then = ethen;
                cur_else = eelse;
                continue;
            }
            break;
        }

        self.saved_locals_stack.truncate(save_mark);
        let else_val = if cur_else.len > 0 {
            self.lower_block(cur_else, false)
        } else {
            None
        };
        let else_fell_through = !self.terminated;
        if else_fell_through {
            any_fell_through = true;
            let vm = self.vals_buf.len();
            for i in mut_mark..mut_end {
                let lid = self.mutated_buf[i];
                self.vals_buf.push(self.local_vals[lid.0 as usize]);
            }
            if produces_val {
                let ev = else_val.unwrap();
                let else_ty = self.block_tail_ty(cur_else).unwrap_or(result_ty);
                let cv = self.coerce_expr_value(ev, else_ty, result_ty);
                self.vals_buf.push(cv);
            }
            let r = self.ir.push_args(&self.vals_buf[vm..]);
            self.vals_buf.truncate(vm);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: join_bb,
                    args: r,
                },
            );
        } else if let Some(live) = last_fell_live {
            self.local_live.copy_from_slice(&live);
        }

        self.cur_bb = join_bb;
        self.ir.begin_block(join_bb);
        if !any_fell_through {
            self.mutated_buf.truncate(mut_mark);
            self.ir.set_term(join_bb, Term::Unreachable);
            self.terminated = true;
            return ValueId::NONE;
        }
        self.terminated = false;
        let n_mut = mut_end - mut_mark;
        for (idx, i) in (mut_mark..mut_end).enumerate() {
            let lid = self.mutated_buf[i];
            self.local_vals[lid.0 as usize] = self.ir.block_param(join_bb, idx);
        }
        self.mutated_buf.truncate(mut_mark);
        if produces_val {
            self.ir.block_param(join_bb, n_mut)
        } else {
            ValueId::NONE
        }
    }

    fn block_tail_ty(&self, stmts: IdRange) -> Option<TypeId> {
        if stmts.len == 0 {
            return None;
        }
        let last_sid = self.ast.stmt_ids[(stmts.start + stmts.len - 1) as usize];
        match self.ast.stmt(last_sid).kind {
            StmtKind::Expr(e) => Some(self.typed.expr_types[e.0 as usize]),
            _ => None,
        }
    }

    fn coerce_expr_value(&mut self, v: ValueId, src_ty: TypeId, dst_ty: TypeId) -> ValueId {
        if let (TypeKind::Array { len, .. }, TypeKind::Slice { .. }) =
            (&self.tmeta(src_ty).kind, &self.tmeta(dst_ty).kind)
        {
            let len = *len;
            self.emit_array_to_slice(v, len)
        } else if matches!(self.tmeta(src_ty).kind, TypeKind::Vec(_))
            && matches!(self.tmeta(dst_ty).kind, TypeKind::Slice { .. })
        {
            self.emit_vec_to_slice(v)
        } else if (matches!(self.tmeta(src_ty).kind, TypeKind::Table(_))
            && matches!(self.tmeta(dst_ty).kind, TypeKind::View(_)))
            || (src_ty != dst_ty
                && matches!(self.tmeta(src_ty).kind, TypeKind::View(_))
                && matches!(self.tmeta(dst_ty).kind, TypeKind::View(_)))
        {
            let is_view_src = matches!(self.tmeta(src_ty).kind, TypeKind::View(_));
            let col_indices: Vec<usize> = match (&self.tmeta(src_ty).kind, &self.tmeta(dst_ty).kind)
            {
                (TypeKind::Table(tm), TypeKind::View(dst_vm)) => dst_vm
                    .columns
                    .iter()
                    .map(|vcol| tm.cols.iter().position(|c| c.path == vcol.path).unwrap_or(0))
                    .collect(),
                (TypeKind::View(src_vm), TypeKind::View(dst_vm)) => dst_vm
                    .columns
                    .iter()
                    .map(|dcol| {
                        src_vm
                            .columns
                            .iter()
                            .position(|c| c.path == dcol.path)
                            .unwrap_or(0)
                    })
                    .collect(),
                _ => unreachable!(),
            };
            let slot_sz = (8 + col_indices.len() * 8) as u32;
            let slot = self.ir.new_slot(slot_sz, 8);
            let vp = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
            let cnt = self
                .ir
                .push_inst(self.cur_bb, IrType::I32, Op::Load { ptr: v, offset: 0 });
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: vp,
                    offset: 0,
                    val: cnt,
                },
            );
            for (vi, ci) in col_indices.into_iter().enumerate() {
                let cp = self.emit_col_ptr(v, ci, is_view_src);
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: vp,
                        offset: 8 + (vi as i32) * 8,
                        val: cp,
                    },
                );
            }
            vp
        } else {
            self.coerce_value(v, dst_ty)
        }
    }

    fn emit_v128_const(&mut self, bytes: [u8; 16]) -> ValueId {
        let did = if let Some(ri) = self.rodata.iter().position(|b| b.as_slice() == bytes) {
            DataId(ri as u32)
        } else {
            let id = DataId(self.rodata.len() as u32);
            self.rodata.push(bytes.to_vec());
            id
        };
        let ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::DataAddr(did));
        self.ir.push_inst(
            self.cur_bb,
            IrType::V128(V128Lane::I8x16),
            Op::VLoad { ptr, offset: 0 },
        )
    }

    fn coerce_value(&mut self, v: ValueId, target_ty: TypeId) -> ValueId {
        if v == ValueId::NONE {
            return v;
        }
        let target_base = if (target_ty.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(target_ty)
        } else {
            target_ty
        };
        let src_ir = self.ir.val_ty(v);
        let dst_ir = self.scalar_ty(target_ty);
        if src_ir == dst_ir || dst_ir == IrType::Void {
            return v;
        }
        if src_ir.is_float() && dst_ir.is_float() {
            self.ir.push_inst(self.cur_bb, dst_ir, Op::FloatCast(v))
        } else if src_ir.is_int() && dst_ir.is_int() {
            if dst_ir.byte_size() > src_ir.byte_size() {
                if target_base.is_signed_int() {
                    self.ir.push_inst(self.cur_bb, dst_ir, Op::SExt(v))
                } else {
                    self.ir.push_inst(self.cur_bb, dst_ir, Op::ZExt(v))
                }
            } else {
                self.ir.push_inst(self.cur_bb, dst_ir, Op::Trunc(v))
            }
        } else {
            v
        }
    }

    fn cast_value_with_kind(
        &mut self,
        v: ValueId,
        src_ty: TypeId,
        dst_ty: TypeId,
        kind: CastKind,
    ) -> ValueId {
        if let (Some((s_lane, sn)), Some((d_lane, dn))) =
            (self.simd_shape(src_ty), self.simd_shape(dst_ty))
        {
            if sn == dn {
                let dmeta = self.tmeta(dst_ty);
                let (dsz, dal) = (dmeta.size, dmeta.align);
                let s_esz = self.tmeta(s_lane).size as i32;
                let d_esz = self.tmeta(d_lane).size as i32;
                let s_ir = lower_scalar_type(self.index, s_lane);
                let slot = self.ir.new_slot(dsz.max(1), dal.max(1));
                let dst = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                for i in 0..sn as i32 {
                    let lv = self.ir.push_inst(
                        self.cur_bb,
                        s_ir,
                        Op::Load {
                            ptr: v,
                            offset: i * s_esz,
                        },
                    );
                    let cv = self.cast_value_with_kind(lv, s_lane, d_lane, kind);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: dst,
                            offset: i * d_esz,
                            val: cv,
                        },
                    );
                }
                return dst;
            }
        }
        if kind == CastKind::Sat {
            let s_base = self.index.peel_distinct(src_ty);
            let d_base = self.index.peel_distinct(dst_ty);
            if let Some((_, d_unsigned, d_min, d_max)) = Self::int_type_bounds(d_base) {
                if s_base.is_int() {
                    let s_unsigned = s_base.is_unsigned_int();
                    let s_bits = self.tmeta(s_base).size * 8;
                    let d_bits = self.tmeta(d_base).size * 8;
                    let v64 = if s_bits == 64 {
                        v
                    } else if s_unsigned {
                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::ZExt(v))
                    } else {
                        self.ir.push_inst(self.cur_bb, IrType::I64, Op::SExt(v))
                    };
                    let mut clamped = v64;
                    if !s_unsigned && d_unsigned {
                        let z = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                        let neg = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Slt, clamped, z),
                        );
                        clamped = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Select { cond: neg, a: z, b: clamped },
                        );
                        if d_bits < 64 {
                            let hi = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(d_max));
                            let over = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I8,
                                Op::ICmp(ICmpCond::Sgt, clamped, hi),
                            );
                            clamped = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I64,
                                Op::Select { cond: over, a: hi, b: clamped },
                            );
                        }
                    } else if s_unsigned {
                        if d_bits < 64 || !d_unsigned {
                            let hi = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(d_max));
                            let over = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I8,
                                Op::ICmp(ICmpCond::Ugt, clamped, hi),
                            );
                            clamped = self.ir.push_inst(
                                self.cur_bb,
                                IrType::I64,
                                Op::Select { cond: over, a: hi, b: clamped },
                            );
                        }
                    } else if d_bits < 64 {
                        let lo = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(d_min));
                        let hi = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(d_max));
                        let under = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Slt, clamped, lo),
                        );
                        clamped = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Select { cond: under, a: lo, b: clamped },
                        );
                        let over = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I8,
                            Op::ICmp(ICmpCond::Sgt, clamped, hi),
                        );
                        clamped = self.ir.push_inst(
                            self.cur_bb,
                            IrType::I64,
                            Op::Select { cond: over, a: hi, b: clamped },
                        );
                    }
                    let d_ir = lower_scalar_type(self.index, d_base);
                    return if d_ir == IrType::I64 {
                        clamped
                    } else {
                        self.ir.push_inst(self.cur_bb, d_ir, Op::Trunc(clamped))
                    };
                } else if s_base.is_float() {
                    let s_ir = lower_scalar_type(self.index, s_base);
                    let (lo_bits, hi_bits) = if s_base == TypeId::F32 {
                        ((d_min as f32).to_bits() as u64, (d_max as f32).to_bits() as u64)
                    } else {
                        ((d_min as f64).to_bits(), (d_max as f64).to_bits())
                    };
                    let lo_f = self.ir.push_inst(self.cur_bb, s_ir, Op::ConstFloat(lo_bits));
                    let hi_f = self.ir.push_inst(self.cur_bb, s_ir, Op::ConstFloat(hi_bits));
                    let c1 = self.emit_poly_max(v, lo_f, s_base, s_ir);
                    let c2 = self.emit_poly_min(c1, hi_f, s_base, s_ir);
                    return self.cast_value(c2, s_base, dst_ty);
                }
            }
        }
        self.cast_value(v, src_ty, dst_ty)
    }

    fn cast_value(&mut self, v: ValueId, src_ty: TypeId, dst_ty: TypeId) -> ValueId {
        let src_base = if (src_ty.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(src_ty)
        } else {
            src_ty
        };
        let dst_base = if (dst_ty.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(dst_ty)
        } else {
            dst_ty
        };
        let src_ir = self.ir.val_ty(v);
        let dst_ir = self.scalar_ty(dst_ty);
        if src_ir == dst_ir {
            return v;
        }
        match (src_ir.is_float(), dst_ir.is_float()) {
            (true, true) => self.ir.push_inst(self.cur_bb, dst_ir, Op::FloatCast(v)),
            (false, true) => self.ir.push_inst(
                self.cur_bb,
                dst_ir,
                Op::IntToFloat {
                    src: v,
                    signed: src_base.is_signed_int(),
                },
            ),
            (true, false) => self.ir.push_inst(
                self.cur_bb,
                dst_ir,
                Op::FloatToInt {
                    src: v,
                    signed: dst_base.is_signed_int(),
                },
            ),
            (false, false) => {
                if dst_ir.byte_size() > src_ir.byte_size() {
                    if src_base.is_signed_int() {
                        self.ir.push_inst(self.cur_bb, dst_ir, Op::SExt(v))
                    } else {
                        self.ir.push_inst(self.cur_bb, dst_ir, Op::ZExt(v))
                    }
                } else {
                    self.ir.push_inst(self.cur_bb, dst_ir, Op::Trunc(v))
                }
            }
        }
    }

    /// Collects locals assigned inside `stmts` into `self.mutated_buf` and returns
    /// `true` if `stmts` contains a `break` or `continue` targeting the enclosing loop.
    fn collect_assigned_locals_mask(&mut self, stmts: IdRange, mask: &mut u64) -> bool {
        let start = stmts.start as usize;
        let len = stmts.len as usize;
        let mut has_bc = false;
        for i in 0..len {
            let sid = self.ast.stmt_ids[start + i];
            match &self.ast.stmt(sid).kind {
                StmtKind::Break | StmtKind::Continue => {
                    has_bc = true;
                }
                StmtKind::VarDecl { init, .. } => {
                    let e = *init;
                    has_bc |= self.collect_expr_assigned_locals_mask(e, mask);
                }
                StmtKind::Assign { value, .. } => {
                    if let Some(lid) = self.typed.stmt_locals[sid.0 as usize] {
                        if lid.0 < 64 {
                            *mask |= 1u64 << lid.0;
                        } else {
                            self.mutated_buf.push(lid);
                        }
                    }
                    let v = *value;
                    has_bc |= self.collect_expr_assigned_locals_mask(v, mask);
                }
                StmtKind::MultiAssign { targets, values } => {
                    for &mlid in &self.typed.multi_target_locals[targets.as_usize()] {
                        if let Some(lid) = mlid {
                            if lid.0 < 64 {
                                *mask |= 1u64 << lid.0;
                            } else {
                                self.mutated_buf.push(lid);
                            }
                        }
                    }
                    let v_start = values.start as usize;
                    let v_len = values.len as usize;
                    for vi in 0..v_len {
                        let ve = self.ast.expr_ids[v_start + vi];
                        has_bc |= self.collect_expr_assigned_locals_mask(ve, mask);
                    }
                }
                StmtKind::StructDestruct { targets, value, .. } => {
                    for &slid in &self.typed.struct_target_locals[targets.as_usize()] {
                        if let Some((lid, _)) = slid {
                            if lid.0 < 64 {
                                *mask |= 1u64 << lid.0;
                            } else {
                                self.mutated_buf.push(lid);
                            }
                        }
                    }
                    let v = *value;
                    has_bc |= self.collect_expr_assigned_locals_mask(v, mask);
                }
                StmtKind::LoopInfinite { body }
                | StmtKind::LoopCond { body, .. }
                | StmtKind::LoopFor { body, .. } => {
                    let b = *body;
                    let _ = self.collect_assigned_locals_mask(b, mask);
                }
                StmtKind::With {
                    is_mut,
                    expr,
                    alias,
                    body,
                } => {
                    let b = *body;
                    if *is_mut && alias.is_some() {
                        if let Some(orig_lid) = self.typed.expr_locals[expr.0 as usize] {
                            if orig_lid.0 < 64 {
                                *mask |= 1u64 << orig_lid.0;
                            } else {
                                self.mutated_buf.push(orig_lid);
                            }
                        }
                    }
                    has_bc |= self.collect_assigned_locals_mask(b, mask);
                }
                StmtKind::Unsafe { body } | StmtKind::Profile { body, .. } => {
                    let b = *body;
                    has_bc |= self.collect_assigned_locals_mask(b, mask);
                }
                StmtKind::Expr(e) => {
                    let e = *e;
                    has_bc |= self.collect_expr_assigned_locals_mask(e, mask);
                }
                StmtKind::Return(vals) => {
                    let v_start = vals.start as usize;
                    let v_len = vals.len as usize;
                    for vi in 0..v_len {
                        let ve = self.ast.expr_ids[v_start + vi];
                        has_bc |= self.collect_expr_assigned_locals_mask(ve, mask);
                    }
                }
                _ => {}
            }
        }
        has_bc
    }

    fn collect_expr_assigned_locals_mask(&mut self, eid: ExprId, mask: &mut u64) -> bool {
        let mut has_bc = false;
        if let ResolvedCall::CursorAdvance { recv, .. } = self.typed.call_targets[eid.0 as usize]
            && let Some(lid) = self.typed.expr_locals[recv.0 as usize]
        {
            if lid.0 < 64 {
                *mask |= 1u64 << lid.0;
            } else {
                self.mutated_buf.push(lid);
            }
        }
        match self.ast.expr(eid).kind {
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                ..
            } => {
                has_bc |= self.collect_expr_assigned_locals_mask(cond, mask);
                has_bc |= self.collect_assigned_locals_mask(then_stmts, mask);
                has_bc |= self.collect_assigned_locals_mask(else_stmts, mask);
            }
            ExprKind::Match { scrutinee, arms } => {
                has_bc |= self.collect_expr_assigned_locals_mask(scrutinee, mask);
                let a_start = arms.start as usize;
                let a_len = arms.len as usize;
                for ai in 0..a_len {
                    let body = self.ast.match_arms[a_start + ai].body;
                    has_bc |= self.collect_assigned_locals_mask(body, mask);
                }
            }
            ExprKind::With {
                is_mut,
                expr,
                alias,
                body,
            } => {
                if is_mut && alias.is_some() {
                    if let Some(orig_lid) = self.typed.expr_locals[expr.0 as usize] {
                        if orig_lid.0 < 64 {
                            *mask |= 1u64 << orig_lid.0;
                        } else {
                            self.mutated_buf.push(orig_lid);
                        }
                    }
                }
                has_bc |= self.collect_expr_assigned_locals_mask(expr, mask);
                has_bc |= self.collect_assigned_locals_mask(body, mask);
            }
            ExprKind::Unsafe { body } => {
                has_bc |= self.collect_assigned_locals_mask(body, mask);
            }
            ExprKind::CoalesceBlock(lhs, body) => {
                has_bc |= self.collect_expr_assigned_locals_mask(lhs, mask);
                has_bc |= self.collect_assigned_locals_mask(body, mask);
            }
            ExprKind::Paren(inner) => {
                has_bc |= self.collect_expr_assigned_locals_mask(inner, mask);
            }
            _ => {}
        }
        has_bc
    }

    #[inline]
    fn finalize_mutated_from_mask(
        &mut self,
        mut_mark: usize,
        mut mask: u64,
        saved_mark: Option<usize>,
    ) -> usize {
        if self.mutated_buf.len() == mut_mark {
            // Fast path: all mutated locals have `lid.0 < 64` (zero sorting, zero dedup!).
            while mask != 0 {
                let tz = mask.trailing_zeros();
                mask &= mask - 1;
                let live = match saved_mark {
                    Some(sm) => self.saved_locals_stack[sm + tz as usize],
                    None => self.local_vals[tz as usize],
                };
                if live != ValueId::NONE {
                    self.mutated_buf.push(LocalId(tz));
                }
            }
            return self.mutated_buf.len();
        }
        // Slow path: function has >= 64 locals and some >= 64 were mutated.
        while mask != 0 {
            let tz = mask.trailing_zeros();
            mask &= mask - 1;
            self.mutated_buf.push(LocalId(tz));
        }
        self.mutated_buf[mut_mark..].sort_unstable_by_key(|l| l.0);
        let mut write = mut_mark;
        for read in mut_mark..self.mutated_buf.len() {
            let l = self.mutated_buf[read];
            let live = match saved_mark {
                Some(sm) => self.saved_locals_stack[sm + l.0 as usize],
                None => self.local_vals[l.0 as usize],
            };
            if live == ValueId::NONE {
                continue;
            }
            if write > mut_mark && self.mutated_buf[write - 1] == l {
                continue;
            }
            self.mutated_buf[write] = l;
            write += 1;
        }
        self.mutated_buf.truncate(write);
        self.mutated_buf.len()
    }

    // -----------------------------------------------------------------------
    // Multi-Threaded Concurrency Outlining (`spec/08`: spawn, parallel:, par loop)
    // -----------------------------------------------------------------------

    fn spawn_outlined_ir(
        &mut self,
        param_tys: &[IrType],
        ret_tys: &[IrType],
        build: impl FnOnce(&mut Lowerer<'_, I>, BlockId),
    ) -> u32 {
        let thunk_fid = self.extra_fn_base + self.extra_funcs.len() as u32;
        // Reserve slot immediately so nested outlining inside `build` receives distinct fn IDs.
        let slot_idx = self.extra_funcs.len();
        self.extra_funcs.push(IrFunc::new());

        let mut sub_ir = IrFunc::new();
        sub_ir.fn_id = thunk_fid;
        sub_ir.param_types.extend_from_slice(param_tys);
        sub_ir.ret_types.extend_from_slice(ret_tys);
        let entry_bb = sub_ir.create_block(param_tys);
        sub_ir.begin_block(entry_bb);

        let mut sub_scratch = LowerScratch::new();
        sub_scratch
            .local_vals
            .resize(self.typed.locals.len(), ValueId::NONE);
        sub_scratch.local_live.resize(self.typed.locals.len(), true);
        sub_scratch
            .drop_flag_slots
            .resize(self.typed.locals.len(), None);

        {
            let mut sub = Lowerer {
                full_src: self.full_src,
                index: self.index,
                interner: self.interner,
                ast: self.ast,
                typed: self.typed,
                rodata: self.rodata,
                ir: &mut sub_ir,
                cur_bb: entry_bb,
                terminated: false,
                sret_ptr: None,
                pending_dest: None,
                last_scope_exit_val: ValueId::NONE,
                local_vals: &mut sub_scratch.local_vals,
                cursor_rems: &mut sub_scratch.cursor_rems,
                local_live: &mut sub_scratch.local_live,
                drop_flag_slots: &mut sub_scratch.drop_flag_slots,
                cleanups: &mut sub_scratch.cleanups,
                loop_stack: &mut sub_scratch.loop_stack,
                saved_locals_stack: &mut sub_scratch.saved_locals_stack,
                mutated_buf: &mut sub_scratch.mutated_buf,
                tys_buf: &mut sub_scratch.tys_buf,
                vals_buf: &mut sub_scratch.vals_buf,
                enable_profiling: self.enable_profiling,
                check_overflow: self.check_overflow,
                extra_fn_base: self.extra_fn_base,
                extra_funcs: self.extra_funcs,
                enable_outlining: self.enable_outlining,
                trap_bb: None,
                fields_of_targets: Vec::new(),
                in_validated_simd_tail: false,
                enable_avx2: self.enable_avx2,
                target_arch: self.target_arch,
                avx2_body: false,
            };
            build(&mut sub, entry_bb);
            if !sub.terminated {
                sub.emit_cleanups_to(0);
                sub.ir.set_term(sub.cur_bb, Term::Ret(ArgRange::EMPTY));
            }
            sub.finalize_trap_blocks();
        }
        self.extra_funcs[slot_idx] = sub_ir;
        thunk_fid
    }

    fn block_has_nonlocal_jump(&self, stmts: IdRange) -> bool {
        for &sid in &self.ast.stmt_ids[stmts.as_usize()] {
            match &self.ast.stmt(sid).kind {
                StmtKind::Return(_) | StmtKind::Break | StmtKind::Continue => return true,
                StmtKind::Unsafe { body }
                | StmtKind::Parallel { body }
                | StmtKind::Profile { body, .. }
                | StmtKind::With { body, .. } => {
                    if self.block_has_nonlocal_jump(*body) {
                        return true;
                    }
                }
                StmtKind::LoopInfinite { body }
                | StmtKind::LoopCond { body, .. }
                | StmtKind::LoopFor { body, .. }
                | StmtKind::ParLoop { body, .. } => {
                    if self.block_has_return(*body) {
                        return true;
                    }
                }
                StmtKind::Expr(e) => {
                    if let ExprKind::If {
                        then_stmts,
                        else_stmts,
                        ..
                    } = self.ast.expr(*e).kind
                    {
                        if self.block_has_nonlocal_jump(then_stmts)
                            || self.block_has_nonlocal_jump(else_stmts)
                        {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn block_has_return(&self, stmts: IdRange) -> bool {
        for &sid in &self.ast.stmt_ids[stmts.as_usize()] {
            match &self.ast.stmt(sid).kind {
                StmtKind::Return(_) => return true,
                StmtKind::Unsafe { body }
                | StmtKind::Parallel { body }
                | StmtKind::Profile { body, .. }
                | StmtKind::With { body, .. }
                | StmtKind::LoopInfinite { body }
                | StmtKind::LoopCond { body, .. }
                | StmtKind::LoopFor { body, .. }
                | StmtKind::ParLoop { body, .. } => {
                    if self.block_has_return(*body) {
                        return true;
                    }
                }
                StmtKind::Expr(e) => {
                    if let ExprKind::If {
                        then_stmts,
                        else_stmts,
                        ..
                    } = self.ast.expr(*e).kind
                    {
                        if self.block_has_return(then_stmts) || self.block_has_return(else_stmts) {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn collect_expr_locals(&self, eid: ExprId, out: &mut Vec<LocalId>) {
        if let Some(lid) = self.typed.expr_locals[eid.0 as usize] {
            out.push(lid);
        }
        match &self.ast.expr(eid).kind {
            ExprKind::Unary(_, a)
            | ExprKind::Paren(a)
            | ExprKind::Cast(a, _, _)
            | ExprKind::Field(a, _)
            | ExprKind::Try(a)
            | ExprKind::Spawn(a)
            | ExprKind::Is { scrutinee: a, .. } => self.collect_expr_locals(*a, out),
            ExprKind::Binary(_, a, b) | ExprKind::Index(a, b) | ExprKind::Coalesce(a, b) => {
                self.collect_expr_locals(*a, out);
                self.collect_expr_locals(*b, out);
            }
            ExprKind::SliceRange { lo, hi } => {
                if let Some(a) = lo {
                    self.collect_expr_locals(*a, out);
                }
                if let Some(b) = hi {
                    self.collect_expr_locals(*b, out);
                }
            }
            ExprKind::CoalesceBlock(a, stmts) => {
                self.collect_expr_locals(*a, out);
                self.collect_stmts_locals(*stmts, out);
            }
            ExprKind::Unsafe { body } => {
                self.collect_stmts_locals(*body, out);
            }
            ExprKind::With { expr, body, .. } => {
                self.collect_expr_locals(*expr, out);
                self.collect_stmts_locals(*body, out);
            }
            ExprKind::Call {
                callee,
                args,
                spread,
                ..
            } => {
                self.collect_expr_locals(*callee, out);
                if let Some(StructSpread::Base(b)) = spread {
                    self.collect_expr_locals(*b, out);
                }
                for a in &self.ast.call_args[args.as_usize()] {
                    self.collect_expr_locals(a.expr, out);
                }
            }
            ExprKind::GenericInit { args, .. } => {
                for a in &self.ast.call_args[args.as_usize()] {
                    self.collect_expr_locals(a.expr, out);
                }
            }
            ExprKind::Tuple(elems) => {
                for &e in &self.ast.expr_ids[elems.as_usize()] {
                    self.collect_expr_locals(e, out);
                }
            }
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                ..
            } => {
                self.collect_expr_locals(*cond, out);
                self.collect_stmts_locals(*then_stmts, out);
                self.collect_stmts_locals(*else_stmts, out);
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_expr_locals(*scrutinee, out);
                for arm in &self.ast.match_arms[arms.as_usize()] {
                    if let Some(g) = arm.guard {
                        self.collect_expr_locals(g, out);
                    }
                    self.collect_stmts_locals(arm.body, out);
                }
            }
            _ => {}
        }
    }

    fn collect_stmts_locals(&self, stmts: IdRange, out: &mut Vec<LocalId>) {
        for &sid in &self.ast.stmt_ids[stmts.as_usize()] {
            self.collect_stmt_locals(sid, out);
        }
    }

    fn collect_stmt_locals(&self, sid: StmtId, out: &mut Vec<LocalId>) {
        if let Some(lid) = self.typed.stmt_locals[sid.0 as usize] {
            out.push(lid);
        }
        match &self.ast.stmt(sid).kind {
            StmtKind::VarDecl { init, .. } => self.collect_expr_locals(*init, out),
            StmtKind::MultiAssign { values, .. } => {
                for &e in &self.ast.expr_ids[values.as_usize()] {
                    self.collect_expr_locals(e, out);
                }
            }
            StmtKind::StructDestruct { value, .. } => self.collect_expr_locals(*value, out),
            StmtKind::Assign { target, value, .. } => {
                self.collect_expr_locals(*target, out);
                self.collect_expr_locals(*value, out);
            }
            StmtKind::Return(vals) => {
                for &e in &self.ast.expr_ids[vals.as_usize()] {
                    self.collect_expr_locals(e, out);
                }
            }
            StmtKind::Defer(e) | StmtKind::Expr(e) => self.collect_expr_locals(*e, out),
            StmtKind::With { expr, body, .. } => {
                self.collect_expr_locals(*expr, out);
                self.collect_stmts_locals(*body, out);
            }
            StmtKind::Unsafe { body }
            | StmtKind::Parallel { body }
            | StmtKind::Profile { body, .. }
            | StmtKind::LoopInfinite { body } => self.collect_stmts_locals(*body, out),
            StmtKind::LoopCond { cond, body } => {
                self.collect_expr_locals(*cond, out);
                self.collect_stmts_locals(*body, out);
            }
            StmtKind::LoopFor {
                iter, filter, body, ..
            }
            | StmtKind::ParLoop {
                iter, filter, body, ..
            } => {
                self.collect_expr_locals(*iter, out);
                if let Some(f) = filter {
                    self.collect_expr_locals(*f, out);
                }
                self.collect_stmts_locals(*body, out);
            }
            StmtKind::Break | StmtKind::Continue => {}
        }
    }

    fn collect_stmt_assigned(&self, sid: StmtId, out: &mut Vec<LocalId>) {
        match &self.ast.stmt(sid).kind {
            StmtKind::VarDecl { init, .. } => {
                if let Some(lid) = self.typed.stmt_locals[sid.0 as usize] {
                    out.push(lid);
                }
                self.collect_expr_assigned(*init, out);
            }
            StmtKind::Assign { value, .. } => {
                if let Some(lid) = self.typed.stmt_locals[sid.0 as usize] {
                    out.push(lid);
                }
                self.collect_expr_assigned(*value, out);
            }
            StmtKind::MultiAssign { targets, values } => {
                for &mlid in &self.typed.multi_target_locals[targets.as_usize()] {
                    if let Some(lid) = mlid {
                        out.push(lid);
                    }
                }
                for &ve in &self.ast.expr_ids[values.as_usize()] {
                    self.collect_expr_assigned(ve, out);
                }
            }
            StmtKind::StructDestruct { targets, value, .. } => {
                for &slid in &self.typed.struct_target_locals[targets.as_usize()] {
                    if let Some((lid, _)) = slid {
                        out.push(lid);
                    }
                }
                self.collect_expr_assigned(*value, out);
            }
            StmtKind::LoopInfinite { body }
            | StmtKind::LoopCond { body, .. }
            | StmtKind::LoopFor { body, .. }
            | StmtKind::ParLoop { body, .. }
            | StmtKind::Unsafe { body }
            | StmtKind::Parallel { body }
            | StmtKind::Profile { body, .. }
            | StmtKind::With { body, .. } => {
                for &s in &self.ast.stmt_ids[body.as_usize()] {
                    self.collect_stmt_assigned(s, out);
                }
            }
            StmtKind::Expr(e) => {
                self.collect_expr_assigned(*e, out);
            }
            StmtKind::Return(vals) => {
                for &ve in &self.ast.expr_ids[vals.as_usize()] {
                    self.collect_expr_assigned(ve, out);
                }
            }
            _ => {}
        }
    }

    fn collect_expr_assigned(&self, eid: ExprId, out: &mut Vec<LocalId>) {
        match self.ast.expr(eid).kind {
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                ..
            } => {
                self.collect_expr_assigned(cond, out);
                for &s in &self.ast.stmt_ids[then_stmts.as_usize()] {
                    self.collect_stmt_assigned(s, out);
                }
                for &s in &self.ast.stmt_ids[else_stmts.as_usize()] {
                    self.collect_stmt_assigned(s, out);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_expr_assigned(scrutinee, out);
                for arm in &self.ast.match_arms[arms.as_usize()] {
                    for &s in &self.ast.stmt_ids[arm.body.as_usize()] {
                        self.collect_stmt_assigned(s, out);
                    }
                }
            }
            ExprKind::With { expr, body, .. } => {
                self.collect_expr_assigned(expr, out);
                for &s in &self.ast.stmt_ids[body.as_usize()] {
                    self.collect_stmt_assigned(s, out);
                }
            }
            ExprKind::Unsafe { body } => {
                for &s in &self.ast.stmt_ids[body.as_usize()] {
                    self.collect_stmt_assigned(s, out);
                }
            }
            ExprKind::CoalesceBlock(lhs, body) => {
                self.collect_expr_assigned(lhs, out);
                for &s in &self.ast.stmt_ids[body.as_usize()] {
                    self.collect_stmt_assigned(s, out);
                }
            }
            ExprKind::Paren(inner) => {
                self.collect_expr_assigned(inner, out);
            }
            _ => {}
        }
    }

    fn lower_spawn(&mut self, inner: ExprId) -> ValueId {
        let inner_ty = self.typed.expr_types[inner.0 as usize];
        let ret_size = if inner_ty == TypeId::VOID || inner_ty == TypeId::ERROR {
            0u64
        } else {
            self.tmeta(inner_ty).size.max(8) as u64
        };
        let ret_is_scalar = self.typed.is_scalar_ir(self.index, inner_ty);

        if !self.enable_outlining {
            let v = self.lower_expr(inner);
            return v;
        }

        // Capture all live outer locals referenced by `inner` into an owned env buffer.
        let mut refs = Vec::new();
        self.collect_expr_locals(inner, &mut refs);
        refs.sort_unstable_by_key(|l| l.0);
        refs.dedup();
        let mut captures: Vec<(LocalId, u32, bool, u32)> = Vec::new(); // (lid, off, is_scalar, size)
        let mut env_size = 0u32;
        for lid in refs {
            if self.local_vals[lid.0 as usize] == ValueId::NONE {
                continue;
            }
            let lty = self.typed.locals[lid.0 as usize].ty;
            let is_sc = self.typed.is_scalar_ir(self.index, lty);
            let sz = if is_sc {
                8
            } else {
                align_up(self.tmeta(lty).size.max(1), 8)
            };
            captures.push((lid, env_size, is_sc, sz));
            env_size += sz;
        }

        let env_alloc = env_size.max(8);
        let env_slot = self.ir.new_slot(env_alloc, 8);
        let env_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(env_slot));

        for &(lid, off, is_sc, sz) in &captures {
            let val = self.local_vals[lid.0 as usize];
            if is_sc {
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: env_ptr,
                        offset: off as i32,
                        val,
                    },
                );
            } else {
                let dst = if off == 0 {
                    env_ptr
                } else {
                    let ov = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(off as i64));
                    self.ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(env_ptr, ov))
                };
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Memcpy {
                        dst,
                        src: val,
                        size: sz,
                    },
                );
            }
            // Disarm caller drop (both runtime drop flag and static liveness) when an owned
            // non-Copy value is moved into the spawned task.
            let lty = self.typed.locals[lid.0 as usize].ty;
            if !self.tmeta(lty).is_copy {
                self.local_live[lid.0 as usize] = false;
                if let Some(df_slot) = self.drop_flag_slots[lid.0 as usize] {
                    let fptr = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(df_slot));
                    let zero = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::Store {
                            ptr: fptr,
                            offset: 0,
                            val: zero,
                        },
                    );
                }
            }
        }

        let thunk_fid =
            self.spawn_outlined_ir(&[IrType::Ptr, IrType::Ptr], &[], |sub, entry_bb| {
                let sub_env = sub.ir.block_param(entry_bb, 0);
                let sub_out = sub.ir.block_param(entry_bb, 1);
                for &(lid, off, is_sc, _) in &captures {
                    let lty = sub.typed.locals[lid.0 as usize].ty;
                    let v = if is_sc {
                        sub.ir.push_inst(
                            sub.cur_bb,
                            sub.scalar_ty(lty),
                            Op::Load {
                                ptr: sub_env,
                                offset: off as i32,
                            },
                        )
                    } else if off == 0 {
                        sub_env
                    } else {
                        let ov =
                            sub.ir
                                .push_inst(sub.cur_bb, IrType::Ptr, Op::ConstInt(off as i64));
                        sub.ir
                            .push_inst(sub.cur_bb, IrType::Ptr, Op::Add(sub_env, ov))
                    };
                    sub.local_vals[lid.0 as usize] = v;
                }
                let res = sub.lower_expr(inner);
                if ret_size > 0 && res != ValueId::NONE {
                    if ret_is_scalar {
                        sub.ir.push_inst(
                            sub.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: sub_out,
                                offset: 0,
                                val: res,
                            },
                        );
                    } else {
                        let sz = sub.tmeta(inner_ty).size;
                        sub.ir.push_inst(
                            sub.cur_bb,
                            IrType::Void,
                            Op::Memcpy {
                                dst: sub_out,
                                src: res,
                                size: sz,
                            },
                        );
                    }
                }
            });

        let fn_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::FnAddr(thunk_fid));
        let esz_v = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(env_size as i64));
        let rsz_v = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(ret_size as i64));
        let args = self.ir.push_args(&[fn_ptr, env_ptr, esz_v, rsz_v]);
        self.ir.push_inst(
            self.cur_bb,
            IrType::Ptr,
            Op::CallRuntime {
                func: RuntimeFn::TaskSpawn,
                args,
            },
        )
    }

    fn lower_task_join(&mut self, recv: ExprId) -> ValueId {
        let recv_ty = self.typed.expr_types[recv.0 as usize];
        let inner_ty = match self.tmeta(recv_ty).kind {
            TypeKind::Task(t) => t,
            _ => TypeId::VOID,
        };
        let task_ptr = self.lower_expr(recv);
        // Disarm drop flag so scope exit won't double-free the consumed Task[T].
        if let Some(lid) = self.typed.expr_locals[recv.0 as usize] {
            if let Some(df_slot) = self.drop_flag_slots[lid.0 as usize] {
                let fptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(df_slot));
                let zero = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: fptr,
                        offset: 0,
                        val: zero,
                    },
                );
            }
        }
        let ret_size = if inner_ty == TypeId::VOID || inner_ty == TypeId::ERROR {
            0u32
        } else {
            self.tmeta(inner_ty).size.max(8)
        };
        let out_slot = self.ir.new_slot(ret_size.max(8), 8);
        let out_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(out_slot));
        let rsz_v = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(ret_size as i64));
        let args = self.ir.push_args(&[task_ptr, out_ptr, rsz_v]);
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::CallRuntime {
                func: RuntimeFn::TaskJoin,
                args,
            },
        );
        if inner_ty == TypeId::VOID || inner_ty == TypeId::ERROR {
            ValueId::NONE
        } else if self.typed.is_scalar_ir(self.index, inner_ty) {
            self.ir.push_inst(
                self.cur_bb,
                self.scalar_ty(inner_ty),
                Op::Load {
                    ptr: out_ptr,
                    offset: 0,
                },
            )
        } else {
            out_ptr
        }
    }

    fn lower_task_join_all(&mut self, arg: ExprId, elem_ty: TypeId) -> ValueId {
        let tasks_ptr = self.lower_expr(arg);
        // Disarm drop flag so scope exit won't double-free the consumed Vec[Task[T]].
        if let Some(lid) = self.typed.expr_locals[arg.0 as usize] {
            if let Some(df_slot) = self.drop_flag_slots[lid.0 as usize] {
                let fptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(df_slot));
                let zero = self.ir.push_inst(self.cur_bb, IrType::I8, Op::ConstInt(0));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: fptr,
                        offset: 0,
                        val: zero,
                    },
                );
            }
        }
        let is_void = elem_ty == TypeId::VOID || elem_ty == TypeId::ERROR;
        let out_ptr = if is_void {
            self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(0))
        } else {
            let out_slot = self.ir.new_slot(24, 8);
            self.ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(out_slot))
        };
        let elem_size = if is_void {
            0i64
        } else {
            self.tmeta(elem_ty).size as i64
        };
        let esz_v = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(elem_size));
        let args = self.ir.push_args(&[tasks_ptr, out_ptr, esz_v]);
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::CallRuntime {
                func: RuntimeFn::TaskJoinAll,
                args,
            },
        );
        if is_void { ValueId::NONE } else { out_ptr }
    }

    fn lower_task_try_take(&mut self, recv: ExprId, opt_ty: TypeId) -> ValueId {
        let recv_ty = self.typed.expr_types[recv.0 as usize];
        let inner_ty = match self.tmeta(recv_ty).kind {
            TypeKind::Task(t) => t,
            _ => TypeId::VOID,
        };
        let task_ptr = self.lower_expr(recv);
        let opt_meta = self.tmeta(opt_ty);
        let opt_size = opt_meta.size.max(8);
        let opt_align = opt_meta.align.max(1);
        let payload_off = align_up(1, opt_align);
        let opt_slot = self.ir.new_slot(opt_size, opt_align);
        let opt_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(opt_slot));
        let off_v = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(payload_off as i64));
        let payload_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::Add(opt_ptr, off_v));
        let ret_size = if inner_ty == TypeId::VOID || inner_ty == TypeId::ERROR {
            0u64
        } else {
            self.tmeta(inner_ty).size.max(1) as u64
        };
        let rsz_v = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(ret_size as i64));
        let args = self.ir.push_args(&[task_ptr, payload_ptr, rsz_v]);
        let tag = self.ir.push_inst(
            self.cur_bb,
            IrType::I8,
            Op::CallRuntime {
                func: RuntimeFn::TaskTryTake,
                args,
            },
        );
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr: opt_ptr,
                offset: 0,
                val: tag,
            },
        );
        opt_ptr
    }

    fn lower_parallel_block(&mut self, body: IdRange) {
        let stmt_ids: Vec<StmtId> = self.ast.stmt_ids[body.as_usize()].to_vec();
        if !self.enable_outlining || stmt_ids.len() < 2 || self.block_has_nonlocal_jump(body) {
            self.lower_block(body, false);
            return;
        }

        // Collect all locals referenced or assigned across all branches.
        let mut per_branch_refs: Vec<Vec<LocalId>> = Vec::with_capacity(stmt_ids.len());
        let mut per_branch_assigns: Vec<Vec<LocalId>> = Vec::with_capacity(stmt_ids.len());
        let mut all_lids: Vec<LocalId> = Vec::new();
        for &sid in &stmt_ids {
            let mut refs = Vec::new();
            let mut assigns = Vec::new();
            self.collect_stmt_locals(sid, &mut refs);
            self.collect_stmt_assigned(sid, &mut assigns);
            refs.sort_unstable_by_key(|l| l.0);
            refs.dedup();
            assigns.sort_unstable_by_key(|l| l.0);
            assigns.dedup();
            all_lids.extend_from_slice(&refs);
            all_lids.extend_from_slice(&assigns);
            per_branch_refs.push(refs);
            per_branch_assigns.push(assigns);
        }
        all_lids.sort_unstable_by_key(|l| l.0);
        all_lids.dedup();

        // Keep only locals that are either live inputs OR top-level outputs of a branch.
        let mut captured: Vec<(LocalId, u32, bool, Option<SlotId>, bool)> = Vec::new(); // (lid, env_off, was_live, fresh_agg_slot, is_agg)
        let mut lid_to_idx: rustc_hash::FxHashMap<LocalId, usize> =
            rustc_hash::FxHashMap::default();
        for lid in all_lids {
            let was_live = self.local_vals[lid.0 as usize] != ValueId::NONE;
            let assigned_by_branch = per_branch_assigns.iter().any(|a| a.contains(&lid));
            if !was_live && !assigned_by_branch {
                continue;
            }
            let lty = self.typed.locals[lid.0 as usize].ty;
            let is_sc = self.typed.is_scalar_ir(self.index, lty);
            let fresh_agg_slot = if !was_live && !is_sc {
                let meta = self.tmeta(lty);
                Some(self.ir.new_slot(meta.size.max(8), meta.align.max(8)))
            } else {
                None
            };
            let idx = captured.len();
            captured.push((lid, (idx as u32) * 8, was_live, fresh_agg_slot, !is_sc));
            lid_to_idx.insert(lid, idx);
        }

        let env_size = ((captured.len() as u32) * 8).max(8);
        let env_slot = self.ir.new_slot(env_size, 8);
        let env_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(env_slot));

        for &(lid, off, was_live, fresh_agg, _) in &captured {
            if was_live {
                let v = self.local_vals[lid.0 as usize];
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: env_ptr,
                        offset: off as i32,
                        val: v,
                    },
                );
            } else if let Some(slot) = fresh_agg {
                let sp = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                self.ir.push_inst(
                    self.cur_bb,
                    IrType::Void,
                    Op::Store {
                        ptr: env_ptr,
                        offset: off as i32,
                        val: sp,
                    },
                );
            }
        }

        let mut thunk_fids = Vec::with_capacity(stmt_ids.len());
        for (bi, &sid) in stmt_ids.iter().enumerate() {
            let b_refs = &per_branch_refs[bi];
            let b_assigns = &per_branch_assigns[bi];
            let fid = self.spawn_outlined_ir(&[IrType::Ptr], &[], |sub, entry_bb| {
                let sub_env = sub.ir.block_param(entry_bb, 0);
                for &lid in b_refs {
                    if let Some(&ci) = lid_to_idx.get(&lid) {
                        let (_, off, was_live, _, _) = captured[ci];
                        if was_live {
                            let lty = sub.typed.locals[lid.0 as usize].ty;
                            let v = sub.ir.push_inst(
                                sub.cur_bb,
                                sub.scalar_ty(lty),
                                Op::Load {
                                    ptr: sub_env,
                                    offset: off as i32,
                                },
                            );
                            sub.local_vals[lid.0 as usize] = v;
                        }
                    }
                }
                sub.lower_stmt(sid);
                if !sub.terminated {
                    for &lid in b_assigns {
                        if let Some(&ci) = lid_to_idx.get(&lid) {
                            let (_, off, _, _, is_agg) = captured[ci];
                            let v = sub.local_vals[lid.0 as usize];
                            if v == ValueId::NONE {
                                continue;
                            }
                            if is_agg {
                                let dst = sub.ir.push_inst(
                                    sub.cur_bb,
                                    IrType::Ptr,
                                    Op::Load {
                                        ptr: sub_env,
                                        offset: off as i32,
                                    },
                                );
                                let sz = sub.tmeta(sub.typed.locals[lid.0 as usize].ty).size;
                                sub.ir.push_inst(
                                    sub.cur_bb,
                                    IrType::Void,
                                    Op::Memcpy {
                                        dst,
                                        src: v,
                                        size: sz,
                                    },
                                );
                            } else {
                                sub.ir.push_inst(
                                    sub.cur_bb,
                                    IrType::Void,
                                    Op::Store {
                                        ptr: sub_env,
                                        offset: off as i32,
                                        val: v,
                                    },
                                );
                            }
                        }
                    }
                }
            });
            thunk_fids.push(fid);
        }

        let thunks_slot = self.ir.new_slot((thunk_fids.len() as u32) * 8, 8);
        let thunks_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(thunks_slot));
        for (i, &tfid) in thunk_fids.iter().enumerate() {
            let faddr = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::FnAddr(tfid));
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: thunks_ptr,
                    offset: (i * 8) as i32,
                    val: faddr,
                },
            );
        }

        let n_val = self.ir.push_inst(
            self.cur_bb,
            IrType::I64,
            Op::ConstInt(thunk_fids.len() as i64),
        );
        let rargs = self.ir.push_args(&[n_val, env_ptr, thunks_ptr]);
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::CallRuntime {
                func: RuntimeFn::ParallelRun,
                args: rargs,
            },
        );

        // Reload all locals assigned inside `parallel:` back into caller SSA state.
        for &(lid, off, _, _, _) in &captured {
            if per_branch_assigns.iter().any(|a| a.contains(&lid)) {
                let lty = self.typed.locals[lid.0 as usize].ty;
                let v = self.ir.push_inst(
                    self.cur_bb,
                    self.scalar_ty(lty),
                    Op::Load {
                        ptr: env_ptr,
                        offset: off as i32,
                    },
                );
                self.local_vals[lid.0 as usize] = v;
            }
        }
    }

    fn reduction_identity(&mut self, op: ReduceOp, ty: TypeId) -> ValueId {
        let ir_ty = self.scalar_ty(ty);
        if ty.is_float() {
            let bits = if ty == TypeId::F32 {
                let f: f32 = match op {
                    ReduceOp::Sum => 0.0,
                    ReduceOp::Prod => 1.0,
                    ReduceOp::Min => f32::INFINITY,
                    ReduceOp::Max => f32::NEG_INFINITY,
                    _ => 0.0,
                };
                f.to_bits() as u64
            } else {
                let f: f64 = match op {
                    ReduceOp::Sum => 0.0,
                    ReduceOp::Prod => 1.0,
                    ReduceOp::Min => f64::INFINITY,
                    ReduceOp::Max => f64::NEG_INFINITY,
                    _ => 0.0,
                };
                f.to_bits()
            };
            self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstFloat(bits))
        } else {
            let imm: i64 = match op {
                ReduceOp::Sum | ReduceOp::BitOr => 0,
                ReduceOp::Prod => 1,
                ReduceOp::BitAnd => -1,
                ReduceOp::Min => match ty {
                    TypeId::I8 => i8::MAX as i64,
                    TypeId::I16 => i16::MAX as i64,
                    TypeId::I32 => i32::MAX as i64,
                    TypeId::I64 => i64::MAX,
                    TypeId::U8 => u8::MAX as i64,
                    TypeId::U16 => u16::MAX as i64,
                    TypeId::U32 => u32::MAX as i64,
                    _ => -1,
                },
                ReduceOp::Max => match ty {
                    TypeId::I8 => i8::MIN as i64,
                    TypeId::I16 => i16::MIN as i64,
                    TypeId::I32 => i32::MIN as i64,
                    TypeId::I64 => i64::MIN,
                    _ => 0,
                },
                ReduceOp::Collect => unreachable!(),
            };
            self.ir.push_inst(self.cur_bb, ir_ty, Op::ConstInt(imm))
        }
    }

    fn combine_reduction(
        &mut self,
        op: ReduceOp,
        ty: TypeId,
        acc: ValueId,
        part: ValueId,
    ) -> ValueId {
        let ir_ty = self.scalar_ty(ty);
        match op {
            ReduceOp::Sum => {
                let iop = if ty.is_float() {
                    Op::FAdd(acc, part)
                } else {
                    Op::Add(acc, part)
                };
                self.ir.push_inst(self.cur_bb, ir_ty, iop)
            }
            ReduceOp::Prod => {
                let iop = if ty.is_float() {
                    Op::FMul(acc, part)
                } else {
                    Op::Mul(acc, part)
                };
                self.ir.push_inst(self.cur_bb, ir_ty, iop)
            }
            ReduceOp::Min => self.emit_poly_min(acc, part, ty, ir_ty),
            ReduceOp::Max => self.emit_poly_max(acc, part, ty, ir_ty),
            ReduceOp::BitOr => self.ir.push_inst(self.cur_bb, ir_ty, Op::Or(acc, part)),
            ReduceOp::BitAnd => self.ir.push_inst(self.cur_bb, ir_ty, Op::And(acc, part)),
            ReduceOp::Collect => unreachable!(),
        }
    }

    fn lower_par_loop(
        &mut self,
        sid: StmtId,
        is_simd: bool,
        iter: ExprId,
        filter: Option<ExprId>,
        reductions: IdRange,
        body: IdRange,
    ) {
        if !self.enable_outlining || self.block_has_nonlocal_jump(body) {
            self.lower_loop_for(sid, iter, filter, body);
            return;
        }
        let Some(var_lid) = self.typed.stmt_locals[sid.0 as usize] else {
            self.lower_loop_for(sid, iter, filter, body);
            return;
        };
        let idx_lid = self.typed.par_loop_index_local(sid);
        let var_ty = self.typed.locals[var_lid.0 as usize].ty;
        let iter_ty = self.typed.expr_types[iter.0 as usize];

        #[derive(Clone, Copy)]
        enum ParIterKind {
            Range(TypeId),
            TableRows,
            Slice(TypeId),
            RowsMut(TypeId),
        }

        let mut row_width_val: Option<ValueId> = None;
        let (kind, base_val, count_i64) =
            if let ResolvedCall::RowsMut {
                recv,
                elem_ty,
                width_expr,
            } = self.typed.call_targets[iter.0 as usize]
            {
                let sptr = self.lower_expr(recv);
                let dptr = self.ir.push_inst(
                    self.cur_bb,
                    IrType::Ptr,
                    Op::Load {
                        ptr: sptr,
                        offset: 0,
                    },
                );
                let len = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    Op::Load {
                        ptr: sptr,
                        offset: 8,
                    },
                );
                let wv = self.lower_expr(width_expr);
                let w64 = self.coerce_value(wv, TypeId::I64);
                let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
                let is_pos = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I8,
                    Op::ICmp(ICmpCond::Sgt, w64, zero),
                );
                let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
                let safe_w = self.emit_select(is_pos, w64, one, IrType::I64);
                let raw_rows = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::UDiv(len, safe_w));
                let nrows = self.emit_select(is_pos, raw_rows, zero, IrType::I64);
                row_width_val = Some(w64);
                (ParIterKind::RowsMut(elem_ty), dptr, nrows)
            } else if let ExprKind::Binary(BinOp::Range, lo, hi) = self.ast.expr(iter).kind {
                let lv = self.lower_expr(lo);
                let lv64 = self.coerce_value(lv, TypeId::I64);
                let rv = self.lower_expr(hi);
                let rv64 = self.coerce_value(rv, TypeId::I64);
                let diff = self
                    .ir
                    .push_inst(self.cur_bb, IrType::I64, Op::Sub(rv64, lv64));
                (ParIterKind::Range(var_ty), lv64, diff)
            } else if matches!(
                self.typed.field_targets[iter.0 as usize],
                ResolvedField::TableRows | ResolvedField::TableRowSlice | ResolvedField::ZipIter
            ) {
                if let Some((s64, e64, is_full, _)) = self.lower_simd_iter_bounds(iter) {
                    if is_full {
                        let zero_ptr = self.ir.push_inst(self.cur_bb, IrType::Ptr, Op::ConstInt(0));
                        (ParIterKind::TableRows, zero_ptr, e64)
                    } else {
                        let diff = self
                            .ir
                            .push_inst(self.cur_bb, IrType::I64, Op::Sub(e64, s64));
                        (ParIterKind::Range(TypeId::U32), s64, diff)
                    }
                } else {
                    self.lower_loop_for(sid, iter, filter, body);
                    return;
                }
            } else if let TypeKind::Slice { elem, .. } | TypeKind::Vec(elem) = self.tmeta(iter_ty).kind {
                let sptr = self.lower_expr(iter);
                let dptr = self.ir.push_inst(
                    self.cur_bb,
                    IrType::Ptr,
                    Op::Load {
                        ptr: sptr,
                        offset: 0,
                    },
                );
                let len = self.ir.push_inst(
                    self.cur_bb,
                    IrType::I64,
                    Op::Load {
                        ptr: sptr,
                        offset: 8,
                    },
                );
                (ParIterKind::Slice(elem), dptr, len)
            } else {
                self.lower_loop_for(sid, iter, filter, body);
                return;
            };

        // Resolve reduction clauses (`with sum(x), min(y), ...`) and `collect(out)` clauses.
        let mut reds: Vec<(ReduceOp, LocalId, TypeId, SlotId)> = Vec::new();
        let mut collects: Vec<(LocalId, bool, u64, SlotId)> = Vec::new();
        for spec in &self.ast.reductions[reductions.as_usize()] {
            if let Some((idx, info)) = self
                .typed
                .locals
                .iter()
                .enumerate()
                .rev()
                .find(|(idx, l)| l.name == spec.var && self.local_vals[*idx] != ValueId::NONE)
            {
                let lid = LocalId(idx as u32);
                if spec.op == ReduceOp::Collect {
                    match self.tmeta(info.ty).kind {
                        TypeKind::Vec(elem_ty) => {
                            let esz = self.tmeta(elem_ty).size.max(1) as u64;
                            let bslot = self.ir.new_slot(64 * 24, 8);
                            collects.push((lid, false, esz, bslot));
                        }
                        TypeKind::Table(_) => {
                            let bslot = self.ir.new_slot(64 * 8, 8);
                            collects.push((lid, true, 0, bslot));
                        }
                        _ => {}
                    }
                } else {
                    let partials_slot = self.ir.new_slot(64 * 8, 8);
                    reds.push((spec.op, lid, info.ty, partials_slot));
                }
            }
        }

        // Collect read-only captured outer locals referenced inside body / filter.
        let mut refs = Vec::new();
        if let Some(f) = filter {
            self.collect_expr_locals(f, &mut refs);
        }
        self.collect_stmts_locals(body, &mut refs);
        refs.sort_unstable_by_key(|l| l.0);
        refs.dedup();
        let env_hdr_size = if row_width_val.is_some() { 16u32 } else { 8u32 };
        let mut captured: Vec<(LocalId, u32)> = Vec::new();
        for lid in refs {
            if lid == var_lid
                || idx_lid == Some(lid)
                || self.local_vals[lid.0 as usize] == ValueId::NONE
                || reds.iter().any(|r| r.1 == lid)
                || collects.iter().any(|c| c.0 == lid)
            {
                continue;
            }
            let off = env_hdr_size + (captured.len() as u32) * 8;
            captured.push((lid, off));
        }

        let reds_env_base = env_hdr_size + (captured.len() as u32) * 8;
        let collects_env_base = reds_env_base + (reds.len() as u32) * 8;
        let env_size = (collects_env_base + (collects.len() as u32) * 16).max(env_hdr_size);
        let env_slot = self.ir.new_slot(env_size, 8);
        let env_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(env_slot));

        // Populate env: [base_val, (row_width?), captured..., partial_ptrs..., (collect_bufs_ptr, dst_ptr)...]
        self.ir.push_inst(
            self.cur_bb,
            IrType::Void,
            Op::Store {
                ptr: env_ptr,
                offset: 0,
                val: base_val,
            },
        );
        if let Some(rw) = row_width_val {
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: env_ptr,
                    offset: 8,
                    val: rw,
                },
            );
        }
        for &(lid, off) in &captured {
            let v = self.local_vals[lid.0 as usize];
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: env_ptr,
                    offset: off as i32,
                    val: v,
                },
            );
        }
        for (ri, &(_, _, _, pslot)) in reds.iter().enumerate() {
            let pptr = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(pslot));
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: env_ptr,
                    offset: (reds_env_base + (ri as u32) * 8) as i32,
                    val: pptr,
                },
            );
        }
        for (ci, &(clid, _, _, bslot)) in collects.iter().enumerate() {
            let bptr = self
                .ir
                .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(bslot));
            let dst_v = self.local_vals[clid.0 as usize];
            let base_off = (collects_env_base + (ci as u32) * 16) as i32;
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: env_ptr,
                    offset: base_off,
                    val: bptr,
                },
            );
            self.ir.push_inst(
                self.cur_bb,
                IrType::Void,
                Op::Store {
                    ptr: env_ptr,
                    offset: base_off + 8,
                    val: dst_v,
                },
            );
        }

        let simd_plan = if is_simd && collects.is_empty() {
            Some(
                self.typed
                    .simd_plan(sid)
                    .cloned()
                    .expect("ICE: `par simd loop` passed sema validation without a SimdLoopPlan"),
            )
        } else {
            None
        };

        // Outline chunk worker: `fn(chunk_idx: i64, start: i64, end: i64, env_ptr: Ptr)`.
        let thunk_fid = self.spawn_outlined_ir(
            &[IrType::I64, IrType::I64, IrType::I64, IrType::Ptr],
            &[],
            |sub, entry_bb| {
                let chunk_idx = sub.ir.block_param(entry_bb, 0);
                let start_v = sub.ir.block_param(entry_bb, 1);
                let end_v = sub.ir.block_param(entry_bb, 2);
                let sub_env = sub.ir.block_param(entry_bb, 3);

                let base_ty = match kind {
                    ParIterKind::Range(_) => IrType::I64,
                    ParIterKind::TableRows | ParIterKind::Slice(_) | ParIterKind::RowsMut(_) => {
                        IrType::Ptr
                    }
                };
                let sub_base = sub.ir.push_inst(
                    sub.cur_bb,
                    base_ty,
                    Op::Load {
                        ptr: sub_env,
                        offset: 0,
                    },
                );
                let sub_row_width = if matches!(kind, ParIterKind::RowsMut(_)) {
                    sub.ir.push_inst(
                        sub.cur_bb,
                        IrType::I64,
                        Op::Load {
                            ptr: sub_env,
                            offset: 8,
                        },
                    )
                } else {
                    ValueId::NONE
                };
                for &(lid, off) in &captured {
                    let lty = sub.typed.locals[lid.0 as usize].ty;
                    let v = sub.ir.push_inst(
                        sub.cur_bb,
                        sub.scalar_ty(lty),
                        Op::Load {
                            ptr: sub_env,
                            offset: off as i32,
                        },
                    );
                    sub.local_vals[lid.0 as usize] = v;
                }

                // Private per-chunk `collect(out)` buffers (`Vec[T]` or `Table[T]`).
                for (ci, &(clid, is_table, _, _)) in collects.iter().enumerate() {
                    let base_off = (collects_env_base + (ci as u32) * 16) as i32;
                    let bptr = sub.ir.push_inst(
                        sub.cur_bb,
                        IrType::Ptr,
                        Op::Load {
                            ptr: sub_env,
                            offset: base_off,
                        },
                    );
                    if !is_table {
                        let sz24 = sub.ir.push_inst(sub.cur_bb, IrType::I64, Op::ConstInt(24));
                        let off =
                            sub.ir
                                .push_inst(sub.cur_bb, IrType::I64, Op::Mul(chunk_idx, sz24));
                        let cvec = sub
                            .ir
                            .push_inst(sub.cur_bb, IrType::Ptr, Op::Add(bptr, off));
                        let a = sub.ir.push_args(&[cvec]);
                        sub.ir.push_inst(
                            sub.cur_bb,
                            IrType::Void,
                            Op::CallRuntime {
                                func: RuntimeFn::VecNew,
                                args: a,
                            },
                        );
                        sub.local_vals[clid.0 as usize] = cvec;
                    } else {
                        let dst_tbl = sub.ir.push_inst(
                            sub.cur_bb,
                            IrType::Ptr,
                            Op::Load {
                                ptr: sub_env,
                                offset: base_off + 8,
                            },
                        );
                        let a = sub.ir.push_args(&[dst_tbl]);
                        let ctbl = sub.ir.push_inst(
                            sub.cur_bb,
                            IrType::Ptr,
                            Op::CallRuntime {
                                func: RuntimeFn::TableCloneEmpty,
                                args: a,
                            },
                        );
                        let eight = sub.ir.push_inst(sub.cur_bb, IrType::I64, Op::ConstInt(8));
                        let off =
                            sub.ir
                                .push_inst(sub.cur_bb, IrType::I64, Op::Mul(chunk_idx, eight));
                        let slot_p = sub
                            .ir
                            .push_inst(sub.cur_bb, IrType::Ptr, Op::Add(bptr, off));
                        sub.ir.push_inst(
                            sub.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: slot_p,
                                offset: 0,
                                val: ctbl,
                            },
                        );
                        sub.local_vals[clid.0 as usize] = ctbl;
                    }
                }

                // Private per-chunk register accumulators initialized to reduction identities.
                let mut init_reds = Vec::with_capacity(reds.len());
                let mut hdr_tys = Vec::with_capacity(1 + reds.len());
                hdr_tys.push(IrType::I64);
                for &(rop, rlid, rty, _) in &reds {
                    let id_v = sub.reduction_identity(rop, rty);
                    sub.local_vals[rlid.0 as usize] = id_v;
                    init_reds.push(id_v);
                    hdr_tys.push(sub.scalar_ty(rty));
                }

                let exit_bb = sub.ir.create_block(&hdr_tys[1..]);

                if let Some(ref plan) = simd_plan {
                    let is_table_rows = matches!(kind, ParIterKind::TableRows);
                    let slice_iter = match kind {
                        ParIterKind::Slice(elem) => Some((sub_base, elem)),
                        _ => None,
                    };
                    let (vec_start, vec_end) = match kind {
                        ParIterKind::Range(_) => (
                            sub.ir
                                .push_inst(sub.cur_bb, IrType::I64, Op::Add(sub_base, start_v)),
                            sub.ir
                                .push_inst(sub.cur_bb, IrType::I64, Op::Add(sub_base, end_v)),
                        ),
                        _ => (start_v, end_v),
                    };
                    let red_specs: Vec<(ReduceOp, LocalId, TypeId, ValueId)> = reds
                        .iter()
                        .enumerate()
                        .map(|(ri, &(rop, rlid, rty, _))| (rop, rlid, rty, init_reds[ri]))
                        .collect();
                    let var_ty = sub.typed.locals[var_lid.0 as usize].ty;
                    let (loop_stream, simd_width) = match self.ast.stmt(sid).kind
                    {
                        StmtKind::ParLoop {
                            is_stream,
                            simd_width,
                            ..
                        } => (is_stream, simd_width),
                        _ => (false, 0),
                    };
                    sub.emit_simd_loop_ir(
                        plan,
                        var_lid,
                        var_ty,
                        vec_start,
                        vec_end,
                        is_table_rows,
                        slice_iter,
                        None,
                        true,
                        loop_stream,
                        simd_width,
                        filter,
                        body,
                        &red_specs,
                        exit_bb,
                    );
                } else {
                    let header_bb = sub.ir.create_block(&hdr_tys);
                    let body_bb = sub.ir.create_block(&[]);

                    let mut init_args_v = Vec::with_capacity(1 + reds.len());
                    init_args_v.push(start_v);
                    init_args_v.extend_from_slice(&init_reds);
                    let init_args = sub.ir.push_args(&init_args_v);
                    sub.ir.set_term(
                        sub.cur_bb,
                        Term::Br {
                            target: header_bb,
                            args: init_args,
                        },
                    );

                    sub.cur_bb = header_bb;
                    sub.terminated = false;
                    sub.ir.begin_block(header_bb);
                    let cur_idx = sub.ir.block_param(header_bb, 0);
                    for (ri, &(_, rlid, _, _)) in reds.iter().enumerate() {
                        sub.local_vals[rlid.0 as usize] = sub.ir.block_param(header_bb, 1 + ri);
                    }
                    let cond = sub.ir.push_inst(
                        sub.cur_bb,
                        IrType::I8,
                        Op::ICmp(ICmpCond::Slt, cur_idx, end_v),
                    );
                    let exit_vals: Vec<ValueId> = reds
                        .iter()
                        .map(|r| sub.local_vals[r.1.0 as usize])
                        .collect();
                    let exit_args = sub.ir.push_args(&exit_vals);
                    sub.ir.set_term(
                        sub.cur_bb,
                        Term::BrIf {
                            cond,
                            then_bb: body_bb,
                            then_args: ArgRange::EMPTY,
                            else_bb: exit_bb,
                            else_args: exit_args,
                        },
                    );

                    sub.cur_bb = body_bb;
                    sub.terminated = false;
                    sub.ir.begin_block(body_bb);
                    let mut slice_mut_eptr: Option<ValueId> = None;
                    if let Some(ilid) = idx_lid {
                        sub.local_vals[ilid.0 as usize] = cur_idx;
                    }
                    match kind {
                        ParIterKind::RowsMut(elem_ty) => {
                            let esz = sub.tmeta(elem_ty).size.max(1) as i64;
                            let esz_v =
                                sub.ir.push_inst(sub.cur_bb, IrType::I64, Op::ConstInt(esz));
                            let row_elems = sub.ir.push_inst(
                                sub.cur_bb,
                                IrType::I64,
                                Op::Mul(cur_idx, sub_row_width),
                            );
                            let row_off = sub.ir.push_inst(
                                sub.cur_bb,
                                IrType::I64,
                                Op::Mul(row_elems, esz_v),
                            );
                            let row_ptr = sub.ir.push_inst(
                                sub.cur_bb,
                                IrType::Ptr,
                                Op::Add(sub_base, row_off),
                            );
                            let slot = sub.ir.new_slot(16, 8);
                            let sp = sub.ir.push_inst(sub.cur_bb, IrType::Ptr, Op::SlotAddr(slot));
                            sub.ir.push_inst(
                                sub.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: sp,
                                    offset: 0,
                                    val: row_ptr,
                                },
                            );
                            sub.ir.push_inst(
                                sub.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: sp,
                                    offset: 8,
                                    val: sub_row_width,
                                },
                            );
                            sub.local_vals[var_lid.0 as usize] = sp;
                        }
                        ParIterKind::Range(vty) => {
                            let sum_idx = sub.ir.push_inst(
                                sub.cur_bb,
                                IrType::I64,
                                Op::Add(sub_base, cur_idx),
                            );
                            sub.local_vals[var_lid.0 as usize] = sub.coerce_value(sum_idx, vty);
                        }
                        ParIterKind::TableRows => {
                            sub.local_vals[var_lid.0 as usize] =
                                sub.coerce_value(cur_idx, TypeId::U32);
                        }
                        ParIterKind::Slice(elem_ty) => {
                            let esz = sub.tmeta(elem_ty).size.max(1) as i64;
                            let esz_v =
                                sub.ir.push_inst(sub.cur_bb, IrType::I64, Op::ConstInt(esz));
                            let off =
                                sub.ir
                                    .push_inst(sub.cur_bb, IrType::I64, Op::Mul(cur_idx, esz_v));
                            let eptr =
                                sub.ir
                                    .push_inst(sub.cur_bb, IrType::Ptr, Op::Add(sub_base, off));
                            let ev = if sub.typed.is_scalar_ir(sub.index, elem_ty) {
                                if sub.typed.locals[var_lid.0 as usize].is_mut {
                                    slice_mut_eptr = Some(eptr);
                                }
                                sub.ir.push_inst(
                                    sub.cur_bb,
                                    sub.scalar_ty(elem_ty),
                                    Op::Load {
                                        ptr: eptr,
                                        offset: 0,
                                    },
                                )
                            } else {
                                eptr
                            };
                            sub.local_vals[var_lid.0 as usize] = ev;
                        }
                    }

                    if let Some(flt) = filter {
                        let fv = sub.lower_expr(flt);
                        let run_bb = sub.ir.create_block(&[]);
                        let skip_bb = sub.ir.create_block(&[]);
                        sub.ir.set_term(
                            sub.cur_bb,
                            Term::BrIf {
                                cond: fv,
                                then_bb: run_bb,
                                then_args: ArgRange::EMPTY,
                                else_bb: skip_bb,
                                else_args: ArgRange::EMPTY,
                            },
                        );
                        sub.cur_bb = skip_bb;
                        sub.ir.begin_block(skip_bb);
                        let one = sub.ir.push_inst(sub.cur_bb, IrType::I64, Op::ConstInt(1));
                        let next_i =
                            sub.ir
                                .push_inst(sub.cur_bb, IrType::I64, Op::Add(cur_idx, one));
                        let mut back_v = Vec::with_capacity(1 + reds.len());
                        back_v.push(next_i);
                        for r in &reds {
                            back_v.push(sub.local_vals[r.1.0 as usize]);
                        }
                        let back_args = sub.ir.push_args(&back_v);
                        sub.ir.set_term(
                            sub.cur_bb,
                            Term::Br {
                                target: header_bb,
                                args: back_args,
                            },
                        );
                        sub.cur_bb = run_bb;
                        sub.ir.begin_block(run_bb);
                    }

                    sub.lower_block(body, false);
                    if !sub.terminated {
                        if let Some(eptr) = slice_mut_eptr {
                            let new_ev = sub.local_vals[var_lid.0 as usize];
                            sub.ir.push_inst(
                                sub.cur_bb,
                                IrType::Void,
                                Op::Store {
                                    ptr: eptr,
                                    offset: 0,
                                    val: new_ev,
                                },
                            );
                        }
                        let one = sub.ir.push_inst(sub.cur_bb, IrType::I64, Op::ConstInt(1));
                        let next_i =
                            sub.ir
                                .push_inst(sub.cur_bb, IrType::I64, Op::Add(cur_idx, one));
                        let mut back_v = Vec::with_capacity(1 + reds.len());
                        back_v.push(next_i);
                        for r in &reds {
                            back_v.push(sub.local_vals[r.1.0 as usize]);
                        }
                        let back_args = sub.ir.push_args(&back_v);
                        sub.ir.set_term(
                            sub.cur_bb,
                            Term::Br {
                                target: header_bb,
                                args: back_args,
                            },
                        );
                    }
                }

                sub.cur_bb = exit_bb;
                sub.terminated = false;
                sub.ir.begin_block(exit_bb);
                if !reds.is_empty() {
                    let eight = sub.ir.push_inst(sub.cur_bb, IrType::I64, Op::ConstInt(8));
                    let byte_off =
                        sub.ir
                            .push_inst(sub.cur_bb, IrType::I64, Op::Mul(chunk_idx, eight));
                    for (ri, _) in reds.iter().enumerate() {
                        let final_v = sub.ir.block_param(exit_bb, ri);
                        let pptr = sub.ir.push_inst(
                            sub.cur_bb,
                            IrType::Ptr,
                            Op::Load {
                                ptr: sub_env,
                                offset: (reds_env_base + (ri as u32) * 8) as i32,
                            },
                        );
                        let slot_p =
                            sub.ir
                                .push_inst(sub.cur_bb, IrType::Ptr, Op::Add(pptr, byte_off));
                        sub.ir.push_inst(
                            sub.cur_bb,
                            IrType::Void,
                            Op::Store {
                                ptr: slot_p,
                                offset: 0,
                                val: final_v,
                            },
                        );
                    }
                }
            },
        );

        let align_v = self.ir.push_inst(
            self.cur_bb,
            IrType::I64,
            Op::ConstInt(
                simd_plan
                    .as_ref()
                    .map(|p| p.step)
                    .unwrap_or(if is_simd { 4 } else { 1 }) as i64,
            ),
        );
        let max_c = self
            .ir
            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(64));
        let fn_ptr = self
            .ir
            .push_inst(self.cur_bb, IrType::Ptr, Op::FnAddr(thunk_fid));
        let par_args = self
            .ir
            .push_args(&[count_i64, align_v, max_c, env_ptr, fn_ptr]);
        let actual_chunks = self.ir.push_inst(
            self.cur_bb,
            IrType::I64,
            Op::CallRuntime {
                func: RuntimeFn::ParFor,
                args: par_args,
            },
        );

        // Deterministic reduction combine across `partials_r[0..actual_chunks]`.
        if !reds.is_empty() {
            let mut hdr_tys = Vec::with_capacity(1 + reds.len());
            hdr_tys.push(IrType::I64);
            for &(_, _, rty, _) in &reds {
                hdr_tys.push(self.scalar_ty(rty));
            }
            let comb_hdr = self.ir.create_block(&hdr_tys);
            let comb_body = self.ir.create_block(&[]);
            let comb_exit = self.ir.create_block(&hdr_tys[1..]);

            let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
            let mut init_v = Vec::with_capacity(1 + reds.len());
            init_v.push(zero);
            for &(_, rlid, _, _) in &reds {
                init_v.push(self.local_vals[rlid.0 as usize]);
            }
            let init_args = self.ir.push_args(&init_v);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: comb_hdr,
                    args: init_args,
                },
            );

            self.cur_bb = comb_hdr;
            self.terminated = false;
            self.ir.begin_block(comb_hdr);
            let ci = self.ir.block_param(comb_hdr, 0);
            let mut cur_accs = Vec::with_capacity(reds.len());
            for ri in 0..reds.len() {
                cur_accs.push(self.ir.block_param(comb_hdr, 1 + ri));
            }
            let cmp = self.ir.push_inst(
                self.cur_bb,
                IrType::I8,
                Op::ICmp(ICmpCond::Slt, ci, actual_chunks),
            );
            let exit_args = self.ir.push_args(&cur_accs);
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: cmp,
                    then_bb: comb_body,
                    then_args: ArgRange::EMPTY,
                    else_bb: comb_exit,
                    else_args: exit_args,
                },
            );

            self.cur_bb = comb_body;
            self.terminated = false;
            self.ir.begin_block(comb_body);
            let eight = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(8));
            let byte_off = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::Mul(ci, eight));
            let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
            let next_c = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::Add(ci, one));
            let mut next_vals = Vec::with_capacity(1 + reds.len());
            next_vals.push(next_c);
            for (ri, &(rop, _, rty, pslot)) in reds.iter().enumerate() {
                let pptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(pslot));
                let slot_p = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::Add(pptr, byte_off));
                let part = self.ir.push_inst(
                    self.cur_bb,
                    self.scalar_ty(rty),
                    Op::Load {
                        ptr: slot_p,
                        offset: 0,
                    },
                );
                let combined = self.combine_reduction(rop, rty, cur_accs[ri], part);
                next_vals.push(combined);
            }
            let back_args = self.ir.push_args(&next_vals);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: comb_hdr,
                    args: back_args,
                },
            );

            self.cur_bb = comb_exit;
            self.terminated = false;
            self.ir.begin_block(comb_exit);
            for (ri, &(_, rlid, _, _)) in reds.iter().enumerate() {
                self.local_vals[rlid.0 as usize] = self.ir.block_param(comb_exit, ri);
            }
        }

        // Deterministic `collect(out)` splice across `0..actual_chunks`.
        if !collects.is_empty() {
            let col_hdr = self.ir.create_block(&[IrType::I64]);
            let col_body = self.ir.create_block(&[]);
            let col_exit = self.ir.create_block(&[]);
            let zero = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(0));
            let init_args = self.ir.push_args(&[zero]);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: col_hdr,
                    args: init_args,
                },
            );

            self.cur_bb = col_hdr;
            self.terminated = false;
            self.ir.begin_block(col_hdr);
            let ci = self.ir.block_param(col_hdr, 0);
            let cmp = self.ir.push_inst(
                self.cur_bb,
                IrType::I8,
                Op::ICmp(ICmpCond::Slt, ci, actual_chunks),
            );
            self.ir.set_term(
                self.cur_bb,
                Term::BrIf {
                    cond: cmp,
                    then_bb: col_body,
                    then_args: ArgRange::EMPTY,
                    else_bb: col_exit,
                    else_args: ArgRange::EMPTY,
                },
            );

            self.cur_bb = col_body;
            self.terminated = false;
            self.ir.begin_block(col_body);
            for &(clid, is_table, elem_size, bslot) in &collects {
                let dst = self.local_vals[clid.0 as usize];
                let bptr = self
                    .ir
                    .push_inst(self.cur_bb, IrType::Ptr, Op::SlotAddr(bslot));
                if !is_table {
                    let sz24 = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(24));
                    let off = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::Mul(ci, sz24));
                    let cvec = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(bptr, off));
                    let esz_v =
                        self.ir
                            .push_inst(self.cur_bb, IrType::I64, Op::ConstInt(elem_size as i64));
                    let app_args = self.ir.push_args(&[dst, cvec, esz_v]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::VecAppend,
                            args: app_args,
                        },
                    );
                    let drop_args = self.ir.push_args(&[cvec, esz_v]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::VecDrop,
                            args: drop_args,
                        },
                    );
                } else {
                    let eight = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(8));
                    let off = self
                        .ir
                        .push_inst(self.cur_bb, IrType::I64, Op::Mul(ci, eight));
                    let slot_p = self
                        .ir
                        .push_inst(self.cur_bb, IrType::Ptr, Op::Add(bptr, off));
                    let ctbl = self.ir.push_inst(
                        self.cur_bb,
                        IrType::Ptr,
                        Op::Load {
                            ptr: slot_p,
                            offset: 0,
                        },
                    );
                    let app_args = self.ir.push_args(&[dst, ctbl]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::TableAppend,
                            args: app_args,
                        },
                    );
                    let drop_args = self.ir.push_args(&[ctbl]);
                    self.ir.push_inst(
                        self.cur_bb,
                        IrType::Void,
                        Op::CallRuntime {
                            func: RuntimeFn::TableDrop,
                            args: drop_args,
                        },
                    );
                }
            }
            let one = self.ir.push_inst(self.cur_bb, IrType::I64, Op::ConstInt(1));
            let next_c = self
                .ir
                .push_inst(self.cur_bb, IrType::I64, Op::Add(ci, one));
            let back_args = self.ir.push_args(&[next_c]);
            self.ir.set_term(
                self.cur_bb,
                Term::Br {
                    target: col_hdr,
                    args: back_args,
                },
            );

            self.cur_bb = col_exit;
            self.terminated = false;
            self.ir.begin_block(col_exit);
        }
    }
}
