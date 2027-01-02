//! Direct Neolang `TypedBody` -> Metal 4 Shading Language (MSL) emitter (`spec/10_gpu_programming.typ`).
//!
//! Design goals:
//! - Zero overhead on CPU-only programs (never invoked when `!index.has_gpu_fns`).
//! - Emits directly from `(ProgramIndex, AstArena, TypedBody)` into a single `String` buffer:
//!   no new GPU IR, no new optimizer, no new register allocator (Apple's `MTLCompiler` handles all
//!   GPU optimization and SIMT register allocation).
//! - Conforms strictly to `noapi`'s 3-rule Shader ABI:
//!   1. `[[buffer(0)]]` = 64-bit BDA root struct (`constant Root&`).
//!   2. `[[buffer(1)]]` = global bindless `MTLResourceID` table (`constant ulong*`), emitted only when used.
//!   3. Byte-exact scalar host struct layout from Pass 1 `TypeMeta` field offsets.

use crate::ast::*;
use crate::config::CompileProfile;
use crate::lexer::Tokens;
use crate::parser::{ParserScratch, parse_body_with_scratch};
use crate::runtime::RuntimeFn;
use crate::sema::{
    CompiledShader, ConstVal, FnId, GpuIntrinsicOp, GpuPtrOp, GpuSliceOp, GpuStage, GpuTexOp,
    PolyMathOp, ProgramIndex, ResolvedCall, ResolvedField, SemaScratch, StructFieldMeta,
    StructMeta, TypeId, TypeKind, TypedBody, check_body_with_scratch,
};
use crate::span::{DiagBag, LocalInterner, LocalSymSnapshot, Span, SymId};
use std::fmt::Write as _;

/// Parsed + type-checked GPU function or dual-compiled POD helper cached for the pre-pass.
pub(crate) struct CheckedGpuFn {
    pub(crate) fid: FnId,
    pub(crate) ast: AstArena,
    pub(crate) body_stmts: IdRange,
    pub(crate) typed: TypedBody,
    pub(crate) locals: LocalSymSnapshot,
}

/// Flat O(1)-indexed table for checked GPU functions and reachable POD helpers.
pub(crate) struct CheckedGpuTable {
    pub(crate) by_fid: Vec<u32>,
    pub(crate) fns: Vec<CheckedGpuFn>,
}

impl CheckedGpuTable {
    #[inline]
    pub(crate) fn get(&self, fid: FnId) -> Option<&CheckedGpuFn> {
        let slot = *self.by_fid.get(fid.0 as usize)?;
        if slot == u32::MAX {
            None
        } else {
            Some(&self.fns[slot as usize])
        }
    }
}

#[derive(Default)]
pub(crate) struct ShaderUsage {
    pub(crate) uses_vertex_id: bool,
    pub(crate) uses_instance_id: bool,
    pub(crate) uses_base_instance: bool,
    pub(crate) uses_frag_coord: bool,
    pub(crate) uses_thread_id: bool,
    pub(crate) uses_group_id: bool,
    pub(crate) uses_local_id: bool,
    pub(crate) uses_bindless: bool,
    pub(crate) uses_atomic_cas: bool,
    pub(crate) uses_sat_mul: bool,
    pub(crate) helpers: Vec<FnId>,
    pub(crate) structs: Vec<TypeId>,
    pub(crate) slices: Vec<(TypeId, bool)>,
}

impl ShaderUsage {
    fn clear(&mut self) {
        self.uses_vertex_id = false;
        self.uses_instance_id = false;
        self.uses_base_instance = false;
        self.uses_frag_coord = false;
        self.uses_thread_id = false;
        self.uses_group_id = false;
        self.uses_local_id = false;
        self.uses_bindless = false;
        self.uses_atomic_cas = false;
        self.uses_sat_mul = false;
        self.helpers.clear();
        self.structs.clear();
        self.slices.clear();
    }
}

/// Pre-compiles every `@gpu(vertex|fragment|compute)` entry point into `index.gpu_shaders`.
/// Returns immediately with zero allocations when `!index.has_gpu_fns`.
pub fn compile_all_gpu_shaders(index: &mut ProgramIndex, full_src: &str, diags: &mut DiagBag) {
    compile_all_gpu_shaders_multi(index, &[full_src], diags);
}

/// Multi-file variant of `compile_all_gpu_shaders`, looking up each function's source text by `FileId`.
pub fn compile_all_gpu_shaders_multi(
    index: &mut ProgramIndex,
    file_srcs: &[&str],
    diags: &mut DiagBag,
) {
    if !index.has_gpu_fns {
        return;
    }

    let mut entry_fids: Vec<FnId> = Vec::new();
    let mut helper_only_fids: Vec<FnId> = Vec::new();
    let mut all_gpu_fids: Vec<FnId> = Vec::new();
    for sig in &index.fns {
        if let Some(stage) = sig.gpu_stage {
            all_gpu_fids.push(sig.id);
            if matches!(
                stage,
                GpuStage::Vertex | GpuStage::Fragment | GpuStage::Compute(_)
            ) {
                entry_fids.push(sig.id);
            } else {
                helper_only_fids.push(sig.id);
            }
        }
    }

    if all_gpu_fids.is_empty() {
        return;
    }

    let mut checked = CheckedGpuTable {
        by_fid: vec![u32::MAX; index.fns.len()],
        fns: Vec::with_capacity(all_gpu_fids.len() * 2),
    };
    {
        let mut tokens = Tokens::new();
        let mut parser_scratch = ParserScratch::new();
        let mut sema_scratch = SemaScratch::new();
        let mut local_interner = LocalInterner::new(&index.interner);

        // Check all `@gpu` functions (entries and helpers) and transitively discover called POD helpers.
        let mut queued = vec![false; index.fns.len()];
        for &fid in &all_gpu_fids {
            queued[fid.0 as usize] = true;
        }
        let mut queue: Vec<FnId> = all_gpu_fids;
        let mut q_idx = 0;
        while q_idx < queue.len() {
            let fid = queue[q_idx];
            q_idx += 1;
            let sig = &index.fns[fid.0 as usize];
            if sig.is_extern {
                continue;
            }
            tokens.clear();
            local_interner.clear();
            let mut ast = AstArena::new();
            let mut typed = TypedBody::new();

            let fsrc = file_srcs
                .get(sig.header_span.file.0 as usize)
                .copied()
                .unwrap_or_else(|| file_srcs.first().copied().unwrap_or(""));
            let parsed = parse_body_with_scratch(
                fsrc,
                sig.body_span,
                &mut tokens,
                &mut ast,
                &mut parser_scratch,
                &mut local_interner,
                diags,
            );
            check_body_with_scratch(
                fsrc,
                index,
                &local_interner,
                fid,
                &ast,
                parsed,
                &mut sema_scratch,
                &mut typed,
                diags,
            );

            // Enqueue any called user functions for dual-compilation.
            for call in &typed.call_targets {
                match *call {
                    ResolvedCall::DirectFn(callee) | ResolvedCall::UfcsFn { fid: callee, .. } => {
                        let cidx = callee.0 as usize;
                        if !index.fns[cidx].is_extern && !queued[cidx] {
                            queued[cidx] = true;
                            queue.push(callee);
                        }
                    }
                    _ => {}
                }
            }

            checked.by_fid[fid.0 as usize] = checked.fns.len() as u32;
            checked.fns.push(CheckedGpuFn {
                fid,
                ast,
                body_stmts: parsed.stmts,
                typed,
                locals: local_interner.snapshot_locals(),
            });
        }
    }

    let mut shaders: Vec<(FnId, CompiledShader)> = Vec::with_capacity(entry_fids.len());
    let mut usage = ShaderUsage::default();
    let mut fn_state = vec![0u32; index.fns.len()];
    let mut struct_state = vec![0u32; index.types.len()];
    let mut slice_seen = vec![0u32; index.types.len()];
    let mut stamp = 0u32;
    #[cfg(not(target_vendor = "apple"))]
    let mut spv_scratch = crate::gpu_spirv::SpvScratch::default();

    for &fid in &entry_fids {
        let stage = index.fns[fid.0 as usize].gpu_stage.unwrap();
        let errs_before = diags.error_count();
        usage.clear();
        stamp += 2;
        collect_fn_usage(
            index,
            &checked,
            fid,
            true,
            stamp,
            &mut fn_state,
            &mut struct_state,
            &mut slice_seen,
            &mut usage,
            diags,
        );
        if diags.error_count() > errs_before {
            continue;
        }

        #[cfg(target_vendor = "apple")]
        {
            let mut msl = String::with_capacity(2048);
            emit_entry_msl(index, &checked, fid, stage, &usage, &mut msl);
            shaders.push((fid, CompiledShader::Msl(msl)));
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let spv = crate::gpu_spirv::emit_entry_spirv(
                index,
                &checked,
                fid,
                stage,
                &usage,
                &mut spv_scratch,
            );
            shaders.push((fid, CompiledShader::Spirv(spv)));
        }
    }
    // Validate standalone `@gpu` helpers not reachable from any entry point (e.g. mutual recursion).
    for &hfid in &helper_only_fids {
        if fn_state[hfid.0 as usize] == 0 {
            usage.clear();
            stamp += 2;
            collect_fn_usage(
                index,
                &checked,
                hfid,
                false,
                stamp,
                &mut fn_state,
                &mut struct_state,
                &mut slice_seen,
                &mut usage,
                diags,
            );
        }
    }
    index.gpu_shaders = shaders;
}

pub(crate) fn is_simd_vec(sm: &StructMeta) -> bool {
    sm.is_simd && sm.simd_lane.is_some() && matches!(sm.simd_lanes, 2 | 3 | 4)
}

#[inline]
fn needs_simd_unpack(sm: &StructMeta) -> bool {
    is_simd_vec(sm)
        && (sm.simd_lanes == 3
            || (sm.simd_lanes == 4 && matches!(sm.simd_lane, Some(TypeId::I64 | TypeId::U64))))
}

fn simd_msl_type(sm: &StructMeta, packed: bool) -> &'static str {
    let lane = sm.simd_lane.unwrap_or(TypeId::F32);
    match (lane, sm.simd_lanes, packed) {
        (TypeId::F32, 2, _) => "float2",
        (TypeId::F32, 3, true) => "packed_float3",
        (TypeId::F32, 3, false) => "float3",
        (TypeId::F32, 4, _) => "float4",
        (TypeId::I8, 2, _) => "char2",
        (TypeId::I8, 3, true) => "packed_char3",
        (TypeId::I8, 3, false) => "char3",
        (TypeId::I8, 4, _) => "char4",
        (TypeId::U8, 2, _) => "uchar2",
        (TypeId::U8, 3, true) => "packed_uchar3",
        (TypeId::U8, 3, false) => "uchar3",
        (TypeId::U8, 4, _) => "uchar4",
        (TypeId::I16, 2, _) => "short2",
        (TypeId::I16, 3, true) => "packed_short3",
        (TypeId::I16, 3, false) => "short3",
        (TypeId::I16, 4, _) => "short4",
        (TypeId::U16, 2, _) => "ushort2",
        (TypeId::U16, 3, true) => "packed_ushort3",
        (TypeId::U16, 3, false) => "ushort3",
        (TypeId::U16, 4, _) => "ushort4",
        (TypeId::I32, 2, _) => "int2",
        (TypeId::I32, 3, true) => "packed_int3",
        (TypeId::I32, 3, false) => "int3",
        (TypeId::I32, 4, _) => "int4",
        (TypeId::U32, 2, _) => "uint2",
        (TypeId::U32, 3, true) => "packed_uint3",
        (TypeId::U32, 3, false) => "uint3",
        (TypeId::U32, 4, _) => "uint4",
        (TypeId::I64, 2, _) => "long2",
        (TypeId::I64, 3, true) => "packed_long3",
        (TypeId::I64, 3, false) => "long3",
        (TypeId::I64, 4, true) => "packed_long4",
        (TypeId::I64, 4, false) => "long4",
        (TypeId::U64, 2, _) => "ulong2",
        (TypeId::U64, 3, true) => "packed_ulong3",
        (TypeId::U64, 3, false) => "ulong3",
        (TypeId::U64, 4, true) => "packed_ulong4",
        (TypeId::U64, 4, false) => "ulong4",
        _ => "float4",
    }
}

pub(crate) fn is_stage_io_int(index: &ProgramIndex, typed: Option<&TypedBody>, tid: TypeId) -> bool {
    match tid {
        TypeId::BOOL
        | TypeId::I8
        | TypeId::I16
        | TypeId::I32
        | TypeId::I64
        | TypeId::U8
        | TypeId::U16
        | TypeId::U32
        | TypeId::U64 => true,
        _ if tid.0 < 16 => false,
        _ => {
            let meta = match typed {
                Some(tb) => tb.type_meta(index, tid),
                None => index.type_meta(tid),
            };
            match &meta.kind {
                TypeKind::Distinct { underlying, .. } => is_stage_io_int(index, typed, *underlying),
                TypeKind::Enum(em) => is_stage_io_int(index, typed, em.repr_ty),
                TypeKind::Flags(fm) => is_stage_io_int(index, typed, fm.repr_ty),
                TypeKind::Array { elem, .. } => is_stage_io_int(index, typed, *elem),
                TypeKind::Struct(sm) if is_simd_vec(sm) => sm
                    .simd_lane
                    .is_some_and(|l| l.is_int() || l == TypeId::BOOL),
                TypeKind::Struct(sm) => sm.fields.iter().any(|f| is_stage_io_int(index, typed, f.ty)),
                _ => false,
            }
        }
    }
}

fn gpu_natural_align(index: &ProgramIndex, typed: Option<&TypedBody>, tid: TypeId) -> u32 {
    match tid {
        TypeId::BOOL | TypeId::I8 | TypeId::U8 => 1,
        TypeId::I16 | TypeId::U16 => 2,
        TypeId::I32 | TypeId::U32 | TypeId::F32 => 4,
        TypeId::I64 | TypeId::U64 | TypeId::F64 => 8,
        _ if tid.0 < 16 => 1,
        _ => {
            let meta = match typed {
                Some(tb) => tb.type_meta(index, tid),
                None => index.type_meta(tid),
            };
            match &meta.kind {
                TypeKind::Distinct { underlying, .. } => gpu_natural_align(index, typed, *underlying),
                TypeKind::Enum(em) => gpu_natural_align(index, typed, em.repr_ty),
                TypeKind::Flags(fm) => gpu_natural_align(index, typed, fm.repr_ty),
                TypeKind::GpuPtr { .. } | TypeKind::GpuSlice { .. } => 8,
                TypeKind::Array { elem, .. } => gpu_natural_align(index, typed, *elem),
                TypeKind::Struct(sm) if is_simd_vec(sm) => {
                    let lane = sm.simd_lane.unwrap_or(TypeId::F32);
                    if sm.simd_lanes == 3 {
                        gpu_natural_align(index, typed, lane)
                    } else if sm.simd_lanes == 4 && matches!(lane, TypeId::I64 | TypeId::U64) {
                        8
                    } else {
                        meta.align.max(gpu_natural_align(index, typed, lane))
                    }
                }
                TypeKind::Struct(sm) => {
                    let mut m = 1u32;
                    for f in &sm.fields {
                        m = m.max(gpu_natural_align(index, typed, f.ty));
                    }
                    m
                }
                _ => meta.align.max(1),
            }
        }
    }
}

fn is_gpu_math_runtime(rt: RuntimeFn) -> bool {
    matches!(
        rt,
        RuntimeFn::MathSin
            | RuntimeFn::MathCos
            | RuntimeFn::MathTan
            | RuntimeFn::MathAsin
            | RuntimeFn::MathAcos
            | RuntimeFn::MathAtan
            | RuntimeFn::MathAtan2
            | RuntimeFn::MathSqrt
            | RuntimeFn::MathPow
            | RuntimeFn::MathFloor
            | RuntimeFn::MathCeil
            | RuntimeFn::MathRound
            | RuntimeFn::MathTrunc
            | RuntimeFn::MathExp
            | RuntimeFn::MathLog
            | RuntimeFn::MathLog10
            | RuntimeFn::MathSinf
            | RuntimeFn::MathCosf
            | RuntimeFn::MathTanf
            | RuntimeFn::MathAsinf
            | RuntimeFn::MathAcosf
            | RuntimeFn::MathAtanf
            | RuntimeFn::MathAtan2f
            | RuntimeFn::MathPowf
            | RuntimeFn::MathExpf
            | RuntimeFn::MathLogf
            | RuntimeFn::MathLog10f
    )
}

fn write_msl_type(
    out: &mut String,
    index: &ProgramIndex,
    typed: Option<&TypedBody>,
    tid: TypeId,
    packed_3: bool,
) {
    match tid {
        TypeId::VOID | TypeId::NEVER | TypeId::ERROR => out.push_str("void"),
        TypeId::BOOL => out.push_str("bool"),
        TypeId::I8 => out.push_str("char"),
        TypeId::I16 => out.push_str("short"),
        TypeId::I32 => out.push_str("int"),
        TypeId::I64 => out.push_str("long"),
        TypeId::U8 => out.push_str("uchar"),
        TypeId::U16 => out.push_str("ushort"),
        TypeId::U32 => out.push_str("uint"),
        TypeId::U64 => out.push_str("ulong"),
        TypeId::F32 | TypeId::F64 => out.push_str("float"),
        _ => {
            let meta = match typed {
                Some(tb) => tb.type_meta(index, tid),
                None => index.type_meta(tid),
            };
            match &meta.kind {
                TypeKind::Distinct { underlying, .. } => {
                    write_msl_type(out, index, typed, *underlying, packed_3);
                }
                TypeKind::Enum(em) => write_msl_type(out, index, typed, em.repr_ty, packed_3),
                TypeKind::Flags(fm) => write_msl_type(out, index, typed, fm.repr_ty, packed_3),
                TypeKind::Mask(lanes) => out.push_str(match *lanes {
                    2 => "bool2",
                    3 => "bool3",
                    _ => "bool4",
                }),
                TypeKind::Struct(sm) => {
                    if is_simd_vec(sm) {
                        out.push_str(simd_msl_type(sm, packed_3));
                    } else {
                        let _ = write!(out, "_neo_s_{}", tid.0);
                    }
                }
                TypeKind::GpuPtr { elem, is_rw } => {
                    out.push_str(if *is_rw { "device " } else { "device const " });
                    write_msl_type(out, index, typed, *elem, true);
                    out.push('*');
                }
                TypeKind::GpuSlice { elem, is_rw } => {
                    let rw = if *is_rw { "rw" } else { "ro" };
                    let _ = write!(out, "_neo_slice_{rw}_{}", elem.0);
                }
                TypeKind::Array { elem, len } => {
                    out.push_str("array<");
                    write_msl_type(out, index, typed, *elem, packed_3);
                    let _ = write!(out, ", {len}>");
                }
                _ => out.push_str("uint"),
            }
        }
    }
}

fn record_bad_tid(tid: TypeId, bad_tids: &mut [TypeId; 8], bad_n: &mut usize) -> bool {
    for i in 0..*bad_n {
        if bad_tids[i] == tid {
            return false;
        }
    }
    if *bad_n < bad_tids.len() {
        bad_tids[*bad_n] = tid;
        *bad_n += 1;
    }
    true
}

fn collect_type_deps(
    index: &ProgramIndex,
    typed: Option<&TypedBody>,
    tid: TypeId,
    span: Span,
    stamp: u32,
    struct_state: &mut Vec<u32>,
    slice_seen: &mut Vec<u32>,
    bad_tids: &mut [TypeId; 8],
    bad_n: &mut usize,
    usage: &mut ShaderUsage,
    diags: &mut DiagBag,
) {
    if matches!(tid, TypeId::VOID | TypeId::NEVER | TypeId::ERROR) {
        return;
    }
    if tid == TypeId::F64 {
        if record_bad_tid(tid, bad_tids, bad_n) {
            diags.error(
                span,
                "gpu.restrictions",
                "`f64` is not supported inside `@gpu` functions; use `f32` instead",
            );
        }
        return;
    }
    if matches!(tid, TypeId::STR | TypeId::REGION) {
        if record_bad_tid(tid, bad_tids, bad_n) {
            diags.error(
                span,
                "gpu.restrictions",
                "non-POD / CPU-only type is forbidden inside `@gpu` functions",
            );
        }
        return;
    }
    if tid.0 < 16 {
        return;
    }
    let meta = match typed {
        Some(tb) => tb.type_meta(index, tid),
        None => index.type_meta(tid),
    };
    match &meta.kind {
        TypeKind::Primitive => {}
        TypeKind::Distinct { underlying, .. } => {
            collect_type_deps(
                index,
                typed,
                *underlying,
                span,
                stamp,
                struct_state,
                slice_seen,
                bad_tids,
                bad_n,
                usage,
                diags,
            );
        }
        TypeKind::Enum(em) => {
            if em.has_payload {
                if record_bad_tid(tid, bad_tids, bad_n) {
                    diags.error(
                        span,
                        "gpu.restrictions",
                        "enums with payloads are forbidden inside `@gpu` functions",
                    );
                }
            } else {
                collect_type_deps(
                    index,
                    typed,
                    em.repr_ty,
                    span,
                    stamp,
                    struct_state,
                    slice_seen,
                    bad_tids,
                    bad_n,
                    usage,
                    diags,
                );
            }
        }
        TypeKind::Flags(fm) => {
            collect_type_deps(
                index,
                typed,
                fm.repr_ty,
                span,
                stamp,
                struct_state,
                slice_seen,
                bad_tids,
                bad_n,
                usage,
                diags,
            );
        }
        TypeKind::Mask(lanes) => {
            if !matches!(*lanes, 2 | 3 | 4) && record_bad_tid(tid, bad_tids, bad_n) {
                diags.error(
                    span,
                    "gpu.restrictions",
                    "wide CPU `Mask` types (>4 lanes) are forbidden inside `@gpu` functions",
                );
            }
        }
        TypeKind::Struct(sm) => {
            if sm.drop_fn.is_some() || sm.com_drop_fn.is_some() {
                if record_bad_tid(tid, bad_tids, bad_n) {
                    diags.error(
                        span,
                        "gpu.restrictions",
                        "`@drop` types are forbidden inside `@gpu` functions",
                    );
                }
                return;
            }
            if sm.is_simd {
                if !is_simd_vec(sm) {
                    if record_bad_tid(tid, bad_tids, bad_n) {
                        diags.error(
                            span,
                            "gpu.restrictions",
                            "`@simd` types with more than 4 lanes are CPU-only and forbidden inside `@gpu` functions",
                        );
                    }
                    return;
                }
                if sm.simd_lane == Some(TypeId::F64) {
                    if record_bad_tid(tid, bad_tids, bad_n) {
                        diags.error(
                            span,
                            "gpu.restrictions",
                            "`f64` `@simd` vectors are not supported inside `@gpu` functions; use `f32`",
                        );
                    }
                }
                return;
            }
            let idx = tid.0 as usize;
            if idx >= struct_state.len() {
                struct_state.resize(idx + 1, 0);
            }
            if struct_state[idx] >= stamp {
                return;
            }
            struct_state[idx] = stamp;
            if sm.repr_packed || sm.fields.iter().any(|f| f.is_packed) {
                let mut max_fa = 1u32;
                let mut unaligned = false;
                for f in &sm.fields {
                    let fa = gpu_natural_align(index, typed, f.ty);
                    max_fa = max_fa.max(fa);
                    if f.offset % fa != 0 {
                        unaligned = true;
                    }
                }
                if (unaligned || meta.size % max_fa != 0) && record_bad_tid(tid, bad_tids, bad_n) {
                    diags.error(
                        span,
                        "gpu.restrictions",
                        "`@repr(packed)` struct with unaligned fields is forbidden inside `@gpu` functions",
                    );
                }
            }
            for f in &sm.fields {
                collect_type_deps(
                    index,
                    typed,
                    f.ty,
                    span,
                    stamp,
                    struct_state,
                    slice_seen,
                    bad_tids,
                    bad_n,
                    usage,
                    diags,
                );
            }
            struct_state[idx] = stamp + 1;
            usage.structs.push(tid);
        }
        TypeKind::GpuPtr { elem, .. } => {
            collect_type_deps(
                index,
                typed,
                *elem,
                span,
                stamp,
                struct_state,
                slice_seen,
                bad_tids,
                bad_n,
                usage,
                diags,
            );
        }
        TypeKind::GpuSlice { elem, is_rw } => {
            collect_type_deps(
                index,
                typed,
                *elem,
                span,
                stamp,
                struct_state,
                slice_seen,
                bad_tids,
                bad_n,
                usage,
                diags,
            );
            let idx = elem.0 as usize;
            if idx >= slice_seen.len() {
                slice_seen.resize(idx + 1, 0);
            }
            let cur = slice_seen[idx];
            let bit = if *is_rw { 2u32 } else { 1u32 };
            let prev_bits = if cur >> 2 == stamp >> 1 { cur & 3 } else { 0 };
            if (prev_bits & bit) == 0 {
                slice_seen[idx] = ((stamp >> 1) << 2) | prev_bits | bit;
                usage.slices.push((*elem, *is_rw));
            }
        }
        TypeKind::Array { elem, .. } => {
            collect_type_deps(
                index,
                typed,
                *elem,
                span,
                stamp,
                struct_state,
                slice_seen,
                bad_tids,
                bad_n,
                usage,
                diags,
            );
        }
        _ => {
            if record_bad_tid(tid, bad_tids, bad_n) {
                diags.error(
                    span,
                    "gpu.restrictions",
                    "non-POD / CPU-only type is forbidden inside `@gpu` functions",
                );
            }
        }
    }
}

fn collect_fn_usage(
    index: &ProgramIndex,
    checked: &CheckedGpuTable,
    fid: FnId,
    is_entry: bool,
    stamp: u32,
    fn_state: &mut [u32],
    struct_state: &mut Vec<u32>,
    slice_seen: &mut Vec<u32>,
    usage: &mut ShaderUsage,
    diags: &mut DiagBag,
) {
    let fidx = fid.0 as usize;
    let sig = &index.fns[fidx];
    if fn_state[fidx] == stamp {
        diags.error(
            sig.header_span,
            "gpu.restrictions",
            "recursion is forbidden inside `@gpu` functions",
        );
        return;
    }
    if fn_state[fidx] == stamp + 1 {
        return;
    }
    fn_state[fidx] = stamp;

    let mut bad_tids = [TypeId::ERROR; 8];
    let mut bad_n = 0usize;

    for p in &sig.params {
        collect_type_deps(
            index,
            None,
            p.ty,
            p.span,
            stamp,
            struct_state,
            slice_seen,
            &mut bad_tids,
            &mut bad_n,
            usage,
            diags,
        );
    }
    collect_type_deps(
        index,
        None,
        sig.ret_ty,
        sig.header_span,
        stamp,
        struct_state,
        slice_seen,
        &mut bad_tids,
        &mut bad_n,
        usage,
        diags,
    );

    if let Some(cf) = checked.get(fid) {
        for loc in &cf.typed.locals {
            collect_type_deps(
                index,
                Some(&cf.typed),
                loc.ty,
                loc.span,
                stamp,
                struct_state,
                slice_seen,
                &mut bad_tids,
                &mut bad_n,
                usage,
                diags,
            );
        }
        for (ei, &ty) in cf.typed.expr_types.iter().enumerate() {
            if ty != TypeId::ERROR && ty != TypeId::VOID {
                collect_type_deps(
                    index,
                    Some(&cf.typed),
                    ty,
                    cf.ast.exprs[ei].span,
                    stamp,
                    struct_state,
                    slice_seen,
                    &mut bad_tids,
                    &mut bad_n,
                    usage,
                    diags,
                );
            }
        }

        for stmt in &cf.ast.stmts {
            match stmt.kind {
                StmtKind::Unsafe { .. } => {
                    if sig.gpu_stage.is_none() {
                        diags.error(
                            stmt.span,
                            "gpu.restrictions",
                            "`unsafe:` blocks are forbidden inside `@gpu` functions",
                        );
                    }
                }
                StmtKind::Defer(_) => {
                    if sig.gpu_stage.is_none() {
                        diags.error(
                            stmt.span,
                            "gpu.restrictions",
                            "`defer` is forbidden inside `@gpu` functions",
                        );
                    }
                }
                StmtKind::Parallel { .. } => diags.error(
                    stmt.span,
                    "gpu.restrictions",
                    "`parallel:` blocks are forbidden inside `@gpu` functions",
                ),
                StmtKind::ParLoop(_) => diags.error(
                    stmt.span,
                    "gpu.restrictions",
                    "`par loop` is forbidden inside `@gpu` functions",
                ),
                StmtKind::With { .. } => diags.error(
                    stmt.span,
                    "gpu.restrictions",
                    "`with` blocks are forbidden inside `@gpu` functions",
                ),
                StmtKind::Assign {
                    op: AssignOp::SaturatingMulAssign,
                    ..
                } => {
                    usage.uses_sat_mul = true;
                }
                _ => {}
            }
        }

        for expr in &cf.ast.exprs {
            match expr.kind {
                ExprKind::Unsafe { .. } => {
                    if sig.gpu_stage.is_none() {
                        diags.error(
                            expr.span,
                            "gpu.restrictions",
                            "`unsafe:` expressions are forbidden inside `@gpu` functions",
                        );
                    }
                }
                ExprKind::Spawn(_) => diags.error(
                    expr.span,
                    "gpu.restrictions",
                    "`spawn` is forbidden inside `@gpu` functions",
                ),
                ExprKind::With { .. } => diags.error(
                    expr.span,
                    "gpu.restrictions",
                    "`with` expressions are forbidden inside `@gpu` functions",
                ),
                ExprKind::Binary(BinOp::SaturatingMul, ..) => {
                    usage.uses_sat_mul = true;
                }
                _ => {}
            }
        }

        for (ei, call) in cf.typed.call_targets.iter().enumerate() {
            let espan = cf.ast.exprs[ei].span;
            match *call {
                ResolvedCall::GpuIntrinsic(op) => match op {
                    GpuIntrinsicOp::VertexId => usage.uses_vertex_id = true,
                    GpuIntrinsicOp::InstanceId => usage.uses_instance_id = true,
                    GpuIntrinsicOp::BaseInstance => usage.uses_base_instance = true,
                    GpuIntrinsicOp::FragCoord => usage.uses_frag_coord = true,
                    GpuIntrinsicOp::ThreadId => usage.uses_thread_id = true,
                    GpuIntrinsicOp::GroupId => usage.uses_group_id = true,
                    GpuIntrinsicOp::LocalId => usage.uses_local_id = true,
                    GpuIntrinsicOp::GroupBarrier => {}
                },
                ResolvedCall::GpuTexMethod { .. } => {
                    usage.uses_bindless = true;
                }
                ResolvedCall::GpuPtrMethod {
                    op: GpuPtrOp::AtomicCas,
                    ..
                } => {
                    usage.uses_atomic_cas = true;
                }
                ResolvedCall::DirectFn(callee) | ResolvedCall::UfcsFn { fid: callee, .. } => {
                    if index.fns[callee.0 as usize].is_extern {
                        if sig.gpu_stage.is_none() {
                            diags.error(
                                espan,
                                "gpu.restrictions",
                                "calling `extern:` functions is forbidden inside `@gpu` functions",
                            );
                        }
                    } else if fn_state[callee.0 as usize] != stamp + 1 {
                        collect_fn_usage(
                            index,
                            checked,
                            callee,
                            false,
                            stamp,
                            fn_state,
                            struct_state,
                            slice_seen,
                            usage,
                            diags,
                        );
                    }
                }
                ResolvedCall::ContainerInit(_) => {
                    if sig.gpu_stage.is_none() {
                        diags.error(
                            espan,
                            "gpu.restrictions",
                            "heap container allocation is forbidden inside `@gpu` functions",
                        );
                    }
                }
                ResolvedCall::SoaLoad { .. } | ResolvedCall::SoaStore { .. } => diags.error(
                    espan,
                    "gpu.restrictions",
                    "`Soa` operations are CPU-only and forbidden inside `@gpu` functions",
                ),
                ResolvedCall::IndirectFn { .. } => diags.error(
                    espan,
                    "gpu.restrictions",
                    "indirect function pointer calls are forbidden inside `@gpu` functions",
                ),
                ResolvedCall::HeapAlloc { .. }
                | ResolvedCall::HeapFree { .. }
                | ResolvedCall::BuiltinPrint { .. }
                | ResolvedCall::BuiltinFormat
                | ResolvedCall::BuiltinFmt
                | ResolvedCall::BuiltinDebug
                | ResolvedCall::UfcsDebug(_)
                | ResolvedCall::StringStatic(_)
                | ResolvedCall::StringMethod { .. }
                | ResolvedCall::VecMethod { .. }
                | ResolvedCall::MapMethod { .. }
                | ResolvedCall::TableMethod { .. }
                | ResolvedCall::RegionMethod { .. }
                | ResolvedCall::TaskJoin(_)
                | ResolvedCall::TaskJoinAll { .. }
                | ResolvedCall::VtableCall { .. }
                | ResolvedCall::ObjcCall { .. }
                | ResolvedCall::AsmIntrinsic { .. } => diags.error(
                    espan,
                    "gpu.restrictions",
                    "CPU-only operation is forbidden inside `@gpu` functions",
                ),
                ResolvedCall::Runtime(rt) | ResolvedCall::UfcsRuntime { func: rt, .. } => {
                    if !is_gpu_math_runtime(rt) {
                        diags.error(
                            espan,
                            "gpu.restrictions",
                            "non-math runtime call is forbidden inside `@gpu` functions",
                        );
                    }
                }
                _ => {}
            }
        }
    }

    fn_state[fidx] = stamp + 1;
    if !is_entry {
        usage.helpers.push(fid);
    }
}

fn sort_field_indices_by_offset(fields: &[StructFieldMeta], order: &mut [usize]) {
    let n = fields.len();
    for i in 0..n {
        order[i] = i;
    }
    // Insertion sort: zero allocations, optimal for small struct field counts.
    for i in 1..n {
        let key = order[i];
        let key_off = fields[key].offset;
        let mut j = i;
        while j > 0 && fields[order[j - 1]].offset > key_off {
            order[j] = order[j - 1];
            j -= 1;
        }
        order[j] = key;
    }
}

#[inline]
fn fields_are_offset_sorted(fields: &[StructFieldMeta]) -> bool {
    for i in 1..fields.len() {
        if fields[i - 1].offset > fields[i].offset {
            return false;
        }
    }
    true
}

fn emit_struct_def(
    out: &mut String,
    index: &ProgramIndex,
    stid: TypeId,
    size: u32,
    fields: &[StructFieldMeta],
    is_stage_io: bool,
) {
    let _ = writeln!(out, "struct _neo_s_{} {{", stid.0);
    let mut stack_order = [0usize; 32];
    let mut heap_order = Vec::new();
    let sorted = fields_are_offset_sorted(fields);
    let order_slice: &[usize] = if sorted {
        &[]
    } else if fields.len() <= 32 {
        sort_field_indices_by_offset(fields, &mut stack_order[..fields.len()]);
        &stack_order[..fields.len()]
    } else {
        heap_order.resize(fields.len(), 0);
        sort_field_indices_by_offset(fields, &mut heap_order);
        &heap_order
    };

    let mut cursor: u32 = 0;
    let mut pad_idx = 0u32;
    let mut marked_pos = false;
    for i in 0..fields.len() {
        let f = &fields[if sorted { i } else { order_slice[i] }];
        if !is_stage_io && f.offset > cursor {
            let gap = f.offset - cursor;
            let _ = writeln!(out, "    uchar _pad{pad_idx}[{gap}];");
            pad_idx += 1;
        }
        let fname = index.interner.resolve(f.name);
        let fmeta = index.type_meta(f.ty);
        out.push_str("    ");
        write_msl_type(out, index, None, f.ty, !is_stage_io);
        if is_stage_io && !marked_pos && (fname == "pos" || fname == "position") {
            let _ = writeln!(out, " _f_{fname} [[position]];");
            marked_pos = true;
        } else if is_stage_io && is_stage_io_int(index, None, f.ty) {
            let _ = writeln!(out, " _f_{fname} [[flat]];");
        } else {
            let _ = writeln!(out, " _f_{fname};");
        }
        cursor = f.offset + fmeta.size;
    }
    if !is_stage_io && size > cursor {
        let gap = size - cursor;
        let _ = writeln!(out, "    uchar _pad_end[{gap}];");
    }
    out.push_str("};\n\n");
}

#[allow(dead_code)]
fn emit_entry_msl(
    index: &ProgramIndex,
    checked: &CheckedGpuTable,
    entry_fid: FnId,
    stage: GpuStage,
    usage: &ShaderUsage,
    out: &mut String,
) {
    let sig = &index.fns[entry_fid.0 as usize];
    let stage_io_struct = match stage {
        GpuStage::Vertex => {
            let mut rt = sig.ret_ty;
            while let TypeKind::Distinct { underlying, .. } = index.type_meta(rt).kind {
                rt = underlying;
            }
            if matches!(index.type_meta(rt).kind, TypeKind::Struct(_)) {
                Some(rt)
            } else {
                None
            }
        }
        GpuStage::Fragment => sig.params.first().and_then(|p| {
            let mut pt = p.ty;
            while let TypeKind::Distinct { underlying, .. } = index.type_meta(pt).kind {
                pt = underlying;
            }
            if matches!(index.type_meta(pt).kind, TypeKind::Struct(_)) {
                Some(pt)
            } else {
                None
            }
        }),
        _ => None,
    };

    out.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");

    if usage.uses_atomic_cas {
        out.push_str(
            "inline uint _noapi_cas_u32(device uint* p, uint expected, uint desired) {\n\
                 uint cur = expected;\n\
                 while (!atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_uint*>(p), &cur, desired, memory_order_relaxed, memory_order_relaxed) && cur == expected) {}\n\
                 return cur;\n\
             }\n\
             inline int _noapi_cas_i32(device int* p, int expected, int desired) {\n\
                 int cur = expected;\n\
                 while (!atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_int*>(p), &cur, desired, memory_order_relaxed, memory_order_relaxed) && cur == expected) {}\n\
                 return cur;\n\
             }\n\n",
        );
    }

    if usage.uses_sat_mul {
        out.push_str(
            "inline char _neo_mulsat(char a, char b) { long p = (long)a * (long)b; return (char)clamp(p, -128l, 127l); }\n\
             inline uchar _neo_mulsat(uchar a, uchar b) { ulong p = (ulong)a * (ulong)b; return (uchar)min(p, 255ul); }\n\
             inline short _neo_mulsat(short a, short b) { long p = (long)a * (long)b; return (short)clamp(p, -32768l, 32767l); }\n\
             inline ushort _neo_mulsat(ushort a, ushort b) { ulong p = (ulong)a * (ulong)b; return (ushort)min(p, 65535ul); }\n\
             inline int _neo_mulsat(int a, int b) { long p = (long)a * (long)b; return (int)clamp(p, -2147483648l, 2147483647l); }\n\
             inline uint _neo_mulsat(uint a, uint b) { ulong p = (ulong)a * (ulong)b; return (uint)min(p, 4294967295ul); }\n\
             inline ulong _neo_mulsat(ulong a, ulong b) { if (b != 0ul && a > (~0ul) / b) return ~0ul; return a * b; }\n\
             inline long _neo_mulsat(long a, long b) {\n\
                 if (a == 0l || b == 0l) return 0l;\n\
                 bool neg = (a < 0l) != (b < 0l);\n\
                 ulong ua = a < 0l ? (0ul - (ulong)a) : (ulong)a;\n\
                 ulong ub = b < 0l ? (0ul - (ulong)b) : (ulong)b;\n\
                 ulong lim = neg ? 9223372036854775808ul : 9223372036854775807ul;\n\
                 if (ua > lim / ub) return neg ? (-9223372036854775807l - 1l) : 9223372036854775807l;\n\
                 return (long)((ulong)a * (ulong)b);\n\
             }\n\
             template<typename T> inline vec<T, 2> _neo_mulsat(vec<T, 2> a, vec<T, 2> b) { return vec<T, 2>(_neo_mulsat(a[0], b[0]), _neo_mulsat(a[1], b[1])); }\n\
             template<typename T> inline vec<T, 3> _neo_mulsat(vec<T, 3> a, vec<T, 3> b) { return vec<T, 3>(_neo_mulsat(a[0], b[0]), _neo_mulsat(a[1], b[1]), _neo_mulsat(a[2], b[2])); }\n\
             template<typename T> inline vec<T, 4> _neo_mulsat(vec<T, 4> a, vec<T, 4> b) { return vec<T, 4>(_neo_mulsat(a[0], b[0]), _neo_mulsat(a[1], b[1]), _neo_mulsat(a[2], b[2]), _neo_mulsat(a[3], b[3])); }\n\n",
        );
    }

    if usage.uses_bindless {
        out.push_str(
            "template<typename T> struct _noapi_box { T t; };\n\
             template<typename T>\n\
             inline T _noapi_get(constant ulong* table, uint slot) {\n\
                 ulong id = table[slot];\n\
                 return (*(thread const _noapi_box<T>*)&id).t;\n\
             }\n\n",
        );
    }

    if index.profile == CompileProfile::Sandbox {
        if !usage.slices.is_empty() {
            out.push_str(
                "template<typename R, typename S>\n\
                 inline R _neo_slice_get(S s, ulong idx) { if (idx < s.len) return s.ptr[idx]; return R{}; }\n\n",
            );
        }
        out.push_str(
            "template<typename R, typename A>\n\
             inline R _neo_arr_get(A a, ulong idx, ulong n) { if (idx < n) return a[idx]; return R{}; }\n\n",
        );
    }

    // Emit slice wrapper structs (already deduped by `(elem, is_rw)`).
    for &(elem, is_rw) in &usage.slices {
        let mut ue = elem;
        while let TypeKind::Distinct { underlying, .. } = index.type_meta(ue).kind {
            ue = underlying;
        }
        if matches!(index.type_meta(ue).kind, TypeKind::Struct(ref sm) if !is_simd_vec(sm)) {
            let _ = writeln!(out, "struct _neo_s_{};", ue.0);
        }
        let rw = if is_rw { "rw" } else { "ro" };
        let ptr_qual = if is_rw { "device" } else { "device const" };
        let _ = write!(out, "struct _neo_slice_{rw}_{} {{ {ptr_qual} ", elem.0);
        write_msl_type(out, index, None, elem, true);
        out.push_str("* ptr; ulong len; };\n");
    }
    if !usage.slices.is_empty() {
        out.push('\n');
    }

    // Emit reachable POD structs in topological order with byte-exact TypeMeta offsets.
    for &stid in &usage.structs {
        let meta = index.type_meta(stid);
        let TypeKind::Struct(ref sm) = meta.kind else {
            continue;
        };
        emit_struct_def(
            out,
            index,
            stid,
            meta.size,
            &sm.fields,
            stage_io_struct == Some(stid),
        );
    }

    // Emit reachable helper functions (dual-compiled pure-POD CPU + `@gpu` helpers).
    for &hfid in &usage.helpers {
        if hfid == entry_fid {
            continue;
        }
        if let Some(cf) = checked.get(hfid) {
            emit_helper_fn(index, cf, usage, out);
        }
    }

    // Emit the entry point itself.
    if let Some(cf) = checked.get(entry_fid) {
        emit_entry_fn(index, cf, stage, usage, out);
    }
}

fn emit_helper_fn(index: &ProgramIndex, cf: &CheckedGpuFn, usage: &ShaderUsage, out: &mut String) {
    let sig = &index.fns[cf.fid.0 as usize];
    out.push_str("inline ");
    write_msl_type(out, index, Some(&cf.typed), sig.ret_ty, false);
    let _ = write!(out, " _neo_fn_{}(", cf.fid.0);
    for (i, p) in sig.params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let pname = index.interner.resolve(p.name);
        if p.mode == ParamMode::Mut {
            out.push_str("thread ");
            write_msl_type(out, index, Some(&cf.typed), p.ty, false);
            let _ = write!(out, "& _v_{pname}");
        } else {
            write_msl_type(out, index, Some(&cf.typed), p.ty, false);
            let _ = write!(out, " _v_{pname}");
        }
    }
    if usage.uses_bindless {
        if !sig.params.is_empty() {
            out.push_str(", ");
        }
        out.push_str("constant ulong* _noapi_res");
    }
    out.push_str(") {\n");
    let mut emitter = BodyEmitter {
        index,
        cf,
        usage,
        is_entry: false,
        out,
        pre: String::new(),
        post: String::new(),
        tmp_id: 0,
        indent: 1,
    };
    emitter.emit_stmts(cf.body_stmts);
    emitter.out.push_str("}\n\n");
}

fn emit_entry_fn(
    index: &ProgramIndex,
    cf: &CheckedGpuFn,
    stage: GpuStage,
    usage: &ShaderUsage,
    out: &mut String,
) {
    let sig = &index.fns[cf.fid.0 as usize];
    let name = index.interner.resolve(sig.name);
    let qual = match stage {
        GpuStage::Vertex => "vertex",
        GpuStage::Fragment => "fragment",
        GpuStage::Compute(_) => "kernel",
        GpuStage::Helper => return,
    };

    out.push_str(qual);
    out.push(' ');
    if matches!(stage, GpuStage::Compute(_)) {
        out.push_str("void");
    } else {
        write_msl_type(out, index, Some(&cf.typed), sig.ret_ty, false);
    }
    let _ = write!(out, " {name}(");
    let mut first = true;

    for (i, p) in sig.params.iter().enumerate() {
        if !first {
            out.push_str(", ");
        }
        first = false;
        let pname = index.interner.resolve(p.name);
        let mut pt = p.ty;
        while let TypeKind::Distinct { underlying, .. } = index.type_meta(pt).kind {
            pt = underlying;
        }
        match (stage, i, &index.type_meta(pt).kind) {
            (_, _, TypeKind::GpuPtr { elem, is_rw }) => {
                out.push_str(if *is_rw { "device " } else { "constant " });
                write_msl_type(out, index, Some(&cf.typed), *elem, true);
                let _ = write!(out, "& _v_{pname} [[buffer(0)]]");
            }
            (GpuStage::Fragment, 0, _) => {
                write_msl_type(out, index, Some(&cf.typed), p.ty, false);
                let _ = write!(out, " _v_{pname} [[stage_in]]");
            }
            _ => {
                write_msl_type(out, index, Some(&cf.typed), p.ty, false);
                let _ = write!(out, " _v_{pname}");
            }
        }
    }

    let builtins: [(bool, &str); 8] = [
        (usage.uses_bindless, "constant ulong* _noapi_res [[buffer(1)]]"),
        (usage.uses_vertex_id, "uint _neo_vid [[vertex_id]]"),
        (usage.uses_instance_id, "uint _neo_iid [[instance_id]]"),
        (usage.uses_base_instance, "uint _neo_bi [[base_instance]]"),
        (usage.uses_frag_coord, "float4 _neo_frag_coord [[position]]"),
        (usage.uses_thread_id, "uint3 _neo_tid [[thread_position_in_grid]]"),
        (usage.uses_group_id, "uint3 _neo_gid [[threadgroup_position_in_grid]]"),
        (usage.uses_local_id, "uint3 _neo_lid [[thread_position_in_threadgroup]]"),
    ];
    for (used, decl) in builtins {
        if used {
            if !first {
                out.push_str(", ");
            }
            first = false;
            out.push_str(decl);
        }
    }

    out.push_str(") {\n");
    let mut emitter = BodyEmitter {
        index,
        cf,
        usage,
        is_entry: true,
        out,
        pre: String::new(),
        post: String::new(),
        tmp_id: 0,
        indent: 1,
    };
    emitter.emit_stmts(cf.body_stmts);
    emitter.out.push_str("}\n");
}

fn runtime_math_msl_name(rt: RuntimeFn) -> &'static str {
    match rt {
        RuntimeFn::MathSin | RuntimeFn::MathSinf => "sin",
        RuntimeFn::MathCos | RuntimeFn::MathCosf => "cos",
        RuntimeFn::MathTan | RuntimeFn::MathTanf => "tan",
        RuntimeFn::MathAsin | RuntimeFn::MathAsinf => "asin",
        RuntimeFn::MathAcos | RuntimeFn::MathAcosf => "acos",
        RuntimeFn::MathAtan | RuntimeFn::MathAtanf => "atan",
        RuntimeFn::MathAtan2 | RuntimeFn::MathAtan2f => "atan2",
        RuntimeFn::MathSqrt => "sqrt",
        RuntimeFn::MathPow | RuntimeFn::MathPowf => "pow",
        RuntimeFn::MathFloor => "floor",
        RuntimeFn::MathCeil => "ceil",
        RuntimeFn::MathRound => "round",
        RuntimeFn::MathTrunc => "trunc",
        RuntimeFn::MathExp | RuntimeFn::MathExpf => "exp",
        RuntimeFn::MathLog | RuntimeFn::MathLogf => "log",
        RuntimeFn::MathLog10 | RuntimeFn::MathLog10f => "log10",
        _ => "sin",
    }
}

struct BodyEmitter<'a> {
    index: &'a ProgramIndex,
    cf: &'a CheckedGpuFn,
    usage: &'a ShaderUsage,
    is_entry: bool,
    out: &'a mut String,
    pre: String,
    post: String,
    tmp_id: u32,
    indent: usize,
}

#[derive(Clone, Copy)]
enum MslPlaceStep {
    Field { eid: ExprId, base: ExprId, sym: SymId },
    Index { base: ExprId, idx: ExprId },
}

fn push_indent(buf: &mut String, indent: usize) {
    for _ in 0..indent {
        buf.push_str("    ");
    }
}

impl<'a> BodyEmitter<'a> {
    fn next_tmp(&mut self) -> u32 {
        let id = self.tmp_id;
        self.tmp_id += 1;
        id
    }

    fn write_indent(&mut self) {
        push_indent(self.out, self.indent);
    }

    fn flush_pre_post(&mut self, mark: usize) {
        if !self.pre.is_empty() {
            self.out.insert_str(mark, &self.pre);
            self.pre.clear();
        }
        if !self.post.is_empty() {
            self.out.push_str(&self.post);
            self.post.clear();
        }
    }

    fn tmeta(&self, tid: TypeId) -> &'a crate::sema::TypeMeta {
        self.cf.typed.type_meta(self.index, tid)
    }

    fn unwrap_distinct(&self, mut tid: TypeId) -> TypeId {
        loop {
            if tid.0 < 16 {
                return tid;
            }
            match &self.tmeta(tid).kind {
                TypeKind::Distinct { underlying, .. } => tid = *underlying,
                TypeKind::Enum(em) => tid = em.repr_ty,
                TypeKind::Flags(fm) => tid = fm.repr_ty,
                _ => return tid,
            }
        }
    }

    fn is_entry_root_ref(&self, eid: ExprId) -> bool {
        if !self.is_entry {
            return false;
        }
        let mut cur = eid;
        while let ExprKind::Paren(inner) = self.cf.ast.expr(cur).kind {
            cur = inner;
        }
        if let Some(lid) = self.cf.typed.expr_locals.get(cur.0 as usize).copied().flatten() {
            let sig = &self.index.fns[self.cf.fid.0 as usize];
            if (lid.0 as usize) < sig.params.len() {
                let pu = self.unwrap_distinct(sig.params[lid.0 as usize].ty);
                return matches!(self.tmeta(pu).kind, TypeKind::GpuPtr { .. });
            }
        }
        false
    }

    fn unsigned_msl_type(&self, tid: TypeId) -> Option<&'static str> {
        let u = self.unwrap_distinct(tid);
        match u {
            TypeId::I8 => Some("uchar"),
            TypeId::I16 => Some("ushort"),
            TypeId::I32 => Some("uint"),
            TypeId::I64 => Some("ulong"),
            _ => match &self.tmeta(u).kind {
                TypeKind::Struct(sm) if is_simd_vec(sm) => {
                    match (sm.simd_lane.unwrap_or(TypeId::F32), sm.simd_lanes) {
                        (TypeId::I8, 2) => Some("uchar2"),
                        (TypeId::I8, 3) => Some("uchar3"),
                        (TypeId::I8, 4) => Some("uchar4"),
                        (TypeId::I16, 2) => Some("ushort2"),
                        (TypeId::I16, 3) => Some("ushort3"),
                        (TypeId::I16, 4) => Some("ushort4"),
                        (TypeId::I32, 2) => Some("uint2"),
                        (TypeId::I32, 3) => Some("uint3"),
                        (TypeId::I32, 4) => Some("uint4"),
                        (TypeId::I64, 2) => Some("ulong2"),
                        (TypeId::I64, 3) => Some("ulong3"),
                        (TypeId::I64, 4) => Some("ulong4"),
                        _ => None,
                    }
                }
                _ => None,
            },
        }
    }

    fn is_float_ty(&self, tid: TypeId) -> bool {
        let u = self.unwrap_distinct(tid);
        matches!(u, TypeId::F32 | TypeId::F64)
            || matches!(
                self.tmeta(u).kind,
                TypeKind::Struct(ref sm)
                    if is_simd_vec(sm) && matches!(sm.simd_lane, Some(TypeId::F32 | TypeId::F64))
            )
    }

    fn is_simd_ty(&self, tid: TypeId) -> bool {
        let u = self.unwrap_distinct(tid);
        matches!(self.tmeta(u).kind, TypeKind::Struct(ref sm) if is_simd_vec(sm))
    }

    fn write_ty(&mut self, tid: TypeId) {
        write_msl_type(self.out, self.index, Some(&self.cf.typed), tid, false);
    }

    fn emit_int_lit(&mut self, v: i128, tid: TypeId) {
        let u = self.unwrap_distinct(tid);
        match u {
            TypeId::BOOL => self.out.push_str(if v != 0 { "true" } else { "false" }),
            TypeId::U32 => {
                let _ = write!(self.out, "{}u", v as u32);
            }
            TypeId::U64 => {
                let _ = write!(self.out, "{}ul", v as u64);
            }
            TypeId::I64 => {
                let iv = v as i64;
                if iv == i64::MIN {
                    self.out.push_str("(-9223372036854775807l - 1l)");
                } else {
                    let _ = write!(self.out, "{iv}l");
                }
            }
            TypeId::I32 => {
                let iv = v as i32;
                if iv == i32::MIN {
                    self.out.push_str("(-2147483647 - 1)");
                } else {
                    let _ = write!(self.out, "{iv}");
                }
            }
            TypeId::I8 => {
                let _ = write!(self.out, "static_cast<char>({})", v as i8);
            }
            TypeId::U8 => {
                let _ = write!(self.out, "static_cast<uchar>({})", v as u8);
            }
            TypeId::I16 => {
                let _ = write!(self.out, "static_cast<short>({})", v as i16);
            }
            TypeId::U16 => {
                let _ = write!(self.out, "static_cast<ushort>({})", v as u16);
            }
            TypeId::F32 | TypeId::F64 => {
                let _ = write!(self.out, "{:.1}f", v as f32);
            }
            _ => {
                let _ = write!(self.out, "{v}");
            }
        }
    }

    fn emit_float_lit(&mut self, v: f64) {
        let f = v as f32;
        if f.is_finite() && f.fract() == 0.0 {
            let _ = write!(self.out, "{f:.1}f");
        } else {
            let _ = write!(self.out, "{f}f");
        }
    }

    fn emit_const_val(&mut self, cv: ConstVal, tid: TypeId) {
        match cv {
            ConstVal::Int(v) => self.emit_int_lit(v as i128, tid),
            ConstVal::Float(v) => self.emit_float_lit(v),
            ConstVal::Bool(b) => self.out.push_str(if b { "true" } else { "false" }),
            ConstVal::Aggregate(agg_idx) => {
                let u = self.unwrap_distinct(tid);
                let agg_len = self.index.const_aggregates[agg_idx as usize].len();
                match &self.tmeta(u).kind {
                    TypeKind::Struct(sm) if is_simd_vec(sm) => {
                        let vty = simd_msl_type(sm, false);
                        let lane_ty = sm.simd_lane.unwrap_or(TypeId::F32);
                        let _ = write!(self.out, "{vty}(");
                        for i in 0..agg_len {
                            if i > 0 {
                                self.out.push_str(", ");
                            }
                            let elem_cv = self.index.const_aggregates[agg_idx as usize][i];
                            self.emit_const_val(elem_cv, lane_ty);
                        }
                        self.out.push(')');
                    }
                    TypeKind::Struct(sm) => {
                        let _ = write!(self.out, "_neo_s_{}{{", u.0);
                        let n = sm.fields.len();
                        let sorted = fields_are_offset_sorted(&sm.fields);
                        let mut stack_order = [0usize; 32];
                        let mut heap_order = Vec::new();
                        let ord: &[usize] = if sorted {
                            &[]
                        } else if n <= 32 {
                            sort_field_indices_by_offset(&sm.fields, &mut stack_order[..n]);
                            &stack_order[..n]
                        } else {
                            heap_order.resize(n, 0);
                            sort_field_indices_by_offset(&sm.fields, &mut heap_order);
                            &heap_order
                        };
                        for out_i in 0..n {
                            let fi = if sorted { out_i } else { ord[out_i] };
                            let f = &sm.fields[fi];
                            if out_i > 0 {
                                self.out.push_str(", ");
                            }
                            let fname = self.index.interner.resolve(f.name);
                            let _ = write!(self.out, "._f_{fname} = ");
                            if fi < agg_len {
                                let fcv = self.index.const_aggregates[agg_idx as usize][fi];
                                self.emit_const_val(fcv, f.ty);
                            } else {
                                self.out.push_str("{}");
                            }
                        }
                        self.out.push('}');
                    }
                    TypeKind::Array { elem, .. } => {
                        let elem_ty = *elem;
                        self.write_ty(u);
                        self.out.push('{');
                        for i in 0..agg_len {
                            if i > 0 {
                                self.out.push_str(", ");
                            }
                            let ecv = self.index.const_aggregates[agg_idx as usize][i];
                            self.emit_const_val(ecv, elem_ty);
                        }
                        self.out.push('}');
                    }
                    _ => self.out.push_str("{}"),
                }
            }
            ConstVal::Str(_) => self.out.push('0'),
        }
    }

    fn emit_simd_field_suffix(&mut self, eid: ExprId, fsym: SymId) {
        const LANE_CH: [char; 4] = ['x', 'y', 'z', 'w'];
        match self.cf.typed.field_targets[eid.0 as usize] {
            ResolvedField::Swizzle { lanes, perm, .. } => {
                let n = (lanes as usize).min(4);
                for i in 0..n {
                    self.out.push(LANE_CH[(perm[i] as usize).min(3)]);
                }
            }
            ResolvedField::StructField { offset, field_ty } => {
                let lane = (offset / self.tmeta(field_ty).size.max(1)) as usize;
                self.out.push(LANE_CH[lane.min(3)]);
            }
            _ => {
                self.out
                    .push_str(self.cf.locals.resolve(&self.index.interner, fsym));
            }
        }
    }

    fn emit_stmts(&mut self, range: IdRange) {
        let start = range.start as usize;
        let end = start + range.len as usize;
        for i in start..end {
            let sid = self.cf.ast.stmt_ids[i];
            self.emit_stmt(sid);
        }
    }

    fn emit_assign_rhs(&mut self, lv: &str, op: AssignOp, target_ty: TypeId, val: &str) {
        if matches!(
            op,
            AssignOp::WrappingAddAssign
                | AssignOp::WrappingSubAssign
                | AssignOp::WrappingMulAssign
        ) && let Some(uty) = self.unsigned_msl_type(target_ty)
        {
            let bin = match op {
                AssignOp::WrappingAddAssign => "+",
                AssignOp::WrappingSubAssign => "-",
                AssignOp::WrappingMulAssign => "*",
                _ => unreachable!(),
            };
            self.out.push_str(lv);
            if self.is_simd_ty(target_ty) {
                self.out.push_str(" = ");
                self.write_ty(target_ty);
                let _ = writeln!(self.out, "({uty}({lv}) {bin} {uty}({val}));");
            } else {
                self.out.push_str(" = static_cast<");
                self.write_ty(target_ty);
                let _ = writeln!(
                    self.out,
                    ">(static_cast<{uty}>({lv}) {bin} static_cast<{uty}>({val}));"
                );
            }
            return;
        }
        if matches!(
            op,
            AssignOp::SaturatingAddAssign
                | AssignOp::SaturatingSubAssign
                | AssignOp::SaturatingMulAssign
        ) && !self.is_float_ty(target_ty)
        {
            let fname = match op {
                AssignOp::SaturatingAddAssign => "addsat",
                AssignOp::SaturatingSubAssign => "subsat",
                AssignOp::SaturatingMulAssign => "_neo_mulsat",
                _ => unreachable!(),
            };
            if self.is_simd_ty(target_ty) {
                let _ = write!(self.out, "{lv} = {fname}({lv}, ");
                self.write_ty(target_ty);
                let _ = writeln!(self.out, "({val}));");
            } else {
                let _ = write!(self.out, "{lv} = {fname}({lv}, static_cast<");
                self.write_ty(target_ty);
                let _ = writeln!(self.out, ">({val}));");
            }
            return;
        }
        let op_s = match op {
            AssignOp::Assign => " = ",
            AssignOp::AddAssign | AssignOp::WrappingAddAssign | AssignOp::SaturatingAddAssign => {
                " += "
            }
            AssignOp::SubAssign | AssignOp::WrappingSubAssign | AssignOp::SaturatingSubAssign => {
                " -= "
            }
            AssignOp::MulAssign | AssignOp::WrappingMulAssign | AssignOp::SaturatingMulAssign => {
                " *= "
            }
            AssignOp::DivAssign => " /= ",
            AssignOp::RemAssign => " %= ",
            AssignOp::BitAndAssign => " &= ",
            AssignOp::BitOrAssign => " |= ",
            AssignOp::BitXorAssign => " ^= ",
            AssignOp::ShlAssign => " <<= ",
            AssignOp::ShrAssign => " >>= ",
        };
        let _ = writeln!(self.out, "{lv}{op_s}{val};");
    }

    fn emit_assign_impl(
        &mut self,
        target: ExprId,
        op: AssignOp,
        value: Option<ExprId>,
        rhs_override: Option<&str>,
    ) {
        let target_ty = self.cf.typed.expr_types[target.0 as usize];
        let mut steps_stack = [MslPlaceStep::Field {
            eid: target,
            base: target,
            sym: SymId::INVALID,
        }; 16];
        let mut steps_heap: Vec<MslPlaceStep> = Vec::new();
        let mut nsteps = 0usize;
        let mut cur = target;
        loop {
            match self.cf.ast.expr(cur).kind {
                ExprKind::Paren(inner) => cur = inner,
                ExprKind::Field(base, sym) => {
                    let st = MslPlaceStep::Field {
                        eid: cur,
                        base,
                        sym,
                    };
                    if !steps_heap.is_empty() {
                        steps_heap.push(st);
                    } else if nsteps < steps_stack.len() {
                        steps_stack[nsteps] = st;
                    } else {
                        steps_heap.extend_from_slice(&steps_stack);
                        steps_heap.push(st);
                    }
                    nsteps += 1;
                    cur = base;
                }
                ExprKind::Index(base, idx) => {
                    let st = MslPlaceStep::Index { base, idx };
                    if !steps_heap.is_empty() {
                        steps_heap.push(st);
                    } else if nsteps < steps_stack.len() {
                        steps_stack[nsteps] = st;
                    } else {
                        steps_heap.extend_from_slice(&steps_stack);
                        steps_heap.push(st);
                    }
                    nsteps += 1;
                    cur = base;
                }
                _ => break,
            }
        }
        let root_expr = cur;
        let steps: &mut [MslPlaceStep] = if steps_heap.is_empty() {
            &mut steps_stack[..nsteps]
        } else {
            &mut steps_heap
        };
        steps.reverse();

        let is_sandbox = self.index.profile == CompileProfile::Sandbox;
        let mut last_slice_step = None;
        if is_sandbox {
            for (si, st) in steps.iter().enumerate() {
                if let MslPlaceStep::Index { base, .. } = *st {
                    let bu = self.unwrap_distinct(self.cf.typed.expr_types[base.0 as usize]);
                    if matches!(self.tmeta(bu).kind, TypeKind::GpuSlice { .. }) {
                        last_slice_step = Some(si);
                    }
                }
            }
        }
        let check_from = last_slice_step.map_or(0, |k| k + 1);
        let mut has_guarded_arr = false;
        if is_sandbox {
            for st in &steps[check_from..] {
                if let MslPlaceStep::Index { base, .. } = *st {
                    let bu = self.unwrap_distinct(self.cf.typed.expr_types[base.0 as usize]);
                    if matches!(self.tmeta(bu).kind, TypeKind::Array { .. })
                        || matches!(self.tmeta(bu).kind, TypeKind::Struct(ref sm) if is_simd_vec(sm))
                    {
                        has_guarded_arr = true;
                        break;
                    }
                }
            }
        }

        if !is_sandbox || (last_slice_step.is_none() && !has_guarded_arr) {
            let mark = self.out.len();
            let mut lv_str = String::new();
            std::mem::swap(self.out, &mut lv_str);
            self.emit_lvalue(target);
            std::mem::swap(self.out, &mut lv_str);
            let val_owned;
            let val_str = if let Some(ve) = value {
                let mut vs = String::new();
                std::mem::swap(self.out, &mut vs);
                self.emit_expr(ve);
                std::mem::swap(self.out, &mut vs);
                val_owned = vs;
                val_owned.as_str()
            } else {
                rhs_override.unwrap_or("0")
            };
            self.write_indent();
            self.emit_assign_rhs(&lv_str, op, target_ty, val_str);
            self.flush_pre_post(mark);
            return;
        }

        // Sandbox guarded write: single-evaluate slice base and every guarded index.
        self.write_indent();
        self.out.push_str("{\n");
        self.indent += 1;
        let mut open_ifs = 0usize;
        let mut lv_str = String::new();

        let start_step = if let Some(sk) = last_slice_step {
            let MslPlaceStep::Index {
                base: sbase,
                idx: sidx,
            } = steps[sk]
            else {
                unreachable!()
            };
            let m = self.out.len();
            self.write_indent();
            self.out.push_str("auto _neo_s = ");
            self.emit_expr(sbase);
            self.out.push_str(";\n");
            self.flush_pre_post(m);

            let m = self.out.len();
            self.write_indent();
            self.out.push_str("ulong _neo_i0 = static_cast<ulong>(");
            self.emit_expr(sidx);
            self.out.push_str(");\n");
            self.flush_pre_post(m);

            self.write_indent();
            self.out.push_str("if (_neo_i0 < _neo_s.len) {\n");
            self.indent += 1;
            open_ifs += 1;
            lv_str.push_str("_neo_s.ptr[_neo_i0]");
            sk + 1
        } else {
            let m = self.out.len();
            let mut rs = String::new();
            std::mem::swap(self.out, &mut rs);
            self.emit_lvalue(root_expr);
            std::mem::swap(self.out, &mut rs);
            self.flush_pre_post(m);
            if matches!(steps.first(), Some(MslPlaceStep::Index { .. }))
                && self.is_entry_root_ref(root_expr)
            {
                let _ = write!(lv_str, "(&{rs})");
            } else {
                lv_str.push_str(&rs);
            }
            0
        };

        for si in start_step..nsteps {
            match steps[si] {
                MslPlaceStep::Field { eid, base, sym } => {
                    let bty = self.unwrap_distinct(self.cf.typed.expr_types[base.0 as usize]);
                    let fname = self.cf.locals.resolve(&self.index.interner, sym);
                    match &self.tmeta(bty).kind {
                        TypeKind::Struct(sm) if is_simd_vec(sm) => {
                            lv_str.push('.');
                            let mut suf = String::new();
                            std::mem::swap(self.out, &mut suf);
                            self.emit_simd_field_suffix(eid, sym);
                            std::mem::swap(self.out, &mut suf);
                            lv_str.push_str(&suf);
                        }
                        TypeKind::GpuSlice { .. } if fname == "len" => {
                            lv_str.push_str(".len");
                        }
                        TypeKind::GpuPtr { elem, .. } => {
                            let sep = if si == 0 && self.is_entry_root_ref(base) {
                                "."
                            } else {
                                "->"
                            };
                            let eu = self.unwrap_distinct(*elem);
                            if matches!(self.tmeta(eu).kind, TypeKind::Struct(ref sm) if is_simd_vec(sm)) {
                                lv_str.push_str(sep);
                                let mut suf = String::new();
                                std::mem::swap(self.out, &mut suf);
                                self.emit_simd_field_suffix(eid, sym);
                                std::mem::swap(self.out, &mut suf);
                                lv_str.push_str(&suf);
                            } else {
                                let _ = write!(lv_str, "{sep}_f_{fname}");
                            }
                        }
                        _ => {
                            let _ = write!(lv_str, "._f_{fname}");
                        }
                    }
                }
                MslPlaceStep::Index { base, idx } => {
                    let bu = self.unwrap_distinct(self.cf.typed.expr_types[base.0 as usize]);
                    let bound = match &self.tmeta(bu).kind {
                        TypeKind::Array { len, .. } => Some(*len as u64),
                        TypeKind::Struct(sm) if is_simd_vec(sm) => Some(sm.simd_lanes as u64),
                        _ => None,
                    };
                    if let Some(n) = bound {
                        let idx_n = open_ifs;
                        let m = self.out.len();
                        self.write_indent();
                        let _ = write!(self.out, "ulong _neo_i{idx_n} = static_cast<ulong>(");
                        self.emit_expr(idx);
                        self.out.push_str(");\n");
                        self.flush_pre_post(m);

                        self.write_indent();
                        let _ = writeln!(self.out, "if (_neo_i{idx_n} < {n}ul) {{");
                        self.indent += 1;
                        open_ifs += 1;
                        let _ = write!(lv_str, "[_neo_i{idx_n}]");
                    } else {
                        let m = self.out.len();
                        let mut idx_s = String::new();
                        std::mem::swap(self.out, &mut idx_s);
                        self.emit_expr(idx);
                        std::mem::swap(self.out, &mut idx_s);
                        self.flush_pre_post(m);
                        let _ = write!(lv_str, "[{idx_s}]");
                    }
                }
            }
        }

        let m = self.out.len();
        let val_owned;
        let val_str = if let Some(ve) = value {
            let mut vs = String::new();
            std::mem::swap(self.out, &mut vs);
            self.emit_expr(ve);
            std::mem::swap(self.out, &mut vs);
            val_owned = vs;
            val_owned.as_str()
        } else {
            rhs_override.unwrap_or("0")
        };
        self.write_indent();
        self.emit_assign_rhs(&lv_str, op, target_ty, val_str);
        self.flush_pre_post(m);

        for _ in 0..open_ifs {
            self.indent -= 1;
            self.write_indent();
            self.out.push_str("}\n");
        }
        self.indent -= 1;
        self.write_indent();
        self.out.push_str("}\n");
    }

    fn emit_stmt(&mut self, sid: StmtId) {
        let stmt = &self.cf.ast.stmt(sid).kind;
        match stmt {
            StmtKind::VarDecl { name, init, .. } => {
                let name = *name;
                let init = *init;
                let vty = self
                    .cf
                    .typed
                    .stmt_locals
                    .get(sid.0 as usize)
                    .copied()
                    .flatten()
                    .map_or(self.cf.typed.expr_types[init.0 as usize], |l| {
                        self.cf.typed.locals[l.0 as usize].ty
                    });
                let mark = self.out.len();
                self.write_indent();
                self.write_ty(vty);
                let vname = self.cf.locals.resolve(&self.index.interner, name);
                let _ = write!(self.out, " _v_{vname} = ");
                self.emit_expr(init);
                self.out.push_str(";\n");
                self.flush_pre_post(mark);
            }
            StmtKind::Assign { target, op, value, .. } => {
                let target = *target;
                let op = *op;
                let value = *value;
                // Both implicit declarations and reassignments have a local ID.
                // Only the binding statement should introduce a new MSL variable.
                if matches!(op, AssignOp::Assign)
                    && let Some(lid) = self.cf.typed.stmt_locals[sid.0 as usize]
                    && self.cf.typed.locals[lid.0 as usize].span == self.cf.ast.stmt(sid).span
                {
                    let mark = self.out.len();
                    self.write_indent();
                    self.write_ty(self.cf.typed.locals[lid.0 as usize].ty);
                    self.out.push(' ');
                    self.emit_lvalue(target);
                    self.out.push_str(" = ");
                    self.emit_expr(value);
                    self.out.push_str(";\n");
                    self.flush_pre_post(mark);
                    return;
                }
                self.emit_assign_impl(target, op, Some(value), None);
            }
            StmtKind::MultiAssign { targets, values } => {
                let targets = *targets;
                let values = *values;
                let vstart = values.start as usize;
                let vlen = values.len as usize;
                let tstart = targets.start as usize;
                let tlen = targets.len as usize;
                let mut tmp_stack = [0u32; 16];
                let mut tmp_heap: Vec<u32> = Vec::new();
                for i in 0..vlen {
                    let ve = self.cf.ast.expr_ids[vstart + i];
                    let vty = self.cf.typed.expr_types[ve.0 as usize];
                    let tid_n = self.next_tmp();
                    if vlen <= tmp_stack.len() {
                        tmp_stack[i] = tid_n;
                    } else {
                        tmp_heap.push(tid_n);
                    }
                    let mark = self.out.len();
                    self.write_indent();
                    self.write_ty(vty);
                    let _ = write!(self.out, " _neo_t{tid_n} = ");
                    self.emit_expr(ve);
                    self.out.push_str(";\n");
                    self.flush_pre_post(mark);
                }
                let tmps: &[u32] = if vlen <= tmp_stack.len() {
                    &tmp_stack[..vlen]
                } else {
                    &tmp_heap
                };
                for i in 0..tlen {
                    let t = self.cf.ast.multi_targets[tstart + i];
                    if t.is_wildcard || i >= tmps.len() {
                        continue;
                    }
                    let Some(lid) = self.cf.typed.multi_target_locals[tstart + i] else {
                        continue;
                    };
                    let loc = self.cf.typed.locals[lid.0 as usize];
                    let vname = self.cf.locals.resolve(&self.index.interner, t.name);
                    self.write_indent();
                    if loc.span == t.span {
                        self.write_ty(loc.ty);
                        self.out.push(' ');
                    }
                    let _ = writeln!(self.out, "_v_{vname} = _neo_t{};", tmps[i]);
                }
            }
            StmtKind::Expr(e) => {
                let e = *e;
                if let ExprKind::If {
                    cond,
                    then_stmts,
                    else_stmts,
                    uniform_skip,
                } = self.cf.ast.expr(e).kind
                {
                    let mut cond_s = String::new();
                    std::mem::swap(self.out, &mut cond_s);
                    self.emit_expr(cond);
                    std::mem::swap(self.out, &mut cond_s);
                    if !self.pre.is_empty() {
                        self.out.push_str(&self.pre);
                        self.pre.clear();
                    }
                    if !self.post.is_empty() {
                        let cid = self.next_tmp();
                        self.write_indent();
                        let _ = writeln!(self.out, "bool _neo_c{cid} = {cond_s};");
                        self.out.push_str(&self.post);
                        self.post.clear();
                        cond_s = format!("_neo_c{cid}");
                    }
                    if uniform_skip && else_stmts.len == 0 {
                        let cid = self.next_tmp();
                        self.write_indent();
                        self.out.push_str("{\n");
                        self.indent += 1;
                        self.write_indent();
                        let _ = writeln!(self.out, "bool _neo_c{cid} = {cond_s};");
                        self.write_indent();
                        let _ = writeln!(self.out, "if (simd_any(_neo_c{cid})) {{");
                        self.indent += 1;
                        self.write_indent();
                        let _ = writeln!(self.out, "if (_neo_c{cid}) {{");
                        self.indent += 1;
                        self.emit_stmts(then_stmts);
                        self.indent -= 1;
                        self.write_indent();
                        self.out.push_str("}\n");
                        self.indent -= 1;
                        self.write_indent();
                        self.out.push_str("}\n");
                        self.indent -= 1;
                        self.write_indent();
                        self.out.push_str("}\n");
                    } else {
                        self.write_indent();
                        let _ = writeln!(self.out, "if ({cond_s}) {{");
                        self.indent += 1;
                        self.emit_stmts(then_stmts);
                        self.indent -= 1;
                        if else_stmts.len > 0 {
                            self.write_indent();
                            self.out.push_str("} else {\n");
                            self.indent += 1;
                            self.emit_stmts(else_stmts);
                            self.indent -= 1;
                        }
                        self.write_indent();
                        self.out.push_str("}\n");
                    }
                } else {
                    let mark = self.out.len();
                    self.write_indent();
                    self.emit_expr(e);
                    self.out.push_str(";\n");
                    self.flush_pre_post(mark);
                }
            }
            StmtKind::Return(vals) => {
                let vals = *vals;
                if vals.len == 0 {
                    self.write_indent();
                    self.out.push_str("return;\n");
                } else {
                    let e = self.cf.ast.expr_ids[vals.start as usize];
                    let mut val_s = String::new();
                    std::mem::swap(self.out, &mut val_s);
                    self.emit_expr(e);
                    std::mem::swap(self.out, &mut val_s);
                    if !self.pre.is_empty() {
                        self.out.push_str(&self.pre);
                        self.pre.clear();
                    }
                    if self.post.is_empty() {
                        self.write_indent();
                        let _ = writeln!(self.out, "return {val_s};");
                    } else {
                        let rty = self.index.fns[self.cf.fid.0 as usize].ret_ty;
                        let rid = self.next_tmp();
                        self.write_indent();
                        self.write_ty(rty);
                        let _ = writeln!(self.out, " _neo_t{rid} = {val_s};");
                        self.out.push_str(&self.post);
                        self.post.clear();
                        self.write_indent();
                        let _ = writeln!(self.out, "return _neo_t{rid};");
                    }
                }
            }
            StmtKind::LoopInfinite { body } => {
                let body = *body;
                self.write_indent();
                self.out.push_str("while (true) {\n");
                self.indent += 1;
                self.emit_stmts(body);
                self.indent -= 1;
                self.write_indent();
                self.out.push_str("}\n");
            }
            StmtKind::LoopCond { cond, body } => {
                let cond = *cond;
                let body = *body;
                let mut cond_s = String::new();
                std::mem::swap(self.out, &mut cond_s);
                self.emit_expr(cond);
                std::mem::swap(self.out, &mut cond_s);
                if self.pre.is_empty() && self.post.is_empty() {
                    self.write_indent();
                    let _ = writeln!(self.out, "while ({cond_s}) {{");
                    self.indent += 1;
                    self.emit_stmts(body);
                    self.indent -= 1;
                    self.write_indent();
                    self.out.push_str("}\n");
                } else {
                    let pre = std::mem::take(&mut self.pre);
                    let post = std::mem::take(&mut self.post);
                    self.write_indent();
                    self.out.push_str("while (true) {\n");
                    self.indent += 1;
                    self.out.push_str(&pre);
                    if post.is_empty() {
                        self.write_indent();
                        let _ = writeln!(self.out, "if (!({cond_s})) break;");
                    } else {
                        let cid = self.next_tmp();
                        self.write_indent();
                        let _ = writeln!(self.out, "bool _neo_c{cid} = {cond_s};");
                        self.out.push_str(&post);
                        self.write_indent();
                        let _ = writeln!(self.out, "if (!_neo_c{cid}) break;");
                    }
                    self.emit_stmts(body);
                    self.indent -= 1;
                    self.write_indent();
                    self.out.push_str("}\n");
                }
            }
            StmtKind::LoopFor(fl_idx) => {
                let crate::ast::ForLoopData {
                    var,
                    iter,
                    filter,
                    body,
                    ..
                } = self.cf.ast.for_loops[*fl_idx as usize];
                if let ExprKind::Binary(BinOp::Range, lo, hi) = self.cf.ast.expr(iter).kind {
                    let vty = self
                        .cf
                        .typed
                        .stmt_locals
                        .get(sid.0 as usize)
                        .copied()
                        .flatten()
                        .map_or(self.cf.typed.expr_types[lo.0 as usize], |l| {
                            self.cf.typed.locals[l.0 as usize].ty
                        });
                    let vname = self.cf.locals.resolve(&self.index.interner, var);
                    let mark = self.out.len();
                    self.write_indent();
                    self.out.push_str("for (");
                    self.write_ty(vty);
                    let _ = write!(self.out, " _v_{vname} = ");
                    self.emit_expr(lo);
                    let _ = write!(self.out, "; _v_{vname} < ");
                    self.emit_expr(hi);
                    let _ = write!(self.out, "; ++_v_{vname}) {{\n");
                    if !self.pre.is_empty() {
                        self.out.insert_str(mark, &self.pre);
                        self.pre.clear();
                    }
                    if !self.post.is_empty() {
                        self.post.clear();
                    }
                    self.indent += 1;
                    if let Some(flt) = filter {
                        let fmark = self.out.len();
                        self.write_indent();
                        self.out.push_str("if (!(");
                        self.emit_expr(flt);
                        self.out.push_str(")) continue;\n");
                        self.flush_pre_post(fmark);
                    }
                    self.emit_stmts(body);
                    self.indent -= 1;
                    self.write_indent();
                    self.out.push_str("}\n");
                }
            }
            StmtKind::Break => {
                self.write_indent();
                self.out.push_str("break;\n");
            }
            StmtKind::Continue => {
                self.write_indent();
                self.out.push_str("continue;\n");
            }
            _ => {}
        }
    }

    fn emit_lvalue(&mut self, eid: ExprId) {
        match self.cf.ast.expr(eid).kind {
            ExprKind::Paren(inner) => {
                self.out.push('(');
                self.emit_lvalue(inner);
                self.out.push(')');
            }
            ExprKind::Field(base, fsym) => {
                let bty = self.unwrap_distinct(self.cf.typed.expr_types[base.0 as usize]);
                let fname = self.cf.locals.resolve(&self.index.interner, fsym);
                match &self.tmeta(bty).kind {
                    TypeKind::Struct(sm) if is_simd_vec(sm) => {
                        self.emit_lvalue(base);
                        self.out.push('.');
                        self.emit_simd_field_suffix(eid, fsym);
                    }
                    TypeKind::GpuSlice { .. } if fname == "len" => {
                        self.emit_lvalue(base);
                        self.out.push_str(".len");
                    }
                    TypeKind::GpuPtr { elem, .. } => {
                        let sep = if self.is_entry_root_ref(base) { "." } else { "->" };
                        let eu = self.unwrap_distinct(*elem);
                        self.emit_lvalue(base);
                        self.out.push_str(sep);
                        if matches!(self.tmeta(eu).kind, TypeKind::Struct(ref sm) if is_simd_vec(sm))
                        {
                            self.emit_simd_field_suffix(eid, fsym);
                        } else {
                            let _ = write!(self.out, "_f_{fname}");
                        }
                    }
                    _ => {
                        self.emit_lvalue(base);
                        let _ = write!(self.out, "._f_{fname}");
                    }
                }
            }
            ExprKind::Index(base, idx) => {
                let bty = self.unwrap_distinct(self.cf.typed.expr_types[base.0 as usize]);
                if matches!(self.tmeta(bty).kind, TypeKind::GpuSlice { .. }) {
                    self.emit_lvalue(base);
                    self.out.push_str(".ptr[");
                    self.emit_expr(idx);
                    self.out.push(']');
                } else if self.is_entry_root_ref(base) {
                    self.out.push_str("(&");
                    self.emit_lvalue(base);
                    self.out.push_str(")[");
                    self.emit_expr(idx);
                    self.out.push(']');
                } else {
                    self.emit_lvalue(base);
                    self.out.push('[');
                    self.emit_expr(idx);
                    self.out.push(']');
                }
            }
            _ => self.emit_expr(eid),
        }
    }

    fn emit_if_branch_into_var(&mut self, stmts: IdRange, tmp_var: &str, res_ty: TypeId) {
        let start = stmts.start as usize;
        let len = stmts.len as usize;
        if len == 0 {
            return;
        }
        for i in 0..len - 1 {
            let sid = self.cf.ast.stmt_ids[start + i];
            self.emit_stmt(sid);
        }
        let last_sid = self.cf.ast.stmt_ids[start + len - 1];
        if let StmtKind::Expr(tail_e) = self.cf.ast.stmt(last_sid).kind {
            let tail_ty = self.cf.typed.expr_types[tail_e.0 as usize];
            let mark = self.out.len();
            self.write_indent();
            if tail_ty != res_ty {
                let _ = write!(self.out, "{tmp_var} = static_cast<");
                self.write_ty(res_ty);
                self.out.push_str(">(");
                self.emit_expr(tail_e);
                self.out.push_str(");\n");
            } else {
                let _ = write!(self.out, "{tmp_var} = ");
                self.emit_expr(tail_e);
                self.out.push_str(";\n");
            }
            self.flush_pre_post(mark);
        } else {
            self.emit_stmt(last_sid);
        }
    }

    fn emit_expr(&mut self, eid: ExprId) {
        let ety = self.cf.typed.expr_types[eid.0 as usize];
        if let Some(&cv) = self.cf.typed.expr_consts.get(&eid.0)
            && !matches!(cv, ConstVal::Str(_))
        {
            self.emit_const_val(cv, ety);
            return;
        }
        match self.cf.typed.field_targets[eid.0 as usize] {
            ResolvedField::EnumUnitVariant { tag, .. } => {
                self.emit_int_lit(tag as i128, ety);
                return;
            }
            ResolvedField::FlagVariant { value, .. } => {
                self.emit_int_lit(value as i128, ety);
                return;
            }
            _ => {}
        }

        match &self.cf.ast.expr(eid).kind {
            ExprKind::Int(v, _) => {
                let v = *v;
                self.emit_int_lit(v as i128, ety);
            }
            ExprKind::IntWide(idx, _) => {
                let v = self.cf.ast.wide_ints[*idx as usize];
                self.emit_int_lit(v, ety);
            }
            ExprKind::Float(v, _) => {
                let v = *v;
                self.emit_float_lit(v);
            }
            ExprKind::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
            ExprKind::Byte(b) => {
                let b = *b;
                self.emit_int_lit(b as i128, ety);
            }
            ExprKind::Ident(sym) => {
                let name = self.cf.locals.resolve(&self.index.interner, *sym);
                let _ = write!(self.out, "_v_{name}");
            }
            ExprKind::Paren(inner) => {
                let inner = *inner;
                self.out.push('(');
                self.emit_expr(inner);
                self.out.push(')');
            }
            ExprKind::ArrayLit(elems) => {
                let elems = *elems;
                let start = elems.start as usize;
                let len = elems.len as usize;
                self.write_ty(ety);
                self.out.push('{');
                for i in 0..len {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.emit_expr(self.cf.ast.expr_ids[start + i]);
                }
                self.out.push('}');
            }
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                uniform_skip,
            } => {
                let cond = *cond;
                let then_stmts = *then_stmts;
                let else_stmts = *else_stmts;
                let uniform_skip = *uniform_skip;
                if !uniform_skip
                    && then_stmts.len == 1
                    && else_stmts.len == 1
                    && let StmtKind::Expr(te) =
                        self.cf.ast.stmt(self.cf.ast.stmt_ids[then_stmts.start as usize]).kind
                    && let StmtKind::Expr(ee) =
                        self.cf.ast.stmt(self.cf.ast.stmt_ids[else_stmts.start as usize]).kind
                {
                    let saved_pre = std::mem::take(&mut self.pre);
                    let saved_post = std::mem::take(&mut self.post);
                    let mut ts = String::new();
                    std::mem::swap(self.out, &mut ts);
                    self.emit_expr(te);
                    std::mem::swap(self.out, &mut ts);
                    let t_clean = self.pre.is_empty() && self.post.is_empty();
                    self.pre.clear();
                    self.post.clear();

                    let mut es = String::new();
                    std::mem::swap(self.out, &mut es);
                    self.emit_expr(ee);
                    std::mem::swap(self.out, &mut es);
                    let e_clean = self.pre.is_empty() && self.post.is_empty();
                    self.pre = saved_pre;
                    self.post = saved_post;

                    if t_clean && e_clean {
                        self.out.push_str("((");
                        self.emit_expr(cond);
                        self.out.push_str(") ? static_cast<");
                        self.write_ty(ety);
                        let _ = write!(self.out, ">({ts}) : static_cast<");
                        self.write_ty(ety);
                        let _ = write!(self.out, ">({es}))");
                        return;
                    }
                }

                // Multi-statement or side-effectful value-position `if`: hoist to `self.pre`.
                let tid_n = self.next_tmp();
                let tmp_name = format!("_neo_t{tid_n}");
                let mut cond_s = String::new();
                std::mem::swap(self.out, &mut cond_s);
                self.emit_expr(cond);
                std::mem::swap(self.out, &mut cond_s);

                let mut saved_pre = std::mem::take(&mut self.pre);
                let saved_post = std::mem::take(&mut self.post);
                let mut buf = String::new();
                std::mem::swap(self.out, &mut buf);

                self.write_indent();
                self.write_ty(ety);
                let _ = writeln!(self.out, " {tmp_name};");
                self.write_indent();
                let _ = writeln!(self.out, "if ({cond_s}) {{");
                self.indent += 1;
                self.emit_if_branch_into_var(then_stmts, &tmp_name, ety);
                self.indent -= 1;
                if else_stmts.len > 0 {
                    self.write_indent();
                    self.out.push_str("} else {\n");
                    self.indent += 1;
                    self.emit_if_branch_into_var(else_stmts, &tmp_name, ety);
                    self.indent -= 1;
                }
                self.write_indent();
                self.out.push_str("}\n");

                std::mem::swap(self.out, &mut buf);
                saved_pre.push_str(&buf);
                self.pre = saved_pre;
                self.post = saved_post;
                self.out.push_str(&tmp_name);
            }
            ExprKind::Unary(op, inner) => {
                let op = *op;
                let inner = *inner;
                if let ResolvedCall::DirectFn(fid) = self.cf.typed.call_targets[eid.0 as usize] {
                    let _ = write!(self.out, "_neo_fn_{}(", fid.0);
                    self.emit_expr(inner);
                    if self.usage.uses_bindless {
                        self.out.push_str(", _noapi_res");
                    }
                    self.out.push(')');
                    return;
                }
                let s = match op {
                    UnOp::Neg => "-",
                    UnOp::Not => "!",
                    UnOp::BitNot => "~",
                };
                self.out.push_str(s);
                self.out.push('(');
                self.emit_expr(inner);
                self.out.push(')');
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let op = *op;
                let lhs = *lhs;
                let rhs = *rhs;
                if let ResolvedCall::DirectFn(fid) = self.cf.typed.call_targets[eid.0 as usize] {
                    let _ = write!(self.out, "_neo_fn_{}(", fid.0);
                    self.emit_expr(lhs);
                    self.out.push_str(", ");
                    self.emit_expr(rhs);
                    if self.usage.uses_bindless {
                        self.out.push_str(", _noapi_res");
                    }
                    self.out.push(')');
                    return;
                }
                if matches!(
                    op,
                    BinOp::WrappingAdd | BinOp::WrappingSub | BinOp::WrappingMul
                ) && let Some(uty) = self.unsigned_msl_type(ety)
                {
                    let bin = match op {
                        BinOp::WrappingAdd => " + ",
                        BinOp::WrappingSub => " - ",
                        BinOp::WrappingMul => " * ",
                        _ => unreachable!(),
                    };
                    if self.is_simd_ty(ety) {
                        self.write_ty(ety);
                        let _ = write!(self.out, "({uty}(");
                        self.emit_expr(lhs);
                        let _ = write!(self.out, "){bin}{uty}(");
                        self.emit_expr(rhs);
                        self.out.push_str("))");
                    } else {
                        self.out.push_str("static_cast<");
                        self.write_ty(ety);
                        let _ = write!(self.out, ">(static_cast<{uty}>(");
                        self.emit_expr(lhs);
                        let _ = write!(self.out, "){bin}static_cast<{uty}>(");
                        self.emit_expr(rhs);
                        self.out.push_str("))");
                    }
                    return;
                }
                if matches!(
                    op,
                    BinOp::SaturatingAdd | BinOp::SaturatingSub | BinOp::SaturatingMul
                ) && !self.is_float_ty(ety)
                {
                    let fname = match op {
                        BinOp::SaturatingAdd => "addsat",
                        BinOp::SaturatingSub => "subsat",
                        BinOp::SaturatingMul => "_neo_mulsat",
                        _ => unreachable!(),
                    };
                    if self.is_simd_ty(ety) {
                        let _ = write!(self.out, "{fname}(");
                        self.write_ty(ety);
                        self.out.push('(');
                        self.emit_expr(lhs);
                        self.out.push_str("), ");
                        self.write_ty(ety);
                        self.out.push('(');
                        self.emit_expr(rhs);
                        self.out.push_str("))");
                    } else {
                        let _ = write!(self.out, "{fname}(static_cast<");
                        self.write_ty(ety);
                        self.out.push_str(">(");
                        self.emit_expr(lhs);
                        self.out.push_str("), static_cast<");
                        self.write_ty(ety);
                        self.out.push_str(">(");
                        self.emit_expr(rhs);
                        self.out.push_str("))");
                    }
                    return;
                }
                let op_s = match op {
                    BinOp::Add | BinOp::WrappingAdd | BinOp::SaturatingAdd => " + ",
                    BinOp::Sub | BinOp::WrappingSub | BinOp::SaturatingSub => " - ",
                    BinOp::Mul | BinOp::WrappingMul | BinOp::SaturatingMul => " * ",
                    BinOp::Div => " / ",
                    BinOp::Rem => " % ",
                    BinOp::BitAnd => " & ",
                    BinOp::BitOr => " | ",
                    BinOp::BitXor => " ^ ",
                    BinOp::Shl => " << ",
                    BinOp::Shr => " >> ",
                    BinOp::Eq => " == ",
                    BinOp::Ne => " != ",
                    BinOp::Lt => " < ",
                    BinOp::Le => " <= ",
                    BinOp::Gt => " > ",
                    BinOp::Ge => " >= ",
                    BinOp::And => " && ",
                    BinOp::Or => " || ",
                    BinOp::Range => " + ",
                };
                self.out.push('(');
                self.emit_expr(lhs);
                self.out.push_str(op_s);
                self.emit_expr(rhs);
                self.out.push(')');
            }
            ExprKind::Cast(inner, _, _) => {
                let inner = *inner;
                self.out.push_str("static_cast<");
                self.write_ty(ety);
                self.out.push_str(">(");
                self.emit_expr(inner);
                self.out.push(')');
            }
            ExprKind::Field(base, fsym) => {
                let base = *base;
                let fsym = *fsym;
                let bty = self.unwrap_distinct(self.cf.typed.expr_types[base.0 as usize]);
                let fname = self.cf.locals.resolve(&self.index.interner, fsym);
                match &self.tmeta(bty).kind {
                    TypeKind::Struct(sm) if is_simd_vec(sm) => {
                        self.emit_expr(base);
                        self.out.push('.');
                        self.emit_simd_field_suffix(eid, fsym);
                        return;
                    }
                    TypeKind::GpuSlice { .. } if fname == "len" => {
                        self.emit_expr(base);
                        self.out.push_str(".len");
                        return;
                    }
                    _ => {}
                }
                let sep = if matches!(self.tmeta(bty).kind, TypeKind::GpuPtr { .. })
                    && !self.is_entry_root_ref(base)
                {
                    "->"
                } else {
                    "."
                };
                let is_ptr_simd = matches!(
                    self.tmeta(bty).kind,
                    TypeKind::GpuPtr { elem, .. }
                        if matches!(self.tmeta(self.unwrap_distinct(elem)).kind, TypeKind::Struct(ref sm) if is_simd_vec(sm))
                );
                let eu = self.unwrap_distinct(ety);
                let need_unpack = matches!(
                    self.tmeta(eu).kind,
                    TypeKind::Struct(ref sm) if needs_simd_unpack(sm)
                );
                if need_unpack {
                    self.write_ty(ety);
                    self.out.push('(');
                }
                self.emit_expr(base);
                self.out.push_str(sep);
                if is_ptr_simd {
                    self.emit_simd_field_suffix(eid, fsym);
                } else {
                    let _ = write!(self.out, "_f_{fname}");
                }
                if need_unpack {
                    self.out.push(')');
                }
            }
            ExprKind::Index(base, idx) => {
                let base = *base;
                let idx = *idx;
                let bty = self.unwrap_distinct(self.cf.typed.expr_types[base.0 as usize]);
                let eu = self.unwrap_distinct(ety);
                let need_unpack = matches!(
                    self.tmeta(eu).kind,
                    TypeKind::Struct(ref sm) if needs_simd_unpack(sm)
                );
                match &self.tmeta(bty).kind {
                    TypeKind::GpuSlice { .. } => {
                        if self.index.profile == CompileProfile::Sandbox {
                            self.out.push_str("_neo_slice_get<");
                            self.write_ty(ety);
                            self.out.push_str(">(");
                            self.emit_expr(base);
                            self.out.push_str(", static_cast<ulong>(");
                            self.emit_expr(idx);
                            self.out.push_str("))");
                        } else {
                            if need_unpack {
                                self.write_ty(ety);
                                self.out.push('(');
                            }
                            self.emit_expr(base);
                            self.out.push_str(".ptr[");
                            self.emit_expr(idx);
                            self.out.push(']');
                            if need_unpack {
                                self.out.push(')');
                            }
                        }
                    }
                    TypeKind::Array { len, .. } => {
                        let len = *len;
                        if self.index.profile == CompileProfile::Sandbox {
                            self.out.push_str("_neo_arr_get<");
                            self.write_ty(ety);
                            self.out.push_str(">(");
                            self.emit_expr(base);
                            self.out.push_str(", static_cast<ulong>(");
                            self.emit_expr(idx);
                            let _ = write!(self.out, "), {len}ul)");
                        } else {
                            if need_unpack {
                                self.write_ty(ety);
                                self.out.push('(');
                            }
                            self.emit_expr(base);
                            self.out.push('[');
                            self.emit_expr(idx);
                            self.out.push(']');
                            if need_unpack {
                                self.out.push(')');
                            }
                        }
                    }
                    TypeKind::Struct(sm) if is_simd_vec(sm) => {
                        let lanes = sm.simd_lanes;
                        if self.index.profile == CompileProfile::Sandbox {
                            self.out.push_str("_neo_arr_get<");
                            self.write_ty(ety);
                            self.out.push_str(">(");
                            self.emit_expr(base);
                            self.out.push_str(", static_cast<ulong>(");
                            self.emit_expr(idx);
                            let _ = write!(self.out, "), {lanes}ul)");
                        } else {
                            self.emit_expr(base);
                            self.out.push('[');
                            self.emit_expr(idx);
                            self.out.push(']');
                        }
                    }
                    TypeKind::GpuPtr { .. } => {
                        if need_unpack {
                            self.write_ty(ety);
                            self.out.push('(');
                        }
                        if self.is_entry_root_ref(base) {
                            self.out.push_str("(&");
                            self.emit_expr(base);
                            self.out.push_str(")[");
                        } else {
                            self.emit_expr(base);
                            self.out.push('[');
                        }
                        self.emit_expr(idx);
                        self.out.push(']');
                        if need_unpack {
                            self.out.push(')');
                        }
                    }
                    _ => {
                        self.emit_expr(base);
                        self.out.push('[');
                        self.emit_expr(idx);
                        self.out.push(']');
                    }
                }
            }
            ExprKind::Call { args, spread, .. } => {
                let args = *args;
                let spread = *spread;
                self.emit_call(eid, args, spread, ety);
            }
            _ => {
                self.out.push('0');
            }
        }
    }

    fn emit_fn_call_arg(&mut self, arg_expr: ExprId, is_mut: bool, param_ty: TypeId) {
        if !is_mut {
            self.emit_expr(arg_expr);
            return;
        }
        let mut unwrapped = arg_expr;
        while let ExprKind::Paren(inner) = self.cf.ast.expr(unwrapped).kind {
            unwrapped = inner;
        }
        if matches!(self.cf.ast.expr(unwrapped).kind, ExprKind::Ident(_))
            && !self.is_entry_root_ref(unwrapped)
        {
            self.emit_lvalue(unwrapped);
            return;
        }
        // Non-thread or derived place: stage through a `thread` temp with copy-back in `self.post`.
        let tid_n = self.next_tmp();
        let tmp_name = format!("_neo_t{tid_n}");
        let mut val_s = String::new();
        std::mem::swap(self.out, &mut val_s);
        self.emit_expr(arg_expr);
        std::mem::swap(self.out, &mut val_s);
        push_indent(&mut self.pre, self.indent);
        write_msl_type(&mut self.pre, self.index, Some(&self.cf.typed), param_ty, false);
        let _ = writeln!(self.pre, " {tmp_name} = {val_s};");

        let saved_pre = std::mem::take(&mut self.pre);
        let mut saved_post = std::mem::take(&mut self.post);
        let mut wb = String::new();
        std::mem::swap(self.out, &mut wb);
        self.emit_assign_impl(arg_expr, AssignOp::Assign, None, Some(&tmp_name));
        std::mem::swap(self.out, &mut wb);
        self.pre = saved_pre;
        saved_post.push_str(&wb);
        self.post = saved_post;

        self.out.push_str(&tmp_name);
    }

    fn emit_call_args(&mut self, args: IdRange, receiver: Option<ExprId>, pass_bindless: bool) {
        let astart = args.start as usize;
        let alen = args.len as usize;
        let mut first = true;
        if let Some(r) = receiver {
            self.emit_expr(r);
            first = false;
        }
        for i in 0..alen {
            if !first {
                self.out.push_str(", ");
            }
            first = false;
            self.emit_expr(self.cf.ast.call_args[astart + i].expr);
        }
        if pass_bindless {
            if !first {
                self.out.push_str(", ");
            }
            self.out.push_str("_noapi_res");
        }
    }

    fn emit_fn_call_args(
        &mut self,
        fid: FnId,
        args: IdRange,
        receiver: Option<ExprId>,
        pass_bindless: bool,
    ) {
        let sig = &self.index.fns[fid.0 as usize];
        let astart = args.start as usize;
        let alen = args.len as usize;
        let mut first = true;
        let mut pi = 0usize;
        if let Some(r) = receiver {
            let (is_mut, pty) = sig
                .params
                .get(pi)
                .map_or((false, TypeId::ERROR), |p| (p.mode == ParamMode::Mut, p.ty));
            self.emit_fn_call_arg(r, is_mut, pty);
            first = false;
            pi += 1;
        }
        for i in 0..alen {
            if !first {
                self.out.push_str(", ");
            }
            first = false;
            let (is_mut, pty) = sig
                .params
                .get(pi)
                .map_or((false, TypeId::ERROR), |p| (p.mode == ParamMode::Mut, p.ty));
            self.emit_fn_call_arg(self.cf.ast.call_args[astart + i].expr, is_mut, pty);
            pi += 1;
        }
        if pass_bindless {
            if !first {
                self.out.push_str(", ");
            }
            self.out.push_str("_noapi_res");
        }
    }

    fn emit_struct_init_field(
        &mut self,
        out_i: usize,
        f: &StructFieldMeta,
        astart: usize,
        alen: usize,
        base_tmp: Option<u32>,
    ) {
        if out_i > 0 {
            self.out.push_str(", ");
        }
        let fname = self.index.interner.resolve(f.name);
        let _ = write!(self.out, "._f_{fname} = ");
        let di = f.decl_index as usize;
        let mut arg_e = None;
        for ai in 0..alen {
            if self.cf.ast.call_args[astart + ai].name == Some(f.name) {
                arg_e = Some(ai);
                break;
            }
        }
        if arg_e.is_none() && di < alen && self.cf.ast.call_args[astart + di].name.is_none() {
            arg_e = Some(di);
        }
        if let Some(ai) = arg_e {
            self.emit_expr(self.cf.ast.call_args[astart + ai].expr);
        } else if let Some(bt) = base_tmp {
            let _ = write!(self.out, "_neo_t{bt}._f_{fname}");
        } else if let Some(dv) = f.default_val {
            self.emit_const_val(dv, f.ty);
        } else {
            self.out.push_str("{}");
        }
    }

    fn emit_gpu_ptr_addr(&mut self, recv: ExprId) {
        if self.is_entry_root_ref(recv) {
            self.out.push_str("(&");
            self.emit_expr(recv);
            self.out.push(')');
        } else {
            self.emit_expr(recv);
        }
    }

    fn emit_sampler_slot(&mut self, slot_expr: ExprId) {
        if self.index.profile == CompileProfile::Sandbox {
            self.out.push_str("min(static_cast<uint>(");
            self.emit_expr(slot_expr);
            self.out.push_str("), 11u)");
        } else {
            self.emit_expr(slot_expr);
        }
    }

    fn emit_call(
        &mut self,
        eid: ExprId,
        args: IdRange,
        spread: Option<StructSpread>,
        ret_ty: TypeId,
    ) {
        let astart = args.start as usize;
        let alen = args.len as usize;
        let call = self.cf.typed.call_targets[eid.0 as usize];
        match call {
            ResolvedCall::GpuIntrinsic(op) => {
                let s = match op {
                    GpuIntrinsicOp::VertexId => "_neo_vid",
                    GpuIntrinsicOp::InstanceId => "_neo_iid",
                    GpuIntrinsicOp::BaseInstance => "_neo_bi",
                    GpuIntrinsicOp::FragCoord => "_neo_frag_coord",
                    GpuIntrinsicOp::ThreadId => "_neo_tid",
                    GpuIntrinsicOp::GroupId => "_neo_gid",
                    GpuIntrinsicOp::LocalId => "_neo_lid",
                    GpuIntrinsicOp::GroupBarrier => {
                        "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)"
                    }
                };
                self.out.push_str(s);
            }
            ResolvedCall::GpuSliceMethod { recv, op, .. } => match op {
                GpuSliceOp::Len => {
                    self.out.push('(');
                    self.emit_expr(recv);
                    self.out.push_str(").len");
                }
                GpuSliceOp::Ptr => {
                    self.out.push('(');
                    self.emit_expr(recv);
                    self.out.push_str(").ptr");
                }
                GpuSliceOp::AsRo => {
                    self.write_ty(ret_ty);
                    self.out.push_str("{(");
                    self.emit_expr(recv);
                    self.out.push_str(").ptr, (");
                    self.emit_expr(recv);
                    self.out.push_str(").len}");
                }
            },
            ResolvedCall::GpuPtrMethod { recv, elem_ty, op } => match op {
                GpuPtrOp::Addr => {
                    self.out.push_str("reinterpret_cast<ulong>(");
                    self.emit_gpu_ptr_addr(recv);
                    self.out.push(')');
                }
                GpuPtrOp::Add => {
                    self.out.push_str("((");
                    self.emit_gpu_ptr_addr(recv);
                    self.out.push_str(") + (");
                    if alen > 0 {
                        self.emit_expr(self.cf.ast.call_args[astart].expr);
                    } else {
                        self.out.push('0');
                    }
                    self.out.push_str("))");
                }
                GpuPtrOp::AsRw | GpuPtrOp::AsRo => {
                    self.out.push_str("const_cast<");
                    self.write_ty(ret_ty);
                    self.out.push_str(">(");
                    self.emit_gpu_ptr_addr(recv);
                    self.out.push(')');
                }
                GpuPtrOp::AtomicCas => {
                    let helper = if elem_ty == TypeId::I32 {
                        "_noapi_cas_i32"
                    } else {
                        "_noapi_cas_u32"
                    };
                    self.out.push_str(helper);
                    self.out.push_str("((");
                    self.emit_gpu_ptr_addr(recv);
                    self.out.push_str(") + (");
                    self.emit_expr(self.cf.ast.call_args[astart].expr);
                    self.out.push_str("), ");
                    self.emit_expr(self.cf.ast.call_args[astart + 1].expr);
                    self.out.push_str(", ");
                    self.emit_expr(self.cf.ast.call_args[astart + 2].expr);
                    self.out.push(')');
                }
                GpuPtrOp::AtomicAdd
                | GpuPtrOp::AtomicSub
                | GpuPtrOp::AtomicMin
                | GpuPtrOp::AtomicMax
                | GpuPtrOp::AtomicAnd
                | GpuPtrOp::AtomicOr
                | GpuPtrOp::AtomicXor
                | GpuPtrOp::AtomicExchange => {
                    let fname = match op {
                        GpuPtrOp::AtomicAdd => "atomic_fetch_add_explicit",
                        GpuPtrOp::AtomicSub => "atomic_fetch_sub_explicit",
                        GpuPtrOp::AtomicMin => "atomic_fetch_min_explicit",
                        GpuPtrOp::AtomicMax => "atomic_fetch_max_explicit",
                        GpuPtrOp::AtomicAnd => "atomic_fetch_and_explicit",
                        GpuPtrOp::AtomicOr => "atomic_fetch_or_explicit",
                        GpuPtrOp::AtomicXor => "atomic_fetch_xor_explicit",
                        GpuPtrOp::AtomicExchange => "atomic_exchange_explicit",
                        _ => unreachable!(),
                    };
                    let aty = if elem_ty == TypeId::I32 {
                        "device atomic_int*"
                    } else {
                        "device atomic_uint*"
                    };
                    let _ = write!(self.out, "{fname}(reinterpret_cast<{aty}>((");
                    self.emit_gpu_ptr_addr(recv);
                    self.out.push_str(") + (");
                    self.emit_expr(self.cf.ast.call_args[astart].expr);
                    self.out.push_str(")), ");
                    self.emit_expr(self.cf.ast.call_args[astart + 1].expr);
                    self.out.push_str(", memory_order_relaxed)");
                }
            },
            ResolvedCall::GpuTexMethod { recv, op } => match op {
                GpuTexOp::Sample => {
                    self.out
                        .push_str("_noapi_get<texture2d<float>>(_noapi_res, ");
                    self.emit_expr(recv);
                    self.out
                        .push_str(").sample(_noapi_get<sampler>(_noapi_res, ");
                    self.emit_sampler_slot(self.cf.ast.call_args[astart].expr);
                    self.out.push_str("), ");
                    self.emit_expr(self.cf.ast.call_args[astart + 1].expr);
                    self.out.push(')');
                }
                GpuTexOp::Sample3d => {
                    self.out
                        .push_str("_noapi_get<texture3d<float>>(_noapi_res, ");
                    self.emit_expr(recv);
                    self.out
                        .push_str(").sample(_noapi_get<sampler>(_noapi_res, ");
                    self.emit_sampler_slot(self.cf.ast.call_args[astart].expr);
                    self.out.push_str("), ");
                    self.emit_expr(self.cf.ast.call_args[astart + 1].expr);
                    self.out.push(')');
                }
                GpuTexOp::Sample2dArray => {
                    self.out
                        .push_str("_noapi_get<texture2d_array<float>>(_noapi_res, ");
                    self.emit_expr(recv);
                    self.out
                        .push_str(").sample(_noapi_get<sampler>(_noapi_res, ");
                    self.emit_sampler_slot(self.cf.ast.call_args[astart].expr);
                    self.out.push_str("), ");
                    self.emit_expr(self.cf.ast.call_args[astart + 1].expr);
                    self.out.push_str(", ");
                    self.emit_expr(self.cf.ast.call_args[astart + 2].expr);
                    self.out.push(')');
                }
                GpuTexOp::SampleCube => {
                    self.out
                        .push_str("_noapi_get<texturecube<float>>(_noapi_res, ");
                    self.emit_expr(recv);
                    self.out
                        .push_str(").sample(_noapi_get<sampler>(_noapi_res, ");
                    self.emit_sampler_slot(self.cf.ast.call_args[astart].expr);
                    self.out.push_str("), ");
                    self.emit_expr(self.cf.ast.call_args[astart + 1].expr);
                    self.out.push(')');
                }
                GpuTexOp::Read => {
                    self.out
                        .push_str("_noapi_get<texture2d<float, access::read_write>>(_noapi_res, ");
                    self.emit_expr(recv);
                    self.out.push_str(").read(uint2(");
                    self.emit_expr(self.cf.ast.call_args[astart].expr);
                    self.out.push_str("))");
                }
                GpuTexOp::Write => {
                    self.out
                        .push_str("_noapi_get<texture2d<float, access::read_write>>(_noapi_res, ");
                    self.emit_expr(recv);
                    self.out.push_str(").write(");
                    self.emit_expr(self.cf.ast.call_args[astart + 1].expr);
                    self.out.push_str(", uint2(");
                    self.emit_expr(self.cf.ast.call_args[astart].expr);
                    self.out.push_str("))");
                }
            },
            ResolvedCall::StructInit(stid) => {
                let meta = self.index.type_meta(stid);
                let TypeKind::Struct(ref sm) = meta.kind else {
                    self.out.push('0');
                    return;
                };
                let base_tmp = if let Some(StructSpread::Base(base_expr)) = spread {
                    let mut sub = String::new();
                    std::mem::swap(self.out, &mut sub);
                    self.emit_expr(base_expr);
                    std::mem::swap(self.out, &mut sub);
                    let bt = self.next_tmp();
                    push_indent(&mut self.pre, self.indent);
                    write_msl_type(&mut self.pre, self.index, Some(&self.cf.typed), stid, false);
                    let _ = writeln!(self.pre, " _neo_t{bt} = {sub};");
                    Some(bt)
                } else {
                    None
                };
                if is_simd_vec(sm) {
                    let vty = simd_msl_type(sm, false);
                    let mut has_named = false;
                    for ai in 0..alen {
                        if self.cf.ast.call_args[astart + ai].name.is_some() {
                            has_named = true;
                            break;
                        }
                    }
                    let _ = write!(self.out, "{vty}(");
                    if !has_named && base_tmp.is_none() && spread.is_none() {
                        self.emit_call_args(args, None, false);
                    } else {
                        for (fi, f) in sm.fields.iter().enumerate() {
                            if fi > 0 {
                                self.out.push_str(", ");
                            }
                            let di = f.decl_index as usize;
                            let mut arg_e = None;
                            for ai in 0..alen {
                                if self.cf.ast.call_args[astart + ai].name == Some(f.name) {
                                    arg_e = Some(ai);
                                    break;
                                }
                            }
                            if arg_e.is_none()
                                && di < alen
                                && self.cf.ast.call_args[astart + di].name.is_none()
                            {
                                arg_e = Some(di);
                            }
                            if let Some(ai) = arg_e {
                                self.emit_expr(self.cf.ast.call_args[astart + ai].expr);
                            } else if let Some(bt) = base_tmp {
                                let _ = write!(self.out, "_neo_t{bt}[{fi}]");
                            } else if let Some(dv) = f.default_val {
                                self.emit_const_val(dv, f.ty);
                            } else {
                                self.out.push('0');
                            }
                        }
                    }
                    self.out.push(')');
                } else {
                    let _ = write!(self.out, "_neo_s_{}{{", stid.0);
                    if fields_are_offset_sorted(&sm.fields) {
                        for (i, f) in sm.fields.iter().enumerate() {
                            self.emit_struct_init_field(i, f, astart, alen, base_tmp);
                        }
                    } else if sm.fields.len() <= 32 {
                        let mut order = [0usize; 32];
                        let ord = &mut order[..sm.fields.len()];
                        sort_field_indices_by_offset(&sm.fields, ord);
                        for (out_i, &fi) in ord.iter().enumerate() {
                            self.emit_struct_init_field(
                                out_i,
                                &sm.fields[fi],
                                astart,
                                alen,
                                base_tmp,
                            );
                        }
                    } else {
                        let mut order = vec![0usize; sm.fields.len()];
                        sort_field_indices_by_offset(&sm.fields, &mut order);
                        for (out_i, &fi) in order.iter().enumerate() {
                            self.emit_struct_init_field(
                                out_i,
                                &sm.fields[fi],
                                astart,
                                alen,
                                base_tmp,
                            );
                        }
                    }
                    self.out.push('}');
                }
            }
            ResolvedCall::DirectFn(fid) => {
                let _ = write!(self.out, "_neo_fn_{}(", fid.0);
                self.emit_fn_call_args(fid, args, None, self.usage.uses_bindless);
                self.out.push(')');
            }
            ResolvedCall::UfcsFn { fid, receiver } => {
                let _ = write!(self.out, "_neo_fn_{}(", fid.0);
                self.emit_fn_call_args(fid, args, Some(receiver), self.usage.uses_bindless);
                self.out.push(')');
            }
            ResolvedCall::PolyMath { op, receiver, .. } => {
                let fname = match op {
                    PolyMathOp::Min => "min",
                    PolyMathOp::Max => "max",
                    PolyMathOp::Abs => "abs",
                    PolyMathOp::Clamp => "clamp",
                    PolyMathOp::Fma => "fma",
                    PolyMathOp::Lerp => "mix",
                    PolyMathOp::Sign => "sign",
                };
                let _ = write!(self.out, "{fname}(");
                self.emit_call_args(args, receiver, false);
                self.out.push(')');
            }
            ResolvedCall::Runtime(rt) => {
                let fname = runtime_math_msl_name(rt);
                let _ = write!(self.out, "{fname}(");
                self.emit_call_args(args, None, false);
                self.out.push(')');
            }
            ResolvedCall::UfcsRuntime { func, receiver } => {
                let fname = runtime_math_msl_name(func);
                let _ = write!(self.out, "{fname}(");
                self.emit_call_args(args, Some(receiver), false);
                self.out.push(')');
            }
            ResolvedCall::DistinctInit(_) => {
                self.out.push_str("static_cast<");
                self.write_ty(ret_ty);
                self.out.push_str(">(");
                if alen > 0 {
                    self.emit_expr(self.cf.ast.call_args[astart].expr);
                } else {
                    self.out.push('0');
                }
                self.out.push(')');
            }
            _ => {
                self.out.push('0');
            }
        }
    }
}
