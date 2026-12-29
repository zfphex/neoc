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
    CompiledShader, FnId, GpuIntrinsicOp, GpuPtrOp, GpuSliceOp, GpuStage, GpuTexOp, PolyMathOp,
    ProgramIndex, ResolvedCall, SemaScratch, StructFieldMeta, StructMeta, TypeId, TypeKind,
    TypedBody, check_body_with_scratch,
};
use crate::span::{DiagBag, LocalInterner, LocalSymSnapshot};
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
    let mut all_gpu_fids: Vec<FnId> = Vec::new();
    for sig in &index.fns {
        if let Some(stage) = sig.gpu_stage {
            all_gpu_fids.push(sig.id);
            if matches!(
                stage,
                GpuStage::Vertex | GpuStage::Fragment | GpuStage::Compute(_)
            ) {
                entry_fids.push(sig.id);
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
    index.gpu_shaders = shaders;
}

pub(crate) fn is_simd_vec(sm: &StructMeta) -> bool {
    sm.is_simd && sm.simd_lane.is_some() && matches!(sm.simd_lanes, 2 | 3 | 4)
}

fn simd_msl_type(sm: &StructMeta, packed: bool) -> &'static str {
    let lane = sm.simd_lane.unwrap_or(TypeId::F32);
    match (lane, sm.simd_lanes, packed) {
        (TypeId::F32, 2, _) => "float2",
        (TypeId::F32, 3, true) => "packed_float3",
        (TypeId::F32, 3, false) => "float3",
        (TypeId::F32, 4, _) => "float4",
        (TypeId::I32, 2, _) => "int2",
        (TypeId::I32, 3, true) => "packed_int3",
        (TypeId::I32, 3, false) => "int3",
        (TypeId::I32, 4, _) => "int4",
        (TypeId::U32, 2, _) => "uint2",
        (TypeId::U32, 3, true) => "packed_uint3",
        (TypeId::U32, 3, false) => "uint3",
        (TypeId::U32, 4, _) => "uint4",
        _ => "float4",
    }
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

fn collect_type_deps(
    index: &ProgramIndex,
    typed: Option<&TypedBody>,
    tid: TypeId,
    stamp: u32,
    struct_state: &mut Vec<u32>,
    slice_seen: &mut Vec<u32>,
    usage: &mut ShaderUsage,
) {
    if tid.0 < 16 {
        return;
    }
    let meta = match typed {
        Some(tb) => tb.type_meta(index, tid),
        None => index.type_meta(tid),
    };
    match &meta.kind {
        TypeKind::Struct(sm) => {
            if is_simd_vec(sm) {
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
            for f in &sm.fields {
                collect_type_deps(index, typed, f.ty, stamp, struct_state, slice_seen, usage);
            }
            struct_state[idx] = stamp + 1;
            usage.structs.push(tid);
        }
        TypeKind::GpuPtr { elem, .. } => {
            collect_type_deps(index, typed, *elem, stamp, struct_state, slice_seen, usage);
        }
        TypeKind::GpuSlice { elem, is_rw } => {
            collect_type_deps(index, typed, *elem, stamp, struct_state, slice_seen, usage);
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
            collect_type_deps(index, typed, *elem, stamp, struct_state, slice_seen, usage);
        }
        _ => {}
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

    for p in &sig.params {
        collect_type_deps(index, None, p.ty, stamp, struct_state, slice_seen, usage);
    }
    collect_type_deps(index, None, sig.ret_ty, stamp, struct_state, slice_seen, usage);

    if let Some(cf) = checked.get(fid) {
        for &ty in &cf.typed.expr_types {
            if ty != TypeId::ERROR && ty != TypeId::VOID {
                collect_type_deps(
                    index,
                    Some(&cf.typed),
                    ty,
                    stamp,
                    struct_state,
                    slice_seen,
                    usage,
                );
            }
        }

        for call in &cf.typed.call_targets {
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
                    if fn_state[callee.0 as usize] != stamp + 1 {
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
            let _ = writeln!(out, " {fname} [[position]];");
            marked_pos = true;
        } else {
            let _ = writeln!(out, " {fname};");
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
            if matches!(index.type_meta(sig.ret_ty).kind, TypeKind::Struct(_)) {
                Some(sig.ret_ty)
            } else {
                None
            }
        }
        GpuStage::Fragment => sig.params.first().and_then(|p| {
            if matches!(index.type_meta(p.ty).kind, TypeKind::Struct(_)) {
                Some(p.ty)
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
                 atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_uint*>(p), &expected, desired, memory_order_relaxed, memory_order_relaxed);\n\
                 return expected;\n\
             }\n\
             inline int _noapi_cas_i32(device int* p, int expected, int desired) {\n\
                 atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_int*>(p), &expected, desired, memory_order_relaxed, memory_order_relaxed);\n\
                 return expected;\n\
             }\n\n",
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

    if index.profile == CompileProfile::Sandbox && !usage.slices.is_empty() {
        out.push_str(
            "template<typename R, typename S>\n\
             inline R _neo_slice_get(S s, ulong idx) { if (idx < s.len) return s.ptr[idx]; return R{}; }\n\n",
        );
    }

    // Emit slice wrapper structs (already deduped by `(elem, is_rw)`).
    for &(elem, is_rw) in &usage.slices {
        if matches!(index.type_meta(elem).kind, TypeKind::Struct(ref sm) if !is_simd_vec(sm)) {
            let _ = writeln!(out, "struct _neo_s_{};", elem.0);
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
        write_msl_type(out, index, Some(&cf.typed), p.ty, false);
        let pname = index.interner.resolve(p.name);
        let _ = write!(out, " {pname}");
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
        out,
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
        match (stage, i, &index.type_meta(p.ty).kind) {
            (_, _, TypeKind::GpuPtr { elem, .. }) => {
                out.push_str("constant ");
                write_msl_type(out, index, Some(&cf.typed), *elem, false);
                let _ = write!(out, "& {pname} [[buffer(0)]]");
            }
            (GpuStage::Fragment, 0, _) => {
                write_msl_type(out, index, Some(&cf.typed), p.ty, false);
                let _ = write!(out, " {pname} [[stage_in]]");
            }
            _ => {
                write_msl_type(out, index, Some(&cf.typed), p.ty, false);
                let _ = write!(out, " {pname}");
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
        out,
        indent: 1,
    };
    emitter.emit_stmts(cf.body_stmts);
    emitter.out.push_str("}\n");
}

fn runtime_math_msl_name(rt: RuntimeFn) -> &'static str {
    match rt {
        RuntimeFn::MathSin => "sin",
        RuntimeFn::MathCos => "cos",
        RuntimeFn::MathTan => "tan",
        RuntimeFn::MathAsin => "asin",
        RuntimeFn::MathAcos => "acos",
        RuntimeFn::MathAtan => "atan",
        RuntimeFn::MathAtan2 => "atan2",
        RuntimeFn::MathSqrt => "sqrt",
        RuntimeFn::MathPow => "pow",
        RuntimeFn::MathFloor => "floor",
        RuntimeFn::MathCeil => "ceil",
        RuntimeFn::MathRound => "round",
        RuntimeFn::MathTrunc => "trunc",
        RuntimeFn::MathExp => "exp",
        RuntimeFn::MathLog => "log",
        RuntimeFn::MathLog10 => "log10",
        _ => "sin",
    }
}

struct BodyEmitter<'a> {
    index: &'a ProgramIndex,
    cf: &'a CheckedGpuFn,
    usage: &'a ShaderUsage,
    out: &'a mut String,
    indent: usize,
}

impl<'a> BodyEmitter<'a> {
    fn write_indent(&mut self) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
    }

    fn tmeta(&self, tid: TypeId) -> &crate::sema::TypeMeta {
        self.cf.typed.type_meta(self.index, tid)
    }

    fn write_ty(&mut self, tid: TypeId) {
        write_msl_type(self.out, self.index, Some(&self.cf.typed), tid, false);
    }

    fn emit_stmts(&mut self, range: IdRange) {
        let start = range.start as usize;
        let end = start + range.len as usize;
        for i in start..end {
            let sid = self.cf.ast.stmt_ids[i];
            self.emit_stmt(sid);
        }
    }

    fn emit_stmt(&mut self, sid: StmtId) {
        let stmt = &self.cf.ast.stmt(sid).kind;
        match stmt {
            StmtKind::VarDecl { name, init, .. } => {
                let vty = self.cf.typed.expr_types[init.0 as usize];
                self.write_indent();
                self.write_ty(vty);
                self.out.push(' ');
                self.out
                    .push_str(self.cf.locals.resolve(&self.index.interner, *name));
                self.out.push_str(" = ");
                self.emit_expr(*init);
                self.out.push_str(";\n");
            }
            StmtKind::Assign { target, op, value, .. } => {
                let sandbox_slice_guard = if self.index.profile == CompileProfile::Sandbox {
                    let mut cur = *target;
                    let mut found = None;
                    loop {
                        match self.cf.ast.expr(cur).kind {
                            ExprKind::Index(base, idx) => {
                                let bty = self.cf.typed.expr_types[base.0 as usize];
                                if matches!(self.tmeta(bty).kind, TypeKind::GpuSlice { .. }) {
                                    found = Some((base, idx));
                                    break;
                                }
                                cur = base;
                            }
                            ExprKind::Field(base, _) => cur = base,
                            _ => break,
                        }
                    }
                    found
                } else {
                    None
                };
                if let Some((sbase, sidx)) = sandbox_slice_guard {
                    self.write_indent();
                    self.out.push_str("if ((ulong)(");
                    self.emit_expr(sidx);
                    self.out.push_str(") < (");
                    self.emit_expr(sbase);
                    self.out.push_str(").len) {\n");
                    self.indent += 1;
                }
                self.write_indent();
                // Both implicit declarations and reassignments have a local ID.
                // Only the binding statement should introduce a new MSL variable.
                if matches!(op, AssignOp::Assign)
                    && let Some(lid) = self.cf.typed.stmt_locals[sid.0 as usize]
                    && self.cf.typed.locals[lid.0 as usize].span == self.cf.ast.stmt(sid).span
                {
                    self.write_ty(self.cf.typed.locals[lid.0 as usize].ty);
                    self.out.push(' ');
                }
                self.emit_lvalue(*target);
                let op_s = match op {
                    AssignOp::Assign => " = ",
                    AssignOp::AddAssign
                    | AssignOp::WrappingAddAssign
                    | AssignOp::SaturatingAddAssign => " += ",
                    AssignOp::SubAssign
                    | AssignOp::WrappingSubAssign
                    | AssignOp::SaturatingSubAssign => " -= ",
                    AssignOp::MulAssign
                    | AssignOp::WrappingMulAssign
                    | AssignOp::SaturatingMulAssign => " *= ",
                    AssignOp::DivAssign => " /= ",
                    AssignOp::RemAssign => " %= ",
                    AssignOp::BitAndAssign => " &= ",
                    AssignOp::BitOrAssign => " |= ",
                    AssignOp::BitXorAssign => " ^= ",
                    AssignOp::ShlAssign => " <<= ",
                    AssignOp::ShrAssign => " >>= ",
                };
                self.out.push_str(op_s);
                self.emit_expr(*value);
                self.out.push_str(";\n");
                if sandbox_slice_guard.is_some() {
                    self.indent -= 1;
                    self.write_indent();
                    self.out.push_str("}\n");
                }
            }
            StmtKind::MultiAssign { values, .. } => {
                for &ve in &self.cf.ast.expr_ids[values.as_usize()] {
                    self.write_indent();
                    self.out.push_str("(void)(");
                    self.emit_expr(ve);
                    self.out.push_str(");\n");
                }
            }
            StmtKind::Expr(e) => {
                if let ExprKind::If {
                    cond,
                    then_stmts,
                    else_stmts,
                    uniform_skip,
                } = self.cf.ast.expr(*e).kind
                {
                    if uniform_skip && else_stmts.len == 0 {
                        self.write_indent();
                        self.out.push_str("if (simd_any(");
                        self.emit_expr(cond);
                        self.out.push_str(")) {\n");
                        self.indent += 1;
                    }
                    self.write_indent();
                    self.out.push_str("if (");
                    self.emit_expr(cond);
                    self.out.push_str(") {\n");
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
                    if uniform_skip && else_stmts.len == 0 {
                        self.indent -= 1;
                        self.write_indent();
                        self.out.push_str("}\n");
                    }
                } else {
                    self.write_indent();
                    self.emit_expr(*e);
                    self.out.push_str(";\n");
                }
            }
            StmtKind::Return(vals) => {
                self.write_indent();
                if vals.len == 0 {
                    self.out.push_str("return;\n");
                } else {
                    let e = self.cf.ast.expr_ids[vals.start as usize];
                    self.out.push_str("return ");
                    self.emit_expr(e);
                    self.out.push_str(";\n");
                }
            }
            StmtKind::LoopInfinite { body } => {
                self.write_indent();
                self.out.push_str("while (true) {\n");
                self.indent += 1;
                self.emit_stmts(*body);
                self.indent -= 1;
                self.write_indent();
                self.out.push_str("}\n");
            }
            StmtKind::LoopCond { cond, body } => {
                self.write_indent();
                self.out.push_str("while (");
                self.emit_expr(*cond);
                self.out.push_str(") {\n");
                self.indent += 1;
                self.emit_stmts(*body);
                self.indent -= 1;
                self.write_indent();
                self.out.push_str("}\n");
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
                    let vty = self.cf.typed.expr_types[lo.0 as usize];
                    let vname = self.cf.locals.resolve(&self.index.interner, var);
                    self.write_indent();
                    self.out.push_str("for (");
                    self.write_ty(vty);
                    let _ = write!(self.out, " {vname} = ");
                    self.emit_expr(lo);
                    let _ = write!(self.out, "; {vname} < ");
                    self.emit_expr(hi);
                    let _ = write!(self.out, "; ++{vname}) {{\n");
                    self.indent += 1;
                    if let Some(flt) = filter {
                        self.write_indent();
                        self.out.push_str("if (!(");
                        self.emit_expr(flt);
                        self.out.push_str(")) continue;\n");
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
        if let ExprKind::Index(base, idx) = self.cf.ast.expr(eid).kind {
            let bty = self.cf.typed.expr_types[base.0 as usize];
            if matches!(self.tmeta(bty).kind, TypeKind::GpuSlice { .. }) {
                self.emit_expr(base);
                self.out.push_str(".ptr[");
                self.emit_expr(idx);
                self.out.push(']');
                return;
            }
        }
        self.emit_expr(eid);
    }

    fn emit_expr(&mut self, eid: ExprId) {
        let ety = self.cf.typed.expr_types[eid.0 as usize];
        let expr = &self.cf.ast.expr(eid).kind;
        match expr {
            ExprKind::Int(v, _) => {
                let _ = write!(self.out, "{v}");
                if ety == TypeId::U32 {
                    self.out.push('u');
                } else if ety == TypeId::U64 {
                    self.out.push_str("ul");
                }
            }
            ExprKind::IntWide(idx, _) => {
                let v = self.cf.ast.wide_ints[*idx as usize];
                let _ = write!(self.out, "{v}");
                if ety == TypeId::U32 {
                    self.out.push('u');
                } else if ety == TypeId::U64 {
                    self.out.push_str("ul");
                }
            }
            ExprKind::Float(v, _) => {
                if v.fract() == 0.0 {
                    let _ = write!(self.out, "{v:.1}f");
                } else {
                    let _ = write!(self.out, "{v}f");
                }
            }
            ExprKind::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
            ExprKind::Byte(b) => {
                let _ = write!(self.out, "{b}u");
            }
            ExprKind::Ident(sym) => {
                self.out
                    .push_str(self.cf.locals.resolve(&self.index.interner, *sym));
            }
            ExprKind::Paren(inner) => {
                self.out.push('(');
                self.emit_expr(*inner);
                self.out.push(')');
            }
            ExprKind::Unary(op, inner) => {
                if let ResolvedCall::DirectFn(fid) = self.cf.typed.call_targets[eid.0 as usize] {
                    let _ = write!(self.out, "_neo_fn_{}(", fid.0);
                    self.emit_expr(*inner);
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
                self.emit_expr(*inner);
                self.out.push(')');
            }
            ExprKind::Binary(op, lhs, rhs) => {
                if let ResolvedCall::DirectFn(fid) = self.cf.typed.call_targets[eid.0 as usize] {
                    let _ = write!(self.out, "_neo_fn_{}(", fid.0);
                    self.emit_expr(*lhs);
                    self.out.push_str(", ");
                    self.emit_expr(*rhs);
                    if self.usage.uses_bindless {
                        self.out.push_str(", _noapi_res");
                    }
                    self.out.push(')');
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
                self.emit_expr(*lhs);
                self.out.push_str(op_s);
                self.emit_expr(*rhs);
                self.out.push(')');
            }
            ExprKind::Cast(inner, _, _) => {
                self.out.push_str("static_cast<");
                self.write_ty(ety);
                self.out.push_str(">(");
                self.emit_expr(*inner);
                self.out.push(')');
            }
            ExprKind::Field(base, fsym) => {
                let fname = self.cf.locals.resolve(&self.index.interner, *fsym);
                let need_unpack = matches!(
                    self.tmeta(ety).kind,
                    TypeKind::Struct(ref sm) if is_simd_vec(sm) && sm.simd_lanes == 3
                );
                if need_unpack {
                    self.write_ty(ety);
                    self.out.push('(');
                    self.emit_expr(*base);
                    let _ = write!(self.out, ".{fname})");
                } else {
                    self.emit_expr(*base);
                    let _ = write!(self.out, ".{fname}");
                }
            }
            ExprKind::Index(base, idx) => {
                let bty = self.cf.typed.expr_types[base.0 as usize];
                if matches!(self.tmeta(bty).kind, TypeKind::GpuSlice { .. }) {
                    if self.index.profile == CompileProfile::Sandbox {
                        self.out.push_str("_neo_slice_get<");
                        self.write_ty(ety);
                        self.out.push_str(">(");
                        self.emit_expr(*base);
                        self.out.push_str(", static_cast<ulong>(");
                        self.emit_expr(*idx);
                        self.out.push_str("))");
                    } else {
                        self.emit_expr(*base);
                        self.out.push_str(".ptr[");
                        self.emit_expr(*idx);
                        self.out.push(']');
                    }
                } else {
                    self.emit_expr(*base);
                    self.out.push('[');
                    self.emit_expr(*idx);
                    self.out.push(']');
                }
            }
            ExprKind::Call { args, .. } => {
                self.emit_call(eid, *args, ety);
            }
            _ => {
                self.out.push('0');
            }
        }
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

    fn emit_struct_init_field(
        &mut self,
        out_i: usize,
        decl_i: usize,
        f: &StructFieldMeta,
        astart: usize,
        alen: usize,
    ) {
        if out_i > 0 {
            self.out.push_str(", ");
        }
        let fname = self.index.interner.resolve(f.name);
        let _ = write!(self.out, ".{fname} = ");
        let arg_e = (0..alen)
            .find(|&ai| self.cf.ast.call_args[astart + ai].name == Some(f.name))
            .or_else(|| if decl_i < alen { Some(decl_i) } else { None });
        if let Some(ai) = arg_e {
            self.emit_expr(self.cf.ast.call_args[astart + ai].expr);
        } else {
            self.out.push('0');
        }
    }

    fn emit_call(&mut self, eid: ExprId, args: IdRange, ret_ty: TypeId) {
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
                        "threadgroup_barrier(mem_flags::mem_threadgroup)"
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
                    self.emit_expr(recv);
                    self.out.push(')');
                }
                GpuPtrOp::Add => {
                    self.out.push_str("((");
                    self.emit_expr(recv);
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
                    self.emit_expr(recv);
                    self.out.push(')');
                }
                GpuPtrOp::AtomicCas => {
                    let helper = if elem_ty == TypeId::I32 { "_noapi_cas_i32" } else { "_noapi_cas_u32" };
                    self.out.push_str(helper);
                    self.out.push_str("((");
                    self.emit_expr(recv);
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
                    let aty = if elem_ty == TypeId::I32 { "device atomic_int*" } else { "device atomic_uint*" };
                    let _ = write!(self.out, "{fname}(reinterpret_cast<{aty}>((");
                    self.emit_expr(recv);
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
                    self.emit_expr(self.cf.ast.call_args[astart].expr);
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
                    self.emit_expr(self.cf.ast.call_args[astart].expr);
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
                    self.emit_expr(self.cf.ast.call_args[astart].expr);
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
                    self.emit_expr(self.cf.ast.call_args[astart].expr);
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
                if is_simd_vec(sm) {
                    let vty = simd_msl_type(sm, false);
                    let _ = write!(self.out, "{vty}(");
                    self.emit_call_args(args, None, false);
                    self.out.push(')');
                } else {
                    let _ = write!(self.out, "_neo_s_{}{{", stid.0);
                    if fields_are_offset_sorted(&sm.fields) {
                        for (i, f) in sm.fields.iter().enumerate() {
                            self.emit_struct_init_field(i, i, f, astart, alen);
                        }
                    } else if sm.fields.len() <= 32 {
                        let mut order = [0usize; 32];
                        let ord = &mut order[..sm.fields.len()];
                        sort_field_indices_by_offset(&sm.fields, ord);
                        for (out_i, &decl_i) in ord.iter().enumerate() {
                            self.emit_struct_init_field(
                                out_i,
                                decl_i,
                                &sm.fields[decl_i],
                                astart,
                                alen,
                            );
                        }
                    } else {
                        let mut order = vec![0usize; sm.fields.len()];
                        sort_field_indices_by_offset(&sm.fields, &mut order);
                        for (out_i, &decl_i) in order.iter().enumerate() {
                            self.emit_struct_init_field(
                                out_i,
                                decl_i,
                                &sm.fields[decl_i],
                                astart,
                                alen,
                            );
                        }
                    }
                    self.out.push('}');
                }
            }
            ResolvedCall::DirectFn(fid) => {
                let _ = write!(self.out, "_neo_fn_{}(", fid.0);
                self.emit_call_args(args, None, self.usage.uses_bindless);
                self.out.push(')');
            }
            ResolvedCall::UfcsFn { fid, receiver } => {
                let _ = write!(self.out, "_neo_fn_{}(", fid.0);
                self.emit_call_args(args, Some(receiver), self.usage.uses_bindless);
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
