//! Direct Neolang `TypedBody` -> SPIR-V 1.5 binary emitter (`spec/10_gpu_programming.typ`).
//!
//! Zero external dependencies, zero hash maps, 100% safe Rust (`#![deny(unsafe_code)]`).
//! Emits directly from `(ProgramIndex, AstArena, TypedBody)` into SPIR-V `u32` words
//! using reusable `SpvScratch` buffers, fixed stack arrays for fixed-domain SPIR-V tables,
//! and flat SoA lookup tables for dynamic types, constants, and locals.
//!
//! Conforms to `noapi`'s Vulkan 1.3/1.4 3-rule Shader ABI:
//! 1. 8-byte `PushConstant` root carrying the 64-bit BDA pointer (`u64`).
//! 2. Descriptor Set 0 global bindless table (binding 0 = 12 static samplers,
//!    binding 1 = `SAMPLED_IMAGE[]`, binding 2 = `STORAGE_IMAGE[]`), emitted only when used.
//! 3. Byte-exact scalar host struct layout from Pass 1 `TypeMeta` field offsets.

use crate::ast::*;
use crate::config::CompileProfile;
use crate::gpu_msl::{CheckedGpuFn, CheckedGpuTable, ShaderUsage, is_simd_vec, is_stage_io_int};
use crate::runtime::RuntimeFn;
use crate::sema::{
    ConstVal, FnId, GpuIntrinsicOp, GpuStage, GpuTexOp, LocalId, PolyMathOp, ProgramIndex,
    ResolvedCall, ResolvedField, TypeId, TypeKind, TypedBody,
};
use crate::span::SymId;

// -- SPIR-V 1.5 constants ----------------------------------------------------------------

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;

// Capabilities (ordered for bitmask emission)
const CAP_TABLE: [u32; 15] = [
    1,    // 0: Shader
    11,   // 1: Int64
    22,   // 2: Int16
    39,   // 3: Int8
    55,   // 4: StorageImageReadWithoutFormat
    56,   // 5: StorageImageWriteWithoutFormat
    4427, // 6: DrawParameters
    62,   // 7: GroupNonUniformVote
    4433, // 8: StorageBuffer16BitAccess
    4448, // 9: StorageBuffer8BitAccess
    5301, // 10: ShaderNonUniform
    5302, // 11: RuntimeDescriptorArray
    5307, // 12: SampledImageArrayNonUniformIndexing
    5309, // 13: StorageImageArrayNonUniformIndexing
    5347, // 14: PhysicalStorageBufferAddresses
];
const CAP_BIT_SHADER: u32 = 1 << 0;
const CAP_BIT_INT64: u32 = 1 << 1;
const CAP_BIT_INT16: u32 = 1 << 2;
const CAP_BIT_INT8: u32 = 1 << 3;
const CAP_BIT_STORAGE_IMG_READ: u32 = 1 << 4;
const CAP_BIT_STORAGE_IMG_WRITE: u32 = 1 << 5;
const CAP_BIT_DRAW_PARAMS: u32 = 1 << 6;
const CAP_BIT_GROUP_NON_UNIFORM_VOTE: u32 = 1 << 7;
const CAP_BIT_STORAGE_BUF_16: u32 = 1 << 8;
const CAP_BIT_STORAGE_BUF_8: u32 = 1 << 9;
const CAP_BIT_NON_UNIFORM: u32 = 1 << 10;
const CAP_BIT_RUNTIME_DESC_ARR: u32 = 1 << 11;
const CAP_BIT_SAMPLED_NON_UNIFORM: u32 = 1 << 12;
const CAP_BIT_STORAGE_NON_UNIFORM: u32 = 1 << 13;
const CAP_BIT_PHYS_STORAGE_BUF: u32 = 1 << 14;

#[allow(dead_code)]
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const SCOPE_SUBGROUP: u32 = 3;

// Addressing / Memory models
const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
const MEM_GLSL450: u32 = 1;

// Execution models & modes
const EXEC_VERTEX: u32 = 0;
const EXEC_FRAGMENT: u32 = 4;
const EXEC_GL_COMPUTE: u32 = 5;
const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const MODE_LOCAL_SIZE: u32 = 17;

// Storage classes
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

// Decorations
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_NON_UNIFORM: u32 = 5300;

// BuiltIns
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;
const BUILTIN_BASE_INSTANCE: u32 = 4425;

// Builtin input slot indices into `[u32; 7]`
const BI_VERTEX_ID: usize = 0;
const BI_INSTANCE_ID: usize = 1;
const BI_BASE_INSTANCE: usize = 2;
const BI_FRAG_COORD: usize = 3;
const BI_THREAD_ID: usize = 4;
const BI_GROUP_ID: usize = 5;
const BI_LOCAL_ID: usize = 6;

// Dynamic type key tags (packed in upper 8 bits of `u64`)
const TY_TAG_STRUCT_VAL: u64 = 1 << 56;
const TY_TAG_STRUCT_LAYOUT: u64 = 2 << 56;
const TY_TAG_BUF_BLOCK: u64 = 3 << 56;
const TY_TAG_PTR: u64 = 4 << 56;
const TY_TAG_ARRAY: u64 = 5 << 56;

// Memory operands & barriers
const MEM_ALIGNED: u32 = 0x2;
const IMAGE_OP_LOD: u32 = 0x2;
const SCOPE_WORKGROUP: u32 = 2;
const SEM_ACQUIRE_RELEASE_WORKGROUP: u32 = 0x0148;

// Opcodes
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_U_CONVERT: u16 = 113;
const OP_S_CONVERT: u16 = 114;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_BITCAST: u16 = 124;
const OP_S_NEGATE: u16 = 126;
const OP_F_NEGATE: u16 = 127;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_S_DIV: u16 = 135;
const OP_F_DIV: u16 = 136;
const OP_U_MOD: u16 = 137;
const OP_S_REM: u16 = 138;
const OP_F_REM: u16 = 140;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_LOGICAL_EQUAL: u16 = 164;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GT: u16 = 172;
const OP_S_GT: u16 = 173;
const OP_U_GE: u16 = 174;
const OP_S_GE: u16 = 175;
const OP_U_LT: u16 = 176;
const OP_S_LT: u16 = 177;
const OP_U_LE: u16 = 178;
const OP_S_LE: u16 = 179;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
const OP_F_ORD_LT: u16 = 184;
const OP_F_ORD_GT: u16 = 186;
const OP_F_ORD_LE: u16 = 188;
const OP_F_ORD_GE: u16 = 190;
const OP_SHR_LOGICAL: u16 = 194;
const OP_SHR_ARITH: u16 = 195;
const OP_SHL: u16 = 196;
const OP_BIT_OR: u16 = 197;
const OP_BIT_XOR: u16 = 198;
const OP_BIT_AND: u16 = 199;
const OP_BIT_NOT: u16 = 200;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_IADD: u16 = 234;
const OP_ATOMIC_ISUB: u16 = 235;
const OP_ATOMIC_SMIN: u16 = 236;
const OP_ATOMIC_UMIN: u16 = 237;
const OP_ATOMIC_SMAX: u16 = 238;
const OP_ATOMIC_UMAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const SCOPE_DEVICE: u32 = 1;
const SEM_NONE: u32 = 0;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_RETURN_VALUE: u16 = 254;
const OP_UNREACHABLE: u16 = 255;
const OP_COPY_LOGICAL: u16 = 400;

// GLSL.std.450 opcodes
const GLSL_ROUND: u32 = 1;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_SABS: u32 = 5;
const GLSL_FSIGN: u32 = 6;
const GLSL_SSIGN: u32 = 7;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_TAN: u32 = 15;
const GLSL_ASIN: u32 = 16;
const GLSL_ACOS: u32 = 17;
const GLSL_ATAN: u32 = 18;
const GLSL_ATAN2: u32 = 25;
const GLSL_POW: u32 = 26;
const GLSL_EXP: u32 = 27;
const GLSL_LOG: u32 = 28;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_FMIN: u32 = 37;
const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_FMAX: u32 = 40;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FCLAMP: u32 = 43;
const GLSL_UCLAMP: u32 = 44;
const GLSL_SCLAMP: u32 = 45;
const GLSL_FMIX: u32 = 46;

// -- Low-level word helpers --------------------------------------------------------------

#[inline(always)]
fn push_head(buf: &mut Vec<u32>, op: u16, arg_count: usize) {
    buf.push((((arg_count + 1) as u32) << 16) | (op as u32));
}

#[inline(always)]
fn push_inst(buf: &mut Vec<u32>, op: u16, ops: &[u32]) {
    push_head(buf, op, ops.len());
    buf.extend_from_slice(ops);
}

#[inline(always)]
fn write_word(out: &mut Vec<u8>, w: u32) {
    out.extend_from_slice(&w.to_le_bytes());
}

#[inline(always)]
fn write_inst(out: &mut Vec<u8>, op: u16, ops: &[u32]) {
    write_word(out, (((ops.len() + 1) as u32) << 16) | (op as u32));
    for &w in ops {
        write_word(out, w);
    }
}

#[inline]
fn string_word_len(s: &str) -> usize {
    (s.len() + 1).div_ceil(4)
}

fn write_string_words(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let words = string_word_len(s);
    for w in 0..words {
        let mut word = 0u32;
        for b in 0..4 {
            let idx = w * 4 + b;
            let byte = if idx < bytes.len() { bytes[idx] } else { 0 };
            word |= (byte as u32) << (b * 8);
        }
        write_word(out, word);
    }
}

#[inline(always)]
fn sc_tag(sc: u32) -> u64 {
    match sc {
        SC_UNIFORM_CONSTANT => 1,
        SC_INPUT => 2,
        SC_OUTPUT => 3,
        SC_FUNCTION => 4,
        SC_PUSH_CONSTANT => 5,
        SC_PHYSICAL_STORAGE_BUFFER => 6,
        _ => 7,
    }
}

// Scalar indices into `scalar_tys: [u32; 11]`
const SC_VOID: usize = 0;
const SC_BOOL: usize = 1;
const SC_I8: usize = 2;
const SC_U8: usize = 3;
const SC_I16: usize = 4;
const SC_U16: usize = 5;
const SC_I32: usize = 6;
const SC_U32: usize = 7;
const SC_I64: usize = 8;
const SC_U64: usize = 9;
const SC_F32: usize = 10;

// -- Reusable scratch memory across all shaders ------------------------------------------

/// Reusable heap buffers for SPIR-V emission. Allocated once per compilation and cleared
/// between `@gpu` entry points so subsequent shaders do zero intermediate allocations.
#[derive(Default)]
pub(crate) struct SpvScratch {
    // Module sections
    decorations: Vec<u32>,
    types_consts: Vec<u32>,
    globals: Vec<u32>,
    functions: Vec<u32>,
    interface_vars: Vec<u32>,

    // Dynamic SoA lookup tables
    type_keys: Vec<u64>,
    type_ids: Vec<u32>,
    fn_param_pool: Vec<u32>,
    fn_types: Vec<(u32, u32, u16, u16)>, // (spv_id, ret_ty, param_start, param_len)
    const32_keys: Vec<u64>,              // (spv_ty << 32) | raw_bits
    const32_ids: Vec<u32>,
    const64_vals: Vec<(u32, u64)>,       // (spv_ty, raw_bits)
    const64_ids: Vec<u32>,
    const_null_tys: Vec<u32>,
    const_null_ids: Vec<u32>,
    helper_fids: Vec<FnId>,
    helper_ids: Vec<u32>,

    // Per-function reusable buffers
    var_decls: Vec<u32>,
    body: Vec<u32>,
    /// Direct O(1) lookup indexed by `LocalId.0`: `(var_id, tid, spv_ty)` (`var_id == 0` = unallocated).
    local_slots: Vec<(u32, TypeId, u32)>,
    local_syms: Vec<SymId>,
    local_sym_info: Vec<(u32, TypeId, u32)>,
    loops: Vec<(u32, u32)>,
    /// Stack-framed scratch for call args, struct init fields, and composite operands.
    tmp_ids: Vec<u32>,
    /// Reusable stage-output field mapping `(struct_field_idx, output_var_id)`.
    stage_out_fields: Vec<(usize, u32)>,
}

impl SpvScratch {
    fn clear_module(&mut self) {
        self.decorations.clear();
        self.types_consts.clear();
        self.globals.clear();
        self.functions.clear();
        self.interface_vars.clear();
        self.type_keys.clear();
        self.type_ids.clear();
        self.fn_param_pool.clear();
        self.fn_types.clear();
        self.const32_keys.clear();
        self.const32_ids.clear();
        self.const64_vals.clear();
        self.const64_ids.clear();
        self.const_null_tys.clear();
        self.const_null_ids.clear();
        self.helper_fids.clear();
        self.helper_ids.clear();
        self.stage_out_fields.clear();
        self.clear_fn();
    }

    fn clear_fn(&mut self) {
        self.var_decls.clear();
        self.body.clear();
        self.local_slots.clear();
        self.local_syms.clear();
        self.local_sym_info.clear();
        self.loops.clear();
        self.tmp_ids.clear();
    }
}

struct SpvModule<'a, 's> {
    index: &'a ProgramIndex,
    s: &'s mut SpvScratch,
    next_id: u32,
    caps_mask: u32,
    glsl_ext: u32,

    // Fixed-domain stack caches (0 = unallocated)
    scalar_tys: [u32; 11],
    vec_tys: [u32; 33], // scalar_slot (0..11) * 3 + (lanes - 2)
    const_bool: [u32; 2],
    builtin_vars: [u32; 7],

    // Singleton types (0 = unallocated)
    ty_slice_val: u32,
    ty_slice_layout: u32,
    ty_push_block: u32,
    ty_sampler: u32,
    ty_sampler_arr12: u32,
    // Indexed by image kind: 0 = 2D, 1 = 3D, 2 = 2DArray, 3 = Cube
    ty_sampled_img: [u32; 4],
    ty_sampled_img_comb: [u32; 4],
    ty_runtime_sampled_imgs: [u32; 4],
    ty_storage_img: u32,
    ty_runtime_storage_imgs: u32,

    // Singleton globals (0 = unallocated)
    push_var: u32,
    samplers_var: u32,
    sampled_imgs_var: [u32; 4],
    storage_imgs_var: u32,
}

impl<'a, 's> SpvModule<'a, 's> {
    fn new(index: &'a ProgramIndex, s: &'s mut SpvScratch) -> Self {
        s.clear_module();
        Self {
            index,
            s,
            next_id: 2, // %1 reserved for GLSL.std.450
            caps_mask: CAP_BIT_SHADER | CAP_BIT_PHYS_STORAGE_BUF | CAP_BIT_INT64,
            glsl_ext: 1,
            scalar_tys: [0; 11],
            vec_tys: [0; 33],
            const_bool: [0; 2],
            builtin_vars: [0; 7],
            ty_slice_val: 0,
            ty_slice_layout: 0,
            ty_push_block: 0,
            ty_sampler: 0,
            ty_sampler_arr12: 0,
            ty_sampled_img: [0; 4],
            ty_sampled_img_comb: [0; 4],
            ty_runtime_sampled_imgs: [0; 4],
            ty_storage_img: 0,
            ty_runtime_storage_imgs: 0,
            push_var: 0,
            samplers_var: 0,
            sampled_imgs_var: [0; 4],
            storage_imgs_var: 0,
        }
    }

    #[inline(always)]
    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    #[inline(always)]
    fn decorate(&mut self, target: u32, dec: u32, extra: &[u32]) {
        push_head(&mut self.s.decorations, OP_DECORATE, 2 + extra.len());
        self.s.decorations.push(target);
        self.s.decorations.push(dec);
        self.s.decorations.extend_from_slice(extra);
    }

    #[inline(always)]
    fn member_decorate(&mut self, target: u32, member: u32, dec: u32, extra: &[u32]) {
        push_head(&mut self.s.decorations, OP_MEMBER_DECORATE, 3 + extra.len());
        self.s.decorations.push(target);
        self.s.decorations.push(member);
        self.s.decorations.push(dec);
        self.s.decorations.extend_from_slice(extra);
    }

    #[inline]
    fn add_interface(&mut self, var_id: u32) {
        if !self.s.interface_vars.contains(&var_id) {
            self.s.interface_vars.push(var_id);
        }
    }

    #[inline]
    fn find_dyn_type(&self, key: u64) -> Option<u32> {
        let keys = &self.s.type_keys;
        for i in 0..keys.len() {
            if keys[i] == key {
                return Some(self.s.type_ids[i]);
            }
        }
        None
    }

    #[inline]
    fn insert_dyn_type(&mut self, key: u64, id: u32) {
        self.s.type_keys.push(key);
        self.s.type_ids.push(id);
    }

    // -- Types ---------------------------------------------------------------------------

    fn ty_scalar(&mut self, slot: usize) -> u32 {
        let cached = self.scalar_tys[slot];
        if cached != 0 {
            return cached;
        }
        let id = self.alloc_id();
        match slot {
            SC_VOID => push_inst(&mut self.s.types_consts, OP_TYPE_VOID, &[id]),
            SC_BOOL => push_inst(&mut self.s.types_consts, OP_TYPE_BOOL, &[id]),
            SC_I8 => {
                self.caps_mask |= CAP_BIT_INT8 | CAP_BIT_STORAGE_BUF_8;
                push_inst(&mut self.s.types_consts, OP_TYPE_INT, &[id, 8, 1]);
            }
            SC_U8 => {
                self.caps_mask |= CAP_BIT_INT8 | CAP_BIT_STORAGE_BUF_8;
                push_inst(&mut self.s.types_consts, OP_TYPE_INT, &[id, 8, 0]);
            }
            SC_I16 => {
                self.caps_mask |= CAP_BIT_INT16 | CAP_BIT_STORAGE_BUF_16;
                push_inst(&mut self.s.types_consts, OP_TYPE_INT, &[id, 16, 1]);
            }
            SC_U16 => {
                self.caps_mask |= CAP_BIT_INT16 | CAP_BIT_STORAGE_BUF_16;
                push_inst(&mut self.s.types_consts, OP_TYPE_INT, &[id, 16, 0]);
            }
            SC_I32 => push_inst(&mut self.s.types_consts, OP_TYPE_INT, &[id, 32, 1]),
            SC_U32 => push_inst(&mut self.s.types_consts, OP_TYPE_INT, &[id, 32, 0]),
            SC_I64 => push_inst(&mut self.s.types_consts, OP_TYPE_INT, &[id, 64, 1]),
            SC_U64 => push_inst(&mut self.s.types_consts, OP_TYPE_INT, &[id, 64, 0]),
            SC_F32 => push_inst(&mut self.s.types_consts, OP_TYPE_FLOAT, &[id, 32]),
            _ => push_inst(&mut self.s.types_consts, OP_TYPE_INT, &[id, 32, 0]),
        }
        self.scalar_tys[slot] = id;
        id
    }

    #[inline(always)]
    fn ty_void(&mut self) -> u32 {
        self.ty_scalar(SC_VOID)
    }
    #[inline(always)]
    fn ty_bool(&mut self) -> u32 {
        self.ty_scalar(SC_BOOL)
    }
    #[inline(always)]
    fn ty_u32(&mut self) -> u32 {
        self.ty_scalar(SC_U32)
    }
    #[inline(always)]
    fn ty_i32(&mut self) -> u32 {
        self.ty_scalar(SC_I32)
    }
    #[inline(always)]
    fn ty_u64(&mut self) -> u32 {
        self.ty_scalar(SC_U64)
    }
    #[inline(always)]
    fn ty_f32(&mut self) -> u32 {
        self.ty_scalar(SC_F32)
    }

    fn ty_vec(&mut self, scalar_slot: usize, lanes: u32) -> u32 {
        let slot = scalar_slot.min(10);
        let idx = slot * 3 + (lanes.clamp(2, 4) as usize - 2);
        let cached = self.vec_tys[idx];
        if cached != 0 {
            return cached;
        }
        let elem = self.ty_scalar(slot);
        let id = self.alloc_id();
        push_inst(&mut self.s.types_consts, OP_TYPE_VECTOR, &[id, elem, lanes]);
        self.vec_tys[idx] = id;
        id
    }

    fn ty_ptr(&mut self, sc: u32, pointee: u32) -> u32 {
        let key = TY_TAG_PTR | (sc_tag(sc) << 32) | (pointee as u64);
        if let Some(id) = self.find_dyn_type(key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.s.types_consts,
            OP_TYPE_POINTER,
            &[id, sc, pointee],
        );
        self.insert_dyn_type(key, id);
        id
    }

    fn ty_fn(&mut self, ret: u32, params: &[u32]) -> u32 {
        for &(id, r, start, len) in &self.s.fn_types {
            if r == ret && len as usize == params.len() {
                let s = start as usize;
                if &self.s.fn_param_pool[s..s + params.len()] == params {
                    return id;
                }
            }
        }
        let id = self.alloc_id();
        push_head(&mut self.s.types_consts, OP_TYPE_FUNCTION, 2 + params.len());
        self.s.types_consts.push(id);
        self.s.types_consts.push(ret);
        self.s.types_consts.extend_from_slice(params);
        let start = self.s.fn_param_pool.len() as u16;
        self.s.fn_param_pool.extend_from_slice(params);
        self.s.fn_types.push((id, ret, start, params.len() as u16));
        id
    }

    fn ty_gpu_slice(&mut self, layout: bool) -> u32 {
        if !layout {
            if self.ty_slice_val != 0 {
                return self.ty_slice_val;
            }
            let u64_ty = self.ty_u64();
            let id = self.alloc_id();
            push_inst(
                &mut self.s.types_consts,
                OP_TYPE_STRUCT,
                &[id, u64_ty, u64_ty],
            );
            self.ty_slice_val = id;
            id
        } else {
            if self.ty_slice_layout != 0 {
                return self.ty_slice_layout;
            }
            let u64_ty = self.ty_u64();
            let id = self.alloc_id();
            push_inst(
                &mut self.s.types_consts,
                OP_TYPE_STRUCT,
                &[id, u64_ty, u64_ty],
            );
            self.member_decorate(id, 0, DEC_OFFSET, &[0]);
            self.member_decorate(id, 1, DEC_OFFSET, &[8]);
            self.ty_slice_layout = id;
            id
        }
    }

    #[inline]
    fn scalar_slot_of(tid: TypeId) -> Option<usize> {
        match tid {
            TypeId::VOID | TypeId::NEVER | TypeId::ERROR => Some(SC_VOID),
            TypeId::BOOL => Some(SC_BOOL),
            TypeId::I8 => Some(SC_I8),
            TypeId::U8 => Some(SC_U8),
            TypeId::I16 => Some(SC_I16),
            TypeId::U16 => Some(SC_U16),
            TypeId::I32 => Some(SC_I32),
            TypeId::U32 => Some(SC_U32),
            TypeId::I64 => Some(SC_I64),
            TypeId::U64 => Some(SC_U64),
            TypeId::F32 | TypeId::F64 => Some(SC_F32),
            _ => None,
        }
    }

    #[inline]
    fn unwrap_distinct(&self, typed: Option<&TypedBody>, mut tid: TypeId) -> TypeId {
        loop {
            if tid.0 < 16 {
                return tid;
            }
            let meta = match typed {
                Some(tb) => tb.type_meta(self.index, tid),
                None => self.index.type_meta(tid),
            };
            match &meta.kind {
                TypeKind::Distinct { underlying, .. } => tid = *underlying,
                TypeKind::Enum(em) => tid = em.repr_ty,
                TypeKind::Flags(fm) => tid = fm.repr_ty,
                _ => return tid,
            }
        }
    }

    fn ty_neolang(&mut self, typed: Option<&TypedBody>, tid: TypeId, layout: bool) -> u32 {
        let tid = self.unwrap_distinct(typed, tid);
        if tid == TypeId::BOOL && layout {
            return self.ty_scalar(SC_U8);
        }
        if let Some(slot) = Self::scalar_slot_of(tid) {
            return self.ty_scalar(slot);
        }
        let index = self.index;
        let meta = match typed {
            Some(tb) => tb.type_meta(index, tid),
            None => index.type_meta(tid),
        };
        match &meta.kind {
            TypeKind::Mask(lanes) => self.ty_vec(SC_BOOL, *lanes as u32),
            TypeKind::Struct(sm) => {
                if is_simd_vec(sm) {
                    let lane = self.unwrap_distinct(typed, sm.simd_lane.unwrap_or(TypeId::F32));
                    let slot = Self::scalar_slot_of(lane).unwrap_or(SC_F32);
                    return self.ty_vec(slot, sm.simd_lanes as u32);
                }
                let tag = if layout {
                    TY_TAG_STRUCT_LAYOUT
                } else {
                    TY_TAG_STRUCT_VAL
                };
                let key = tag | (tid.0 as u64);
                if let Some(id) = self.find_dyn_type(key) {
                    return id;
                }
                // Stack-frame field types in `s.tmp_ids` (zero heap alloc, supports nested structs).
                let field_count = sm.fields.len();
                let base = self.s.tmp_ids.len();
                for f in &sm.fields {
                    let fspv = self.ty_neolang(typed, f.ty, layout);
                    self.s.tmp_ids.push(fspv);
                }
                let id = self.alloc_id();
                push_head(&mut self.s.types_consts, OP_TYPE_STRUCT, 1 + field_count);
                self.s.types_consts.push(id);
                self.s
                    .types_consts
                    .extend_from_slice(&self.s.tmp_ids[base..base + field_count]);
                self.s.tmp_ids.truncate(base);

                if layout {
                    for (fi, f) in sm.fields.iter().enumerate() {
                        self.member_decorate(id, fi as u32, DEC_OFFSET, &[f.offset]);
                    }
                }
                self.insert_dyn_type(key, id);
                id
            }
            TypeKind::GpuPtr { .. } => self.ty_u64(),
            TypeKind::GpuSlice { .. } => self.ty_gpu_slice(layout),
            TypeKind::Array { elem, len } => {
                let elem_ty = *elem;
                let len_val = *len;
                let elem_spv = self.ty_neolang(typed, elem_ty, layout);
                let key = TY_TAG_ARRAY
                    | ((layout as u64) << 55)
                    | ((elem_spv as u64) << 28)
                    | (len_val as u64);
                if let Some(id) = self.find_dyn_type(key) {
                    return id;
                }
                let len_c = self.const_u32(len_val);
                let id = self.alloc_id();
                push_inst(
                    &mut self.s.types_consts,
                    OP_TYPE_ARRAY,
                    &[id, elem_spv, len_c],
                );
                if layout {
                    let elem_size = match typed {
                        Some(tb) => tb.type_meta(index, elem_ty).size,
                        None => index.type_meta(elem_ty).size,
                    };
                    self.decorate(id, DEC_ARRAY_STRIDE, &[elem_size]);
                }
                self.insert_dyn_type(key, id);
                id
            }
            _ => self.ty_u32(),
        }
    }

    fn ty_buf_block(&mut self, inner_layout_ty: u32) -> u32 {
        let key = TY_TAG_BUF_BLOCK | (inner_layout_ty as u64);
        if let Some(id) = self.find_dyn_type(key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.s.types_consts,
            OP_TYPE_STRUCT,
            &[id, inner_layout_ty],
        );
        self.decorate(id, DEC_BLOCK, &[]);
        self.member_decorate(id, 0, DEC_OFFSET, &[0]);
        self.insert_dyn_type(key, id);
        id
    }

    // -- Constants -----------------------------------------------------------------------

    fn const_bool(&mut self, v: bool) -> u32 {
        let idx = usize::from(v);
        let cached = self.const_bool[idx];
        if cached != 0 {
            return cached;
        }
        let bty = self.ty_bool();
        let id = self.alloc_id();
        push_inst(
            &mut self.s.types_consts,
            if v {
                OP_CONSTANT_TRUE
            } else {
                OP_CONSTANT_FALSE
            },
            &[bty, id],
        );
        self.const_bool[idx] = id;
        id
    }

    fn const32(&mut self, spv_ty: u32, bits: u32) -> u32 {
        let key = ((spv_ty as u64) << 32) | (bits as u64);
        let keys = &self.s.const32_keys;
        for i in 0..keys.len() {
            if keys[i] == key {
                return self.s.const32_ids[i];
            }
        }
        let id = self.alloc_id();
        push_inst(&mut self.s.types_consts, OP_CONSTANT, &[spv_ty, id, bits]);
        self.s.const32_keys.push(key);
        self.s.const32_ids.push(id);
        id
    }

    #[inline(always)]
    fn const_u32(&mut self, v: u32) -> u32 {
        let ty = self.ty_u32();
        self.const32(ty, v)
    }

    #[inline(always)]
    fn const_i32(&mut self, v: i32) -> u32 {
        let ty = self.ty_i32();
        self.const32(ty, v as u32)
    }

    #[inline(always)]
    fn const_f32(&mut self, v: f32) -> u32 {
        let ty = self.ty_f32();
        self.const32(ty, v.to_bits())
    }

    fn const64(&mut self, spv_ty: u32, bits: u64) -> u32 {
        let key = (spv_ty, bits);
        let vals = &self.s.const64_vals;
        for i in 0..vals.len() {
            if vals[i] == key {
                return self.s.const64_ids[i];
            }
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.s.types_consts,
            OP_CONSTANT,
            &[spv_ty, id, bits as u32, (bits >> 32) as u32],
        );
        self.s.const64_vals.push(key);
        self.s.const64_ids.push(id);
        id
    }

    #[inline(always)]
    fn const_u64(&mut self, v: u64) -> u32 {
        let ty = self.ty_u64();
        self.const64(ty, v)
    }

    fn const_int_for_ty(&mut self, typed: Option<&TypedBody>, tid: TypeId, v: i128) -> u32 {
        let tid = self.unwrap_distinct(typed, tid);
        match tid {
            TypeId::BOOL => self.const_bool(v != 0),
            TypeId::U32 => self.const_u32(v as u32),
            TypeId::I32 => self.const_i32(v as i32),
            TypeId::U64 => self.const_u64(v as u64),
            TypeId::I64 => {
                let ty = self.ty_scalar(SC_I64);
                self.const64(ty, v as u64)
            }
            TypeId::U8 => {
                let ty = self.ty_scalar(SC_U8);
                self.const32(ty, (v as u8) as u32)
            }
            TypeId::I8 => {
                let ty = self.ty_scalar(SC_I8);
                self.const32(ty, (v as i8 as i32) as u32)
            }
            TypeId::U16 => {
                let ty = self.ty_scalar(SC_U16);
                self.const32(ty, (v as u16) as u32)
            }
            TypeId::I16 => {
                let ty = self.ty_scalar(SC_I16);
                self.const32(ty, (v as i16 as i32) as u32)
            }
            TypeId::F32 | TypeId::F64 => self.const_f32(v as f32),
            _ => self.const_i32(v as i32),
        }
    }

    fn const_null(&mut self, spv_ty: u32) -> u32 {
        let tys = &self.s.const_null_tys;
        for i in 0..tys.len() {
            if tys[i] == spv_ty {
                return self.s.const_null_ids[i];
            }
        }
        let id = self.alloc_id();
        push_inst(&mut self.s.types_consts, OP_CONSTANT_NULL, &[spv_ty, id]);
        self.s.const_null_tys.push(spv_ty);
        self.s.const_null_ids.push(id);
        id
    }

    // -- Globals (PushConstant, BuiltIns, Bindless) --------------------------------------

    fn ensure_push_root(&mut self) -> u32 {
        if self.push_var != 0 {
            return self.push_var;
        }
        let u64_ty = self.ty_u64();
        if self.ty_push_block == 0 {
            let id = self.alloc_id();
            push_inst(&mut self.s.types_consts, OP_TYPE_STRUCT, &[id, u64_ty]);
            self.decorate(id, DEC_BLOCK, &[]);
            self.member_decorate(id, 0, DEC_OFFSET, &[0]);
            self.ty_push_block = id;
        }
        let ptr_ty = self.ty_ptr(SC_PUSH_CONSTANT, self.ty_push_block);
        let var_id = self.alloc_id();
        push_inst(
            &mut self.s.globals,
            OP_VARIABLE,
            &[ptr_ty, var_id, SC_PUSH_CONSTANT],
        );
        self.add_interface(var_id);
        self.push_var = var_id;
        var_id
    }

    fn ensure_builtin_input(&mut self, slot: usize, builtin: u32, val_spv_ty: u32) -> u32 {
        let cached = self.builtin_vars[slot];
        if cached != 0 {
            return cached;
        }
        if builtin == BUILTIN_BASE_INSTANCE {
            self.caps_mask |= CAP_BIT_DRAW_PARAMS;
        }
        let ptr_ty = self.ty_ptr(SC_INPUT, val_spv_ty);
        let var_id = self.alloc_id();
        push_inst(
            &mut self.s.globals,
            OP_VARIABLE,
            &[ptr_ty, var_id, SC_INPUT],
        );
        self.decorate(var_id, DEC_BUILTIN, &[builtin]);
        self.add_interface(var_id);
        self.builtin_vars[slot] = var_id;
        var_id
    }

    fn ensure_bindless_samplers(&mut self) -> (u32, u32) {
        if self.ty_sampler == 0 {
            let id = self.alloc_id();
            push_inst(&mut self.s.types_consts, OP_TYPE_SAMPLER, &[id]);
            self.ty_sampler = id;
        }
        if self.samplers_var != 0 {
            return (self.samplers_var, self.ty_sampler);
        }
        self.caps_mask |= CAP_BIT_NON_UNIFORM | CAP_BIT_SAMPLED_NON_UNIFORM;
        if self.ty_sampler_arr12 == 0 {
            let c12 = self.const_u32(12);
            let id = self.alloc_id();
            let samp_ty = self.ty_sampler;
            push_inst(&mut self.s.types_consts, OP_TYPE_ARRAY, &[id, samp_ty, c12]);
            self.ty_sampler_arr12 = id;
        }
        let ptr_ty = self.ty_ptr(SC_UNIFORM_CONSTANT, self.ty_sampler_arr12);
        let var_id = self.alloc_id();
        push_inst(
            &mut self.s.globals,
            OP_VARIABLE,
            &[ptr_ty, var_id, SC_UNIFORM_CONSTANT],
        );
        self.decorate(var_id, DEC_DESCRIPTOR_SET, &[0]);
        self.decorate(var_id, DEC_BINDING, &[0]);
        self.add_interface(var_id);
        self.samplers_var = var_id;
        (var_id, self.ty_sampler)
    }

    fn ensure_bindless_sampled_images(&mut self, kind: usize) -> (u32, u32, u32) {
        // SPIR-V (Dim, Arrayed): 0=2D(1,0), 1=3D(2,0), 2=2DArray(1,1), 3=Cube(3,0)
        const SPEC: [(u32, u32); 4] = [(1, 0), (2, 0), (1, 1), (3, 0)];
        let (dim, arrayed) = SPEC[kind];
        if self.ty_sampled_img[kind] == 0 {
            let f32_ty = self.ty_f32();
            let id = self.alloc_id();
            push_inst(
                &mut self.s.types_consts,
                OP_TYPE_IMAGE,
                &[id, f32_ty, dim, 0, arrayed, 0, 1, 0],
            );
            self.ty_sampled_img[kind] = id;
        }
        if self.ty_sampled_img_comb[kind] == 0 {
            let id = self.alloc_id();
            let img_ty = self.ty_sampled_img[kind];
            push_inst(
                &mut self.s.types_consts,
                OP_TYPE_SAMPLED_IMAGE,
                &[id, img_ty],
            );
            self.ty_sampled_img_comb[kind] = id;
        }
        if self.sampled_imgs_var[kind] != 0 {
            return (
                self.sampled_imgs_var[kind],
                self.ty_sampled_img[kind],
                self.ty_sampled_img_comb[kind],
            );
        }
        self.caps_mask |=
            CAP_BIT_RUNTIME_DESC_ARR | CAP_BIT_NON_UNIFORM | CAP_BIT_SAMPLED_NON_UNIFORM;
        if self.ty_runtime_sampled_imgs[kind] == 0 {
            let id = self.alloc_id();
            let img_ty = self.ty_sampled_img[kind];
            push_inst(
                &mut self.s.types_consts,
                OP_TYPE_RUNTIME_ARRAY,
                &[id, img_ty],
            );
            self.ty_runtime_sampled_imgs[kind] = id;
        }
        let ptr_ty = self.ty_ptr(SC_UNIFORM_CONSTANT, self.ty_runtime_sampled_imgs[kind]);
        let var_id = self.alloc_id();
        push_inst(
            &mut self.s.globals,
            OP_VARIABLE,
            &[ptr_ty, var_id, SC_UNIFORM_CONSTANT],
        );
        self.decorate(var_id, DEC_DESCRIPTOR_SET, &[0]);
        self.decorate(var_id, DEC_BINDING, &[1]);
        self.add_interface(var_id);
        self.sampled_imgs_var[kind] = var_id;
        (
            var_id,
            self.ty_sampled_img[kind],
            self.ty_sampled_img_comb[kind],
        )
    }

    fn ensure_bindless_storage_images(&mut self, for_read: bool, for_write: bool) -> (u32, u32) {
        if for_read {
            self.caps_mask |= CAP_BIT_STORAGE_IMG_READ;
        }
        if for_write {
            self.caps_mask |= CAP_BIT_STORAGE_IMG_WRITE;
        }
        if self.ty_storage_img == 0 {
            let f32_ty = self.ty_f32();
            let id = self.alloc_id();
            push_inst(
                &mut self.s.types_consts,
                OP_TYPE_IMAGE,
                &[id, f32_ty, 1, 0, 0, 0, 2, 0],
            );
            self.ty_storage_img = id;
        }
        if self.storage_imgs_var != 0 {
            return (self.storage_imgs_var, self.ty_storage_img);
        }
        self.caps_mask |=
            CAP_BIT_RUNTIME_DESC_ARR | CAP_BIT_NON_UNIFORM | CAP_BIT_STORAGE_NON_UNIFORM;
        if self.ty_runtime_storage_imgs == 0 {
            let id = self.alloc_id();
            let img_ty = self.ty_storage_img;
            push_inst(
                &mut self.s.types_consts,
                OP_TYPE_RUNTIME_ARRAY,
                &[id, img_ty],
            );
            self.ty_runtime_storage_imgs = id;
        }
        let ptr_ty = self.ty_ptr(SC_UNIFORM_CONSTANT, self.ty_runtime_storage_imgs);
        let var_id = self.alloc_id();
        push_inst(
            &mut self.s.globals,
            OP_VARIABLE,
            &[ptr_ty, var_id, SC_UNIFORM_CONSTANT],
        );
        self.decorate(var_id, DEC_DESCRIPTOR_SET, &[0]);
        self.decorate(var_id, DEC_BINDING, &[2]);
        self.add_interface(var_id);
        self.storage_imgs_var = var_id;
        (var_id, self.ty_storage_img)
    }

    #[inline]
    fn find_helper(&self, fid: FnId) -> u32 {
        let fids = &self.s.helper_fids;
        for i in 0..fids.len() {
            if fids[i] == fid {
                return self.s.helper_ids[i];
            }
        }
        0
    }

    /// Streams the complete SPIR-V 1.5 binary directly into a single pre-sized `Vec<u8>`.
    fn finish(&self, stage: GpuStage, entry_fn_id: u32, entry_name: &str) -> Vec<u8> {
        let cap_count = self.caps_mask.count_ones() as usize;
        let glsl_words = string_word_len("GLSL.std.450");
        let name_words = string_word_len(entry_name);
        let exec_mode_words = match stage {
            GpuStage::Fragment => 3,
            GpuStage::Compute(_) => 6,
            _ => 0,
        };
        let total_words = 5
            + cap_count * 2
            + (2 + glsl_words)
            + 3
            + (3 + name_words + self.s.interface_vars.len())
            + exec_mode_words
            + self.s.decorations.len()
            + self.s.types_consts.len()
            + self.s.globals.len()
            + self.s.functions.len();

        let mut out = Vec::with_capacity(total_words * 4);

        // Header
        write_word(&mut out, SPV_MAGIC);
        write_word(&mut out, SPV_VERSION_1_5);
        write_word(&mut out, 0);
        write_word(&mut out, self.next_id);
        write_word(&mut out, 0);

        // Capabilities from bitmask
        let mut mask = self.caps_mask;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            write_inst(&mut out, OP_CAPABILITY, &[CAP_TABLE[bit]]);
        }

        // OpExtInstImport "GLSL.std.450"
        write_word(
            &mut out,
            (((2 + glsl_words) as u32) << 16) | (OP_EXT_INST_IMPORT as u32),
        );
        write_word(&mut out, self.glsl_ext);
        write_string_words(&mut out, "GLSL.std.450");

        // OpMemoryModel PhysicalStorageBuffer64 GLSL450
        write_inst(
            &mut out,
            OP_MEMORY_MODEL,
            &[ADDR_PHYSICAL_STORAGE_BUFFER_64, MEM_GLSL450],
        );

        // OpEntryPoint
        let exec = match stage {
            GpuStage::Vertex => EXEC_VERTEX,
            GpuStage::Fragment => EXEC_FRAGMENT,
            GpuStage::Compute(_) | GpuStage::Helper => EXEC_GL_COMPUTE,
        };
        let ep_wc = (3 + name_words + self.s.interface_vars.len()) as u32;
        write_word(&mut out, (ep_wc << 16) | (OP_ENTRY_POINT as u32));
        write_word(&mut out, exec);
        write_word(&mut out, entry_fn_id);
        write_string_words(&mut out, entry_name);
        for &v in &self.s.interface_vars {
            write_word(&mut out, v);
        }

        // OpExecutionMode
        match stage {
            GpuStage::Fragment => {
                write_inst(
                    &mut out,
                    OP_EXECUTION_MODE,
                    &[entry_fn_id, MODE_ORIGIN_UPPER_LEFT],
                );
            }
            GpuStage::Compute([x, y, z]) => {
                write_inst(
                    &mut out,
                    OP_EXECUTION_MODE,
                    &[
                        entry_fn_id,
                        MODE_LOCAL_SIZE,
                        (x as u32).max(1),
                        (y as u32).max(1),
                        (z as u32).max(1),
                    ],
                );
            }
            _ => {}
        }

        // Sections
        for &w in &self.s.decorations {
            write_word(&mut out, w);
        }
        for &w in &self.s.types_consts {
            write_word(&mut out, w);
        }
        for &w in &self.s.globals {
            write_word(&mut out, w);
        }
        for &w in &self.s.functions {
            write_word(&mut out, w);
        }

        out
    }
}

// -- Stage I/O metadata ------------------------------------------------------------------

#[derive(Clone, Copy)]
enum StageOut {
    None,
    VertexStruct { pos_var: u32 },
    VertexPosOnly(u32),
    FragmentColor(u32),
}

// -- Per-function SPIR-V emitter ---------------------------------------------------------

struct FnEmitter<'a, 's, 'm> {
    m: &'m mut SpvModule<'a, 's>,
    cf: &'a CheckedGpuFn,
    stage: GpuStage,
    is_entry: bool,
    stage_out: StageOut,
    terminated: bool,
}

impl<'a, 's, 'm> FnEmitter<'a, 's, 'm> {
    #[inline(always)]
    fn tmeta(&self, tid: TypeId) -> &'a crate::sema::TypeMeta {
        self.cf.typed.type_meta(self.m.index, tid)
    }

    #[inline]
    fn find_local(&self, eid: ExprId, sym: SymId) -> Option<(u32, TypeId, u32)> {
        if let Some(lid) = self.cf.typed.expr_locals.get(eid.0 as usize).copied().flatten() {
            if let Some(&info) = self.m.s.local_slots.get(lid.0 as usize)
                && info.0 != 0
            {
                return Some(info);
            }
        }
        let syms = &self.m.s.local_syms;
        for i in 0..syms.len() {
            if syms[i] == sym {
                return Some(self.m.s.local_sym_info[i]);
            }
        }
        None
    }

    fn alloc_local(&mut self, lid: Option<LocalId>, sym: Option<SymId>, tid: TypeId) -> (u32, u32) {
        let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), tid, false);
        let ptr_ty = self.m.ty_ptr(SC_FUNCTION, spv_ty);
        let var_id = self.m.alloc_id();
        push_inst(
            &mut self.m.s.var_decls,
            OP_VARIABLE,
            &[ptr_ty, var_id, SC_FUNCTION],
        );
        if let Some(l) = lid {
            let idx = l.0 as usize;
            if idx >= self.m.s.local_slots.len() {
                self.m.s.local_slots.resize(idx + 1, (0, TypeId::VOID, 0));
            }
            self.m.s.local_slots[idx] = (var_id, tid, spv_ty);
        } else if let Some(s) = sym {
            let syms = &self.m.s.local_syms;
            let mut found = None;
            for i in 0..syms.len() {
                if syms[i] == s {
                    found = Some(i);
                    break;
                }
            }
            if let Some(i) = found {
                self.m.s.local_sym_info[i] = (var_id, tid, spv_ty);
            } else {
                self.m.s.local_syms.push(s);
                self.m.s.local_sym_info.push((var_id, tid, spv_ty));
            }
        }
        (var_id, spv_ty)
    }

    #[inline(always)]
    fn emit_label(&mut self, label_id: u32) {
        push_inst(&mut self.m.s.body, OP_LABEL, &[label_id]);
        self.terminated = false;
    }

    #[inline(always)]
    fn emit_branch(&mut self, target: u32) {
        if !self.terminated {
            push_inst(&mut self.m.s.body, OP_BRANCH, &[target]);
            self.terminated = true;
        }
    }

    fn is_signed(&self, tid: TypeId) -> bool {
        let u = self.m.unwrap_distinct(Some(&self.cf.typed), tid);
        matches!(u, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64)
            || matches!(
                self.tmeta(u).kind,
                TypeKind::Struct(ref sm) if is_simd_vec(sm) && matches!(sm.simd_lane, Some(TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64))
            )
    }

    fn is_float(&self, tid: TypeId) -> bool {
        let u = self.m.unwrap_distinct(Some(&self.cf.typed), tid);
        matches!(u, TypeId::F32 | TypeId::F64)
            || matches!(
                self.tmeta(u).kind,
                TypeKind::Struct(ref sm) if is_simd_vec(sm) && matches!(sm.simd_lane, Some(TypeId::F32 | TypeId::F64))
            )
    }

    fn simd_info(&self, tid: TypeId) -> Option<(TypeId, u32)> {
        let u = self.m.unwrap_distinct(Some(&self.cf.typed), tid);
        if let TypeKind::Struct(ref sm) = self.tmeta(u).kind
            && is_simd_vec(sm)
        {
            return Some((sm.simd_lane.unwrap_or(TypeId::F32), sm.simd_lanes as u32));
        }
        None
    }

    fn to_u64(&mut self, val: u32, from_ty: TypeId) -> u32 {
        let u = self.m.unwrap_distinct(Some(&self.cf.typed), from_ty);
        let u64_ty = self.m.ty_u64();
        if u == TypeId::U64 {
            return val;
        }
        let id = self.m.alloc_id();
        if u == TypeId::I64 {
            push_inst(&mut self.m.s.body, OP_BITCAST, &[u64_ty, id, val]);
        } else if self.is_signed(u) {
            push_inst(&mut self.m.s.body, OP_S_CONVERT, &[u64_ty, id, val]);
        } else {
            push_inst(&mut self.m.s.body, OP_U_CONVERT, &[u64_ty, id, val]);
        }
        id
    }

    fn bda_field_ptr(&mut self, addr_u64: u32, inner_spv_ty: u32) -> u32 {
        let block_ty = self.m.ty_buf_block(inner_spv_ty);
        let ptr_block_ty = self.m.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, block_ty);
        let ptr_inner_ty = self.m.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, inner_spv_ty);
        let bp = self.m.alloc_id();
        push_inst(
            &mut self.m.s.body,
            OP_CONVERT_U_TO_PTR,
            &[ptr_block_ty, bp, addr_u64],
        );
        let c0 = self.m.const_u32(0);
        let fp = self.m.alloc_id();
        push_inst(
            &mut self.m.s.body,
            OP_ACCESS_CHAIN,
            &[ptr_inner_ty, fp, bp, c0],
        );
        fp
    }

    fn type_contains_bool(&self, tid: TypeId) -> bool {
        let u = self.m.unwrap_distinct(Some(&self.cf.typed), tid);
        if u == TypeId::BOOL {
            return true;
        }
        if u.0 < 16 {
            return false;
        }
        match &self.tmeta(u).kind {
            TypeKind::Struct(sm) if !is_simd_vec(sm) => {
                for f in &sm.fields {
                    if self.type_contains_bool(f.ty) {
                        return true;
                    }
                }
                false
            }
            TypeKind::Array { elem, .. } => self.type_contains_bool(*elem),
            _ => false,
        }
    }

    fn convert_from_layout(&mut self, val: u32, tid: TypeId) -> u32 {
        let val_ty = self.m.ty_neolang(Some(&self.cf.typed), tid, false);
        let layout_ty = self.m.ty_neolang(Some(&self.cf.typed), tid, true);
        if layout_ty == val_ty {
            return val;
        }
        if !self.type_contains_bool(tid) {
            let copied = self.m.alloc_id();
            push_inst(
                &mut self.m.s.body,
                OP_COPY_LOGICAL,
                &[val_ty, copied, val],
            );
            return copied;
        }
        let u = self.m.unwrap_distinct(Some(&self.cf.typed), tid);
        if u == TypeId::BOOL {
            let u8_zero = self.m.const_int_for_ty(None, TypeId::U8, 0);
            let id = self.m.alloc_id();
            push_inst(&mut self.m.s.body, OP_I_NOT_EQUAL, &[val_ty, id, val, u8_zero]);
            return id;
        }
        match &self.tmeta(u).kind {
            TypeKind::Struct(sm) => {
                let nfields = sm.fields.len();
                let base = self.m.s.tmp_ids.len();
                for fi in 0..nfields {
                    let fty = sm.fields[fi].ty;
                    let flayout = self.m.ty_neolang(Some(&self.cf.typed), fty, true);
                    let raw = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_COMPOSITE_EXTRACT,
                        &[flayout, raw, val, fi as u32],
                    );
                    let conv = self.convert_from_layout(raw, fty);
                    self.m.s.tmp_ids.push(conv);
                }
                let id = self.m.alloc_id();
                push_head(&mut self.m.s.body, OP_COMPOSITE_CONSTRUCT, 2 + nfields);
                self.m.s.body.push(val_ty);
                self.m.s.body.push(id);
                self.m.s.body.extend_from_slice(&self.m.s.tmp_ids[base..]);
                self.m.s.tmp_ids.truncate(base);
                id
            }
            TypeKind::Array { elem, len } => {
                let elem_ty = *elem;
                let len_val = *len;
                let elayout = self.m.ty_neolang(Some(&self.cf.typed), elem_ty, true);
                let eval_spv = self.m.ty_neolang(Some(&self.cf.typed), elem_ty, false);
                if len_val <= 16 {
                    let base = self.m.s.tmp_ids.len();
                    for i in 0..len_val {
                        let raw = self.m.alloc_id();
                        push_inst(
                            &mut self.m.s.body,
                            OP_COMPOSITE_EXTRACT,
                            &[elayout, raw, val, i],
                        );
                        let conv = self.convert_from_layout(raw, elem_ty);
                        self.m.s.tmp_ids.push(conv);
                    }
                    let id = self.m.alloc_id();
                    push_head(
                        &mut self.m.s.body,
                        OP_COMPOSITE_CONSTRUCT,
                        2 + len_val as usize,
                    );
                    self.m.s.body.push(val_ty);
                    self.m.s.body.push(id);
                    self.m.s.body.extend_from_slice(&self.m.s.tmp_ids[base..]);
                    self.m.s.tmp_ids.truncate(base);
                    id
                } else {
                    let src_ptr_ty = self.m.ty_ptr(SC_FUNCTION, layout_ty);
                    let src_var = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.var_decls,
                        OP_VARIABLE,
                        &[src_ptr_ty, src_var, SC_FUNCTION],
                    );
                    push_inst(&mut self.m.s.body, OP_STORE, &[src_var, val]);
                    let (dst_var, _) = self.alloc_local(None, None, u);
                    let (ivar, u32_ty) = self.alloc_local(None, None, TypeId::U32);
                    let c0 = self.m.const_u32(0);
                    let c1 = self.m.const_u32(1);
                    let clen = self.m.const_u32(len_val);
                    push_inst(&mut self.m.s.body, OP_STORE, &[ivar, c0]);

                    let header_bb = self.m.alloc_id();
                    let body_bb = self.m.alloc_id();
                    let cont_bb = self.m.alloc_id();
                    let merge_bb = self.m.alloc_id();
                    self.emit_branch(header_bb);
                    self.emit_label(header_bb);
                    let cur = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[u32_ty, cur, ivar]);
                    let bty = self.m.ty_bool();
                    let cond = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_U_LT, &[bty, cond, cur, clen]);
                    push_inst(&mut self.m.s.body, OP_LOOP_MERGE, &[merge_bb, cont_bb, 0]);
                    push_inst(
                        &mut self.m.s.body,
                        OP_BRANCH_CONDITIONAL,
                        &[cond, body_bb, merge_bb],
                    );
                    self.terminated = true;

                    self.emit_label(body_bb);
                    let sp_ty = self.m.ty_ptr(SC_FUNCTION, elayout);
                    let sp = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_ACCESS_CHAIN, &[sp_ty, sp, src_var, cur]);
                    let sv = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[elayout, sv, sp]);
                    let dv = self.convert_from_layout(sv, elem_ty);
                    let dp_ty = self.m.ty_ptr(SC_FUNCTION, eval_spv);
                    let dp = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_ACCESS_CHAIN, &[dp_ty, dp, dst_var, cur]);
                    push_inst(&mut self.m.s.body, OP_STORE, &[dp, dv]);
                    self.emit_branch(cont_bb);

                    self.emit_label(cont_bb);
                    let cur2 = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[u32_ty, cur2, ivar]);
                    let next = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_I_ADD, &[u32_ty, next, cur2, c1]);
                    push_inst(&mut self.m.s.body, OP_STORE, &[ivar, next]);
                    self.emit_branch(header_bb);

                    self.emit_label(merge_bb);
                    let res = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[val_ty, res, dst_var]);
                    res
                }
            }
            _ => val,
        }
    }

    fn convert_to_layout(&mut self, val: u32, tid: TypeId) -> u32 {
        let val_ty = self.m.ty_neolang(Some(&self.cf.typed), tid, false);
        let layout_ty = self.m.ty_neolang(Some(&self.cf.typed), tid, true);
        if layout_ty == val_ty {
            return val;
        }
        if !self.type_contains_bool(tid) {
            let copied = self.m.alloc_id();
            push_inst(
                &mut self.m.s.body,
                OP_COPY_LOGICAL,
                &[layout_ty, copied, val],
            );
            return copied;
        }
        let u = self.m.unwrap_distinct(Some(&self.cf.typed), tid);
        if u == TypeId::BOOL {
            let u8_one = self.m.const_int_for_ty(None, TypeId::U8, 1);
            let u8_zero = self.m.const_int_for_ty(None, TypeId::U8, 0);
            let id = self.m.alloc_id();
            push_inst(
                &mut self.m.s.body,
                OP_SELECT,
                &[layout_ty, id, val, u8_one, u8_zero],
            );
            return id;
        }
        match &self.tmeta(u).kind {
            TypeKind::Struct(sm) => {
                let nfields = sm.fields.len();
                let base = self.m.s.tmp_ids.len();
                for fi in 0..nfields {
                    let fty = sm.fields[fi].ty;
                    let fval_spv = self.m.ty_neolang(Some(&self.cf.typed), fty, false);
                    let raw = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_COMPOSITE_EXTRACT,
                        &[fval_spv, raw, val, fi as u32],
                    );
                    let conv = self.convert_to_layout(raw, fty);
                    self.m.s.tmp_ids.push(conv);
                }
                let id = self.m.alloc_id();
                push_head(&mut self.m.s.body, OP_COMPOSITE_CONSTRUCT, 2 + nfields);
                self.m.s.body.push(layout_ty);
                self.m.s.body.push(id);
                self.m.s.body.extend_from_slice(&self.m.s.tmp_ids[base..]);
                self.m.s.tmp_ids.truncate(base);
                id
            }
            TypeKind::Array { elem, len } => {
                let elem_ty = *elem;
                let len_val = *len;
                let elayout = self.m.ty_neolang(Some(&self.cf.typed), elem_ty, true);
                let eval_spv = self.m.ty_neolang(Some(&self.cf.typed), elem_ty, false);
                if len_val <= 16 {
                    let base = self.m.s.tmp_ids.len();
                    for i in 0..len_val {
                        let raw = self.m.alloc_id();
                        push_inst(
                            &mut self.m.s.body,
                            OP_COMPOSITE_EXTRACT,
                            &[eval_spv, raw, val, i],
                        );
                        let conv = self.convert_to_layout(raw, elem_ty);
                        self.m.s.tmp_ids.push(conv);
                    }
                    let id = self.m.alloc_id();
                    push_head(
                        &mut self.m.s.body,
                        OP_COMPOSITE_CONSTRUCT,
                        2 + len_val as usize,
                    );
                    self.m.s.body.push(layout_ty);
                    self.m.s.body.push(id);
                    self.m.s.body.extend_from_slice(&self.m.s.tmp_ids[base..]);
                    self.m.s.tmp_ids.truncate(base);
                    id
                } else {
                    let (src_var, _) = self.alloc_local(None, None, u);
                    push_inst(&mut self.m.s.body, OP_STORE, &[src_var, val]);
                    let dst_ptr_ty = self.m.ty_ptr(SC_FUNCTION, layout_ty);
                    let dst_var = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.var_decls,
                        OP_VARIABLE,
                        &[dst_ptr_ty, dst_var, SC_FUNCTION],
                    );
                    let (ivar, u32_ty) = self.alloc_local(None, None, TypeId::U32);
                    let c0 = self.m.const_u32(0);
                    let c1 = self.m.const_u32(1);
                    let clen = self.m.const_u32(len_val);
                    push_inst(&mut self.m.s.body, OP_STORE, &[ivar, c0]);

                    let header_bb = self.m.alloc_id();
                    let body_bb = self.m.alloc_id();
                    let cont_bb = self.m.alloc_id();
                    let merge_bb = self.m.alloc_id();
                    self.emit_branch(header_bb);
                    self.emit_label(header_bb);
                    let cur = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[u32_ty, cur, ivar]);
                    let bty = self.m.ty_bool();
                    let cond = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_U_LT, &[bty, cond, cur, clen]);
                    push_inst(&mut self.m.s.body, OP_LOOP_MERGE, &[merge_bb, cont_bb, 0]);
                    push_inst(
                        &mut self.m.s.body,
                        OP_BRANCH_CONDITIONAL,
                        &[cond, body_bb, merge_bb],
                    );
                    self.terminated = true;

                    self.emit_label(body_bb);
                    let sp_ty = self.m.ty_ptr(SC_FUNCTION, eval_spv);
                    let sp = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_ACCESS_CHAIN, &[sp_ty, sp, src_var, cur]);
                    let sv = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[eval_spv, sv, sp]);
                    let dv = self.convert_to_layout(sv, elem_ty);
                    let dp_ty = self.m.ty_ptr(SC_FUNCTION, elayout);
                    let dp = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_ACCESS_CHAIN, &[dp_ty, dp, dst_var, cur]);
                    push_inst(&mut self.m.s.body, OP_STORE, &[dp, dv]);
                    self.emit_branch(cont_bb);

                    self.emit_label(cont_bb);
                    let cur2 = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[u32_ty, cur2, ivar]);
                    let next = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_I_ADD, &[u32_ty, next, cur2, c1]);
                    push_inst(&mut self.m.s.body, OP_STORE, &[ivar, next]);
                    self.emit_branch(header_bb);

                    self.emit_label(merge_bb);
                    let res = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[layout_ty, res, dst_var]);
                    res
                }
            }
            _ => val,
        }
    }

    fn bda_load(&mut self, addr_u64: u32, tid: TypeId) -> u32 {
        let layout_ty = self.m.ty_neolang(Some(&self.cf.typed), tid, true);
        let align = self.tmeta(tid).align.max(1);
        let fp = self.bda_field_ptr(addr_u64, layout_ty);
        let loaded = self.m.alloc_id();
        push_inst(
            &mut self.m.s.body,
            OP_LOAD,
            &[layout_ty, loaded, fp, MEM_ALIGNED, align],
        );
        self.convert_from_layout(loaded, tid)
    }

    fn bda_store(&mut self, addr_u64: u32, tid: TypeId, val: u32) {
        let layout_ty = self.m.ty_neolang(Some(&self.cf.typed), tid, true);
        let align = self.tmeta(tid).align.max(1);
        let store_val = self.convert_to_layout(val, tid);
        let fp = self.bda_field_ptr(addr_u64, layout_ty);
        push_inst(
            &mut self.m.s.body,
            OP_STORE,
            &[fp, store_val, MEM_ALIGNED, align],
        );
    }

    fn common_ty(&self, a: TypeId, b: TypeId) -> TypeId {
        let au = self.m.unwrap_distinct(Some(&self.cf.typed), a);
        let bu = self.m.unwrap_distinct(Some(&self.cf.typed), b);
        if au == bu {
            au
        } else if au.can_widen_to(bu) {
            bu
        } else if bu.can_widen_to(au) {
            au
        } else {
            au
        }
    }

    fn emit_const_val(&mut self, cv: ConstVal, tid: TypeId) -> u32 {
        match cv {
            ConstVal::Int(v) => self.m.const_int_for_ty(Some(&self.cf.typed), tid, v as i128),
            ConstVal::Float(v) => self.m.const_f32(v as f32),
            ConstVal::Bool(b) => self.m.const_bool(b),
            ConstVal::Aggregate(agg_idx) => {
                let u = self.m.unwrap_distinct(Some(&self.cf.typed), tid);
                let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), u, false);
                let agg_len = self.m.index.const_aggregates[agg_idx as usize].len();
                let base = self.m.s.tmp_ids.len();
                match &self.tmeta(u).kind {
                    TypeKind::Struct(sm) if is_simd_vec(sm) => {
                        let lane_ty = sm.simd_lane.unwrap_or(TypeId::F32);
                        for i in 0..agg_len {
                            let ecv = self.m.index.const_aggregates[agg_idx as usize][i];
                            let v = self.emit_const_val(ecv, lane_ty);
                            self.m.s.tmp_ids.push(v);
                        }
                    }
                    TypeKind::Struct(sm) => {
                        for (fi, f) in sm.fields.iter().enumerate() {
                            let v = if fi < agg_len {
                                let fcv = self.m.index.const_aggregates[agg_idx as usize][fi];
                                self.emit_const_val(fcv, f.ty)
                            } else {
                                let fspv = self.m.ty_neolang(Some(&self.cf.typed), f.ty, false);
                                self.m.const_null(fspv)
                            };
                            self.m.s.tmp_ids.push(v);
                        }
                    }
                    TypeKind::Array { elem, len } => {
                        let elem_ty = *elem;
                        let n = *len as usize;
                        for i in 0..n {
                            let v = if i < agg_len {
                                let ecv = self.m.index.const_aggregates[agg_idx as usize][i];
                                self.emit_const_val(ecv, elem_ty)
                            } else {
                                let espv = self.m.ty_neolang(Some(&self.cf.typed), elem_ty, false);
                                self.m.const_null(espv)
                            };
                            self.m.s.tmp_ids.push(v);
                        }
                    }
                    _ => {
                        return self.m.const_null(spv_ty);
                    }
                }
                let count = self.m.s.tmp_ids.len() - base;
                let id = self.m.alloc_id();
                push_head(&mut self.m.s.body, OP_COMPOSITE_CONSTRUCT, 2 + count);
                self.m.s.body.push(spv_ty);
                self.m.s.body.push(id);
                self.m.s.body.extend_from_slice(&self.m.s.tmp_ids[base..]);
                self.m.s.tmp_ids.truncate(base);
                id
            }
            ConstVal::Str(_) => {
                let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), tid, false);
                self.m.const_null(spv_ty)
            }
        }
    }

    fn emit_if_expr(
        &mut self,
        cond: ExprId,
        then_stmts: IdRange,
        else_stmts: IdRange,
        uniform_skip: bool,
        ety: TypeId,
    ) -> u32 {
        let produces_val = !matches!(ety, TypeId::VOID | TypeId::NEVER | TypeId::ERROR);
        let cond_v = self.emit_expr(cond);
        let has_else = else_stmts.len > 0;
        let outer_merge_bb = if uniform_skip && !has_else && !produces_val {
            self.m.caps_mask |= CAP_BIT_GROUP_NON_UNIFORM_VOTE;
            let bool_ty = self.m.ty_bool();
            let scope_c = self.m.const_u32(SCOPE_SUBGROUP);
            let any_v = self.m.alloc_id();
            push_inst(
                &mut self.m.s.body,
                OP_GROUP_NON_UNIFORM_ANY,
                &[bool_ty, any_v, scope_c, cond_v],
            );
            let inner_bb = self.m.alloc_id();
            let outer_merge = self.m.alloc_id();
            push_inst(&mut self.m.s.body, OP_SELECTION_MERGE, &[outer_merge, 0]);
            push_inst(
                &mut self.m.s.body,
                OP_BRANCH_CONDITIONAL,
                &[any_v, inner_bb, outer_merge],
            );
            self.terminated = true;
            self.emit_label(inner_bb);
            Some(outer_merge)
        } else {
            None
        };

        let val_slot = if produces_val {
            Some(self.alloc_local(None, None, ety))
        } else {
            None
        };

        let then_bb = self.m.alloc_id();
        let merge_bb = self.m.alloc_id();
        let else_bb = if has_else {
            self.m.alloc_id()
        } else {
            merge_bb
        };
        push_inst(&mut self.m.s.body, OP_SELECTION_MERGE, &[merge_bb, 0]);
        push_inst(
            &mut self.m.s.body,
            OP_BRANCH_CONDITIONAL,
            &[cond_v, then_bb, else_bb],
        );
        self.terminated = true;

        self.emit_label(then_bb);
        if let Some((tmp, _)) = val_slot {
            self.emit_if_val_branch(then_stmts, tmp, ety);
        } else {
            self.emit_stmts(then_stmts);
        }
        let then_term = self.terminated;
        self.emit_branch(merge_bb);

        let mut else_term = false;
        if has_else {
            self.emit_label(else_bb);
            if let Some((tmp, _)) = val_slot {
                self.emit_if_val_branch(else_stmts, tmp, ety);
            } else {
                self.emit_stmts(else_stmts);
            }
            else_term = self.terminated;
            self.emit_branch(merge_bb);
        }
        self.emit_label(merge_bb);
        if let Some(outer_merge) = outer_merge_bb {
            self.emit_branch(outer_merge);
            self.emit_label(outer_merge);
        }
        if let Some((tmp, res_spv)) = val_slot {
            if has_else && then_term && else_term {
                push_inst(&mut self.m.s.body, OP_UNREACHABLE, &[]);
                self.terminated = true;
                self.m.const_null(res_spv)
            } else {
                let res = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_LOAD, &[res_spv, res, tmp]);
                res
            }
        } else {
            0
        }
    }

    fn emit_if_val_branch(&mut self, stmts: IdRange, tmp: u32, ety: TypeId) {
        let start = stmts.start as usize;
        let len = stmts.len as usize;
        if len == 0 {
            return;
        }
        for i in 0..len - 1 {
            if self.terminated {
                return;
            }
            let sid = self.cf.ast.stmt_ids[start + i];
            self.emit_stmt(sid);
        }
        if self.terminated {
            return;
        }
        let last_sid = self.cf.ast.stmt_ids[start + len - 1];
        if let StmtKind::Expr(tail_e) = self.cf.ast.stmt(last_sid).kind {
            let tail_ty = self.cf.typed.expr_types[tail_e.0 as usize];
            let tv = self.emit_expr(tail_e);
            if !self.terminated {
                let tv = self.emit_cast(tv, tail_ty, ety);
                push_inst(&mut self.m.s.body, OP_STORE, &[tmp, tv]);
            }
        } else {
            self.emit_stmt(last_sid);
        }
    }

    fn bda_elem_addr(
        &mut self,
        base_u64: u32,
        idx_val: u32,
        idx_ty: TypeId,
        elem_size: u32,
    ) -> u32 {
        let idx64 = self.to_u64(idx_val, idx_ty);
        let u64_ty = self.m.ty_u64();
        let stride = self.m.const_u64(elem_size as u64);
        let byte_off = self.m.alloc_id();
        push_inst(
            &mut self.m.s.body,
            OP_I_MUL,
            &[u64_ty, byte_off, idx64, stride],
        );
        let addr = self.m.alloc_id();
        push_inst(
            &mut self.m.s.body,
            OP_I_ADD,
            &[u64_ty, addr, base_u64, byte_off],
        );
        addr
    }

    // -- Statements ----------------------------------------------------------------------

    fn emit_stmts(&mut self, range: IdRange) {
        let start = range.start as usize;
        let end = start + range.len as usize;
        for i in start..end {
            if self.terminated {
                break;
            }
            let sid = self.cf.ast.stmt_ids[i];
            self.emit_stmt(sid);
        }
    }

    fn emit_stmt(&mut self, sid: StmtId) {
        match self.cf.ast.stmt(sid).kind {
            StmtKind::VarDecl { name, init, .. } => {
                let lid = self.cf.typed.stmt_locals.get(sid.0 as usize).copied().flatten();
                let init_ty = self.cf.typed.expr_types[init.0 as usize];
                let vty = lid.map_or(init_ty, |l| self.cf.typed.locals[l.0 as usize].ty);
                let val = self.emit_expr(init);
                let val = self.emit_cast(val, init_ty, vty);
                let (var_id, _) = self.alloc_local(lid, Some(name), vty);
                push_inst(&mut self.m.s.body, OP_STORE, &[var_id, val]);
            }
            StmtKind::Assign { target, op, value, .. } => {
                if matches!(op, AssignOp::Assign)
                    && let Some(lid) = self
                        .cf
                        .typed
                        .stmt_locals
                        .get(sid.0 as usize)
                        .copied()
                        .flatten()
                    && let ExprKind::Ident(sym) = self.cf.ast.expr(target).kind
                    && self
                        .m
                        .s
                        .local_slots
                        .get(lid.0 as usize)
                        .map_or(true, |s| s.0 == 0)
                {
                    let val_ty = self.cf.typed.expr_types[value.0 as usize];
                    let vty = self.cf.typed.locals[lid.0 as usize].ty;
                    let val = self.emit_expr(value);
                    let val = self.emit_cast(val, val_ty, vty);
                    let (var_id, _) = self.alloc_local(Some(lid), Some(sym), vty);
                    push_inst(&mut self.m.s.body, OP_STORE, &[var_id, val]);
                    return;
                }
                let val_ty = self.cf.typed.expr_types[value.0 as usize];
                let target_ty = self.cf.typed.expr_types[target.0 as usize];
                let rhs = self.emit_expr(value);
                let (rhs, rhs_ty) = if matches!(op, AssignOp::Assign) {
                    (self.emit_cast(rhs, val_ty, target_ty), target_ty)
                } else {
                    (rhs, val_ty)
                };
                self.emit_assign(target, op, rhs, rhs_ty);
            }
            StmtKind::MultiAssign { targets, values } => {
                let vstart = values.start as usize;
                let vlen = values.len as usize;
                let tstart = targets.start as usize;
                let tlen = targets.len as usize;
                let base = self.m.s.tmp_ids.len();
                for i in 0..vlen {
                    let ve = self.cf.ast.expr_ids[vstart + i];
                    let v = self.emit_expr(ve);
                    self.m.s.tmp_ids.push(v);
                }
                for i in 0..tlen {
                    let t = self.cf.ast.multi_targets[tstart + i];
                    if t.is_wildcard || i >= vlen {
                        continue;
                    }
                    let Some(lid) = self.cf.typed.multi_target_locals[tstart + i] else {
                        continue;
                    };
                    let dst_ty = self.cf.typed.locals[lid.0 as usize].ty;
                    let src_e = self.cf.ast.expr_ids[vstart + i];
                    let src_ty = self.cf.typed.expr_types[src_e.0 as usize];
                    let raw_v = self.m.s.tmp_ids[base + i];
                    let val = self.emit_cast(raw_v, src_ty, dst_ty);
                    let existing = self
                        .m
                        .s
                        .local_slots
                        .get(lid.0 as usize)
                        .copied()
                        .unwrap_or((0, TypeId::VOID, 0));
                    if existing.0 != 0 {
                        push_inst(&mut self.m.s.body, OP_STORE, &[existing.0, val]);
                    } else {
                        let (var_id, _) = self.alloc_local(Some(lid), Some(t.name), dst_ty);
                        push_inst(&mut self.m.s.body, OP_STORE, &[var_id, val]);
                    }
                }
                self.m.s.tmp_ids.truncate(base);
            }
            StmtKind::Expr(e) => {
                if let ExprKind::If {
                    cond,
                    then_stmts,
                    else_stmts,
                    uniform_skip,
                } = self.cf.ast.expr(e).kind
                {
                    let _ = self.emit_if_expr(cond, then_stmts, else_stmts, uniform_skip, TypeId::VOID);
                } else {
                    let _ = self.emit_expr(e);
                }
            }
            StmtKind::Return(vals) => {
                if vals.len == 0 {
                    push_inst(&mut self.m.s.body, OP_RETURN, &[]);
                    self.terminated = true;
                } else {
                    let e = self.cf.ast.expr_ids[vals.start as usize];
                    let ety = self.cf.typed.expr_types[e.0 as usize];
                    let ret_ty = self.m.index.fns[self.cf.fid.0 as usize].ret_ty;
                    let rv = self.emit_expr(e);
                    let rv = self.emit_cast(rv, ety, ret_ty);
                    if self.is_entry {
                        self.emit_entry_return(rv);
                    } else {
                        push_inst(&mut self.m.s.body, OP_RETURN_VALUE, &[rv]);
                        self.terminated = true;
                    }
                }
            }
            StmtKind::LoopInfinite { body } => {
                let header_bb = self.m.alloc_id();
                let body_bb = self.m.alloc_id();
                let cont_bb = self.m.alloc_id();
                let merge_bb = self.m.alloc_id();

                self.emit_branch(header_bb);
                self.emit_label(header_bb);
                push_inst(&mut self.m.s.body, OP_LOOP_MERGE, &[merge_bb, cont_bb, 0]);
                self.emit_branch(body_bb);

                self.m.s.loops.push((cont_bb, merge_bb));
                self.emit_label(body_bb);
                self.emit_stmts(body);
                self.emit_branch(cont_bb);
                self.m.s.loops.pop();

                self.emit_label(cont_bb);
                self.emit_branch(header_bb);
                self.emit_label(merge_bb);
            }
            StmtKind::LoopCond { cond, body } => {
                let header_bb = self.m.alloc_id();
                let cond_bb = self.m.alloc_id();
                let body_bb = self.m.alloc_id();
                let cont_bb = self.m.alloc_id();
                let merge_bb = self.m.alloc_id();

                self.emit_branch(header_bb);
                self.emit_label(header_bb);
                push_inst(&mut self.m.s.body, OP_LOOP_MERGE, &[merge_bb, cont_bb, 0]);
                self.emit_branch(cond_bb);

                self.emit_label(cond_bb);
                let cv = self.emit_expr(cond);
                push_inst(
                    &mut self.m.s.body,
                    OP_BRANCH_CONDITIONAL,
                    &[cv, body_bb, merge_bb],
                );
                self.terminated = true;

                self.m.s.loops.push((cont_bb, merge_bb));
                self.emit_label(body_bb);
                self.emit_stmts(body);
                self.emit_branch(cont_bb);
                self.m.s.loops.pop();

                self.emit_label(cont_bb);
                self.emit_branch(header_bb);
                self.emit_label(merge_bb);
            }
            StmtKind::LoopFor(fl_idx) => {
                let crate::ast::ForLoopData {
                    var,
                    iter,
                    filter,
                    body,
                    ..
                } = self.cf.ast.for_loops[fl_idx as usize];
                if let ExprKind::Binary(BinOp::Range, lo, hi) = self.cf.ast.expr(iter).kind {
                    let lo_ty = self.cf.typed.expr_types[lo.0 as usize];
                    let hi_ty = self.cf.typed.expr_types[hi.0 as usize];
                    let lid = self.cf.typed.stmt_locals.get(sid.0 as usize).copied().flatten();
                    let vty = match lid {
                        Some(l) => self.cf.typed.locals[l.0 as usize].ty,
                        None => self.common_ty(lo_ty, hi_ty),
                    };
                    let cmp_ty = self.common_ty(vty, hi_ty);
                    let lo_v = self.emit_expr(lo);
                    let lo_v = self.emit_cast(lo_v, lo_ty, vty);
                    let hi_v = self.emit_expr(hi);
                    let hi_v = self.emit_cast(hi_v, hi_ty, cmp_ty);
                    let (ivar, ivar_spv_ty) = self.alloc_local(lid, Some(var), vty);
                    push_inst(&mut self.m.s.body, OP_STORE, &[ivar, lo_v]);

                    let header_bb = self.m.alloc_id();
                    let body_bb = self.m.alloc_id();
                    let cont_bb = self.m.alloc_id();
                    let merge_bb = self.m.alloc_id();

                    self.emit_branch(header_bb);
                    self.emit_label(header_bb);
                    let cur = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[ivar_spv_ty, cur, ivar]);
                    let cur_cmp = self.emit_cast(cur, vty, cmp_ty);
                    let cmp_op = if self.is_signed(cmp_ty) {
                        OP_S_LT
                    } else {
                        OP_U_LT
                    };
                    let bty = self.m.ty_bool();
                    let cond = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, cmp_op, &[bty, cond, cur_cmp, hi_v]);
                    push_inst(&mut self.m.s.body, OP_LOOP_MERGE, &[merge_bb, cont_bb, 0]);
                    push_inst(
                        &mut self.m.s.body,
                        OP_BRANCH_CONDITIONAL,
                        &[cond, body_bb, merge_bb],
                    );
                    self.terminated = true;

                    self.m.s.loops.push((cont_bb, merge_bb));
                    self.emit_label(body_bb);
                    if let Some(flt) = filter {
                        let fv = self.emit_expr(flt);
                        let pass_bb = self.m.alloc_id();
                        let skip_bb = self.m.alloc_id();
                        push_inst(&mut self.m.s.body, OP_SELECTION_MERGE, &[pass_bb, 0]);
                        push_inst(
                            &mut self.m.s.body,
                            OP_BRANCH_CONDITIONAL,
                            &[fv, pass_bb, skip_bb],
                        );
                        self.terminated = true;
                        self.emit_label(skip_bb);
                        self.emit_branch(cont_bb);
                        self.emit_label(pass_bb);
                    }
                    self.emit_stmts(body);
                    self.emit_branch(cont_bb);
                    self.m.s.loops.pop();

                    self.emit_label(cont_bb);
                    let cur2 = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[ivar_spv_ty, cur2, ivar]);
                    let one = self.m.const_int_for_ty(Some(&self.cf.typed), vty, 1);
                    let next = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_I_ADD,
                        &[ivar_spv_ty, next, cur2, one],
                    );
                    push_inst(&mut self.m.s.body, OP_STORE, &[ivar, next]);
                    self.emit_branch(header_bb);
                    self.emit_label(merge_bb);
                }
            }
            StmtKind::Break => {
                if let Some(&(_, merge_bb)) = self.m.s.loops.last() {
                    self.emit_branch(merge_bb);
                }
            }
            StmtKind::Continue => {
                if let Some(&(cont_bb, _)) = self.m.s.loops.last() {
                    self.emit_branch(cont_bb);
                }
            }
            _ => {}
        }
    }

    fn emit_entry_return(&mut self, rv: u32) {
        match self.stage_out {
            StageOut::None => {}
            StageOut::VertexPosOnly(pos_var) => {
                push_inst(&mut self.m.s.body, OP_STORE, &[pos_var, rv]);
            }
            StageOut::FragmentColor(col_var) => {
                push_inst(&mut self.m.s.body, OP_STORE, &[col_var, rv]);
            }
            StageOut::VertexStruct { pos_var } => {
                let ret_ty = self.m.unwrap_distinct(
                    Some(&self.cf.typed),
                    self.m.index.fns[self.cf.fid.0 as usize].ret_ty,
                );
                if pos_var != 0 {
                    let pos_idx = if let TypeKind::Struct(ref sm) = self.tmeta(ret_ty).kind {
                        sm.fields.iter().position(|f| {
                            let n = self.m.index.interner.resolve(f.name);
                            n == "pos" || n == "position"
                        })
                    } else {
                        None
                    };
                    if let Some(idx) = pos_idx {
                        let f4 = self.m.ty_vec(SC_F32, 4);
                        let pval = self.m.alloc_id();
                        push_inst(
                            &mut self.m.s.body,
                            OP_COMPOSITE_EXTRACT,
                            &[f4, pval, rv, idx as u32],
                        );
                        push_inst(&mut self.m.s.body, OP_STORE, &[pos_var, pval]);
                    }
                }
                let nfields = self.m.s.stage_out_fields.len();
                for i in 0..nfields {
                    let (fidx, ovar) = self.m.s.stage_out_fields[i];
                    let fty = if let TypeKind::Struct(ref sm) = self.tmeta(ret_ty).kind {
                        sm.fields[fidx].ty
                    } else {
                        TypeId::F32
                    };
                    let fspv = self.m.ty_neolang(Some(&self.cf.typed), fty, false);
                    let fval = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_COMPOSITE_EXTRACT,
                        &[fspv, fval, rv, fidx as u32],
                    );
                    push_inst(&mut self.m.s.body, OP_STORE, &[ovar, fval]);
                }
            }
        }
        push_inst(&mut self.m.s.body, OP_RETURN, &[]);
        self.terminated = true;
    }

    fn apply_compound(
        &mut self,
        op: AssignOp,
        lhs: u32,
        rhs: u32,
        ty: TypeId,
        rhs_ty: TypeId,
    ) -> u32 {
        let bin = match op {
            AssignOp::Assign => return rhs,
            AssignOp::AddAssign | AssignOp::WrappingAddAssign => BinOp::Add,
            AssignOp::SaturatingAddAssign => BinOp::SaturatingAdd,
            AssignOp::SubAssign | AssignOp::WrappingSubAssign => BinOp::Sub,
            AssignOp::SaturatingSubAssign => BinOp::SaturatingSub,
            AssignOp::MulAssign | AssignOp::WrappingMulAssign => BinOp::Mul,
            AssignOp::SaturatingMulAssign => BinOp::SaturatingMul,
            AssignOp::DivAssign => BinOp::Div,
            AssignOp::RemAssign => BinOp::Rem,
            AssignOp::BitAndAssign => BinOp::BitAnd,
            AssignOp::BitOrAssign => BinOp::BitOr,
            AssignOp::BitXorAssign => BinOp::BitXor,
            AssignOp::ShlAssign => BinOp::Shl,
            AssignOp::ShrAssign => BinOp::Shr,
        };
        self.emit_binop(bin, lhs, ty, rhs, rhs_ty, ty)
    }

    fn store_local_assign(
        &mut self,
        ptr: u32,
        spv_ty: u32,
        ty: TypeId,
        op: AssignOp,
        rhs: u32,
        rhs_ty: TypeId,
    ) {
        let val = if matches!(op, AssignOp::Assign) {
            rhs
        } else {
            let cur = self.m.alloc_id();
            push_inst(&mut self.m.s.body, OP_LOAD, &[spv_ty, cur, ptr]);
            self.apply_compound(op, cur, rhs, ty, rhs_ty)
        };
        push_inst(&mut self.m.s.body, OP_STORE, &[ptr, val]);
    }

    fn store_bda_assign(
        &mut self,
        addr: u32,
        ty: TypeId,
        op: AssignOp,
        rhs: u32,
        rhs_ty: TypeId,
    ) {
        let val = if matches!(op, AssignOp::Assign) {
            rhs
        } else {
            let cur = self.bda_load(addr, ty);
            self.apply_compound(op, cur, rhs, ty, rhs_ty)
        };
        self.bda_store(addr, ty, val);
    }

    fn swizzle_lanes(&self, eid: ExprId, fsym: SymId) -> (usize, [u8; 4]) {
        let mut perm = [0u8; 4];
        match self.cf.typed.field_targets[eid.0 as usize] {
            ResolvedField::Swizzle { lanes, perm: p, .. } => {
                let n = (lanes as usize).min(4);
                perm[..n].copy_from_slice(&p[..n]);
                (n, perm)
            }
            ResolvedField::StructField { offset, field_ty } => {
                perm[0] = (offset / self.tmeta(field_ty).size.max(1)) as u8;
                (1, perm)
            }
            _ => {
                let fname = self.cf.locals.resolve(&self.m.index.interner, fsym);
                let bytes = fname.as_bytes();
                let n = bytes.len().min(4);
                for i in 0..n {
                    perm[i] = swizzle_index(bytes[i]).unwrap_or(0) as u8;
                }
                (n, perm)
            }
        }
    }

    fn apply_swizzle_vec_write(
        &mut self,
        mut cur_vec: u32,
        vec_ty: TypeId,
        vec_spv: u32,
        lanes: usize,
        perm: [u8; 4],
        target_ty: TypeId,
        op: AssignOp,
        rhs: u32,
        rhs_ty: TypeId,
    ) -> u32 {
        let target_spv = self.m.ty_neolang(Some(&self.cf.typed), target_ty, false);
        let new_swiz = if matches!(op, AssignOp::Assign) {
            rhs
        } else {
            let cur_swiz = self.m.alloc_id();
            push_head(&mut self.m.s.body, OP_VECTOR_SHUFFLE, 4 + lanes);
            self.m.s.body.push(target_spv);
            self.m.s.body.push(cur_swiz);
            self.m.s.body.push(cur_vec);
            self.m.s.body.push(cur_vec);
            for k in 0..lanes {
                self.m.s.body.push(perm[k] as u32);
            }
            self.apply_compound(op, cur_swiz, rhs, target_ty, rhs_ty)
        };
        let (lane_ty, _) = self.simd_info(vec_ty).unwrap_or((TypeId::F32, 4));
        let lane_spv = self.m.ty_neolang(Some(&self.cf.typed), lane_ty, false);
        for k in 0..lanes {
            let lv = self.m.alloc_id();
            push_inst(
                &mut self.m.s.body,
                OP_COMPOSITE_EXTRACT,
                &[lane_spv, lv, new_swiz, k as u32],
            );
            let next_vec = self.m.alloc_id();
            push_inst(
                &mut self.m.s.body,
                OP_COMPOSITE_INSERT,
                &[vec_spv, next_vec, lv, cur_vec, perm[k] as u32],
            );
            cur_vec = next_vec;
        }
        cur_vec
    }

    fn emit_sandbox_bounds_guard(
        &mut self,
        idx_val: u32,
        idx_ty: TypeId,
        bound_u64: u32,
        merge_stack: &mut [u32; 16],
        merge_len: &mut usize,
    ) {
        let idx64 = self.to_u64(idx_val, idx_ty);
        let bty_spv = self.m.ty_bool();
        let in_b = self.m.alloc_id();
        push_inst(&mut self.m.s.body, OP_U_LT, &[bty_spv, in_b, idx64, bound_u64]);
        let then_bb = self.m.alloc_id();
        let merge_bb = self.m.alloc_id();
        push_inst(&mut self.m.s.body, OP_SELECTION_MERGE, &[merge_bb, 0]);
        push_inst(
            &mut self.m.s.body,
            OP_BRANCH_CONDITIONAL,
            &[in_b, then_bb, merge_bb],
        );
        self.terminated = true;
        self.emit_label(then_bb);
        if *merge_len < merge_stack.len() {
            merge_stack[*merge_len] = merge_bb;
            *merge_len += 1;
        }
    }

    fn close_merge_stack(&mut self, merge_stack: &[u32; 16], merge_len: usize) {
        for i in (0..merge_len).rev() {
            let mbb = merge_stack[i];
            self.emit_branch(mbb);
            self.emit_label(mbb);
        }
    }

    fn emit_assign(&mut self, target: ExprId, op: AssignOp, rhs: u32, rhs_ty: TypeId) {
        #[derive(Clone, Copy)]
        enum Step {
            Field(ExprId, ExprId, SymId),
            Index(ExprId, ExprId),
        }
        let mut steps_stack = [Step::Index(target, target); 16];
        let mut steps_heap: Vec<Step> = Vec::new();
        let mut nsteps = 0usize;
        let mut cur = target;
        loop {
            match self.cf.ast.expr(cur).kind {
                ExprKind::Paren(inner) => cur = inner,
                ExprKind::Field(base, fsym) => {
                    let st = Step::Field(cur, base, fsym);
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
                    let st = Step::Index(base, idx);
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
        let steps: &mut [Step] = if steps_heap.is_empty() {
            &mut steps_stack[..nsteps]
        } else {
            &mut steps_heap
        };
        steps.reverse();

        let is_sandbox = self.m.index.profile == CompileProfile::Sandbox;
        let target_ty = self.cf.typed.expr_types[target.0 as usize];

        // Find the outermost step whose base is a BDA `GpuSlice` or `GpuPtr`.
        let mut last_gpu_step: Option<usize> = None;
        for (si, st) in steps.iter().enumerate() {
            let base = match *st {
                Step::Field(_, b, _) | Step::Index(b, _) => b,
            };
            let bu = self
                .m
                .unwrap_distinct(Some(&self.cf.typed), self.cf.typed.expr_types[base.0 as usize]);
            if matches!(
                self.tmeta(bu).kind,
                TypeKind::GpuSlice { .. } | TypeKind::GpuPtr { .. }
            ) {
                last_gpu_step = Some(si);
            }
        }

        let mut merge_stack = [0u32; 16];
        let mut merge_len = 0usize;

        if let Some(gk) = last_gpu_step {
            let u64_ty = self.m.ty_u64();
            let (mut addr, mut cur_ty, start_si) = match steps[gk] {
                Step::Index(base, idx) => {
                    let bu = self.m.unwrap_distinct(
                        Some(&self.cf.typed),
                        self.cf.typed.expr_types[base.0 as usize],
                    );
                    let idx_ty = self.cf.typed.expr_types[idx.0 as usize];
                    let (is_slice, elem) = match self.tmeta(bu).kind {
                        TypeKind::GpuSlice { elem, .. } => (true, elem),
                        TypeKind::GpuPtr { elem, .. } => (false, elem),
                        _ => return,
                    };
                    let elem_size = self.tmeta(elem).size;
                    let base_v = self.emit_expr(base);
                    let idx_v = self.emit_expr(idx);
                    let ptr_u64 = if is_slice {
                        let ptr_u64 = self.m.alloc_id();
                        push_inst(
                            &mut self.m.s.body,
                            OP_COMPOSITE_EXTRACT,
                            &[u64_ty, ptr_u64, base_v, 0],
                        );
                        if is_sandbox {
                            let len_u64 = self.m.alloc_id();
                            push_inst(
                                &mut self.m.s.body,
                                OP_COMPOSITE_EXTRACT,
                                &[u64_ty, len_u64, base_v, 1],
                            );
                            self.emit_sandbox_bounds_guard(
                                idx_v,
                                idx_ty,
                                len_u64,
                                &mut merge_stack,
                                &mut merge_len,
                            );
                        }
                        ptr_u64
                    } else {
                        base_v
                    };
                    let a = self.bda_elem_addr(ptr_u64, idx_v, idx_ty, elem_size);
                    (a, elem, gk + 1)
                }
                Step::Field(_, base, _) => {
                    let bu = self.m.unwrap_distinct(
                        Some(&self.cf.typed),
                        self.cf.typed.expr_types[base.0 as usize],
                    );
                    let TypeKind::GpuPtr { elem, .. } = self.tmeta(bu).kind else {
                        return;
                    };
                    (self.emit_expr(base), elem, gk)
                }
            };

            for si in start_si..nsteps {
                match steps[si] {
                    Step::Field(step_eid, _, fsym) => {
                        if let Some((lane_ty, _)) = self.simd_info(cur_ty) {
                            let (nlanes, perm) = self.swizzle_lanes(step_eid, fsym);
                            if nlanes > 1 {
                                let vec_spv = self.m.ty_neolang(Some(&self.cf.typed), cur_ty, false);
                                let cur_vec = self.bda_load(addr, cur_ty);
                                let new_vec = self.apply_swizzle_vec_write(
                                    cur_vec, cur_ty, vec_spv, nlanes, perm, target_ty, op, rhs,
                                    rhs_ty,
                                );
                                self.bda_store(addr, cur_ty, new_vec);
                                self.close_merge_stack(&merge_stack, merge_len);
                                return;
                            }
                            let lane_off = (perm[0] as u32) * self.tmeta(lane_ty).size;
                            if lane_off != 0 {
                                let off_c = self.m.const_u64(lane_off as u64);
                                let a = self.m.alloc_id();
                                push_inst(&mut self.m.s.body, OP_I_ADD, &[u64_ty, a, addr, off_c]);
                                addr = a;
                            }
                            cur_ty = lane_ty;
                        } else if let Some((off, fty)) =
                            self.resolve_gpu_field(step_eid, cur_ty, fsym)
                        {
                            if off != 0 {
                                let off_c = self.m.const_u64(off as u64);
                                let a = self.m.alloc_id();
                                push_inst(&mut self.m.s.body, OP_I_ADD, &[u64_ty, a, addr, off_c]);
                                addr = a;
                            }
                            cur_ty = fty;
                        } else {
                            self.close_merge_stack(&merge_stack, merge_len);
                            return;
                        }
                    }
                    Step::Index(_, idx) => {
                        let cu = self.m.unwrap_distinct(Some(&self.cf.typed), cur_ty);
                        let (elem_ty, bound) = match self.tmeta(cu).kind {
                            TypeKind::Array { elem, len } => (elem, len as u64),
                            _ => match self.simd_info(cu) {
                                Some((lt, lanes)) => (lt, lanes as u64),
                                None => {
                                    self.close_merge_stack(&merge_stack, merge_len);
                                    return;
                                }
                            },
                        };
                        let idx_ty = self.cf.typed.expr_types[idx.0 as usize];
                        let iv = self.emit_expr(idx);
                        if is_sandbox {
                            let bc = self.m.const_u64(bound);
                            self.emit_sandbox_bounds_guard(
                                iv,
                                idx_ty,
                                bc,
                                &mut merge_stack,
                                &mut merge_len,
                            );
                        }
                        let elem_size = self.tmeta(elem_ty).size;
                        addr = self.bda_elem_addr(addr, iv, idx_ty, elem_size);
                        cur_ty = elem_ty;
                    }
                }
            }

            self.store_bda_assign(addr, cur_ty, op, rhs, rhs_ty);
            self.close_merge_stack(&merge_stack, merge_len);
            return;
        }

        // Local variable place chain.
        let ExprKind::Ident(sym) = self.cf.ast.expr(root_expr).kind else {
            return;
        };
        let Some((mut cur_ptr, mut cur_ty, mut cur_spv)) = self.find_local(root_expr, sym) else {
            return;
        };

        for si in 0..nsteps {
            match steps[si] {
                Step::Field(step_eid, _, fsym) => {
                    if self.simd_info(cur_ty).is_some() {
                        let (nlanes, perm) = self.swizzle_lanes(step_eid, fsym);
                        if nlanes > 1 {
                            let cur_vec = self.m.alloc_id();
                            push_inst(&mut self.m.s.body, OP_LOAD, &[cur_spv, cur_vec, cur_ptr]);
                            let new_vec = self.apply_swizzle_vec_write(
                                cur_vec, cur_ty, cur_spv, nlanes, perm, target_ty, op, rhs, rhs_ty,
                            );
                            push_inst(&mut self.m.s.body, OP_STORE, &[cur_ptr, new_vec]);
                            self.close_merge_stack(&merge_stack, merge_len);
                            return;
                        }
                        let fty = self.cf.typed.expr_types[step_eid.0 as usize];
                        let fspv = self.m.ty_neolang(Some(&self.cf.typed), fty, false);
                        let fptr_ty = self.m.ty_ptr(SC_FUNCTION, fspv);
                        let c_idx = self.m.const_u32(perm[0] as u32);
                        let ptr = self.m.alloc_id();
                        push_inst(
                            &mut self.m.s.body,
                            OP_ACCESS_CHAIN,
                            &[fptr_ty, ptr, cur_ptr, c_idx],
                        );
                        cur_ptr = ptr;
                        cur_ty = fty;
                        cur_spv = fspv;
                    } else if let Some((fidx, _, fty)) = self.find_field(cur_ty, fsym) {
                        let fspv = self.m.ty_neolang(Some(&self.cf.typed), fty, false);
                        let fptr_ty = self.m.ty_ptr(SC_FUNCTION, fspv);
                        let c_idx = self.m.const_u32(fidx as u32);
                        let ptr = self.m.alloc_id();
                        push_inst(
                            &mut self.m.s.body,
                            OP_ACCESS_CHAIN,
                            &[fptr_ty, ptr, cur_ptr, c_idx],
                        );
                        cur_ptr = ptr;
                        cur_ty = fty;
                        cur_spv = fspv;
                    } else {
                        self.close_merge_stack(&merge_stack, merge_len);
                        return;
                    }
                }
                Step::Index(_, idx) => {
                    let cu = self.m.unwrap_distinct(Some(&self.cf.typed), cur_ty);
                    let (elem_ty, bound) = match self.tmeta(cu).kind {
                        TypeKind::Array { elem, len } => (elem, len as u64),
                        _ => match self.simd_info(cu) {
                            Some((lt, lanes)) => (lt, lanes as u64),
                            None => {
                                self.close_merge_stack(&merge_stack, merge_len);
                                return;
                            }
                        },
                    };
                    let idx_ty = self.cf.typed.expr_types[idx.0 as usize];
                    let iv = self.emit_expr(idx);
                    if is_sandbox {
                        let bc = self.m.const_u64(bound);
                        self.emit_sandbox_bounds_guard(
                            iv,
                            idx_ty,
                            bc,
                            &mut merge_stack,
                            &mut merge_len,
                        );
                    }
                    let espv = self.m.ty_neolang(Some(&self.cf.typed), elem_ty, false);
                    let eptr_ty = self.m.ty_ptr(SC_FUNCTION, espv);
                    let ptr = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_ACCESS_CHAIN,
                        &[eptr_ty, ptr, cur_ptr, iv],
                    );
                    cur_ptr = ptr;
                    cur_ty = elem_ty;
                    cur_spv = espv;
                }
            }
        }

        self.store_local_assign(cur_ptr, cur_spv, cur_ty, op, rhs, rhs_ty);
        self.close_merge_stack(&merge_stack, merge_len);
    }

    fn emit_local_ptr_guarded(
        &mut self,
        eid: ExprId,
        merge_stack: &mut [u32; 16],
        merge_len: &mut usize,
    ) -> Option<(u32, u32)> {
        let ety = self.cf.typed.expr_types[eid.0 as usize];
        match self.cf.ast.expr(eid).kind {
            ExprKind::Paren(inner) => self.emit_local_ptr_guarded(inner, merge_stack, merge_len),
            ExprKind::Ident(sym) => self.find_local(eid, sym).map(|(v, _, ty)| (v, ty)),
            ExprKind::Field(base, fsym) => {
                let (bptr, _) = self.emit_local_ptr_guarded(base, merge_stack, merge_len)?;
                let bty = self.cf.typed.expr_types[base.0 as usize];
                let idx = if self.simd_info(bty).is_some() {
                    let (nlanes, perm) = self.swizzle_lanes(eid, fsym);
                    if nlanes != 1 {
                        return None;
                    }
                    perm[0] as usize
                } else {
                    self.find_field(bty, fsym)?.0
                };
                let fspv = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                let fptr_ty = self.m.ty_ptr(SC_FUNCTION, fspv);
                let c_idx = self.m.const_u32(idx as u32);
                let ptr = self.m.alloc_id();
                push_inst(
                    &mut self.m.s.body,
                    OP_ACCESS_CHAIN,
                    &[fptr_ty, ptr, bptr, c_idx],
                );
                Some((ptr, fspv))
            }
            ExprKind::Index(base, idx) => {
                let bty = self.cf.typed.expr_types[base.0 as usize];
                let bu = self.m.unwrap_distinct(Some(&self.cf.typed), bty);
                if matches!(
                    self.tmeta(bu).kind,
                    TypeKind::GpuSlice { .. } | TypeKind::GpuPtr { .. }
                ) {
                    return None;
                }
                let (bptr, _) = self.emit_local_ptr_guarded(base, merge_stack, merge_len)?;
                let iv = self.emit_expr(idx);
                if self.m.index.profile == CompileProfile::Sandbox {
                    let bound = match self.tmeta(bu).kind {
                        TypeKind::Array { len, .. } => Some(len as u64),
                        _ => self.simd_info(bu).map(|(_, l)| l as u64),
                    };
                    if let Some(n) = bound {
                        let idx_ty = self.cf.typed.expr_types[idx.0 as usize];
                        let bc = self.m.const_u64(n);
                        self.emit_sandbox_bounds_guard(iv, idx_ty, bc, merge_stack, merge_len);
                    }
                }
                let espv = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                let eptr_ty = self.m.ty_ptr(SC_FUNCTION, espv);
                let ptr = self.m.alloc_id();
                push_inst(
                    &mut self.m.s.body,
                    OP_ACCESS_CHAIN,
                    &[eptr_ty, ptr, bptr, iv],
                );
                Some((ptr, espv))
            }
            _ => None,
        }
    }

    fn is_local_place(&self, mut eid: ExprId) -> bool {
        loop {
            match self.cf.ast.expr(eid).kind {
                ExprKind::Paren(inner) => eid = inner,
                ExprKind::Ident(sym) => return self.find_local(eid, sym).is_some(),
                ExprKind::Field(base, fsym) => {
                    let bty = self.cf.typed.expr_types[base.0 as usize];
                    let bu = self.m.unwrap_distinct(Some(&self.cf.typed), bty);
                    if matches!(
                        self.tmeta(bu).kind,
                        TypeKind::GpuPtr { .. } | TypeKind::GpuSlice { .. }
                    ) {
                        return false;
                    }
                    if self.simd_info(bu).is_some() && self.swizzle_lanes(eid, fsym).0 != 1 {
                        return false;
                    }
                    eid = base;
                }
                ExprKind::Index(base, _) => {
                    let bty = self.cf.typed.expr_types[base.0 as usize];
                    let bu = self.m.unwrap_distinct(Some(&self.cf.typed), bty);
                    if matches!(
                        self.tmeta(bu).kind,
                        TypeKind::GpuPtr { .. } | TypeKind::GpuSlice { .. }
                    ) {
                        return false;
                    }
                    eid = base;
                }
                _ => return false,
            }
        }
    }

    #[inline]
    fn resolve_gpu_field(&self, eid: ExprId, elem: TypeId, fsym: SymId) -> Option<(u32, TypeId)> {
        if let ResolvedField::StructField { offset, field_ty } =
            self.cf.typed.field_targets[eid.0 as usize]
        {
            return Some((offset, field_ty));
        }
        self.find_field(elem, fsym).map(|(_, off, fty)| (off, fty))
    }

    fn find_field(&self, struct_ty: TypeId, fsym: SymId) -> Option<(usize, u32, TypeId)> {
        let u = self.m.unwrap_distinct(Some(&self.cf.typed), struct_ty);
        if let TypeKind::Struct(ref sm) = self.tmeta(u).kind {
            for (i, f) in sm.fields.iter().enumerate() {
                if f.name == fsym {
                    return Some((i, f.offset, f.ty));
                }
            }
        }
        None
    }

    // -- Expressions ---------------------------------------------------------------------

    fn emit_expr(&mut self, eid: ExprId) -> u32 {
        let ety = self.cf.typed.expr_types[eid.0 as usize];
        if let Some(&cv) = self.cf.typed.expr_consts.get(&eid.0)
            && !matches!(cv, ConstVal::Str(_))
        {
            return self.emit_const_val(cv, ety);
        }
        match self.cf.typed.field_targets[eid.0 as usize] {
            ResolvedField::EnumUnitVariant { tag, .. } => {
                return self
                    .m
                    .const_int_for_ty(Some(&self.cf.typed), ety, tag as i128);
            }
            ResolvedField::FlagVariant { value, .. } => {
                return self
                    .m
                    .const_int_for_ty(Some(&self.cf.typed), ety, value as i128);
            }
            _ => {}
        }

        match self.cf.ast.expr(eid).kind {
            ExprKind::Int(v, _) => self
                .m
                .const_int_for_ty(Some(&self.cf.typed), ety, v as i128),
            ExprKind::IntWide(idx, _) => self.m.const_int_for_ty(
                Some(&self.cf.typed),
                ety,
                self.cf.ast.wide_ints[idx as usize],
            ),
            ExprKind::Float(v, _) => self.m.const_f32(v as f32),
            ExprKind::Bool(b) => self.m.const_bool(b),
            ExprKind::Byte(b) => self
                .m
                .const_int_for_ty(Some(&self.cf.typed), ety, b as i128),
            ExprKind::Ident(sym) => {
                if let Some((var_id, _, spv_ty)) = self.find_local(eid, sym) {
                    let id = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[spv_ty, id, var_id]);
                    id
                } else {
                    let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                    self.m.const_null(spv_ty)
                }
            }
            ExprKind::Paren(inner) => self.emit_expr(inner),
            ExprKind::ArrayLit(elems) => {
                let u = self.m.unwrap_distinct(Some(&self.cf.typed), ety);
                let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), u, false);
                let elem_ty = match self.tmeta(u).kind {
                    TypeKind::Array { elem, .. } => elem,
                    _ => TypeId::U32,
                };
                let start = elems.start as usize;
                let len = elems.len as usize;
                let base = self.m.s.tmp_ids.len();
                for i in 0..len {
                    let ee = self.cf.ast.expr_ids[start + i];
                    let e_ty = self.cf.typed.expr_types[ee.0 as usize];
                    let v = self.emit_expr(ee);
                    let v = self.emit_cast(v, e_ty, elem_ty);
                    self.m.s.tmp_ids.push(v);
                }
                let id = self.m.alloc_id();
                push_head(&mut self.m.s.body, OP_COMPOSITE_CONSTRUCT, 2 + len);
                self.m.s.body.push(spv_ty);
                self.m.s.body.push(id);
                self.m.s.body.extend_from_slice(&self.m.s.tmp_ids[base..]);
                self.m.s.tmp_ids.truncate(base);
                id
            }
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                uniform_skip,
            } => self.emit_if_expr(cond, then_stmts, else_stmts, uniform_skip, ety),
            ExprKind::Unary(op, inner) => {
                if let ResolvedCall::DirectFn(fid) = self.cf.typed.call_targets[eid.0 as usize] {
                    let arg_ty = self.cf.typed.expr_types[inner.0 as usize];
                    let pty = self.m.index.fns[fid.0 as usize]
                        .params
                        .first()
                        .map_or(arg_ty, |p| p.ty);
                    let arg = self.emit_expr(inner);
                    let arg = self.emit_cast(arg, arg_ty, pty);
                    return self.emit_helper_call(fid, &[arg], ety);
                }
                let iv = self.emit_expr(inner);
                let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                let id = self.m.alloc_id();
                match op {
                    UnOp::Neg => {
                        let opc = if self.is_float(ety) {
                            OP_F_NEGATE
                        } else {
                            OP_S_NEGATE
                        };
                        push_inst(&mut self.m.s.body, opc, &[spv_ty, id, iv]);
                    }
                    UnOp::Not => push_inst(&mut self.m.s.body, OP_LOGICAL_NOT, &[spv_ty, id, iv]),
                    UnOp::BitNot => push_inst(&mut self.m.s.body, OP_BIT_NOT, &[spv_ty, id, iv]),
                }
                id
            }
            ExprKind::Binary(op, lhs, rhs) => {
                if let ResolvedCall::DirectFn(fid) = self.cf.typed.call_targets[eid.0 as usize] {
                    let lty = self.cf.typed.expr_types[lhs.0 as usize];
                    let rty = self.cf.typed.expr_types[rhs.0 as usize];
                    let p0_ty = self.m.index.fns[fid.0 as usize]
                        .params
                        .first()
                        .map_or(lty, |p| p.ty);
                    let p1_ty = self.m.index.fns[fid.0 as usize]
                        .params
                        .get(1)
                        .map_or(rty, |p| p.ty);
                    let lv = self.emit_expr(lhs);
                    let lv = self.emit_cast(lv, lty, p0_ty);
                    let rv = self.emit_expr(rhs);
                    let rv = self.emit_cast(rv, rty, p1_ty);
                    return self.emit_helper_call(fid, &[lv, rv], ety);
                }
                if matches!(op, BinOp::And | BinOp::Or) {
                    return self.emit_short_circuit(op, lhs, rhs);
                }
                let lty = self.cf.typed.expr_types[lhs.0 as usize];
                let rty = self.cf.typed.expr_types[rhs.0 as usize];
                let lv = self.emit_expr(lhs);
                let rv = self.emit_expr(rhs);
                self.emit_binop(op, lv, lty, rv, rty, ety)
            }
            ExprKind::Cast(inner, _, _) => {
                let from_ty = self.cf.typed.expr_types[inner.0 as usize];
                let iv = self.emit_expr(inner);
                self.emit_cast(iv, from_ty, ety)
            }
            ExprKind::Field(base, fsym) => {
                let bty = self.cf.typed.expr_types[base.0 as usize];
                let bu = self.m.unwrap_distinct(Some(&self.cf.typed), bty);
                match &self.tmeta(bu).kind {
                    TypeKind::GpuPtr { elem, .. } => {
                        let base_u64 = self.emit_expr(base);
                        if let Some((off, fty)) = self.resolve_gpu_field(eid, *elem, fsym) {
                            let u64_ty = self.m.ty_u64();
                            let addr = if off == 0 {
                                base_u64
                            } else {
                                let off_c = self.m.const_u64(off as u64);
                                let a = self.m.alloc_id();
                                push_inst(&mut self.m.s.body, OP_I_ADD, &[u64_ty, a, base_u64, off_c]);
                                a
                            };
                            return self.bda_load(addr, fty);
                        }
                        let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                        return self.m.const_null(spv_ty);
                    }
                    TypeKind::GpuSlice { .. }
                        if self.cf.locals.resolve(&self.m.index.interner, fsym) == "len" =>
                    {
                        let sv = self.emit_expr(base);
                        let u64_ty = self.m.ty_u64();
                        let id = self.m.alloc_id();
                        push_inst(
                            &mut self.m.s.body,
                            OP_COMPOSITE_EXTRACT,
                            &[u64_ty, id, sv, 1],
                        );
                        return id;
                    }
                    TypeKind::Struct(sm) if is_simd_vec(sm) => {
                        let bv = self.emit_expr(base);
                        let res_spv = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                        let (len, perm) = self.swizzle_lanes(eid, fsym);
                        let id = self.m.alloc_id();
                        if len == 1 {
                            push_inst(
                                &mut self.m.s.body,
                                OP_COMPOSITE_EXTRACT,
                                &[res_spv, id, bv, perm[0] as u32],
                            );
                        } else {
                            push_head(&mut self.m.s.body, OP_VECTOR_SHUFFLE, 4 + len);
                            self.m.s.body.push(res_spv);
                            self.m.s.body.push(id);
                            self.m.s.body.push(bv);
                            self.m.s.body.push(bv);
                            for k in 0..len {
                                self.m.s.body.push(perm[k] as u32);
                            }
                        }
                        return id;
                    }
                    _ => {}
                }
                let bv = self.emit_expr(base);
                let res_spv = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                if let Some((idx, _, _)) = self.find_field(bty, fsym) {
                    let id = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_COMPOSITE_EXTRACT,
                        &[res_spv, id, bv, idx as u32],
                    );
                    id
                } else {
                    self.m.const_null(res_spv)
                }
            }
            ExprKind::Index(base, idx) => {
                let bty = self.cf.typed.expr_types[base.0 as usize];
                let idx_ty = self.cf.typed.expr_types[idx.0 as usize];
                let bu = self.m.unwrap_distinct(Some(&self.cf.typed), bty);
                let (is_slice, gpu_elem) = match self.tmeta(bu).kind {
                    TypeKind::GpuSlice { elem, .. } => (true, Some(elem)),
                    TypeKind::GpuPtr { elem, .. } => (false, Some(elem)),
                    _ => (false, None),
                };
                if let Some(elem) = gpu_elem {
                    let elem_size = self.tmeta(elem).size;
                    if is_slice {
                        let sv = self.emit_expr(base);
                        let iv = self.emit_expr(idx);
                        let u64_ty = self.m.ty_u64();
                        let ptr_u64 = self.m.alloc_id();
                        push_inst(
                            &mut self.m.s.body,
                            OP_COMPOSITE_EXTRACT,
                            &[u64_ty, ptr_u64, sv, 0],
                        );
                        if self.m.index.profile == CompileProfile::Sandbox {
                            let len_u64 = self.m.alloc_id();
                            push_inst(
                                &mut self.m.s.body,
                                OP_COMPOSITE_EXTRACT,
                                &[u64_ty, len_u64, sv, 1],
                            );
                            let idx64 = self.to_u64(iv, idx_ty);
                            let bty_spv = self.m.ty_bool();
                            let in_b = self.m.alloc_id();
                            push_inst(
                                &mut self.m.s.body,
                                OP_U_LT,
                                &[bty_spv, in_b, idx64, len_u64],
                            );
                            let (tmp, elem_spv) = self.alloc_local(None, None, elem);
                            let zero = self.m.const_null(elem_spv);
                            push_inst(&mut self.m.s.body, OP_STORE, &[tmp, zero]);
                            let then_bb = self.m.alloc_id();
                            let merge_bb = self.m.alloc_id();
                            push_inst(&mut self.m.s.body, OP_SELECTION_MERGE, &[merge_bb, 0]);
                            push_inst(
                                &mut self.m.s.body,
                                OP_BRANCH_CONDITIONAL,
                                &[in_b, then_bb, merge_bb],
                            );
                            self.terminated = true;
                            self.emit_label(then_bb);
                            let addr = self.bda_elem_addr(ptr_u64, iv, idx_ty, elem_size);
                            let loaded = self.bda_load(addr, elem);
                            push_inst(&mut self.m.s.body, OP_STORE, &[tmp, loaded]);
                            self.emit_branch(merge_bb);
                            self.emit_label(merge_bb);
                            let res = self.m.alloc_id();
                            push_inst(&mut self.m.s.body, OP_LOAD, &[elem_spv, res, tmp]);
                            res
                        } else {
                            let addr = self.bda_elem_addr(ptr_u64, iv, idx_ty, elem_size);
                            self.bda_load(addr, elem)
                        }
                    } else {
                        let ptr_u64 = self.emit_expr(base);
                        let iv = self.emit_expr(idx);
                        let addr = self.bda_elem_addr(ptr_u64, iv, idx_ty, elem_size);
                        self.bda_load(addr, elem)
                    }
                } else if self.is_local_place(eid) {
                    let mut merge_stack = [0u32; 16];
                    let mut merge_len = 0usize;
                    if self.m.index.profile == CompileProfile::Sandbox {
                        let (tmp, espv) = self.alloc_local(None, None, ety);
                        let zero = self.m.const_null(espv);
                        push_inst(&mut self.m.s.body, OP_STORE, &[tmp, zero]);
                        if let Some((ptr, spv_ty)) =
                            self.emit_local_ptr_guarded(eid, &mut merge_stack, &mut merge_len)
                        {
                            let loaded = self.m.alloc_id();
                            push_inst(&mut self.m.s.body, OP_LOAD, &[spv_ty, loaded, ptr]);
                            push_inst(&mut self.m.s.body, OP_STORE, &[tmp, loaded]);
                        }
                        self.close_merge_stack(&merge_stack, merge_len);
                        let res = self.m.alloc_id();
                        push_inst(&mut self.m.s.body, OP_LOAD, &[espv, res, tmp]);
                        res
                    } else if let Some((ptr, spv_ty)) =
                        self.emit_local_ptr_guarded(eid, &mut merge_stack, &mut merge_len)
                    {
                        let id = self.m.alloc_id();
                        push_inst(&mut self.m.s.body, OP_LOAD, &[spv_ty, id, ptr]);
                        id
                    } else {
                        let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                        self.m.const_null(spv_ty)
                    }
                } else {
                    let bound = match self.tmeta(bu).kind {
                        TypeKind::Array { len, .. } => Some(len as u64),
                        _ => self.simd_info(bu).map(|(_, l)| l as u64),
                    };
                    if let Some(n) = bound {
                        let bv = self.emit_expr(base);
                        let iv = self.emit_expr(idx);
                        let (btmp, _) = self.alloc_local(None, None, bty);
                        push_inst(&mut self.m.s.body, OP_STORE, &[btmp, bv]);
                        let espv = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                        let eptr_ty = self.m.ty_ptr(SC_FUNCTION, espv);
                        if self.m.index.profile == CompileProfile::Sandbox {
                            let (tmp, _) = self.alloc_local(None, None, ety);
                            let zero = self.m.const_null(espv);
                            push_inst(&mut self.m.s.body, OP_STORE, &[tmp, zero]);
                            let mut merge_stack = [0u32; 16];
                            let mut merge_len = 0usize;
                            let bc = self.m.const_u64(n);
                            self.emit_sandbox_bounds_guard(
                                iv,
                                idx_ty,
                                bc,
                                &mut merge_stack,
                                &mut merge_len,
                            );
                            let ep = self.m.alloc_id();
                            push_inst(
                                &mut self.m.s.body,
                                OP_ACCESS_CHAIN,
                                &[eptr_ty, ep, btmp, iv],
                            );
                            let loaded = self.m.alloc_id();
                            push_inst(&mut self.m.s.body, OP_LOAD, &[espv, loaded, ep]);
                            push_inst(&mut self.m.s.body, OP_STORE, &[tmp, loaded]);
                            self.close_merge_stack(&merge_stack, merge_len);
                            let res = self.m.alloc_id();
                            push_inst(&mut self.m.s.body, OP_LOAD, &[espv, res, tmp]);
                            res
                        } else {
                            let ep = self.m.alloc_id();
                            push_inst(
                                &mut self.m.s.body,
                                OP_ACCESS_CHAIN,
                                &[eptr_ty, ep, btmp, iv],
                            );
                            let res = self.m.alloc_id();
                            push_inst(&mut self.m.s.body, OP_LOAD, &[espv, res, ep]);
                            res
                        }
                    } else {
                        let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                        self.m.const_null(spv_ty)
                    }
                }
            }
            ExprKind::Call { args, spread, .. } => self.emit_call(eid, args, spread, ety),
            _ => {
                let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
                if spv_ty == self.m.ty_void() {
                    0
                } else {
                    self.m.const_null(spv_ty)
                }
            }
        }
    }

    fn emit_short_circuit(&mut self, op: BinOp, lhs: ExprId, rhs: ExprId) -> u32 {
        let lv = self.emit_expr(lhs);
        let (tmp, bty) = self.alloc_local(None, None, TypeId::BOOL);
        push_inst(&mut self.m.s.body, OP_STORE, &[tmp, lv]);
        let rhs_bb = self.m.alloc_id();
        let merge_bb = self.m.alloc_id();
        push_inst(&mut self.m.s.body, OP_SELECTION_MERGE, &[merge_bb, 0]);
        if matches!(op, BinOp::And) {
            push_inst(
                &mut self.m.s.body,
                OP_BRANCH_CONDITIONAL,
                &[lv, rhs_bb, merge_bb],
            );
        } else {
            push_inst(
                &mut self.m.s.body,
                OP_BRANCH_CONDITIONAL,
                &[lv, merge_bb, rhs_bb],
            );
        }
        self.terminated = true;
        self.emit_label(rhs_bb);
        let rv = self.emit_expr(rhs);
        push_inst(&mut self.m.s.body, OP_STORE, &[tmp, rv]);
        self.emit_branch(merge_bb);
        self.emit_label(merge_bb);
        let res = self.m.alloc_id();
        push_inst(&mut self.m.s.body, OP_LOAD, &[bty, res, tmp]);
        res
    }

    fn splat_scalar(&mut self, scalar_v: u32, lanes: u32, vec_spv_ty: u32) -> u32 {
        let id = self.m.alloc_id();
        push_head(
            &mut self.m.s.body,
            OP_COMPOSITE_CONSTRUCT,
            2 + lanes as usize,
        );
        self.m.s.body.push(vec_spv_ty);
        self.m.s.body.push(id);
        for _ in 0..lanes {
            self.m.s.body.push(scalar_v);
        }
        id
    }

    fn const_int_or_splat(&mut self, elem_ty: TypeId, lanes: Option<u32>, spv_ty: u32, v: i128) -> u32 {
        let c = self.m.const_int_for_ty(Some(&self.cf.typed), elem_ty, v);
        if let Some(l) = lanes {
            self.splat_scalar(c, l, spv_ty)
        } else {
            c
        }
    }

    fn emit_saturating_binop(
        &mut self,
        op: BinOp,
        lv: u32,
        rv: u32,
        op_ty: TypeId,
        res_spv: u32,
    ) -> u32 {
        let (elem_ty, lanes) = if let Some((lt, l)) = self.simd_info(op_ty) {
            (self.m.unwrap_distinct(Some(&self.cf.typed), lt), Some(l))
        } else {
            (self.m.unwrap_distinct(Some(&self.cf.typed), op_ty), None)
        };
        let bits = self.tmeta(elem_ty).size * 8;
        let is_sgn = self.is_signed(elem_ty);
        let bool_spv = if let Some(l) = lanes {
            self.m.ty_vec(SC_BOOL, l)
        } else {
            self.m.ty_bool()
        };

        if !is_sgn && matches!(op, BinOp::SaturatingSub) {
            let diff = self.m.alloc_id();
            push_inst(&mut self.m.s.body, OP_I_SUB, &[res_spv, diff, lv, rv]);
            let uf = self.m.alloc_id();
            push_inst(&mut self.m.s.body, OP_U_LT, &[bool_spv, uf, lv, rv]);
            let zero = self.m.const_null(res_spv);
            let res = self.m.alloc_id();
            push_inst(&mut self.m.s.body, OP_SELECT, &[res_spv, res, uf, zero, diff]);
            return res;
        }

        if bits < 64 {
            let ext = self.m.glsl_ext;
            if !is_sgn {
                let u64_spv = if let Some(l) = lanes {
                    self.m.ty_vec(SC_U64, l)
                } else {
                    self.m.ty_u64()
                };
                let lw = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_U_CONVERT, &[u64_spv, lw, lv]);
                let rw = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_U_CONVERT, &[u64_spv, rw, rv]);
                let opc = if matches!(op, BinOp::SaturatingAdd) {
                    OP_I_ADD
                } else {
                    OP_I_MUL
                };
                let wide = self.m.alloc_id();
                push_inst(&mut self.m.s.body, opc, &[u64_spv, wide, lw, rw]);
                let max_v = ((1u64 << bits) - 1) as i128;
                let max_c = self.const_int_or_splat(TypeId::U64, lanes, u64_spv, max_v);
                let clamped = self.m.alloc_id();
                push_inst(
                    &mut self.m.s.body,
                    OP_EXT_INST,
                    &[u64_spv, clamped, ext, GLSL_UMIN, wide, max_c],
                );
                let res = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_U_CONVERT, &[res_spv, res, clamped]);
                return res;
            } else {
                let i64_spv = if let Some(l) = lanes {
                    self.m.ty_vec(SC_I64, l)
                } else {
                    self.m.ty_scalar(SC_I64)
                };
                let lw = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_S_CONVERT, &[i64_spv, lw, lv]);
                let rw = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_S_CONVERT, &[i64_spv, rw, rv]);
                let opc = match op {
                    BinOp::SaturatingAdd => OP_I_ADD,
                    BinOp::SaturatingSub => OP_I_SUB,
                    _ => OP_I_MUL,
                };
                let wide = self.m.alloc_id();
                push_inst(&mut self.m.s.body, opc, &[i64_spv, wide, lw, rw]);
                let min_v = -(1i128 << (bits - 1));
                let max_v = (1i128 << (bits - 1)) - 1;
                let min_c = self.const_int_or_splat(TypeId::I64, lanes, i64_spv, min_v);
                let max_c = self.const_int_or_splat(TypeId::I64, lanes, i64_spv, max_v);
                let clamped = self.m.alloc_id();
                push_inst(
                    &mut self.m.s.body,
                    OP_EXT_INST,
                    &[i64_spv, clamped, ext, GLSL_SCLAMP, wide, min_c, max_c],
                );
                let res = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_S_CONVERT, &[res_spv, res, clamped]);
                return res;
            }
        }

        // 64-bit saturating arithmetic (`u64` / `i64` scalars & vectors).
        if !is_sgn {
            let max_c = self.const_int_or_splat(TypeId::U64, lanes, res_spv, u64::MAX as i128);
            if matches!(op, BinOp::SaturatingAdd) {
                let sum = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_I_ADD, &[res_spv, sum, lv, rv]);
                let ovf = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_U_LT, &[bool_spv, ovf, sum, lv]);
                let res = self.m.alloc_id();
                push_inst(
                    &mut self.m.s.body,
                    OP_SELECT,
                    &[res_spv, res, ovf, max_c, sum],
                );
                res
            } else {
                let zero = self.m.const_null(res_spv);
                let one = self.const_int_or_splat(TypeId::U64, lanes, res_spv, 1);
                let rz = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_I_EQUAL, &[bool_spv, rz, rv, zero]);
                let rnz = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_LOGICAL_NOT, &[bool_spv, rnz, rz]);
                let safe_rv = self.m.alloc_id();
                push_inst(
                    &mut self.m.s.body,
                    OP_SELECT,
                    &[res_spv, safe_rv, rz, one, rv],
                );
                let lim = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_U_DIV, &[res_spv, lim, max_c, safe_rv]);
                let gt = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_U_GT, &[bool_spv, gt, lv, lim]);
                let ovf = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_LOGICAL_AND, &[bool_spv, ovf, rnz, gt]);
                let prod = self.m.alloc_id();
                push_inst(&mut self.m.s.body, OP_I_MUL, &[res_spv, prod, lv, rv]);
                let res = self.m.alloc_id();
                push_inst(
                    &mut self.m.s.body,
                    OP_SELECT,
                    &[res_spv, res, ovf, max_c, prod],
                );
                res
            }
        } else {
            let zero = self.m.const_null(res_spv);
            let min_c = self.const_int_or_splat(TypeId::I64, lanes, res_spv, i64::MIN as i128);
            let max_c = self.const_int_or_splat(TypeId::I64, lanes, res_spv, i64::MAX as i128);
            match op {
                BinOp::SaturatingAdd => {
                    let sum = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_I_ADD, &[res_spv, sum, lv, rv]);
                    let x1 = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_BIT_XOR, &[res_spv, x1, sum, lv]);
                    let x2 = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_BIT_XOR, &[res_spv, x2, sum, rv]);
                    let and = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_BIT_AND, &[res_spv, and, x1, x2]);
                    let ovf = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_S_LT, &[bool_spv, ovf, and, zero]);
                    let lneg = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_S_LT, &[bool_spv, lneg, lv, zero]);
                    let bound = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SELECT,
                        &[res_spv, bound, lneg, min_c, max_c],
                    );
                    let res = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SELECT,
                        &[res_spv, res, ovf, bound, sum],
                    );
                    res
                }
                BinOp::SaturatingSub => {
                    let diff = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_I_SUB, &[res_spv, diff, lv, rv]);
                    let x1 = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_BIT_XOR, &[res_spv, x1, lv, rv]);
                    let x2 = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_BIT_XOR, &[res_spv, x2, lv, diff]);
                    let and = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_BIT_AND, &[res_spv, and, x1, x2]);
                    let ovf = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_S_LT, &[bool_spv, ovf, and, zero]);
                    let lneg = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_S_LT, &[bool_spv, lneg, lv, zero]);
                    let bound = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SELECT,
                        &[res_spv, bound, lneg, min_c, max_c],
                    );
                    let res = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SELECT,
                        &[res_spv, res, ovf, bound, diff],
                    );
                    res
                }
                _ => {
                    let u64_spv = if let Some(l) = lanes {
                        self.m.ty_vec(SC_U64, l)
                    } else {
                        self.m.ty_u64()
                    };
                    let lneg = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_S_LT, &[bool_spv, lneg, lv, zero]);
                    let rneg = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_S_LT, &[bool_spv, rneg, rv, zero]);
                    let neg = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_LOGICAL_NOT_EQUAL,
                        &[bool_spv, neg, lneg, rneg],
                    );
                    let nlv = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_S_NEGATE, &[res_spv, nlv, lv]);
                    let nrv = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_S_NEGATE, &[res_spv, nrv, rv]);
                    let alv = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SELECT,
                        &[res_spv, alv, lneg, nlv, lv],
                    );
                    let arv = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SELECT,
                        &[res_spv, arv, rneg, nrv, rv],
                    );
                    let ua = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_BITCAST, &[u64_spv, ua, alv]);
                    let ub = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_BITCAST, &[u64_spv, ub, arv]);
                    let uzero = self.m.const_null(u64_spv);
                    let uone = self.const_int_or_splat(TypeId::U64, lanes, u64_spv, 1);
                    let lim_neg = self.const_int_or_splat(
                        TypeId::U64,
                        lanes,
                        u64_spv,
                        0x8000_0000_0000_0000u64 as i128,
                    );
                    let lim_pos = self.const_int_or_splat(
                        TypeId::U64,
                        lanes,
                        u64_spv,
                        0x7FFF_FFFF_FFFF_FFFFu64 as i128,
                    );
                    let lim = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SELECT,
                        &[u64_spv, lim, neg, lim_neg, lim_pos],
                    );
                    let ubz = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_I_EQUAL, &[bool_spv, ubz, ub, uzero]);
                    let ubnz = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOGICAL_NOT, &[bool_spv, ubnz, ubz]);
                    let safe_ub = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SELECT,
                        &[u64_spv, safe_ub, ubz, uone, ub],
                    );
                    let q = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_U_DIV, &[u64_spv, q, lim, safe_ub]);
                    let gt = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_U_GT, &[bool_spv, gt, ua, q]);
                    let ovf = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOGICAL_AND, &[bool_spv, ovf, ubnz, gt]);
                    let prod = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_I_MUL, &[res_spv, prod, lv, rv]);
                    let bound = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SELECT,
                        &[res_spv, bound, neg, min_c, max_c],
                    );
                    let res = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SELECT,
                        &[res_spv, res, ovf, bound, prod],
                    );
                    res
                }
            }
        }
    }

    fn emit_binop(
        &mut self,
        op: BinOp,
        mut lv: u32,
        lty: TypeId,
        mut rv: u32,
        rty: TypeId,
        ety: TypeId,
    ) -> u32 {
        let res_spv = self.m.ty_neolang(Some(&self.cf.typed), ety, false);
        let l_vec = self.simd_info(lty);
        let r_vec = self.simd_info(rty);
        let is_cmp = matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        );
        let is_shift = matches!(op, BinOp::Shl | BinOp::Shr);

        let op_ty = if is_shift {
            lv = self.emit_cast(lv, lty, ety);
            if let (Some((_, lanes)), None) = (l_vec, r_vec) {
                let ru = self.m.unwrap_distinct(Some(&self.cf.typed), rty);
                let r_slot = SpvModule::scalar_slot_of(ru).unwrap_or(SC_U32);
                let r_vec_spv = self.m.ty_vec(r_slot, lanes);
                rv = self.splat_scalar(rv, lanes, r_vec_spv);
            }
            ety
        } else if let (Some((lane_ty, lanes)), None) = (l_vec, r_vec) {
            rv = self.emit_cast(rv, rty, lane_ty);
            if matches!(op, BinOp::Mul | BinOp::WrappingMul | BinOp::SaturatingMul)
                && self.is_float(lane_ty)
            {
                let id = self.m.alloc_id();
                push_inst(
                    &mut self.m.s.body,
                    OP_VECTOR_TIMES_SCALAR,
                    &[res_spv, id, lv, rv],
                );
                return id;
            }
            let l_spv = self.m.ty_neolang(Some(&self.cf.typed), lty, false);
            rv = self.splat_scalar(rv, lanes, l_spv);
            lty
        } else if let (None, Some((lane_ty, lanes))) = (l_vec, r_vec) {
            lv = self.emit_cast(lv, lty, lane_ty);
            if matches!(op, BinOp::Mul | BinOp::WrappingMul | BinOp::SaturatingMul)
                && self.is_float(lane_ty)
            {
                let id = self.m.alloc_id();
                push_inst(
                    &mut self.m.s.body,
                    OP_VECTOR_TIMES_SCALAR,
                    &[res_spv, id, rv, lv],
                );
                return id;
            }
            let r_spv = self.m.ty_neolang(Some(&self.cf.typed), rty, false);
            lv = self.splat_scalar(lv, lanes, r_spv);
            rty
        } else {
            let ct = if is_cmp {
                self.common_ty(lty, rty)
            } else {
                ety
            };
            lv = self.emit_cast(lv, lty, ct);
            rv = self.emit_cast(rv, rty, ct);
            ct
        };

        let is_flt = self.is_float(op_ty);
        let is_sgn = self.is_signed(op_ty);
        let op_u = self.m.unwrap_distinct(Some(&self.cf.typed), op_ty);
        let is_bool_op =
            op_u == TypeId::BOOL || matches!(self.tmeta(op_u).kind, TypeKind::Mask(_));

        if !is_flt
            && matches!(
                op,
                BinOp::SaturatingAdd | BinOp::SaturatingSub | BinOp::SaturatingMul
            )
        {
            return self.emit_saturating_binop(op, lv, rv, op_ty, res_spv);
        }

        let opc = match op {
            BinOp::Add | BinOp::WrappingAdd | BinOp::SaturatingAdd | BinOp::Range => {
                if is_flt {
                    OP_F_ADD
                } else {
                    OP_I_ADD
                }
            }
            BinOp::Sub | BinOp::WrappingSub | BinOp::SaturatingSub => {
                if is_flt {
                    OP_F_SUB
                } else {
                    OP_I_SUB
                }
            }
            BinOp::Mul | BinOp::WrappingMul | BinOp::SaturatingMul => {
                if is_flt {
                    OP_F_MUL
                } else {
                    OP_I_MUL
                }
            }
            BinOp::Div => {
                if is_flt {
                    OP_F_DIV
                } else if is_sgn {
                    OP_S_DIV
                } else {
                    OP_U_DIV
                }
            }
            BinOp::Rem => {
                if is_flt {
                    OP_F_REM
                } else if is_sgn {
                    OP_S_REM
                } else {
                    OP_U_MOD
                }
            }
            BinOp::BitAnd => {
                if is_bool_op {
                    OP_LOGICAL_AND
                } else {
                    OP_BIT_AND
                }
            }
            BinOp::BitOr => {
                if is_bool_op {
                    OP_LOGICAL_OR
                } else {
                    OP_BIT_OR
                }
            }
            BinOp::BitXor => {
                if is_bool_op {
                    OP_LOGICAL_NOT_EQUAL
                } else {
                    OP_BIT_XOR
                }
            }
            BinOp::Shl => OP_SHL,
            BinOp::Shr => {
                if is_sgn {
                    OP_SHR_ARITH
                } else {
                    OP_SHR_LOGICAL
                }
            }
            BinOp::Eq => {
                if is_bool_op {
                    OP_LOGICAL_EQUAL
                } else if is_flt {
                    OP_F_ORD_EQUAL
                } else {
                    OP_I_EQUAL
                }
            }
            BinOp::Ne => {
                if is_bool_op {
                    OP_LOGICAL_NOT_EQUAL
                } else if is_flt {
                    OP_F_UNORD_NOT_EQUAL
                } else {
                    OP_I_NOT_EQUAL
                }
            }
            BinOp::Lt => {
                if is_flt {
                    OP_F_ORD_LT
                } else if is_sgn {
                    OP_S_LT
                } else {
                    OP_U_LT
                }
            }
            BinOp::Le => {
                if is_flt {
                    OP_F_ORD_LE
                } else if is_sgn {
                    OP_S_LE
                } else {
                    OP_U_LE
                }
            }
            BinOp::Gt => {
                if is_flt {
                    OP_F_ORD_GT
                } else if is_sgn {
                    OP_S_GT
                } else {
                    OP_U_GT
                }
            }
            BinOp::Ge => {
                if is_flt {
                    OP_F_ORD_GE
                } else if is_sgn {
                    OP_S_GE
                } else {
                    OP_U_GE
                }
            }
            BinOp::And | BinOp::Or => OP_I_ADD,
        };
        let id = self.m.alloc_id();
        push_inst(&mut self.m.s.body, opc, &[res_spv, id, lv, rv]);
        id
    }

    fn emit_cast(&mut self, val: u32, from_ty: TypeId, to_ty: TypeId) -> u32 {
        let fu = self.m.unwrap_distinct(Some(&self.cf.typed), from_ty);
        let tu = self.m.unwrap_distinct(Some(&self.cf.typed), to_ty);
        if matches!(fu, TypeId::VOID | TypeId::NEVER | TypeId::ERROR)
            || matches!(tu, TypeId::VOID | TypeId::NEVER | TypeId::ERROR)
        {
            return val;
        }
        let f_spv = self.m.ty_neolang(Some(&self.cf.typed), fu, false);
        let t_spv = self.m.ty_neolang(Some(&self.cf.typed), tu, false);
        if f_spv == t_spv {
            return val;
        }
        let f_flt = self.is_float(fu);
        let t_flt = self.is_float(tu);
        let f_sgn = self.is_signed(fu);
        let t_sgn = self.is_signed(tu);
        let id = self.m.alloc_id();
        if fu == TypeId::BOOL {
            let one = self.m.const_int_for_ty(Some(&self.cf.typed), tu, 1);
            let zero = self.m.const_null(t_spv);
            push_inst(&mut self.m.s.body, OP_SELECT, &[t_spv, id, val, one, zero]);
            return id;
        }
        if tu == TypeId::BOOL {
            let zero = self.m.const_null(f_spv);
            let opc = if f_flt {
                OP_F_UNORD_NOT_EQUAL
            } else {
                OP_I_NOT_EQUAL
            };
            push_inst(&mut self.m.s.body, opc, &[t_spv, id, val, zero]);
            return id;
        }
        if f_flt && !t_flt {
            let opc = if t_sgn {
                OP_CONVERT_F_TO_S
            } else {
                OP_CONVERT_F_TO_U
            };
            push_inst(&mut self.m.s.body, opc, &[t_spv, id, val]);
        } else if !f_flt && t_flt {
            let opc = if f_sgn {
                OP_CONVERT_S_TO_F
            } else {
                OP_CONVERT_U_TO_F
            };
            push_inst(&mut self.m.s.body, opc, &[t_spv, id, val]);
        } else if !f_flt && !t_flt {
            let f_bits = self.tmeta(fu).size;
            let t_bits = self.tmeta(tu).size;
            if f_bits == t_bits {
                push_inst(&mut self.m.s.body, OP_BITCAST, &[t_spv, id, val]);
            } else {
                let opc = if f_sgn { OP_S_CONVERT } else { OP_U_CONVERT };
                push_inst(&mut self.m.s.body, opc, &[t_spv, id, val]);
            }
        } else {
            return val;
        }
        id
    }

    fn emit_helper_call(&mut self, fid: FnId, args: &[u32], ret_ty: TypeId) -> u32 {
        let callee_id = self.m.find_helper(fid);
        let ret_spv = self.m.ty_neolang(Some(&self.cf.typed), ret_ty, false);
        let id = self.m.alloc_id();
        push_head(&mut self.m.s.body, OP_FUNCTION_CALL, 3 + args.len());
        self.m.s.body.push(ret_spv);
        self.m.s.body.push(id);
        self.m.s.body.push(callee_id);
        self.m.s.body.extend_from_slice(args);
        id
    }

    fn emit_helper_call_from_tmp(&mut self, fid: FnId, base: usize, ret_ty: TypeId) -> u32 {
        let callee_id = self.m.find_helper(fid);
        let ret_spv = self.m.ty_neolang(Some(&self.cf.typed), ret_ty, false);
        let id = self.m.alloc_id();
        let argc = self.m.s.tmp_ids.len() - base;
        push_head(&mut self.m.s.body, OP_FUNCTION_CALL, 3 + argc);
        self.m.s.body.push(ret_spv);
        self.m.s.body.push(id);
        self.m.s.body.push(callee_id);
        self.m.s.body.extend_from_slice(&self.m.s.tmp_ids[base..]);
        self.m.s.tmp_ids.truncate(base);
        id
    }

    fn emit_fn_call_spv(
        &mut self,
        fid: FnId,
        args: IdRange,
        receiver: Option<ExprId>,
        ret_ty: TypeId,
    ) -> u32 {
        let index = self.m.index;
        let sig = &index.fns[fid.0 as usize];
        let astart = args.start as usize;
        let alen = args.len as usize;
        let base = self.m.s.tmp_ids.len();
        let mut wb_stack = [(ExprId(0), 0u32, 0u32, TypeId::VOID); 8];
        let mut wb_len = 0usize;
        let mut wb_heap: Vec<(ExprId, u32, u32, TypeId)> = Vec::new();
        let mut pi = 0usize;

        let total = usize::from(receiver.is_some()) + alen;
        for step in 0..total {
            let arg_expr = if step == 0 && receiver.is_some() {
                receiver.unwrap()
            } else {
                let ai = step - usize::from(receiver.is_some());
                self.cf.ast.call_args[astart + ai].expr
            };
            let arg_ty = self.cf.typed.expr_types[arg_expr.0 as usize];
            let (is_mut, param_ty) = if pi < sig.params.len() {
                (sig.params[pi].mode == ParamMode::Mut, sig.params[pi].ty)
            } else {
                (false, arg_ty)
            };
            pi += 1;

            if is_mut {
                let mut u = arg_expr;
                while let ExprKind::Paren(inner) = self.cf.ast.expr(u).kind {
                    u = inner;
                }
                let p_spv = self.m.ty_neolang(Some(&self.cf.typed), param_ty, false);
                if let ExprKind::Ident(sym) = self.cf.ast.expr(u).kind
                    && let Some((var_id, _, l_spv)) = self.find_local(u, sym)
                    && l_spv == p_spv
                {
                    self.m.s.tmp_ids.push(var_id);
                } else {
                    let init_v = self.emit_expr(arg_expr);
                    let init_v = self.emit_cast(init_v, arg_ty, param_ty);
                    let (tmp_var, tmp_spv) = self.alloc_local(None, None, param_ty);
                    push_inst(&mut self.m.s.body, OP_STORE, &[tmp_var, init_v]);
                    self.m.s.tmp_ids.push(tmp_var);
                    let entry = (arg_expr, tmp_var, tmp_spv, param_ty);
                    if !wb_heap.is_empty() {
                        wb_heap.push(entry);
                    } else if wb_len < wb_stack.len() {
                        wb_stack[wb_len] = entry;
                        wb_len += 1;
                    } else {
                        wb_heap.extend_from_slice(&wb_stack);
                        wb_heap.push(entry);
                    }
                }
            } else {
                let v = self.emit_expr(arg_expr);
                let v = self.emit_cast(v, arg_ty, param_ty);
                self.m.s.tmp_ids.push(v);
            }
        }

        let res = self.emit_helper_call_from_tmp(fid, base, ret_ty);
        let wbs: &[(ExprId, u32, u32, TypeId)] = if wb_heap.is_empty() {
            &wb_stack[..wb_len]
        } else {
            &wb_heap
        };
        for &(arg_expr, tmp_var, tmp_spv, param_ty) in wbs {
            let updated = self.m.alloc_id();
            push_inst(&mut self.m.s.body, OP_LOAD, &[tmp_spv, updated, tmp_var]);
            let dst_ty = self.cf.typed.expr_types[arg_expr.0 as usize];
            let wb_v = self.emit_cast(updated, param_ty, dst_ty);
            self.emit_assign(arg_expr, AssignOp::Assign, wb_v, dst_ty);
        }
        res
    }

    fn load_bindless_descriptor(&mut self, arr_var: u32, elem_ty: u32, slot: u32) -> u32 {
        // Copy slot via OpCopyObject (opcode 83) before decorating NonUniform so we never
        // illegally decorate a module-wide deduplicated OpConstant ID.
        const OP_COPY_OBJECT: u16 = 83;
        let u32_ty = self.m.ty_u32();
        let nu_slot = self.m.alloc_id();
        push_inst(&mut self.m.s.body, OP_COPY_OBJECT, &[u32_ty, nu_slot, slot]);
        self.m.decorate(nu_slot, DEC_NON_UNIFORM, &[]);
        let ptr_ty = self.m.ty_ptr(SC_UNIFORM_CONSTANT, elem_ty);
        let ptr = self.m.alloc_id();
        push_inst(
            &mut self.m.s.body,
            OP_ACCESS_CHAIN,
            &[ptr_ty, ptr, arr_var, nu_slot],
        );
        self.m.decorate(ptr, DEC_NON_UNIFORM, &[]);
        let val = self.m.alloc_id();
        push_inst(&mut self.m.s.body, OP_LOAD, &[elem_ty, val, ptr]);
        self.m.decorate(val, DEC_NON_UNIFORM, &[]);
        val
    }

    fn emit_runtime_math(&mut self, rt: RuntimeFn, base: usize, ret_ty: TypeId) -> u32 {
        if matches!(rt, RuntimeFn::MathLog10) {
            let lg2 = self.emit_glsl_ext_from_tmp(GLSL_LOG2, base, ret_ty);
            let scale = self.m.const_f32(std::f32::consts::LOG10_2);
            let ret_spv = self.m.ty_neolang(Some(&self.cf.typed), ret_ty, false);
            let id = self.m.alloc_id();
            let opc = if self.simd_info(ret_ty).is_some() {
                OP_VECTOR_TIMES_SCALAR
            } else {
                OP_F_MUL
            };
            push_inst(&mut self.m.s.body, opc, &[ret_spv, id, lg2, scale]);
            return id;
        }
        self.emit_glsl_ext_from_tmp(runtime_math_glsl_op(rt), base, ret_ty)
    }

    fn emit_glsl_ext_from_tmp(&mut self, glsl_op: u32, base: usize, ret_ty: TypeId) -> u32 {
        let ret_spv = self.m.ty_neolang(Some(&self.cf.typed), ret_ty, false);
        let id = self.m.alloc_id();
        let argc = self.m.s.tmp_ids.len() - base;
        let ext = self.m.glsl_ext;
        push_head(&mut self.m.s.body, OP_EXT_INST, 4 + argc);
        self.m.s.body.push(ret_spv);
        self.m.s.body.push(id);
        self.m.s.body.push(ext);
        self.m.s.body.push(glsl_op);
        self.m.s.body.extend_from_slice(&self.m.s.tmp_ids[base..]);
        self.m.s.tmp_ids.truncate(base);
        id
    }

    fn coerce_math_arg(&mut self, arg_expr: ExprId, target_ty: TypeId) -> u32 {
        let arg_ty = self.cf.typed.expr_types[arg_expr.0 as usize];
        let v = self.emit_expr(arg_expr);
        if let Some((lane_ty, lanes)) = self.simd_info(target_ty)
            && self.simd_info(arg_ty).is_none()
        {
            let w = self.emit_cast(v, arg_ty, lane_ty);
            let target_spv = self.m.ty_neolang(Some(&self.cf.typed), target_ty, false);
            return self.splat_scalar(w, lanes, target_spv);
        }
        self.emit_cast(v, arg_ty, target_ty)
    }

    fn emit_call(
        &mut self,
        eid: ExprId,
        args: IdRange,
        spread: Option<StructSpread>,
        ret_ty: TypeId,
    ) -> u32 {
        let astart = args.start as usize;
        let alen = args.len as usize;
        let call = self.cf.typed.call_targets[eid.0 as usize];
        match call {
            ResolvedCall::GpuIntrinsic(op) => match op {
                GpuIntrinsicOp::VertexId => {
                    let ty = self.m.ty_u32();
                    let v = self
                        .m
                        .ensure_builtin_input(BI_VERTEX_ID, BUILTIN_VERTEX_INDEX, ty);
                    let id = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[ty, id, v]);
                    id
                }
                GpuIntrinsicOp::InstanceId => {
                    let ty = self.m.ty_u32();
                    let v = self
                        .m
                        .ensure_builtin_input(BI_INSTANCE_ID, BUILTIN_INSTANCE_INDEX, ty);
                    let id = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[ty, id, v]);
                    id
                }
                GpuIntrinsicOp::BaseInstance => {
                    let ty = self.m.ty_u32();
                    let v =
                        self.m
                            .ensure_builtin_input(BI_BASE_INSTANCE, BUILTIN_BASE_INSTANCE, ty);
                    let id = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[ty, id, v]);
                    id
                }
                GpuIntrinsicOp::FragCoord => {
                    let ty = self.m.ty_vec(SC_F32, 4);
                    let v = self
                        .m
                        .ensure_builtin_input(BI_FRAG_COORD, BUILTIN_FRAG_COORD, ty);
                    let id = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[ty, id, v]);
                    id
                }
                GpuIntrinsicOp::ThreadId => {
                    let ty = self.m.ty_vec(SC_U32, 3);
                    let v =
                        self.m
                            .ensure_builtin_input(BI_THREAD_ID, BUILTIN_GLOBAL_INVOCATION_ID, ty);
                    let id = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[ty, id, v]);
                    id
                }
                GpuIntrinsicOp::GroupId => {
                    let ty = self.m.ty_vec(SC_U32, 3);
                    let v = self
                        .m
                        .ensure_builtin_input(BI_GROUP_ID, BUILTIN_WORKGROUP_ID, ty);
                    let id = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[ty, id, v]);
                    id
                }
                GpuIntrinsicOp::LocalId => {
                    let ty = self.m.ty_vec(SC_U32, 3);
                    let v =
                        self.m
                            .ensure_builtin_input(BI_LOCAL_ID, BUILTIN_LOCAL_INVOCATION_ID, ty);
                    let id = self.m.alloc_id();
                    push_inst(&mut self.m.s.body, OP_LOAD, &[ty, id, v]);
                    id
                }
                GpuIntrinsicOp::GroupBarrier => {
                    let s_wg = self.m.const_u32(SCOPE_WORKGROUP);
                    let sem = self.m.const_u32(SEM_ACQUIRE_RELEASE_WORKGROUP);
                    push_inst(&mut self.m.s.body, OP_CONTROL_BARRIER, &[s_wg, s_wg, sem]);
                    0
                }
            },
            ResolvedCall::GpuTexMethod { recv, op } => match op {
                GpuTexOp::Sample
                | GpuTexOp::Sample3d
                | GpuTexOp::Sample2dArray
                | GpuTexOp::SampleCube => {
                    let img_kind = match op {
                        GpuTexOp::Sample => 0,
                        GpuTexOp::Sample3d => 1,
                        GpuTexOp::Sample2dArray => 2,
                        GpuTexOp::SampleCube => 3,
                        _ => unreachable!(),
                    };
                    let tex_slot = self.emit_expr(recv);
                    let samp_expr = self.cf.ast.call_args[astart].expr;
                    let samp_ty = self.cf.typed.expr_types[samp_expr.0 as usize];
                    let samp_slot_raw = self.emit_expr(samp_expr);
                    let samp_slot_u32 = self.emit_cast(samp_slot_raw, samp_ty, TypeId::U32);
                    let samp_slot = if self.m.index.profile == CompileProfile::Sandbox {
                        let c12 = self.m.const_u32(12);
                        let c0 = self.m.const_u32(0);
                        let bty = self.m.ty_bool();
                        let ok = self.m.alloc_id();
                        push_inst(&mut self.m.s.body, OP_U_LT, &[bty, ok, samp_slot_u32, c12]);
                        let u32_ty = self.m.ty_u32();
                        let safe = self.m.alloc_id();
                        push_inst(
                            &mut self.m.s.body,
                            OP_SELECT,
                            &[u32_ty, safe, ok, samp_slot_u32, c0],
                        );
                        safe
                    } else {
                        samp_slot_u32
                    };
                    let coord = if op == GpuTexOp::Sample2dArray {
                        let uv = self.emit_expr(self.cf.ast.call_args[astart + 1].expr);
                        let layer_e = self.cf.ast.call_args[astart + 2].expr;
                        let layer_ty = self.cf.typed.expr_types[layer_e.0 as usize];
                        let layer_v = self.emit_expr(layer_e);
                        let layer_f = self.emit_cast(layer_v, layer_ty, TypeId::F32);
                        let f3_ty = self.m.ty_vec(SC_F32, 3);
                        let c = self.m.alloc_id();
                        push_inst(
                            &mut self.m.s.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[f3_ty, c, uv, layer_f],
                        );
                        c
                    } else {
                        self.emit_expr(self.cf.ast.call_args[astart + 1].expr)
                    };

                    let (imgs_var, img_ty, combined_ty) =
                        self.m.ensure_bindless_sampled_images(img_kind);
                    let (samps_var, samp_ty) = self.m.ensure_bindless_samplers();

                    let img_val = self.load_bindless_descriptor(imgs_var, img_ty, tex_slot);
                    let samp_val = self.load_bindless_descriptor(samps_var, samp_ty, samp_slot);

                    let sampled = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_SAMPLED_IMAGE,
                        &[combined_ty, sampled, img_val, samp_val],
                    );

                    let f4_ty = self.m.ty_vec(SC_F32, 4);
                    let res = self.m.alloc_id();
                    if matches!(self.stage, GpuStage::Fragment) {
                        push_inst(
                            &mut self.m.s.body,
                            OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                            &[f4_ty, res, sampled, coord],
                        );
                    } else {
                        let lod0 = self.m.const_f32(0.0);
                        push_inst(
                            &mut self.m.s.body,
                            OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                            &[f4_ty, res, sampled, coord, IMAGE_OP_LOD, lod0],
                        );
                    }
                    res
                }
                GpuTexOp::Read => {
                    let tex_slot = self.emit_expr(recv);
                    let coord = self.emit_expr(self.cf.ast.call_args[astart].expr);
                    let (imgs_var, img_ty) = self.m.ensure_bindless_storage_images(true, false);
                    let img_val = self.load_bindless_descriptor(imgs_var, img_ty, tex_slot);

                    let f4_ty = self.m.ty_vec(SC_F32, 4);
                    let res = self.m.alloc_id();
                    push_inst(
                        &mut self.m.s.body,
                        OP_IMAGE_READ,
                        &[f4_ty, res, img_val, coord],
                    );
                    res
                }
                GpuTexOp::Write => {
                    let tex_slot = self.emit_expr(recv);
                    let coord = self.emit_expr(self.cf.ast.call_args[astart].expr);
                    let val = self.emit_expr(self.cf.ast.call_args[astart + 1].expr);
                    let (imgs_var, img_ty) = self.m.ensure_bindless_storage_images(false, true);
                    let img_val = self.load_bindless_descriptor(imgs_var, img_ty, tex_slot);

                    push_inst(&mut self.m.s.body, OP_IMAGE_WRITE, &[img_val, coord, val]);
                    0
                }
            },
            ResolvedCall::GpuPtrMethod { recv, elem_ty, op } => {
                use crate::sema::GpuPtrOp;
                match op {
                    GpuPtrOp::AtomicAdd
                    | GpuPtrOp::AtomicSub
                    | GpuPtrOp::AtomicMin
                    | GpuPtrOp::AtomicMax
                    | GpuPtrOp::AtomicAnd
                    | GpuPtrOp::AtomicOr
                    | GpuPtrOp::AtomicXor
                    | GpuPtrOp::AtomicExchange
                    | GpuPtrOp::AtomicCas => {
                        let base_u64 = self.emit_expr(recv);
                        let off_expr = self.cf.ast.call_args[astart].expr;
                        let off = self.emit_expr(off_expr);
                        let off_ty = self.cf.typed.expr_types[off_expr.0 as usize];
                        let elem_size = self.tmeta(elem_ty).size.max(1);
                        let elem_addr = self.bda_elem_addr(base_u64, off, off_ty, elem_size);
                        let elem_spv = self.m.ty_neolang(Some(&self.cf.typed), elem_ty, false);
                        let elem_ptr = self.bda_field_ptr(elem_addr, elem_spv);
                        let scope = self.m.const_u32(SCOPE_DEVICE);
                        let sem = self.m.const_u32(SEM_NONE);
                        let res = self.m.alloc_id();
                        if op == GpuPtrOp::AtomicCas {
                            let exp_e = self.cf.ast.call_args[astart + 1].expr;
                            let des_e = self.cf.ast.call_args[astart + 2].expr;
                            let exp_ty = self.cf.typed.expr_types[exp_e.0 as usize];
                            let des_ty = self.cf.typed.expr_types[des_e.0 as usize];
                            let expected = self.emit_expr(exp_e);
                            let expected = self.emit_cast(expected, exp_ty, elem_ty);
                            let desired = self.emit_expr(des_e);
                            let desired = self.emit_cast(desired, des_ty, elem_ty);
                            push_inst(
                                &mut self.m.s.body,
                                OP_ATOMIC_COMPARE_EXCHANGE,
                                &[elem_spv, res, elem_ptr, scope, sem, sem, desired, expected],
                            );
                        } else {
                            let val_e = self.cf.ast.call_args[astart + 1].expr;
                            let val_ty = self.cf.typed.expr_types[val_e.0 as usize];
                            let val = self.emit_expr(val_e);
                            let val = self.emit_cast(val, val_ty, elem_ty);
                            let is_signed = elem_ty == TypeId::I32;
                            let spv_op = match op {
                                GpuPtrOp::AtomicAdd => OP_ATOMIC_IADD,
                                GpuPtrOp::AtomicSub => OP_ATOMIC_ISUB,
                                GpuPtrOp::AtomicMin => {
                                    if is_signed {
                                        OP_ATOMIC_SMIN
                                    } else {
                                        OP_ATOMIC_UMIN
                                    }
                                }
                                GpuPtrOp::AtomicMax => {
                                    if is_signed {
                                        OP_ATOMIC_SMAX
                                    } else {
                                        OP_ATOMIC_UMAX
                                    }
                                }
                                GpuPtrOp::AtomicAnd => OP_ATOMIC_AND,
                                GpuPtrOp::AtomicOr => OP_ATOMIC_OR,
                                GpuPtrOp::AtomicXor => OP_ATOMIC_XOR,
                                GpuPtrOp::AtomicExchange => OP_ATOMIC_EXCHANGE,
                                _ => unreachable!(),
                            };
                            push_inst(
                                &mut self.m.s.body,
                                spv_op,
                                &[elem_spv, res, elem_ptr, scope, sem, val],
                            );
                        }
                        res
                    }
                    GpuPtrOp::Add => {
                        let base_u64 = self.emit_expr(recv);
                        let off_expr = self.cf.ast.call_args[astart].expr;
                        let off = self.emit_expr(off_expr);
                        let off_ty = self.cf.typed.expr_types[off_expr.0 as usize];
                        let elem_size = self.tmeta(elem_ty).size.max(1);
                        self.bda_elem_addr(base_u64, off, off_ty, elem_size)
                    }
                    _ => self.emit_expr(recv),
                }
            }
            ResolvedCall::GpuSliceMethod { recv, op, .. } => {
                use crate::sema::GpuSliceOp;
                let s = self.emit_expr(recv);
                match op {
                    GpuSliceOp::Ptr => {
                        let u64_ty = self.m.ty_u64();
                        let id = self.m.alloc_id();
                        push_inst(&mut self.m.s.body, OP_COMPOSITE_EXTRACT, &[u64_ty, id, s, 0]);
                        id
                    }
                    GpuSliceOp::Len => {
                        let u64_ty = self.m.ty_u64();
                        let id = self.m.alloc_id();
                        push_inst(&mut self.m.s.body, OP_COMPOSITE_EXTRACT, &[u64_ty, id, s, 1]);
                        id
                    }
                    GpuSliceOp::AsRo => s,
                }
            }
            ResolvedCall::StructInit(stid) => {
                let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), stid, false);
                let base_v = if let Some(StructSpread::Base(base_expr)) = spread {
                    Some(self.emit_expr(base_expr))
                } else {
                    None
                };
                let mut has_named = false;
                for ai in 0..alen {
                    if self.cf.ast.call_args[astart + ai].name.is_some() {
                        has_named = true;
                        break;
                    }
                }
                let base = self.m.s.tmp_ids.len();
                if let TypeKind::Struct(sm) = &self.tmeta(stid).kind
                    && (!is_simd_vec(sm) || has_named || base_v.is_some() || spread.is_some())
                {
                    let nfields = sm.fields.len();
                    for (fi, f) in sm.fields.iter().enumerate() {
                        let mut arg_i = None;
                        for ai in 0..alen {
                            if self.cf.ast.call_args[astart + ai].name == Some(f.name) {
                                arg_i = Some(ai);
                                break;
                            }
                        }
                        let di = f.decl_index as usize;
                        if arg_i.is_none()
                            && di < alen
                            && self.cf.ast.call_args[astart + di].name.is_none()
                        {
                            arg_i = Some(di);
                        }
                        let v = if let Some(ai) = arg_i {
                            let ae = self.cf.ast.call_args[astart + ai].expr;
                            let aty = self.cf.typed.expr_types[ae.0 as usize];
                            let raw = self.emit_expr(ae);
                            self.emit_cast(raw, aty, f.ty)
                        } else if let Some(bv) = base_v {
                            let fspv = self.m.ty_neolang(Some(&self.cf.typed), f.ty, false);
                            let ext = self.m.alloc_id();
                            push_inst(
                                &mut self.m.s.body,
                                OP_COMPOSITE_EXTRACT,
                                &[fspv, ext, bv, fi as u32],
                            );
                            ext
                        } else if let Some(dv) = f.default_val {
                            self.emit_const_val(dv, f.ty)
                        } else {
                            let fspv = self.m.ty_neolang(Some(&self.cf.typed), f.ty, false);
                            self.m.const_null(fspv)
                        };
                        self.m.s.tmp_ids.push(v);
                    }
                    let id = self.m.alloc_id();
                    push_head(&mut self.m.s.body, OP_COMPOSITE_CONSTRUCT, 2 + nfields);
                    self.m.s.body.push(spv_ty);
                    self.m.s.body.push(id);
                    self.m.s.body.extend_from_slice(&self.m.s.tmp_ids[base..]);
                    self.m.s.tmp_ids.truncate(base);
                    id
                } else {
                    let simd = self.simd_info(stid);
                    for i in 0..alen {
                        let ae = self.cf.ast.call_args[astart + i].expr;
                        let aty = self.cf.typed.expr_types[ae.0 as usize];
                        let mut v = self.emit_expr(ae);
                        if let Some((lane_ty, _)) = simd
                            && self.simd_info(aty).is_none()
                        {
                            v = self.emit_cast(v, aty, lane_ty);
                        }
                        self.m.s.tmp_ids.push(v);
                    }
                    if alen == 1
                        && let Some((_, lanes)) = simd
                        && lanes > 1
                        && self
                            .simd_info(self.cf.typed.expr_types[self.cf.ast.call_args[astart].expr.0 as usize])
                            .is_none()
                    {
                        let s = self.m.s.tmp_ids[base];
                        self.m.s.tmp_ids.truncate(base);
                        return self.splat_scalar(s, lanes, spv_ty);
                    }
                    let id = self.m.alloc_id();
                    push_head(&mut self.m.s.body, OP_COMPOSITE_CONSTRUCT, 2 + alen);
                    self.m.s.body.push(spv_ty);
                    self.m.s.body.push(id);
                    self.m.s.body.extend_from_slice(&self.m.s.tmp_ids[base..]);
                    self.m.s.tmp_ids.truncate(base);
                    id
                }
            }
            ResolvedCall::DirectFn(fid) => self.emit_fn_call_spv(fid, args, None, ret_ty),
            ResolvedCall::UfcsFn { fid, receiver } => {
                self.emit_fn_call_spv(fid, args, Some(receiver), ret_ty)
            }
            ResolvedCall::PolyMath { op, receiver, .. } => {
                let base = self.m.s.tmp_ids.len();
                if let Some(r) = receiver {
                    let rv = self.coerce_math_arg(r, ret_ty);
                    self.m.s.tmp_ids.push(rv);
                }
                for i in 0..alen {
                    let v = self.coerce_math_arg(self.cf.ast.call_args[astart + i].expr, ret_ty);
                    self.m.s.tmp_ids.push(v);
                }
                let is_flt = self.is_float(ret_ty);
                let is_sgn = self.is_signed(ret_ty);
                let glsl_op = match op {
                    PolyMathOp::Min => {
                        if is_flt {
                            GLSL_FMIN
                        } else if is_sgn {
                            GLSL_SMIN
                        } else {
                            GLSL_UMIN
                        }
                    }
                    PolyMathOp::Max => {
                        if is_flt {
                            GLSL_FMAX
                        } else if is_sgn {
                            GLSL_SMAX
                        } else {
                            GLSL_UMAX
                        }
                    }
                    PolyMathOp::Abs => {
                        if is_flt {
                            GLSL_FABS
                        } else {
                            GLSL_SABS
                        }
                    }
                    PolyMathOp::Clamp => {
                        if is_flt {
                            GLSL_FCLAMP
                        } else if is_sgn {
                            GLSL_SCLAMP
                        } else {
                            GLSL_UCLAMP
                        }
                    }
                    PolyMathOp::Fma => 50, // GLSL.std.450 Fma
                    PolyMathOp::Lerp => GLSL_FMIX,
                    PolyMathOp::Sign => {
                        if is_flt {
                            GLSL_FSIGN
                        } else {
                            GLSL_SSIGN
                        }
                    }
                };
                self.emit_glsl_ext_from_tmp(glsl_op, base, ret_ty)
            }
            ResolvedCall::Runtime(rt) => {
                let base = self.m.s.tmp_ids.len();
                for i in 0..alen {
                    let v = self.coerce_math_arg(self.cf.ast.call_args[astart + i].expr, ret_ty);
                    self.m.s.tmp_ids.push(v);
                }
                self.emit_runtime_math(rt, base, ret_ty)
            }
            ResolvedCall::UfcsRuntime { func, receiver } => {
                let base = self.m.s.tmp_ids.len();
                let rv = self.coerce_math_arg(receiver, ret_ty);
                self.m.s.tmp_ids.push(rv);
                for i in 0..alen {
                    let v = self.coerce_math_arg(self.cf.ast.call_args[astart + i].expr, ret_ty);
                    self.m.s.tmp_ids.push(v);
                }
                self.emit_runtime_math(func, base, ret_ty)
            }
            ResolvedCall::DistinctInit(_) => {
                if alen > 0 {
                    let arg = self.cf.ast.call_args[astart].expr;
                    let arg_ty = self.cf.typed.expr_types[arg.0 as usize];
                    let v = self.emit_expr(arg);
                    self.emit_cast(v, arg_ty, ret_ty)
                } else {
                    let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), ret_ty, false);
                    self.m.const_null(spv_ty)
                }
            }
            _ => {
                let spv_ty = self.m.ty_neolang(Some(&self.cf.typed), ret_ty, false);
                if spv_ty == self.m.ty_void() {
                    0
                } else {
                    self.m.const_null(spv_ty)
                }
            }
        }
    }
}

#[inline(always)]
fn swizzle_index(b: u8) -> Option<usize> {
    match b {
        b'x' | b'r' | b's' => Some(0),
        b'y' | b'g' | b't' => Some(1),
        b'z' | b'b' | b'p' => Some(2),
        b'w' | b'a' | b'q' => Some(3),
        _ => None,
    }
}

#[inline(always)]
fn runtime_math_glsl_op(rt: RuntimeFn) -> u32 {
    match rt {
        RuntimeFn::MathSin | RuntimeFn::MathSinf => GLSL_SIN,
        RuntimeFn::MathCos | RuntimeFn::MathCosf => GLSL_COS,
        RuntimeFn::MathTan | RuntimeFn::MathTanf => GLSL_TAN,
        RuntimeFn::MathAsin | RuntimeFn::MathAsinf => GLSL_ASIN,
        RuntimeFn::MathAcos | RuntimeFn::MathAcosf => GLSL_ACOS,
        RuntimeFn::MathAtan | RuntimeFn::MathAtanf => GLSL_ATAN,
        RuntimeFn::MathAtan2 | RuntimeFn::MathAtan2f => GLSL_ATAN2,
        RuntimeFn::MathSqrt => GLSL_SQRT,
        RuntimeFn::MathPow | RuntimeFn::MathPowf => GLSL_POW,
        RuntimeFn::MathFloor => GLSL_FLOOR,
        RuntimeFn::MathCeil => GLSL_CEIL,
        RuntimeFn::MathRound => GLSL_ROUND,
        RuntimeFn::MathTrunc => GLSL_TRUNC,
        RuntimeFn::MathExp | RuntimeFn::MathExpf => GLSL_EXP,
        RuntimeFn::MathLog | RuntimeFn::MathLogf => GLSL_LOG,
        _ => GLSL_SIN,
    }
}

// -- Top-level entry point compilation ---------------------------------------------------

#[cfg_attr(target_vendor = "apple", allow(dead_code))]
pub(crate) fn emit_entry_spirv(
    index: &ProgramIndex,
    checked: &CheckedGpuTable,
    entry_fid: FnId,
    stage: GpuStage,
    usage: &ShaderUsage,
    scratch: &mut SpvScratch,
) -> Vec<u8> {
    let mut m = SpvModule::new(index, scratch);

    for &hfid in &usage.helpers {
        if hfid != entry_fid {
            let id = m.alloc_id();
            m.s.helper_fids.push(hfid);
            m.s.helper_ids.push(id);
        }
    }

    for &hfid in &usage.helpers {
        if hfid == entry_fid {
            continue;
        }
        if let Some(cf) = checked.get(hfid) {
            emit_helper_spv(&mut m, cf, stage);
        }
    }

    let entry_fn_id = m.alloc_id();
    let entry_name = index.interner.resolve(index.fns[entry_fid.0 as usize].name);
    if let Some(cf) = checked.get(entry_fid) {
        emit_entry_fn_spv(&mut m, cf, stage, entry_fn_id);
    }

    m.finish(stage, entry_fn_id, entry_name)
}

fn emit_helper_spv<'a>(m: &mut SpvModule<'a, '_>, cf: &'a CheckedGpuFn, stage: GpuStage) {
    m.s.clear_fn();
    m.s.local_slots
        .resize(cf.typed.locals.len(), (0, TypeId::VOID, 0));
    let sig = &m.index.fns[cf.fid.0 as usize];
    let ret_ty = m.ty_neolang(Some(&cf.typed), sig.ret_ty, false);
    let nparams = sig.params.len();
    let pty_base = m.s.tmp_ids.len();
    for p in &sig.params {
        let val_spv = m.ty_neolang(Some(&cf.typed), p.ty, false);
        let pspv = if p.mode == ParamMode::Mut {
            m.ty_ptr(SC_FUNCTION, val_spv)
        } else {
            val_spv
        };
        m.s.tmp_ids.push(pspv);
    }
    let fn_ty = {
        // Slice temporarily via stack copy for up to 16 params, or direct slice.
        let mut pbuf = [0u32; 16];
        if nparams <= 16 {
            pbuf[..nparams].copy_from_slice(&m.s.tmp_ids[pty_base..pty_base + nparams]);
            m.ty_fn(ret_ty, &pbuf[..nparams])
        } else {
            let v = m.s.tmp_ids[pty_base..pty_base + nparams].to_vec();
            m.ty_fn(ret_ty, &v)
        }
    };
    let fn_id = m.find_helper(cf.fid);

    let pid_base = m.s.tmp_ids.len();
    for _ in 0..nparams {
        let pid = m.alloc_id();
        m.s.tmp_ids.push(pid);
    }

    let entry_label = m.alloc_id();
    let mut fe = FnEmitter {
        m,
        cf,
        stage,
        is_entry: false,
        stage_out: StageOut::None,
        terminated: false,
    };

    for (i, p) in sig.params.iter().enumerate() {
        let pid = fe.m.s.tmp_ids[pid_base + i];
        if p.mode == ParamMode::Mut {
            let val_spv = fe.m.ty_neolang(Some(&cf.typed), p.ty, false);
            if i >= fe.m.s.local_slots.len() {
                fe.m.s.local_slots.resize(i + 1, (0, TypeId::VOID, 0));
            }
            fe.m.s.local_slots[i] = (pid, p.ty, val_spv);
            fe.m.s.local_syms.push(p.name);
            fe.m.s.local_sym_info.push((pid, p.ty, val_spv));
        } else {
            let (var_id, _) = fe.alloc_local(Some(LocalId(i as u32)), Some(p.name), p.ty);
            push_inst(&mut fe.m.s.body, OP_STORE, &[var_id, pid]);
        }
    }

    fe.emit_stmts(cf.body_stmts);
    if !fe.terminated {
        if ret_ty == fe.m.ty_void() {
            push_inst(&mut fe.m.s.body, OP_RETURN, &[]);
        } else {
            let zero = fe.m.const_null(ret_ty);
            push_inst(&mut fe.m.s.body, OP_RETURN_VALUE, &[zero]);
        }
    }

    push_inst(&mut m.s.functions, OP_FUNCTION, &[ret_ty, fn_id, 0, fn_ty]);
    for i in 0..nparams {
        let pty = m.s.tmp_ids[pty_base + i];
        let pid = m.s.tmp_ids[pid_base + i];
        push_inst(&mut m.s.functions, OP_FUNCTION_PARAMETER, &[pty, pid]);
    }
    m.s.tmp_ids.truncate(pty_base);
    push_inst(&mut m.s.functions, OP_LABEL, &[entry_label]);
    m.s.functions.extend_from_slice(&m.s.var_decls);
    m.s.functions.extend_from_slice(&m.s.body);
    push_inst(&mut m.s.functions, OP_FUNCTION_END, &[]);
}

fn emit_entry_fn_spv<'a>(
    m: &mut SpvModule<'a, '_>,
    cf: &'a CheckedGpuFn,
    stage: GpuStage,
    entry_fn_id: u32,
) {
    m.s.clear_fn();
    m.s.local_slots
        .resize(cf.typed.locals.len(), (0, TypeId::VOID, 0));
    m.s.stage_out_fields.clear();
    let sig = &m.index.fns[cf.fid.0 as usize];
    let void_ty = m.ty_void();
    let fn_ty = m.ty_fn(void_ty, &[]);

    let stage_out = match stage {
        GpuStage::Vertex => {
            let ret_u = m.unwrap_distinct(Some(&cf.typed), sig.ret_ty);
            if let TypeKind::Struct(ref sm) = cf.typed.type_meta(m.index, ret_u).kind {
                if is_simd_vec(sm) {
                    let f4 = m.ty_vec(SC_F32, 4);
                    let ptr_ty = m.ty_ptr(SC_OUTPUT, f4);
                    let pv = m.alloc_id();
                    push_inst(&mut m.s.globals, OP_VARIABLE, &[ptr_ty, pv, SC_OUTPUT]);
                    m.decorate(pv, DEC_BUILTIN, &[BUILTIN_POSITION]);
                    m.add_interface(pv);
                    StageOut::VertexPosOnly(pv)
                } else {
                    let mut pos_var = 0u32;
                    let mut loc = 0u32;
                    for (idx, f) in sm.fields.iter().enumerate() {
                        let fname = m.index.interner.resolve(f.name);
                        if pos_var == 0 && (fname == "pos" || fname == "position") {
                            let f4 = m.ty_vec(SC_F32, 4);
                            let ptr_ty = m.ty_ptr(SC_OUTPUT, f4);
                            let pv = m.alloc_id();
                            push_inst(&mut m.s.globals, OP_VARIABLE, &[ptr_ty, pv, SC_OUTPUT]);
                            m.decorate(pv, DEC_BUILTIN, &[BUILTIN_POSITION]);
                            m.add_interface(pv);
                            pos_var = pv;
                        } else {
                            let fspv = m.ty_neolang(Some(&cf.typed), f.ty, false);
                            let ptr_ty = m.ty_ptr(SC_OUTPUT, fspv);
                            let ov = m.alloc_id();
                            push_inst(&mut m.s.globals, OP_VARIABLE, &[ptr_ty, ov, SC_OUTPUT]);
                            m.decorate(ov, DEC_LOCATION, &[loc]);
                            if is_stage_io_int(m.index, Some(&cf.typed), f.ty) {
                                m.decorate(ov, DEC_FLAT, &[]);
                            }
                            m.add_interface(ov);
                            m.s.stage_out_fields.push((idx, ov));
                            loc += 1;
                        }
                    }
                    StageOut::VertexStruct { pos_var }
                }
            } else {
                StageOut::None
            }
        }
        GpuStage::Fragment => {
            let f4 = m.ty_vec(SC_F32, 4);
            let ptr_ty = m.ty_ptr(SC_OUTPUT, f4);
            let cv = m.alloc_id();
            push_inst(&mut m.s.globals, OP_VARIABLE, &[ptr_ty, cv, SC_OUTPUT]);
            m.decorate(cv, DEC_LOCATION, &[0]);
            m.add_interface(cv);
            StageOut::FragmentColor(cv)
        }
        _ => StageOut::None,
    };

    let entry_label = m.alloc_id();
    let mut fe = FnEmitter {
        m,
        cf,
        stage,
        is_entry: true,
        stage_out,
        terminated: false,
    };

    let index = fe.m.index;
    for (i, p) in sig.params.iter().enumerate() {
        let lid = Some(LocalId(i as u32));
        let pu = fe.m.unwrap_distinct(Some(&cf.typed), p.ty);
        match &cf.typed.type_meta(index, pu).kind {
            TypeKind::GpuPtr { .. } => {
                let push_var = fe.m.ensure_push_root();
                let u64_ty = fe.m.ty_u64();
                let ptr_u64 = fe.m.ty_ptr(SC_PUSH_CONSTANT, u64_ty);
                let c0 = fe.m.const_u32(0);
                let field_ptr = fe.m.alloc_id();
                push_inst(
                    &mut fe.m.s.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_u64, field_ptr, push_var, c0],
                );
                let root_u64 = fe.m.alloc_id();
                push_inst(&mut fe.m.s.body, OP_LOAD, &[u64_ty, root_u64, field_ptr]);
                let (lvar, _) = fe.alloc_local(lid, Some(p.name), p.ty);
                push_inst(&mut fe.m.s.body, OP_STORE, &[lvar, root_u64]);
            }
            TypeKind::Struct(sm)
                if matches!(stage, GpuStage::Fragment) && i == 0 && !is_simd_vec(sm) =>
            {
                let base = fe.m.s.tmp_ids.len();
                let mut loc = 0u32;
                let mut saw_pos = false;
                for f in &sm.fields {
                    let fname = index.interner.resolve(f.name);
                    if !saw_pos && (fname == "pos" || fname == "position") {
                        saw_pos = true;
                        let f4 = fe.m.ty_vec(SC_F32, 4);
                        let fc_var =
                            fe.m.ensure_builtin_input(BI_FRAG_COORD, BUILTIN_FRAG_COORD, f4);
                        let v = fe.m.alloc_id();
                        push_inst(&mut fe.m.s.body, OP_LOAD, &[f4, v, fc_var]);
                        fe.m.s.tmp_ids.push(v);
                    } else {
                        let fspv = fe.m.ty_neolang(Some(&cf.typed), f.ty, false);
                        let ptr_ty = fe.m.ty_ptr(SC_INPUT, fspv);
                        let iv = fe.m.alloc_id();
                        push_inst(&mut fe.m.s.globals, OP_VARIABLE, &[ptr_ty, iv, SC_INPUT]);
                        fe.m.decorate(iv, DEC_LOCATION, &[loc]);
                        if is_stage_io_int(index, Some(&cf.typed), f.ty) {
                            fe.m.decorate(iv, DEC_FLAT, &[]);
                        }
                        fe.m.add_interface(iv);
                        let loaded = fe.m.alloc_id();
                        push_inst(&mut fe.m.s.body, OP_LOAD, &[fspv, loaded, iv]);
                        fe.m.s.tmp_ids.push(loaded);
                        loc += 1;
                    }
                }
                let struct_spv = fe.m.ty_neolang(Some(&cf.typed), p.ty, false);
                let constructed = fe.m.alloc_id();
                push_head(&mut fe.m.s.body, OP_COMPOSITE_CONSTRUCT, 2 + sm.fields.len());
                fe.m.s.body.push(struct_spv);
                fe.m.s.body.push(constructed);
                fe.m.s.body.extend_from_slice(&fe.m.s.tmp_ids[base..]);
                fe.m.s.tmp_ids.truncate(base);
                let (lvar, _) = fe.alloc_local(lid, Some(p.name), p.ty);
                push_inst(&mut fe.m.s.body, OP_STORE, &[lvar, constructed]);
            }
            _ => {
                let (lvar, spv_ty) = fe.alloc_local(lid, Some(p.name), p.ty);
                let zero = fe.m.const_null(spv_ty);
                push_inst(&mut fe.m.s.body, OP_STORE, &[lvar, zero]);
            }
        }
    }

    fe.emit_stmts(cf.body_stmts);
    if !fe.terminated {
        push_inst(&mut fe.m.s.body, OP_RETURN, &[]);
    }

    push_inst(
        &mut m.s.functions,
        OP_FUNCTION,
        &[void_ty, entry_fn_id, 0, fn_ty],
    );
    push_inst(&mut m.s.functions, OP_LABEL, &[entry_label]);
    m.s.functions.extend_from_slice(&m.s.var_decls);
    m.s.functions.extend_from_slice(&m.s.body);
    push_inst(&mut m.s.functions, OP_FUNCTION_END, &[]);
}
