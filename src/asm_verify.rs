//! Structured-assembly intrinsic catalog and Level 1 eBPF-style compile-time
//! memory-safety verifier (`verify_asm_body`).
//!
//! Runs cross-platform on every `asm <target>.<name>` function regardless of host
//! architecture, proving in microseconds that every cursor load/store is statically
//! in bounds, respects mutability, and that cursor loops make strict forward progress.

use crate::ast::{
    AsmTarget, AstArena, BinOp, ExprId, ExprKind, IdRange, PatKind, StmtId, StmtKind,
    StructSpread, UnOp,
};
use crate::ir::{ICmpCond, IrType, V128Lane, V256Lane};
use crate::sema::{
    ConstVal, FnSig, LocalId, ProgramIndex, ResolvedCall, ResolvedField, TypeId, TypeKind,
    TypedBody,
};
use crate::span::{DiagBag, Diagnostic, Span, SymInterner};

/// Operand / return type descriptor shared between `sema` type-checking and LSP docs/completions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmTy {
    Void,
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    Cursor,
    U8x16,
    U16x8,
    U32x4,
    U64x2,
    F32x4,
    F64x2,
    U8x32,
    U16x16,
    U32x8,
    U64x4,
    F32x8,
    F64x4,
    /// Polymorphic 128-bit vector type (binds to first `SameV128` argument's concrete `V128` type).
    SameV128,
    /// Any 128-bit vector type (independent of `SameV128`, e.g. bitcasts or `bsl` mask).
    AnyV128,
    /// Polymorphic 256-bit vector type (binds to first `SameV256` argument's concrete `V256` type).
    SameV256,
    /// Any 256-bit vector type (independent of `SameV256`, e.g. bitcasts or `vptest`).
    AnyV256,
    /// Tuple of `count` (`2 | 3 | 4`) identical `V128` vectors for `ld2`/`ld3`/`ld4`.
    TupleV128(V128Lane, u8),
}

impl AsmTy {
    #[inline]
    pub const fn to_type_id(self) -> TypeId {
        match self {
            Self::Void => TypeId::VOID,
            Self::Bool => TypeId::BOOL,
            Self::U8 => TypeId::U8,
            Self::I8 => TypeId::I8,
            Self::U16 => TypeId::U16,
            Self::I16 => TypeId::I16,
            Self::U32 => TypeId::U32,
            Self::I32 => TypeId::I32,
            Self::U64 => TypeId::U64,
            Self::I64 => TypeId::I64,
            Self::F32 => TypeId::F32,
            Self::F64 => TypeId::F64,
            Self::Cursor
            | Self::SameV128
            | Self::AnyV128
            | Self::SameV256
            | Self::AnyV256
            | Self::TupleV128(_, _) => TypeId::ERROR,
            Self::U8x16 => TypeId::ASM_U8X16,
            Self::U16x8 => TypeId::ASM_U16X8,
            Self::U32x4 => TypeId::ASM_U32X4,
            Self::U64x2 => TypeId::ASM_U64X2,
            Self::F32x4 => TypeId::ASM_F32X4,
            Self::F64x2 => TypeId::ASM_F64X2,
            Self::U8x32 => TypeId::ASM_U8X32,
            Self::U16x16 => TypeId::ASM_U16X16,
            Self::U32x8 => TypeId::ASM_U32X8,
            Self::U64x4 => TypeId::ASM_U64X4,
            Self::F32x8 => TypeId::ASM_F32X8,
            Self::F64x4 => TypeId::ASM_F64X4,
        }
    }

    #[inline]
    pub const fn from_ir_vec(ir: IrType) -> Option<Self> {
        match ir {
            IrType::V128(V128Lane::I8x16) => Some(Self::U8x16),
            IrType::V128(V128Lane::I16x8) => Some(Self::U16x8),
            IrType::V128(V128Lane::I32x4) => Some(Self::U32x4),
            IrType::V128(V128Lane::I64x2) => Some(Self::U64x2),
            IrType::V128(V128Lane::F32x4) => Some(Self::F32x4),
            IrType::V128(V128Lane::F64x2) => Some(Self::F64x2),
            IrType::V256(V256Lane::I8x32) => Some(Self::U8x32),
            IrType::V256(V256Lane::I16x16) => Some(Self::U16x16),
            IrType::V256(V256Lane::I32x8) => Some(Self::U32x8),
            IrType::V256(V256Lane::I64x4) => Some(Self::U64x4),
            IrType::V256(V256Lane::F32x8) => Some(Self::F32x8),
            IrType::V256(V256Lane::F64x4) => Some(Self::F64x4),
            _ => None,
        }
    }

    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Void => "void",
            Self::Bool => "bool",
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::U64 => "u64",
            Self::I64 => "i64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Cursor => "Cursor[T]",
            Self::U8x16 => "u8x16",
            Self::U16x8 => "u16x8",
            Self::U32x4 => "u32x4",
            Self::U64x2 => "u64x2",
            Self::F32x4 => "f32x4",
            Self::F64x2 => "f64x2",
            Self::U8x32 => "u8x32",
            Self::U16x16 => "u16x16",
            Self::U32x8 => "u32x8",
            Self::U64x4 => "u64x4",
            Self::F32x8 => "f32x8",
            Self::F64x4 => "f64x4",
            Self::SameV128 | Self::AnyV128 => "v128",
            Self::SameV256 | Self::AnyV256 => "v256",
            Self::TupleV128(V128Lane::I8x16, 2) => "(u8x16, u8x16)",
            Self::TupleV128(V128Lane::I8x16, 3) => "(u8x16, u8x16, u8x16)",
            Self::TupleV128(V128Lane::I8x16, 4) => "(u8x16, u8x16, u8x16, u8x16)",
            Self::TupleV128(V128Lane::I16x8, 2) => "(u16x8, u16x8)",
            Self::TupleV128(V128Lane::I16x8, 3) => "(u16x8, u16x8, u16x8)",
            Self::TupleV128(V128Lane::I16x8, 4) => "(u16x8, u16x8, u16x8, u16x8)",
            Self::TupleV128(V128Lane::I32x4, 2) => "(u32x4, u32x4)",
            Self::TupleV128(V128Lane::I32x4, 3) => "(u32x4, u32x4, u32x4)",
            Self::TupleV128(V128Lane::I32x4, 4) => "(u32x4, u32x4, u32x4, u32x4)",
            Self::TupleV128(V128Lane::F32x4, 2) => "(f32x4, f32x4)",
            Self::TupleV128(V128Lane::F32x4, 3) => "(f32x4, f32x4, f32x4)",
            Self::TupleV128(V128Lane::F32x4, 4) => "(f32x4, f32x4, f32x4, f32x4)",
            Self::TupleV128(V128Lane::I64x2, 2) => "(u64x2, u64x2)",
            Self::TupleV128(V128Lane::I64x2, 3) => "(u64x2, u64x2, u64x2)",
            Self::TupleV128(V128Lane::I64x2, 4) => "(u64x2, u64x2, u64x2, u64x2)",
            Self::TupleV128(V128Lane::F64x2, 2) => "(f64x2, f64x2)",
            Self::TupleV128(V128Lane::F64x2, 3) => "(f64x2, f64x2, f64x2)",
            Self::TupleV128(V128Lane::F64x2, 4) => "(f64x2, f64x2, f64x2, f64x2)",
            Self::TupleV128(_, _) => "(v128, ...)",
        }
    }

    #[inline]
    pub const fn is_v128(self) -> bool {
        matches!(
            self,
            Self::U8x16 | Self::U16x8 | Self::U32x4 | Self::U64x2 | Self::F32x4 | Self::F64x2
        )
    }

    #[inline]
    pub const fn is_v256(self) -> bool {
        matches!(
            self,
            Self::U8x32 | Self::U16x16 | Self::U32x8 | Self::U64x4 | Self::F32x8 | Self::F64x4
        )
    }

    #[inline]
    pub const fn is_vec(self) -> bool {
        self.is_v128() || self.is_v256()
    }
}

/// IR lowering strategy for an assembly intrinsic (drives `lower_asm_intrinsic` with zero per-op boilerplate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmLower {
    /// Generic target-specific op lowered to `Op::AsmOp`.
    AsmOp,
    /// Non-faulting prefetch hint (`cur`, `byte_off`) lowered to `Op::AsmOp([ptr, ConstInt(off)])`.
    Prefetch,
    StoreFence,
    BitCast,
    Load,
    Store,
    FAbs,
    FSqrt,
    FFma,
    FMax,
    FMin,
    Select,
    SelectFloat,
    Clz,
    Ctz,
    Popcnt,
    VLoad,
    VStore,
    VStreamStore,
    VStnp,
    Arm64LdN { count: u8, non_temporal: bool },
    Arm64StN(u8),
    VSplat,
    VConstF32x4,
    VConstF64x2,
    VExtractLane,
    VInsertLane,
    VMoveMask,
    VPermuteU8,
    VAdd,
    VSub,
    VMul,
    VDiv,
    VUAddSat,
    VSAddSat,
    VUSubSat,
    VSSubSat,
    VNeg,
    VAbs,
    VSqrt,
    VNot,
    VAnd,
    VOr,
    VXor,
    VShlImm,
    VLShrImm,
    VAShrImm,
    VShl,
    VLShr,
    VAShr,
    VCmp(ICmpCond),
    VMin { unsigned: bool },
    VMax { unsigned: bool },
    VCast { signed: bool },
    VSelect,
    VFma,
}

/// Register-allocation constraint for an `Op::AsmOp` or structured-assembly intrinsic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmRegConstraint {
    /// Standard 3-address non-destructive op (`dst` may freely alias any source).
    Normal,
    /// Destructive accumulator / insert op: `dst` prefers `arg[0]` and early-clobbers `arg[1..]`.
    TiedArg0,
    /// Multi-register consecutive vector group (`ld2`/`ld3`/`ld4`, `st2`/`st3`/`st4`).
    Consecutive(u8),
}

/// Unified metadata for a 1-to-1 structured-assembly intrinsic.
#[derive(Clone, Copy, Debug)]
pub struct AsmIntrinsicMeta {
    pub op: AsmIntrinsic,
    pub ns: &'static str,
    pub name: &'static str,
    pub params: &'static [(&'static str, AsmTy)],
    pub ret: AsmTy,
    pub hw_insn: &'static str,
    pub doc: &'static str,
    pub mem: Option<(u32, bool)>,
    pub reg_constraint: AsmRegConstraint,
    pub imm_arg: Option<(u8, i64, i64)>,
    pub has_side_effect: bool,
    pub privileged: bool,
    pub lower: AsmLower,
}

impl AsmIntrinsicMeta {
    pub const fn new(
        op: AsmIntrinsic,
        ns: &'static str,
        name: &'static str,
        ret: AsmTy,
        params: &'static [(&'static str, AsmTy)],
        hw_insn: &'static str,
        doc: &'static str,
    ) -> Self {
        Self {
            op,
            ns,
            name,
            params,
            ret,
            hw_insn,
            doc,
            mem: None,
            reg_constraint: AsmRegConstraint::Normal,
            imm_arg: None,
            has_side_effect: false,
            privileged: false,
            lower: AsmLower::AsmOp,
        }
    }

    pub const fn lower(mut self, lower: AsmLower) -> Self {
        self.lower = lower;
        self
    }

    pub const fn mem_read(mut self, bytes: u32) -> Self {
        self.mem = Some((bytes, false));
        self
    }

    pub const fn mem_write(mut self, bytes: u32) -> Self {
        self.mem = Some((bytes, true));
        self
    }

    pub const fn tied_arg0(mut self) -> Self {
        self.reg_constraint = AsmRegConstraint::TiedArg0;
        self
    }

    pub const fn consecutive(mut self, count: u8) -> Self {
        self.reg_constraint = AsmRegConstraint::Consecutive(count);
        self
    }

    pub const fn imm(mut self, param_idx: u8, min: i64, max: i64) -> Self {
        self.imm_arg = Some((param_idx, min, max));
        self
    }

    pub const fn side_effect(mut self) -> Self {
        self.has_side_effect = true;
        self
    }

    pub const fn privileged(mut self) -> Self {
        self.has_side_effect = true;
        self.privileged = true;
        self
    }

    pub fn isa_label(&self) -> &'static str {
        match self.ns {
            "arm64" => "AArch64 Scalar",
            "neon" => "AArch64 NEON",
            "x64" => "x86-64 Scalar",
            "sse" => "x86-64 SSE4.2",
            "avx2" => "x86-64 AVX2",
            _ => "Assembly",
        }
    }

    pub fn format_params(&self, skip_first: bool) -> String {
        let slice = if skip_first && !self.params.is_empty() {
            &self.params[1..]
        } else {
            self.params
        };
        let mut out = String::new();
        for (i, &(pname, pty)) in slice.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(pname);
            out.push_str(": ");
            out.push_str(pty.display_name());
        }
        out
    }

    pub fn format_detail(&self, skip_first: bool) -> String {
        let params = self.format_params(skip_first);
        if self.ret == AsmTy::Void {
            format!("fn({params})")
        } else {
            format!("fn({params}) -> {}", self.ret.display_name())
        }
    }

    pub fn format_sig(&self, is_ufcs: bool) -> String {
        if is_ufcs && let Some(&(_, recv_ty)) = self.params.first() {
            let params = self.format_params(true);
            let self_params = if params.is_empty() {
                "self".to_string()
            } else {
                format!("self, {params}")
            };
            if self.ret == AsmTy::Void {
                format!("fn {}.{name}({self_params})", recv_ty.display_name(), name = self.name)
            } else {
                format!(
                    "fn {}.{name}({self_params}) -> {}",
                    recv_ty.display_name(),
                    self.ret.display_name(),
                    name = self.name
                )
            }
        } else {
            let params = self.format_params(false);
            if self.ret == AsmTy::Void {
                format!("fn {}.{}({params})", self.ns, self.name)
            } else {
                format!(
                    "fn {}.{}({params}) -> {}",
                    self.ns,
                    self.name,
                    self.ret.display_name()
                )
            }
        }
    }

    pub fn format_markdown(&self, is_ufcs: bool) -> String {
        let mut md = format!(
            "```neolang\n{}\n```\n{}\n\n`{}`",
            self.format_sig(is_ufcs),
            self.doc,
            self.hw_insn,
        );
        if let Some((bytes, is_store)) = self.op.mem_access() {
            if is_store {
                md.push_str(&format!(" · {bytes}B write (`mut Cursor`)"));
            } else {
                md.push_str(&format!(" · {bytes}B read"));
            }
        }
        md
    }
}

/// Returns `(title, description)` for an assembly intrinsic namespace (`arm64`, `neon`, `x64`, `sse`, `avx2`).
pub const fn asm_namespace_doc(ns: &str) -> Option<(&'static str, &'static str)> {
    match ns.as_bytes() {
        b"arm64" => Some((
            "namespace arm64",
            "AArch64 scalar hardware intrinsics and `asm arm64.<name>` kernel specializations (available inside `asm arm64.*`).",
        )),
        b"neon" => Some((
            "namespace neon",
            "AArch64 NEON 128-bit SIMD hardware intrinsics (`u8x16`, `u16x8`, `u32x4`, `u64x2`, `f32x4`, `f64x2`; available inside `asm arm64.*`).",
        )),
        b"x64" => Some((
            "namespace x64",
            "x86-64 scalar hardware intrinsics and `asm x64.<name>` kernel specializations (available inside `asm x64.*` and `asm avx2.*`).",
        )),
        b"sse" => Some((
            "namespace sse",
            "x86-64 SSE4.2 128-bit SIMD hardware intrinsics (`u8x16`, `u32x4`, `f32x4`; available inside `asm x64.*` and `asm avx2.*`).",
        )),
        b"avx2" => Some((
            "namespace avx2",
            "x86-64 AVX2 256-bit SIMD hardware intrinsics and `asm avx2.<name>` kernel specializations (`u8x32`, `u32x8`, `f32x8`; available inside `asm avx2.*`).",
        )),
        _ => None,
    }
}

/// Returns the valid ISA intrinsic namespaces for an `asm <target>.<name>` body.
pub const fn asm_target_namespaces(target: AsmTarget) -> &'static [&'static str] {
    match target {
        AsmTarget::Arm64 => &["arm64", "neon"],
        AsmTarget::X64 => &["x64", "sse"],
        AsmTarget::Avx2 => &["x64", "sse", "avx2"],
    }
}

/// 1-to-1 target-scoped hardware instructions callable inside `asm <target>.<name>`.
/// Variant discriminants index directly into `ASM_INTRINSICS`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AsmIntrinsic {
    // --- AArch64 Scalar (`arm64.*`) ---
    Arm64LdrU8,
    Arm64LdrU16,
    Arm64LdrU32,
    Arm64LdrF32,
    Arm64LdrU64,
    Arm64LdrF64,
    Arm64StrU8,
    Arm64StrU16,
    Arm64StrU32,
    Arm64StrF32,
    Arm64StrU64,
    Arm64StrF64,
    Arm64PrfmPldl1Keep,
    Arm64PrfmPldl1Strm,
    Arm64FabsF32,
    Arm64FabsF64,
    Arm64FsqrtF32,
    Arm64FsqrtF64,
    Arm64FmaddF32,
    Arm64FmaddF64,
    Arm64FmaxnmF32,
    Arm64FmaxnmF64,
    Arm64FminnmF32,
    Arm64FminnmF64,
    Arm64CselU32,
    Arm64CselI32,
    Arm64CselF32,
    Arm64CselU64,
    Arm64CselI64,
    Arm64CselF64,
    Arm64ClzU32,
    Arm64ClzU64,
    Arm64RbitU32,
    Arm64RbitU64,
    Arm64RevU32,
    Arm64RevU64,

    // --- AArch64 NEON (`neon.*`) ---
    // Zero-cost bitcasts
    NeonAsU8x16,
    NeonAsU16x8,
    NeonAsU32x4,
    NeonAsU64x2,
    NeonAsF32x4,
    NeonAsF64x2,
    // Memory: ld1 / st1 / ldnp / stnp / ld2..4 / st2..4
    NeonLd1U8,
    NeonLd1U16,
    NeonLd1U32,
    NeonLd1U64,
    NeonLd1F32,
    NeonLd1F64,
    NeonSt1U8,
    NeonSt1U16,
    NeonSt1U32,
    NeonSt1U64,
    NeonSt1F32,
    NeonSt1F64,
    NeonLdnpU8,
    NeonLdnpU16,
    NeonLdnpU32,
    NeonLdnpU64,
    NeonLdnpF32,
    NeonLdnpF64,
    NeonStnp,
    NeonStnpU32,
    NeonLd2U8,
    NeonLd2U16,
    NeonLd2U32,
    NeonLd2F32,
    NeonSt2U8,
    NeonSt2U16,
    NeonSt2U32,
    NeonSt2F32,
    NeonLd3U8,
    NeonLd3U16,
    NeonLd3U32,
    NeonLd3F32,
    NeonSt3U8,
    NeonSt3U16,
    NeonSt3U32,
    NeonSt3F32,
    NeonLd4U8,
    NeonLd4U16,
    NeonLd4U32,
    NeonLd4F32,
    NeonSt4U8,
    NeonSt4U16,
    NeonSt4U32,
    NeonSt4F32,
    // Create / Extract / Insert
    NeonDupU8,
    NeonDupU16,
    NeonDupU32,
    NeonDupU64,
    NeonDupF32,
    NeonDupF64,
    NeonConstF32x4,
    NeonConstF64x2,
    NeonLaneU8,
    NeonLaneU16,
    NeonLaneU32,
    NeonLaneU64,
    NeonLaneF32,
    NeonLaneF64,
    NeonSetLaneU8,
    NeonSetLaneU16,
    NeonSetLaneU32,
    NeonSetLaneU64,
    NeonSetLaneF32,
    NeonSetLaneF64,
    // Integer arithmetic (wrapping, mla/mls, saturating, abs/neg)
    NeonAddU8,
    NeonAddU16,
    NeonAddU32,
    NeonAddU64,
    NeonSubU8,
    NeonSubU16,
    NeonSubU32,
    NeonSubU64,
    NeonMulU8,
    NeonMulU16,
    NeonMulU32,
    NeonMlaU8,
    NeonMlaU16,
    NeonMlaU32,
    NeonMlsU8,
    NeonMlsU16,
    NeonMlsU32,
    NeonNegI8,
    NeonNegI16,
    NeonNegI32,
    NeonNegI64,
    NeonAbsI8,
    NeonAbsI16,
    NeonAbsI32,
    NeonAbsI64,
    NeonUqaddU8,
    NeonUqaddU16,
    NeonUqaddU32,
    NeonUqaddU64,
    NeonSqaddI8,
    NeonSqaddI16,
    NeonSqaddI32,
    NeonSqaddI64,
    NeonUqsubU8,
    NeonUqsubU16,
    NeonUqsubU32,
    NeonUqsubU64,
    NeonSqsubI8,
    NeonSqsubI16,
    NeonSqsubI32,
    NeonSqsubI64,
    // Widening & narrowing
    NeonUmullLoU8,
    NeonUmullHiU8,
    NeonUmullLoU16,
    NeonUmullHiU16,
    NeonUmullLoU32,
    NeonUmullHiU32,
    NeonSmullLoI8,
    NeonSmullHiI8,
    NeonSmullLoI16,
    NeonSmullHiI16,
    NeonSmullLoI32,
    NeonSmullHiI32,
    NeonUmlalLoU8,
    NeonUmlalHiU8,
    NeonUmlalLoU16,
    NeonUmlalHiU16,
    NeonUmlalLoU32,
    NeonUmlalHiU32,
    NeonSmlalLoI8,
    NeonSmlalHiI8,
    NeonSmlalLoI16,
    NeonSmlalHiI16,
    NeonSmlalLoI32,
    NeonSmlalHiI32,
    NeonUaddlLoU8,
    NeonUaddlHiU8,
    NeonUaddlLoU16,
    NeonUaddlHiU16,
    NeonUaddlLoU32,
    NeonUaddlHiU32,
    NeonXtnLoU16,
    NeonXtnHiU16,
    NeonXtnLoU32,
    NeonXtnHiU32,
    NeonXtnLoU64,
    NeonXtnHiU64,
    NeonUqxtnLoU16,
    NeonUqxtnHiU16,
    NeonUqxtnLoU32,
    NeonUqxtnHiU32,
    NeonUqxtnLoU64,
    NeonUqxtnHiU64,
    NeonShrnLoU16,
    NeonShrnHiU16,
    NeonShrnLoU32,
    NeonShrnHiU32,
    NeonShrnLoU64,
    NeonShrnHiU64,
    // Float arithmetic & rounding & conversions
    NeonFaddF32,
    NeonFaddF64,
    NeonFsubF32,
    NeonFsubF64,
    NeonFmulF32,
    NeonFmulF64,
    NeonFdivF32,
    NeonFdivF64,
    NeonFmlaF32,
    NeonFmlaF64,
    NeonFmlsF32,
    NeonFmlsF64,
    NeonFabsF32,
    NeonFabsF64,
    NeonFnegF32,
    NeonFnegF64,
    NeonFsqrtF32,
    NeonFsqrtF64,
    NeonFrintnF32,
    NeonFrintnF64,
    NeonFrintmF32,
    NeonFrintmF64,
    NeonFrintpF32,
    NeonFrintpF64,
    NeonFrintzF32,
    NeonFrintzF64,
    NeonFcvtzsI32,
    NeonFcvtzuU32,
    NeonScvtfF32,
    NeonUcvtfF32,
    NeonFcvtzsI64,
    NeonFcvtzuU64,
    NeonScvtfF64,
    NeonUcvtfF64,
    // Bitwise, shifts & bit-ops
    NeonAnd,
    NeonOr,
    NeonXor,
    NeonBic,
    NeonNot,
    NeonAndU32,
    NeonOrU32,
    NeonXorU32,
    NeonShlU8Imm,
    NeonShlU16Imm,
    NeonShlU32Imm,
    NeonShlU64Imm,
    NeonShrU8Imm,
    NeonShrU16Imm,
    NeonShrU32Imm,
    NeonShrU64Imm,
    NeonSshrI8Imm,
    NeonSshrI16Imm,
    NeonSshrI32Imm,
    NeonSshrI64Imm,
    NeonCntU8,
    NeonRev16U8,
    NeonRev32U8,
    NeonRev32U16,
    NeonRev64U8,
    NeonRev64U16,
    NeonRev64U32,
    // Comparisons & branchless select
    NeonCmeqU8,
    NeonCmeqU16,
    NeonCmeqU32,
    NeonCmeqU64,
    NeonCmgtI8,
    NeonCmgtI16,
    NeonCmgtI32,
    NeonCmgtI64,
    NeonCmgeI8,
    NeonCmgeI16,
    NeonCmgeI32,
    NeonCmgeI64,
    NeonCmhiU8,
    NeonCmhiU16,
    NeonCmhiU32,
    NeonCmhiU64,
    NeonCmhsU8,
    NeonCmhsU16,
    NeonCmhsU32,
    NeonCmhsU64,
    NeonFcmeqF32,
    NeonFcmeqF64,
    NeonFcmgtF32,
    NeonFcmgtF64,
    NeonFcmgeF32,
    NeonFcmgeF64,
    NeonBsl,
    // Lane-wise min/max & horizontal reductions
    NeonUminU8,
    NeonUminU16,
    NeonUminU32,
    NeonUmaxU8,
    NeonUmaxU16,
    NeonUmaxU32,
    NeonSminI8,
    NeonSminI16,
    NeonSminI32,
    NeonSmaxI8,
    NeonSmaxI16,
    NeonSmaxI32,
    NeonFmaxnmF32,
    NeonFmaxnmF64,
    NeonFminnmF32,
    NeonFminnmF64,
    NeonFaddpF32,
    NeonFaddpF64,
    NeonAddpU8,
    NeonAddpU16,
    NeonAddpU32,
    NeonAddpU64,
    NeonAddvU8,
    NeonAddvU16,
    NeonAddvU32,
    NeonUaddlvU8,
    NeonUaddlvU16,
    NeonUaddlvU32,
    NeonUmaxvU8,
    NeonUmaxvU16,
    NeonUmaxvU32,
    NeonUminvU8,
    NeonUminvU16,
    NeonUminvU32,
    NeonSmaxvI8,
    NeonSmaxvI16,
    NeonSmaxvI32,
    NeonSminvI8,
    NeonSminvI16,
    NeonSminvI32,
    NeonFmaxnmvF32,
    NeonFminnmvF32,
    // Permutes & shuffles
    NeonTblU8,
    NeonTbxU8,
    NeonExt,
    NeonZip1U8,
    NeonZip1U16,
    NeonZip1U32,
    NeonZip1U64,
    NeonZip1F32,
    NeonZip1F64,
    NeonZip2U8,
    NeonZip2U16,
    NeonZip2U32,
    NeonZip2U64,
    NeonZip2F32,
    NeonZip2F64,
    NeonUzp1U8,
    NeonUzp1U16,
    NeonUzp1U32,
    NeonUzp1U64,
    NeonUzp1F32,
    NeonUzp1F64,
    NeonUzp2U8,
    NeonUzp2U16,
    NeonUzp2U32,
    NeonUzp2U64,
    NeonUzp2F32,
    NeonUzp2F64,
    NeonTrn1U8,
    NeonTrn1U16,
    NeonTrn1U32,
    NeonTrn1U64,
    NeonTrn1F32,
    NeonTrn1F64,
    NeonTrn2U8,
    NeonTrn2U16,
    NeonTrn2U32,
    NeonTrn2U64,
    NeonTrn2F32,
    NeonTrn2F64,

    // --- x86-64 Scalar (`x64.*`) ---
    X86LdrU8,
    X86LdrU16,
    X86LdrU32,
    X86LdrF32,
    X86LdrU64,
    X86LdrF64,
    X86StrU8,
    X86StrU16,
    X86StrU32,
    X86StrF32,
    X86StrU64,
    X86StrF64,
    X86Sfence,
    X86PrefetchT0,
    X86PrefetchNta,
    X86FabsF32,
    X86FabsF64,
    X86Sqrtss,
    X86Sqrtsd,
    X86Minss,
    X86Minsd,
    X86Maxss,
    X86Maxsd,
    X86Roundss,
    X86Roundsd,
    X86CmovU32,
    X86CmovI32,
    X86CmovF32,
    X86CmovU64,
    X86CmovI64,
    X86CmovF64,
    X86ClzU32,
    X86ClzU64,
    X86CtzU32,
    X86CtzU64,
    X86PopcntU32,
    X86PopcntU64,
    X86BswapU32,
    X86BswapU64,

    // --- x86-64 SSE4.2 (`sse.*`) ---
    // Bitcasts
    SseAsU8x16,
    SseAsU16x8,
    SseAsU32x4,
    SseAsU64x2,
    SseAsF32x4,
    SseAsF64x2,
    // Memory
    SseMovdquLoadU8,
    SseMovdquLoadU16,
    SseMovdquLoadU32,
    SseMovdquLoadU64,
    SseMovdquLoadF32,
    SseMovdquLoadF64,
    SseMovdquStoreU8,
    SseMovdquStoreU16,
    SseMovdquStoreU32,
    SseMovdquStoreU64,
    SseMovdquStoreF32,
    SseMovdquStoreF64,
    SseMovntdqStoreU8,
    SseMovntdqStoreU16,
    SseMovntdqStoreU32,
    SseMovntdqStoreU64,
    SseMovntpsStoreF32,
    SseMovntpdStoreF64,
    // Create / Extract / Insert
    SseSet1U8,
    SseSet1U16,
    SseSet1U32,
    SseSet1U64,
    SseSet1F32,
    SseSet1F64,
    SseConstF32x4,
    SseConstF64x2,
    SsePextrb,
    SsePextrw,
    SsePextrd,
    SsePextrq,
    SseExtractF32,
    SseExtractF64,
    SsePinsrb,
    SsePinsrw,
    SsePinsrd,
    SsePinsrq,
    SseInsertF32,
    SseInsertF64,
    // Integer arithmetic
    SsePaddb,
    SsePaddw,
    SsePaddd,
    SsePaddq,
    SsePsubb,
    SsePsubw,
    SsePsubd,
    SsePsubq,
    SsePmullw,
    SsePmulld,
    SsePmulhw,
    SsePmulhuw,
    SsePmuludq,
    SsePmuldq,
    SsePaddusb,
    SsePaddusw,
    SsePaddsb,
    SsePaddsw,
    SsePsubusb,
    SsePsubusw,
    SsePsubsb,
    SsePsubsw,
    SsePabsb,
    SsePabsw,
    SsePabsd,
    SsePavgb,
    SsePavgw,
    SsePmaddwd,
    SsePmaddubsw,
    SsePsadbw,
    SsePhaddw,
    SsePhaddd,
    SsePhsubw,
    SsePhsubd,
    // Float arithmetic, rounding & conversions
    SseAddps,
    SseSubps,
    SseMulps,
    SseDivps,
    SseMinps,
    SseMaxps,
    SseSqrtps,
    SseAddpd,
    SseSubpd,
    SseMulpd,
    SseDivpd,
    SseMinpd,
    SseMaxpd,
    SseSqrtpd,
    SseHaddps,
    SseHsubps,
    SseHaddpd,
    SseHsubpd,
    SseRcpps,
    SseRsqrtps,
    SseRoundps,
    SseRoundpd,
    SseCvtdq2ps,
    SseCvttps2dq,
    SseCvtps2dq,
    SseCvtdq2pd,
    SseCvttpd2dq,
    SseCvtps2pd,
    SseCvtpd2ps,
    // Bitwise & shifts
    SsePand,
    SsePor,
    SsePxor,
    SsePandn,
    SsePsllwImm,
    SsePsrlwImm,
    SsePsrawImm,
    SsePslldImm,
    SsePsrldImm,
    SsePsradImm,
    SsePsllqImm,
    SsePsrlqImm,
    SsePslldq,
    SsePsrldq,
    // Comparisons, min/max, select & test
    SsePcmpeqb,
    SsePcmpeqw,
    SsePcmpeqd,
    SsePcmpeqq,
    SsePcmpgtb,
    SsePcmpgtw,
    SsePcmpgtd,
    SsePcmpgtq,
    SseCmpeqps,
    SseCmpltps,
    SseCmpleps,
    SseCmpgtps,
    SseCmpgeps,
    SseCmpneqps,
    SseCmpeqpd,
    SseCmpltpd,
    SseCmplepd,
    SseCmpgtpd,
    SseCmpgepd,
    SseCmpneqpd,
    SsePminub,
    SsePmaxub,
    SsePminsb,
    SsePmaxsb,
    SsePminuw,
    SsePmaxuw,
    SsePminsw,
    SsePmaxsw,
    SsePminud,
    SsePmaxud,
    SsePminsd,
    SsePmaxsd,
    SsePmovmskb,
    SseMovmskps,
    SseMovmskpd,
    SseSelect,
    SsePblendvb,
    SseBlendvps,
    SseBlendvpd,
    SsePblendw,
    SsePtestAllZeros,
    SsePtestAllOnes,
    // Widening / narrowing / packing
    SsePmovzxbw,
    SsePmovzxbd,
    SsePmovzxbq,
    SsePmovzxwd,
    SsePmovzxwq,
    SsePmovzxdq,
    SsePmovsxbw,
    SsePmovsxbd,
    SsePmovsxbq,
    SsePmovsxwd,
    SsePmovsxwq,
    SsePmovsxdq,
    SsePackuswb,
    SsePacksswb,
    SsePackusdw,
    SsePackssdw,
    // Permutes, shuffles & unpacks
    SsePshufb,
    SsePshufd,
    SsePshuflw,
    SsePshufhw,
    SseShufps,
    SseShufpd,
    SsePalignr,
    SsePunpcklbw,
    SsePunpckhbw,
    SsePunpcklwd,
    SsePunpckhwd,
    SsePunpckldq,
    SsePunpckhdq,
    SsePunpcklqdq,
    SsePunpckhqdq,
    SseUnpcklps,
    SseUnpckhps,
    SseUnpcklpd,
    SseUnpckhpd,

    // --- x86-64 AVX2 (`avx2.*`) ---
    // Bitcasts
    Avx2AsU8x32,
    Avx2AsU16x16,
    Avx2AsU32x8,
    Avx2AsU64x4,
    Avx2AsF32x8,
    Avx2AsF64x4,
    // Memory
    Avx2VmovdquLoadU8,
    Avx2VmovdquLoadU16,
    Avx2VmovdquLoadU32,
    Avx2VmovdquLoadU64,
    Avx2VmovdquLoadF32,
    Avx2VmovdquLoadF64,
    Avx2VmovdquStoreU8,
    Avx2VmovdquStoreU16,
    Avx2VmovdquStoreU32,
    Avx2VmovdquStoreU64,
    Avx2VmovdquStoreF32,
    Avx2VmovdquStoreF64,
    Avx2VmovntdqStoreU8,
    Avx2VmovntdqStoreU16,
    Avx2VmovntdqStoreU32,
    Avx2VmovntdqStoreU64,
    Avx2VmovntpsStoreF32,
    Avx2VmovntpdStoreF64,
    // Broadcast & 128-bit lane extract/insert
    Avx2Vpbroadcastb,
    Avx2Vpbroadcastw,
    Avx2Vpbroadcastd,
    Avx2Vpbroadcastq,
    Avx2Vbroadcastss,
    Avx2Vbroadcastsd,
    Avx2Vbroadcasti128U8,
    Avx2Vbroadcasti128U32,
    Avx2Vbroadcastf128F32,
    Avx2Vextracti128U8,
    Avx2Vextracti128U16,
    Avx2Vextracti128U32,
    Avx2Vextracti128U64,
    Avx2Vextractf128F32,
    Avx2Vextractf128F64,
    Avx2Vinserti128U8,
    Avx2Vinserti128U16,
    Avx2Vinserti128U32,
    Avx2Vinserti128U64,
    Avx2Vinsertf128F32,
    Avx2Vinsertf128F64,
    // Integer arithmetic
    Avx2Vpaddb,
    Avx2Vpaddw,
    Avx2Vpaddd,
    Avx2Vpaddq,
    Avx2Vpsubb,
    Avx2Vpsubw,
    Avx2Vpsubd,
    Avx2Vpsubq,
    Avx2Vpmullw,
    Avx2Vpmulld,
    Avx2Vpmulhw,
    Avx2Vpmulhuw,
    Avx2Vpmuludq,
    Avx2Vpmuldq,
    Avx2Vpaddusb,
    Avx2Vpaddusw,
    Avx2Vpaddsb,
    Avx2Vpaddsw,
    Avx2Vpsubusb,
    Avx2Vpsubusw,
    Avx2Vpsubsb,
    Avx2Vpsubsw,
    Avx2Vpabsb,
    Avx2Vpabsw,
    Avx2Vpabsd,
    Avx2Vpavgb,
    Avx2Vpavgw,
    Avx2Vpmaddwd,
    Avx2Vpmaddubsw,
    Avx2Vpsadbw,
    Avx2Vphaddw,
    Avx2Vphaddd,
    Avx2Vphsubw,
    Avx2Vphsubd,
    // Float arithmetic, FMA3, rounding & conversions
    Avx2Vaddps,
    Avx2Vsubps,
    Avx2Vmulps,
    Avx2Vdivps,
    Avx2Vminps,
    Avx2Vmaxps,
    Avx2Vsqrtps,
    Avx2Vaddpd,
    Avx2Vsubpd,
    Avx2Vmulpd,
    Avx2Vdivpd,
    Avx2Vminpd,
    Avx2Vmaxpd,
    Avx2Vsqrtpd,
    Avx2Vfmadd231ps,
    Avx2Vfmadd231pd,
    Avx2Vfmsub231ps,
    Avx2Vfmsub231pd,
    Avx2Vfnmadd231ps,
    Avx2Vfnmadd231pd,
    Avx2Vhaddps,
    Avx2Vhsubps,
    Avx2Vhaddpd,
    Avx2Vhsubpd,
    Avx2Vrcpps,
    Avx2Vrsqrtps,
    Avx2Vroundps,
    Avx2Vroundpd,
    Avx2Vcvtdq2ps,
    Avx2Vcvttps2dq,
    Avx2Vcvtps2dq,
    Avx2Vcvtdq2pd,
    Avx2Vcvttpd2dq,
    Avx2Vcvtps2pd,
    Avx2Vcvtpd2ps,
    // Bitwise & shifts
    Avx2Vpand,
    Avx2Vpor,
    Avx2Vpxor,
    Avx2Vpandn,
    Avx2VpsllwImm,
    Avx2VpsrlwImm,
    Avx2VpsrawImm,
    Avx2VpslldImm,
    Avx2VpsrldImm,
    Avx2VpsradImm,
    Avx2VpsllqImm,
    Avx2VpsrlqImm,
    Avx2Vpsllvd,
    Avx2Vpsrlvd,
    Avx2Vpsravd,
    Avx2Vpsllvq,
    Avx2Vpsrlvq,
    Avx2Vpslldq,
    Avx2Vpsrldq,
    // Comparisons, min/max, blend & test
    Avx2Vpcmpeqb,
    Avx2Vpcmpeqw,
    Avx2Vpcmpeqd,
    Avx2Vpcmpeqq,
    Avx2Vpcmpgtb,
    Avx2Vpcmpgtw,
    Avx2Vpcmpgtd,
    Avx2Vpcmpgtq,
    Avx2Vcmpeqps,
    Avx2Vcmpltps,
    Avx2Vcmpleps,
    Avx2Vcmpgtps,
    Avx2Vcmpgeps,
    Avx2Vcmpneqps,
    Avx2Vcmpeqpd,
    Avx2Vcmpltpd,
    Avx2Vcmplepd,
    Avx2Vcmpgtpd,
    Avx2Vcmpgepd,
    Avx2Vcmpneqpd,
    Avx2Vpminub,
    Avx2Vpmaxub,
    Avx2Vpminsb,
    Avx2Vpmaxsb,
    Avx2Vpminuw,
    Avx2Vpmaxuw,
    Avx2Vpminsw,
    Avx2Vpmaxsw,
    Avx2Vpminud,
    Avx2Vpmaxud,
    Avx2Vpminsd,
    Avx2Vpmaxsd,
    Avx2Vpmovmskb,
    Avx2Vmovmskps,
    Avx2Vmovmskpd,
    Avx2Vpblendvb,
    Avx2Vblendvps,
    Avx2Vblendvpd,
    Avx2Vpblendw,
    Avx2Vpblendd,
    Avx2VptestAllZeros,
    Avx2VptestAllOnes,
    // Widening / narrowing / packing
    Avx2Vpmovzxbw,
    Avx2Vpmovzxbd,
    Avx2Vpmovzxbq,
    Avx2Vpmovzxwd,
    Avx2Vpmovzxwq,
    Avx2Vpmovzxdq,
    Avx2Vpmovsxbw,
    Avx2Vpmovsxbd,
    Avx2Vpmovsxbq,
    Avx2Vpmovsxwd,
    Avx2Vpmovsxwq,
    Avx2Vpmovsxdq,
    Avx2Vpackuswb,
    Avx2Vpacksswb,
    Avx2Vpackusdw,
    Avx2Vpackssdw,
    // Permutes, shuffles & unpacks
    Avx2Vpshufb,
    Avx2Vpshufd,
    Avx2Vpshuflw,
    Avx2Vpshufhw,
    Avx2Vshufps,
    Avx2Vshufpd,
    Avx2Vpalignr,
    Avx2Vperm2i128,
    Avx2Vpermq,
    Avx2Vpermpd,
    Avx2Vpermd,
    Avx2Vpermps,
    Avx2Vpunpcklbw,
    Avx2Vpunpckhbw,
    Avx2Vpunpcklwd,
    Avx2Vpunpckhwd,
    Avx2Vpunpckldq,
    Avx2Vpunpckhdq,
    Avx2Vpunpcklqdq,
    Avx2Vpunpckhqdq,
    Avx2Vunpcklps,
    Avx2Vunpckhps,
    Avx2Vunpcklpd,
    Avx2Vunpckhpd,

    // --- Privileged OS / Hardware Intrinsics (`x64.*` and `arm64.*`) ---
    X86Inb,
    X86Inw,
    X86Inl,
    X86Outb,
    X86Outw,
    X86Outl,
    X86Cli,
    X86Sti,
    X86Hlt,
    X86ReadCr0,
    X86WriteCr0,
    X86ReadCr2,
    X86ReadCr3,
    X86WriteCr3,
    X86ReadCr4,
    X86WriteCr4,
    X86Lgdt,
    X86Lidt,
    X86Ltr,
    X86Invlpg,
    X86Rdmsr,
    X86Wrmsr,
    X86Rdtsc,
    X86Swapgs,
    X86ContextSwitch,
    X86Rdgsbase,
    X86Wrgsbase,
    X86Rdfsbase,
    X86Wrfsbase,
    X86ReadGsU64,
    X86WriteGsU64,
    X86Cpuid,
    X86ReadRflags,
    X86WriteRflags,
    X86ReadRsp,
    X86Int3,
    X86Mfence,
    X86Lfence,
    X86Pause,
    X86ReloadSegments,
    X86SwitchStackAndJump,
    X86IretqUser,
    X86Sysretq,
    X86SyscallTrampoline,
    X86Fxsave,
    X86Fxrstor,
    X86Xsave,
    X86Xrstor,
    X86Xgetbv,
    X86Xsetbv,
    Arm64Wfi,
    Arm64Wfe,
    Arm64Sev,
    Arm64Isb,
    Arm64DsbSy,
    Arm64DmbSy,
    Arm64DaifSet,
    Arm64DaifClr,
    Arm64ReadTpidrEl1,
    Arm64WriteTpidrEl1,
    Arm64ReadVbarEl1,
    Arm64WriteVbarEl1,
    Arm64ReadTtbr0El1,
    Arm64WriteTtbr0El1,
    Arm64ReadSctlrEl1,
    Arm64WriteSctlrEl1,
    Arm64ReadCntpct,
    Arm64TlbiVmalle1,
    Arm64ContextSwitch,
    Arm64ReadEsrEl1,
    Arm64ReadFarEl1,
    Arm64ReadElrEl1,
    Arm64WriteElrEl1,
    Arm64ReadSpsrEl1,
    Arm64WriteSpsrEl1,
    Arm64ReadSpEl0,
    Arm64WriteSpEl0,
    Arm64ReadCurrentEl,
    Arm64ReadMpidrEl1,
    Arm64ReadTtbr1El1,
    Arm64WriteTtbr1El1,
    Arm64ReadTcrEl1,
    Arm64WriteTcrEl1,
    Arm64ReadMairEl1,
    Arm64WriteMairEl1,
    Arm64ReadCntfrqEl0,
    Arm64WriteCntpTvalEl0,
    Arm64WriteCntpCtlEl0,
    Arm64TlbiVae1,
    Arm64DcCivac,
    Arm64IcIallu,
    Arm64Smc,
    Arm64Hvc,
    Arm64SwitchStackAndJump,
    Arm64EretUser,
    Arm64VectorTable16,
}

/// Complete catalog of all 1-to-1 assembly intrinsics, indexed directly by `AsmIntrinsic as usize`.
pub const ASM_INTRINSICS: &[AsmIntrinsicMeta] = {
    use AsmIntrinsic as I;
    use AsmLower as L;
    use AsmTy as T;
    &[
        // --- AArch64 Scalar (`arm64.*`) ---
        AsmIntrinsicMeta::new(I::Arm64LdrU8, "arm64", "ldr_u8", T::U8, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDRB Wt, [Xn, #imm]", "Load `u8` at `cur + byte_off`.").mem_read(1).lower(L::Load),
        AsmIntrinsicMeta::new(I::Arm64LdrU16, "arm64", "ldr_u16", T::U16, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDRH Wt, [Xn, #imm]", "Load `u16` at `cur + byte_off`.").mem_read(2).lower(L::Load),
        AsmIntrinsicMeta::new(I::Arm64LdrU32, "arm64", "ldr_u32", T::U32, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDR Wt, [Xn, #imm]", "Load `u32` at `cur + byte_off`.").mem_read(4).lower(L::Load),
        AsmIntrinsicMeta::new(I::Arm64LdrF32, "arm64", "ldr_f32", T::F32, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDR St, [Xn, #imm]", "Load `f32` at `cur + byte_off`.").mem_read(4).lower(L::Load),
        AsmIntrinsicMeta::new(I::Arm64LdrU64, "arm64", "ldr_u64", T::U64, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDR Xt, [Xn, #imm]", "Load `u64` at `cur + byte_off`.").mem_read(8).lower(L::Load),
        AsmIntrinsicMeta::new(I::Arm64LdrF64, "arm64", "ldr_f64", T::F64, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDR Dt, [Xn, #imm]", "Load `f64` at `cur + byte_off`.").mem_read(8).lower(L::Load),
        AsmIntrinsicMeta::new(I::Arm64StrU8, "arm64", "str_u8", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U8)], "STRB Wt, [Xn, #imm]", "Store `val` at `cur + byte_off`.").mem_write(1).lower(L::Store),
        AsmIntrinsicMeta::new(I::Arm64StrU16, "arm64", "str_u16", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U16)], "STRH Wt, [Xn, #imm]", "Store `val` at `cur + byte_off`.").mem_write(2).lower(L::Store),
        AsmIntrinsicMeta::new(I::Arm64StrU32, "arm64", "str_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U32)], "STR Wt, [Xn, #imm]", "Store `val` at `cur + byte_off`.").mem_write(4).lower(L::Store),
        AsmIntrinsicMeta::new(I::Arm64StrF32, "arm64", "str_f32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F32)], "STR St, [Xn, #imm]", "Store `val` at `cur + byte_off`.").mem_write(4).lower(L::Store),
        AsmIntrinsicMeta::new(I::Arm64StrU64, "arm64", "str_u64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U64)], "STR Xt, [Xn, #imm]", "Store `val` at `cur + byte_off`.").mem_write(8).lower(L::Store),
        AsmIntrinsicMeta::new(I::Arm64StrF64, "arm64", "str_f64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F64)], "STR Dt, [Xn, #imm]", "Store `val` at `cur + byte_off`.").mem_write(8).lower(L::Store),
        AsmIntrinsicMeta::new(I::Arm64PrfmPldl1Keep, "arm64", "prfm_pldl1keep", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64)], "PRFM PLDL1KEEP, [Xn, #imm]", "Prefetch for L1 temporal read at `cur + byte_off` (non-faulting hint).").side_effect().lower(L::Prefetch),
        AsmIntrinsicMeta::new(I::Arm64PrfmPldl1Strm, "arm64", "prfm_pldl1strm", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64)], "PRFM PLDL1STRM, [Xn, #imm]", "Prefetch for L1 streaming read at `cur + byte_off` (non-faulting hint).").side_effect().lower(L::Prefetch),
        AsmIntrinsicMeta::new(I::Arm64FabsF32, "arm64", "fabs_f32", T::F32, &[("x", T::F32)], "FABS Sd, Sn", "Absolute value `|x|`.").lower(L::FAbs),
        AsmIntrinsicMeta::new(I::Arm64FabsF64, "arm64", "fabs_f64", T::F64, &[("x", T::F64)], "FABS Dd, Dn", "Absolute value `|x|`.").lower(L::FAbs),
        AsmIntrinsicMeta::new(I::Arm64FsqrtF32, "arm64", "fsqrt_f32", T::F32, &[("x", T::F32)], "FSQRT Sd, Sn", "Square root `sqrt(x)`.").lower(L::FSqrt),
        AsmIntrinsicMeta::new(I::Arm64FsqrtF64, "arm64", "fsqrt_f64", T::F64, &[("x", T::F64)], "FSQRT Dd, Dn", "Square root `sqrt(x)`.").lower(L::FSqrt),
        AsmIntrinsicMeta::new(I::Arm64FmaddF32, "arm64", "fmadd_f32", T::F32, &[("a", T::F32), ("b", T::F32), ("c", T::F32)], "FMADD Sd, Sn, Sm, Sa", "Fused multiply-add `a * b + c`.").lower(L::FFma),
        AsmIntrinsicMeta::new(I::Arm64FmaddF64, "arm64", "fmadd_f64", T::F64, &[("a", T::F64), ("b", T::F64), ("c", T::F64)], "FMADD Dd, Dn, Dm, Da", "Fused multiply-add `a * b + c`.").lower(L::FFma),
        AsmIntrinsicMeta::new(I::Arm64FmaxnmF32, "arm64", "fmaxnm_f32", T::F32, &[("a", T::F32), ("b", T::F32)], "FMAXNM Sd, Sn, Sm", "IEEE-754 `maxNum(a, b)` (prefers non-NaN).").lower(L::FMax),
        AsmIntrinsicMeta::new(I::Arm64FmaxnmF64, "arm64", "fmaxnm_f64", T::F64, &[("a", T::F64), ("b", T::F64)], "FMAXNM Dd, Dn, Dm", "IEEE-754 `maxNum(a, b)` (prefers non-NaN).").lower(L::FMax),
        AsmIntrinsicMeta::new(I::Arm64FminnmF32, "arm64", "fminnm_f32", T::F32, &[("a", T::F32), ("b", T::F32)], "FMINNM Sd, Sn, Sm", "IEEE-754 `minNum(a, b)` (prefers non-NaN).").lower(L::FMin),
        AsmIntrinsicMeta::new(I::Arm64FminnmF64, "arm64", "fminnm_f64", T::F64, &[("a", T::F64), ("b", T::F64)], "FMINNM Dd, Dn, Dm", "IEEE-754 `minNum(a, b)` (prefers non-NaN).").lower(L::FMin),
        AsmIntrinsicMeta::new(I::Arm64CselU32, "arm64", "csel_u32", T::U32, &[("cond", T::Bool), ("a", T::U32), ("b", T::U32)], "CSEL Wd, Wn, Wm, NE", "Branchless select: `a` if `cond`, else `b`.").lower(L::Select),
        AsmIntrinsicMeta::new(I::Arm64CselI32, "arm64", "csel_i32", T::I32, &[("cond", T::Bool), ("a", T::I32), ("b", T::I32)], "CSEL Wd, Wn, Wm, NE", "Branchless select: `a` if `cond`, else `b`.").lower(L::Select),
        AsmIntrinsicMeta::new(I::Arm64CselF32, "arm64", "csel_f32", T::F32, &[("cond", T::Bool), ("a", T::F32), ("b", T::F32)], "FCSEL Sd, Sn, Sm, NE", "Branchless select: `a` if `cond`, else `b`.").lower(L::SelectFloat),
        AsmIntrinsicMeta::new(I::Arm64CselU64, "arm64", "csel_u64", T::U64, &[("cond", T::Bool), ("a", T::U64), ("b", T::U64)], "CSEL Xd, Xn, Xm, NE", "Branchless select: `a` if `cond`, else `b`.").lower(L::Select),
        AsmIntrinsicMeta::new(I::Arm64CselI64, "arm64", "csel_i64", T::I64, &[("cond", T::Bool), ("a", T::I64), ("b", T::I64)], "CSEL Xd, Xn, Xm, NE", "Branchless select: `a` if `cond`, else `b`.").lower(L::Select),
        AsmIntrinsicMeta::new(I::Arm64CselF64, "arm64", "csel_f64", T::F64, &[("cond", T::Bool), ("a", T::F64), ("b", T::F64)], "FCSEL Dd, Dn, Dm, NE", "Branchless select: `a` if `cond`, else `b`.").lower(L::SelectFloat),
        AsmIntrinsicMeta::new(I::Arm64ClzU32, "arm64", "clz_u32", T::U32, &[("x", T::U32)], "CLZ Wd, Wn", "Count leading zero bits in `u32`.").lower(L::Clz),
        AsmIntrinsicMeta::new(I::Arm64ClzU64, "arm64", "clz_u64", T::U64, &[("x", T::U64)], "CLZ Xd, Xn", "Count leading zero bits in `u64`.").lower(L::Clz),
        AsmIntrinsicMeta::new(I::Arm64RbitU32, "arm64", "rbit_u32", T::U32, &[("x", T::U32)], "RBIT Wd, Wn", "Reverse bit order of `u32`."),
        AsmIntrinsicMeta::new(I::Arm64RbitU64, "arm64", "rbit_u64", T::U64, &[("x", T::U64)], "RBIT Xd, Xn", "Reverse bit order of `u64`."),
        AsmIntrinsicMeta::new(I::Arm64RevU32, "arm64", "rev_u32", T::U32, &[("x", T::U32)], "REV Wd, Wn", "Reverse byte order (endian swap) of `u32`."),
        AsmIntrinsicMeta::new(I::Arm64RevU64, "arm64", "rev_u64", T::U64, &[("x", T::U64)], "REV Xd, Xn", "Reverse byte order (endian swap) of `u64`."),

        // --- AArch64 NEON (`neon.*`) ---
        // Zero-cost bitcasts
        AsmIntrinsicMeta::new(I::NeonAsU8x16, "neon", "as_u8x16", T::U8x16, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `u8x16`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::NeonAsU16x8, "neon", "as_u16x8", T::U16x8, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `u16x8`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::NeonAsU32x4, "neon", "as_u32x4", T::U32x4, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `u32x4`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::NeonAsU64x2, "neon", "as_u64x2", T::U64x2, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `u64x2`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::NeonAsF32x4, "neon", "as_f32x4", T::F32x4, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `f32x4`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::NeonAsF64x2, "neon", "as_f64x2", T::F64x2, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `f64x2`.").lower(L::BitCast),

        // Memory: ld1 / st1 / ldnp / stnp / ld2..4 / st2..4
        AsmIntrinsicMeta::new(I::NeonLd1U8, "neon", "ld1_u8", T::U8x16, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDR Qt, [Xn, #imm]", "Unaligned load of `u8x16` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::NeonLd1U16, "neon", "ld1_u16", T::U16x8, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDR Qt, [Xn, #imm]", "Unaligned load of `u16x8` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::NeonLd1U32, "neon", "ld1_u32", T::U32x4, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDR Qt, [Xn, #imm]", "Unaligned load of `u32x4` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::NeonLd1U64, "neon", "ld1_u64", T::U64x2, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDR Qt, [Xn, #imm]", "Unaligned load of `u64x2` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::NeonLd1F32, "neon", "ld1_f32", T::F32x4, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDR Qt, [Xn, #imm]", "Unaligned load of `f32x4` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::NeonLd1F64, "neon", "ld1_f64", T::F64x2, &[("cur", T::Cursor), ("byte_off", T::I64)], "LDR Qt, [Xn, #imm]", "Unaligned load of `f64x2` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::NeonSt1U8, "neon", "st1_u8", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U8x16)], "STR Qt, [Xn, #imm]", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::NeonSt1U16, "neon", "st1_u16", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U16x8)], "STR Qt, [Xn, #imm]", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::NeonSt1U32, "neon", "st1_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U32x4)], "STR Qt, [Xn, #imm]", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::NeonSt1U64, "neon", "st1_u64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U64x2)], "STR Qt, [Xn, #imm]", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::NeonSt1F32, "neon", "st1_f32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F32x4)], "STR Qt, [Xn, #imm]", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::NeonSt1F64, "neon", "st1_f64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F64x2)], "STR Qt, [Xn, #imm]", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::NeonLdnpU8, "neon", "ldnp_u8", T::TupleV128(V128Lane::I8x16, 2), &[("cur", T::Cursor), ("byte_off", T::I64)], "LDNP Qt1, Qt2, [Xn, #imm]", "Non-temporal streaming load pair `(v0, v1)` of `u8x16` at `cur + byte_off`.").mem_read(32).consecutive(2).lower(L::Arm64LdN { count: 2, non_temporal: true }),
        AsmIntrinsicMeta::new(I::NeonLdnpU16, "neon", "ldnp_u16", T::TupleV128(V128Lane::I16x8, 2), &[("cur", T::Cursor), ("byte_off", T::I64)], "LDNP Qt1, Qt2, [Xn, #imm]", "Non-temporal streaming load pair `(v0, v1)` of `u16x8` at `cur + byte_off`.").mem_read(32).consecutive(2).lower(L::Arm64LdN { count: 2, non_temporal: true }),
        AsmIntrinsicMeta::new(I::NeonLdnpU32, "neon", "ldnp_u32", T::TupleV128(V128Lane::I32x4, 2), &[("cur", T::Cursor), ("byte_off", T::I64)], "LDNP Qt1, Qt2, [Xn, #imm]", "Non-temporal streaming load pair `(v0, v1)` of `u32x4` at `cur + byte_off`.").mem_read(32).consecutive(2).lower(L::Arm64LdN { count: 2, non_temporal: true }),
        AsmIntrinsicMeta::new(I::NeonLdnpU64, "neon", "ldnp_u64", T::TupleV128(V128Lane::I64x2, 2), &[("cur", T::Cursor), ("byte_off", T::I64)], "LDNP Qt1, Qt2, [Xn, #imm]", "Non-temporal streaming load pair `(v0, v1)` of `u64x2` at `cur + byte_off`.").mem_read(32).consecutive(2).lower(L::Arm64LdN { count: 2, non_temporal: true }),
        AsmIntrinsicMeta::new(I::NeonLdnpF32, "neon", "ldnp_f32", T::TupleV128(V128Lane::F32x4, 2), &[("cur", T::Cursor), ("byte_off", T::I64)], "LDNP Qt1, Qt2, [Xn, #imm]", "Non-temporal streaming load pair `(v0, v1)` of `f32x4` at `cur + byte_off`.").mem_read(32).consecutive(2).lower(L::Arm64LdN { count: 2, non_temporal: true }),
        AsmIntrinsicMeta::new(I::NeonLdnpF64, "neon", "ldnp_f64", T::TupleV128(V128Lane::F64x2, 2), &[("cur", T::Cursor), ("byte_off", T::I64)], "LDNP Qt1, Qt2, [Xn, #imm]", "Non-temporal streaming load pair `(v0, v1)` of `f64x2` at `cur + byte_off`.").mem_read(32).consecutive(2).lower(L::Arm64LdN { count: 2, non_temporal: true }),
        AsmIntrinsicMeta::new(I::NeonStnp, "neon", "stnp", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::SameV128), ("v1", T::SameV128)], "STNP Qt1, Qt2, [Xn, #imm]", "Non-temporal streaming store pair `(v0, v1)` at `cur + byte_off`.").mem_write(32).lower(L::VStnp),
        AsmIntrinsicMeta::new(I::NeonStnpU32, "neon", "stnp_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::U32x4), ("v1", T::U32x4)], "STNP Qt1, Qt2, [Xn, #imm]", "Non-temporal streaming store pair `(v0, v1)` at `cur + byte_off`.").mem_write(32).lower(L::VStnp),
        AsmIntrinsicMeta::new(I::NeonLd2U8, "neon", "ld2_u8", T::TupleV128(V128Lane::I8x16, 2), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD2 {Vt.16B, Vt2.16B}, [Xn]", "Load and de-interleave 2×`u8x16` channels at `cur + byte_off`.").mem_read(32).consecutive(2).lower(L::Arm64LdN { count: 2, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonLd2U16, "neon", "ld2_u16", T::TupleV128(V128Lane::I16x8, 2), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD2 {Vt.8H, Vt2.8H}, [Xn]", "Load and de-interleave 2×`u16x8` channels at `cur + byte_off`.").mem_read(32).consecutive(2).lower(L::Arm64LdN { count: 2, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonLd2U32, "neon", "ld2_u32", T::TupleV128(V128Lane::I32x4, 2), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD2 {Vt.4S, Vt2.4S}, [Xn]", "Load and de-interleave 2×`u32x4` channels at `cur + byte_off`.").mem_read(32).consecutive(2).lower(L::Arm64LdN { count: 2, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonLd2F32, "neon", "ld2_f32", T::TupleV128(V128Lane::F32x4, 2), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD2 {Vt.4S, Vt2.4S}, [Xn]", "Load and de-interleave 2×`f32x4` channels (e.g. stereo / complex) at `cur + byte_off`.").mem_read(32).consecutive(2).lower(L::Arm64LdN { count: 2, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonSt2U8, "neon", "st2_u8", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::U8x16), ("v1", T::U8x16)], "ST2 {Vt.16B, Vt2.16B}, [Xn]", "Interleave 2×`u8x16` channels and store at `cur + byte_off`.").mem_write(32).consecutive(2).lower(L::Arm64StN(2)),
        AsmIntrinsicMeta::new(I::NeonSt2U16, "neon", "st2_u16", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::U16x8), ("v1", T::U16x8)], "ST2 {Vt.8H, Vt2.8H}, [Xn]", "Interleave 2×`u16x8` channels and store at `cur + byte_off`.").mem_write(32).consecutive(2).lower(L::Arm64StN(2)),
        AsmIntrinsicMeta::new(I::NeonSt2U32, "neon", "st2_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::U32x4), ("v1", T::U32x4)], "ST2 {Vt.4S, Vt2.4S}, [Xn]", "Interleave 2×`u32x4` channels and store at `cur + byte_off`.").mem_write(32).consecutive(2).lower(L::Arm64StN(2)),
        AsmIntrinsicMeta::new(I::NeonSt2F32, "neon", "st2_f32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::F32x4), ("v1", T::F32x4)], "ST2 {Vt.4S, Vt2.4S}, [Xn]", "Interleave 2×`f32x4` channels and store at `cur + byte_off`.").mem_write(32).consecutive(2).lower(L::Arm64StN(2)),
        AsmIntrinsicMeta::new(I::NeonLd3U8, "neon", "ld3_u8", T::TupleV128(V128Lane::I8x16, 3), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD3 {Vt.16B-Vt2.16B}, [Xn]", "Load and de-interleave 3×`u8x16` channels (e.g. RGB) at `cur + byte_off`.").mem_read(48).consecutive(3).lower(L::Arm64LdN { count: 3, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonLd3U16, "neon", "ld3_u16", T::TupleV128(V128Lane::I16x8, 3), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD3 {Vt.8H-Vt2.8H}, [Xn]", "Load and de-interleave 3×`u16x8` channels at `cur + byte_off`.").mem_read(48).consecutive(3).lower(L::Arm64LdN { count: 3, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonLd3U32, "neon", "ld3_u32", T::TupleV128(V128Lane::I32x4, 3), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD3 {Vt.4S-Vt2.4S}, [Xn]", "Load and de-interleave 3×`u32x4` channels at `cur + byte_off`.").mem_read(48).consecutive(3).lower(L::Arm64LdN { count: 3, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonLd3F32, "neon", "ld3_f32", T::TupleV128(V128Lane::F32x4, 3), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD3 {Vt.4S-Vt2.4S}, [Xn]", "Load and de-interleave 3×`f32x4` channels (e.g. XYZ) at `cur + byte_off`.").mem_read(48).consecutive(3).lower(L::Arm64LdN { count: 3, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonSt3U8, "neon", "st3_u8", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::U8x16), ("v1", T::U8x16), ("v2", T::U8x16)], "ST3 {Vt.16B-Vt2.16B}, [Xn]", "Interleave 3×`u8x16` channels and store at `cur + byte_off`.").mem_write(48).consecutive(3).lower(L::Arm64StN(3)),
        AsmIntrinsicMeta::new(I::NeonSt3U16, "neon", "st3_u16", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::U16x8), ("v1", T::U16x8), ("v2", T::U16x8)], "ST3 {Vt.8H-Vt2.8H}, [Xn]", "Interleave 3×`u16x8` channels and store at `cur + byte_off`.").mem_write(48).consecutive(3).lower(L::Arm64StN(3)),
        AsmIntrinsicMeta::new(I::NeonSt3U32, "neon", "st3_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::U32x4), ("v1", T::U32x4), ("v2", T::U32x4)], "ST3 {Vt.4S-Vt2.4S}, [Xn]", "Interleave 3×`u32x4` channels and store at `cur + byte_off`.").mem_write(48).consecutive(3).lower(L::Arm64StN(3)),
        AsmIntrinsicMeta::new(I::NeonSt3F32, "neon", "st3_f32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::F32x4), ("v1", T::F32x4), ("v2", T::F32x4)], "ST3 {Vt.4S-Vt2.4S}, [Xn]", "Interleave 3×`f32x4` channels and store at `cur + byte_off`.").mem_write(48).consecutive(3).lower(L::Arm64StN(3)),
        AsmIntrinsicMeta::new(I::NeonLd4U8, "neon", "ld4_u8", T::TupleV128(V128Lane::I8x16, 4), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD4 {Vt.16B-Vt3.16B}, [Xn]", "Load and de-interleave 4×`u8x16` channels (e.g. 16 RGBA pixels) at `cur + byte_off`.").mem_read(64).consecutive(4).lower(L::Arm64LdN { count: 4, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonLd4U16, "neon", "ld4_u16", T::TupleV128(V128Lane::I16x8, 4), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD4 {Vt.8H-Vt3.8H}, [Xn]", "Load and de-interleave 4×`u16x8` channels at `cur + byte_off`.").mem_read(64).consecutive(4).lower(L::Arm64LdN { count: 4, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonLd4U32, "neon", "ld4_u32", T::TupleV128(V128Lane::I32x4, 4), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD4 {Vt.4S-Vt3.4S}, [Xn]", "Load and de-interleave 4×`u32x4` channels at `cur + byte_off`.").mem_read(64).consecutive(4).lower(L::Arm64LdN { count: 4, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonLd4F32, "neon", "ld4_f32", T::TupleV128(V128Lane::F32x4, 4), &[("cur", T::Cursor), ("byte_off", T::I64)], "LD4 {Vt.4S-Vt3.4S}, [Xn]", "Load and de-interleave 4×`f32x4` channels (e.g. XYZW / RGBA32F) at `cur + byte_off`.").mem_read(64).consecutive(4).lower(L::Arm64LdN { count: 4, non_temporal: false }),
        AsmIntrinsicMeta::new(I::NeonSt4U8, "neon", "st4_u8", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::U8x16), ("v1", T::U8x16), ("v2", T::U8x16), ("v3", T::U8x16)], "ST4 {Vt.16B-Vt3.16B}, [Xn]", "Interleave 4×`u8x16` channels and store at `cur + byte_off`.").mem_write(64).consecutive(4).lower(L::Arm64StN(4)),
        AsmIntrinsicMeta::new(I::NeonSt4U16, "neon", "st4_u16", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::U16x8), ("v1", T::U16x8), ("v2", T::U16x8), ("v3", T::U16x8)], "ST4 {Vt.8H-Vt3.8H}, [Xn]", "Interleave 4×`u16x8` channels and store at `cur + byte_off`.").mem_write(64).consecutive(4).lower(L::Arm64StN(4)),
        AsmIntrinsicMeta::new(I::NeonSt4U32, "neon", "st4_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::U32x4), ("v1", T::U32x4), ("v2", T::U32x4), ("v3", T::U32x4)], "ST4 {Vt.4S-Vt3.4S}, [Xn]", "Interleave 4×`u32x4` channels and store at `cur + byte_off`.").mem_write(64).consecutive(4).lower(L::Arm64StN(4)),
        AsmIntrinsicMeta::new(I::NeonSt4F32, "neon", "st4_f32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("v0", T::F32x4), ("v1", T::F32x4), ("v2", T::F32x4), ("v3", T::F32x4)], "ST4 {Vt.4S-Vt3.4S}, [Xn]", "Interleave 4×`f32x4` channels and store at `cur + byte_off`.").mem_write(64).consecutive(4).lower(L::Arm64StN(4)),

        // Create / Extract / Insert
        AsmIntrinsicMeta::new(I::NeonDupU8, "neon", "dup_u8", T::U8x16, &[("val", T::U8)], "DUP Vd.16B, Wn", "Broadcast `val` to all 16 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::NeonDupU16, "neon", "dup_u16", T::U16x8, &[("val", T::U16)], "DUP Vd.8H, Wn", "Broadcast `val` to all 8 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::NeonDupU32, "neon", "dup_u32", T::U32x4, &[("val", T::U32)], "DUP Vd.4S, Wn", "Broadcast `val` to all 4 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::NeonDupU64, "neon", "dup_u64", T::U64x2, &[("val", T::U64)], "DUP Vd.2D, Xn", "Broadcast `val` to both 64-bit lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::NeonDupF32, "neon", "dup_f32", T::F32x4, &[("val", T::F32)], "DUP Vd.4S, Vn.S[0]", "Broadcast `val` to all 4 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::NeonDupF64, "neon", "dup_f64", T::F64x2, &[("val", T::F64)], "DUP Vd.2D, Vn.D[0]", "Broadcast `val` to both 64-bit lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::NeonConstF32x4, "neon", "const_f32x4", T::F32x4, &[("v0", T::F32), ("v1", T::F32), ("v2", T::F32), ("v3", T::F32)], "LDR Qd, [sp]", "Build `f32x4` from lanes `[v0, v1, v2, v3]`.").lower(L::VConstF32x4),
        AsmIntrinsicMeta::new(I::NeonConstF64x2, "neon", "const_f64x2", T::F64x2, &[("v0", T::F64), ("v1", T::F64)], "INS Vd.D[0..1]", "Build `f64x2` from lanes `[v0, v1]`.").lower(L::VConstF64x2),
        AsmIntrinsicMeta::new(I::NeonLaneU8, "neon", "lane_u8", T::U8, &[("vec", T::U8x16), ("lane", T::I64)], "UMOV Wd, Vn.B[lane]", "Extract lane `lane` (`0..=15`).").imm(1, 0, 15).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::NeonLaneU16, "neon", "lane_u16", T::U16, &[("vec", T::U16x8), ("lane", T::I64)], "UMOV Wd, Vn.H[lane]", "Extract lane `lane` (`0..=7`).").imm(1, 0, 7).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::NeonLaneU32, "neon", "lane_u32", T::U32, &[("vec", T::U32x4), ("lane", T::I64)], "UMOV Wd, Vn.S[lane]", "Extract lane `lane` (`0..=3`).").imm(1, 0, 3).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::NeonLaneU64, "neon", "lane_u64", T::U64, &[("vec", T::U64x2), ("lane", T::I64)], "UMOV Xd, Vn.D[lane]", "Extract lane `lane` (`0..=1`).").imm(1, 0, 1).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::NeonLaneF32, "neon", "lane_f32", T::F32, &[("vec", T::F32x4), ("lane", T::I64)], "DUP Sd, Vn.S[lane]", "Extract lane `lane` (`0..=3`).").imm(1, 0, 3).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::NeonLaneF64, "neon", "lane_f64", T::F64, &[("vec", T::F64x2), ("lane", T::I64)], "DUP Dd, Vn.D[lane]", "Extract lane `lane` (`0..=1`).").imm(1, 0, 1).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::NeonSetLaneU8, "neon", "set_lane_u8", T::U8x16, &[("vec", T::U8x16), ("val", T::U8), ("lane", T::I64)], "INS Vd.B[lane], Wn", "Insert `val` into lane `lane` (`0..=15`).").tied_arg0().imm(2, 0, 15).lower(L::VInsertLane),
        AsmIntrinsicMeta::new(I::NeonSetLaneU16, "neon", "set_lane_u16", T::U16x8, &[("vec", T::U16x8), ("val", T::U16), ("lane", T::I64)], "INS Vd.H[lane], Wn", "Insert `val` into lane `lane` (`0..=7`).").tied_arg0().imm(2, 0, 7).lower(L::VInsertLane),
        AsmIntrinsicMeta::new(I::NeonSetLaneU32, "neon", "set_lane_u32", T::U32x4, &[("vec", T::U32x4), ("val", T::U32), ("lane", T::I64)], "INS Vd.S[lane], Wn", "Insert `val` into lane `lane` (`0..=3`).").tied_arg0().imm(2, 0, 3).lower(L::VInsertLane),
        AsmIntrinsicMeta::new(I::NeonSetLaneU64, "neon", "set_lane_u64", T::U64x2, &[("vec", T::U64x2), ("val", T::U64), ("lane", T::I64)], "INS Vd.D[lane], Xn", "Insert `val` into lane `lane` (`0..=1`).").tied_arg0().imm(2, 0, 1).lower(L::VInsertLane),
        AsmIntrinsicMeta::new(I::NeonSetLaneF32, "neon", "set_lane_f32", T::F32x4, &[("vec", T::F32x4), ("val", T::F32), ("lane", T::I64)], "INS Vd.S[lane], Vn.S[0]", "Insert `val` into lane `lane` (`0..=3`).").tied_arg0().imm(2, 0, 3).lower(L::VInsertLane),
        AsmIntrinsicMeta::new(I::NeonSetLaneF64, "neon", "set_lane_f64", T::F64x2, &[("vec", T::F64x2), ("val", T::F64), ("lane", T::I64)], "INS Vd.D[lane], Vn.D[0]", "Insert `val` into lane `lane` (`0..=1`).").tied_arg0().imm(2, 0, 1).lower(L::VInsertLane),

        // Integer arithmetic
        AsmIntrinsicMeta::new(I::NeonAddU8, "neon", "add_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "ADD Vd.16B, Vn.16B, Vm.16B", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::NeonAddU16, "neon", "add_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "ADD Vd.8H, Vn.8H, Vm.8H", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::NeonAddU32, "neon", "add_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "ADD Vd.4S, Vn.4S, Vm.4S", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::NeonAddU64, "neon", "add_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "ADD Vd.2D, Vn.2D, Vm.2D", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::NeonSubU8, "neon", "sub_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "SUB Vd.16B, Vn.16B, Vm.16B", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::NeonSubU16, "neon", "sub_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "SUB Vd.8H, Vn.8H, Vm.8H", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::NeonSubU32, "neon", "sub_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "SUB Vd.4S, Vn.4S, Vm.4S", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::NeonSubU64, "neon", "sub_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "SUB Vd.2D, Vn.2D, Vm.2D", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::NeonMulU8, "neon", "mul_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "MUL Vd.16B, Vn.16B, Vm.16B", "Lane-wise wrapping `a * b`.").lower(L::VMul),
        AsmIntrinsicMeta::new(I::NeonMulU16, "neon", "mul_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "MUL Vd.8H, Vn.8H, Vm.8H", "Lane-wise wrapping `a * b`.").lower(L::VMul),
        AsmIntrinsicMeta::new(I::NeonMulU32, "neon", "mul_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "MUL Vd.4S, Vn.4S, Vm.4S", "Lane-wise wrapping `a * b`.").lower(L::VMul),
        AsmIntrinsicMeta::new(I::NeonMlaU8, "neon", "mla_u8", T::U8x16, &[("acc", T::U8x16), ("a", T::U8x16), ("b", T::U8x16)], "MLA Vd.16B, Vn.16B, Vm.16B", "Lane-wise wrapping `acc + a * b`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonMlaU16, "neon", "mla_u16", T::U16x8, &[("acc", T::U16x8), ("a", T::U16x8), ("b", T::U16x8)], "MLA Vd.8H, Vn.8H, Vm.8H", "Lane-wise wrapping `acc + a * b`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonMlaU32, "neon", "mla_u32", T::U32x4, &[("acc", T::U32x4), ("a", T::U32x4), ("b", T::U32x4)], "MLA Vd.4S, Vn.4S, Vm.4S", "Lane-wise wrapping `acc + a * b`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonMlsU8, "neon", "mls_u8", T::U8x16, &[("acc", T::U8x16), ("a", T::U8x16), ("b", T::U8x16)], "MLS Vd.16B, Vn.16B, Vm.16B", "Lane-wise wrapping `acc - a * b`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonMlsU16, "neon", "mls_u16", T::U16x8, &[("acc", T::U16x8), ("a", T::U16x8), ("b", T::U16x8)], "MLS Vd.8H, Vn.8H, Vm.8H", "Lane-wise wrapping `acc - a * b`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonMlsU32, "neon", "mls_u32", T::U32x4, &[("acc", T::U32x4), ("a", T::U32x4), ("b", T::U32x4)], "MLS Vd.4S, Vn.4S, Vm.4S", "Lane-wise wrapping `acc - a * b`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonNegI8, "neon", "neg_i8", T::U8x16, &[("a", T::U8x16)], "NEG Vd.16B, Vn.16B", "Lane-wise two's-complement `-a`.").lower(L::VNeg),
        AsmIntrinsicMeta::new(I::NeonNegI16, "neon", "neg_i16", T::U16x8, &[("a", T::U16x8)], "NEG Vd.8H, Vn.8H", "Lane-wise two's-complement `-a`.").lower(L::VNeg),
        AsmIntrinsicMeta::new(I::NeonNegI32, "neon", "neg_i32", T::U32x4, &[("a", T::U32x4)], "NEG Vd.4S, Vn.4S", "Lane-wise two's-complement `-a`.").lower(L::VNeg),
        AsmIntrinsicMeta::new(I::NeonNegI64, "neon", "neg_i64", T::U64x2, &[("a", T::U64x2)], "NEG Vd.2D, Vn.2D", "Lane-wise two's-complement `-a`.").lower(L::VNeg),
        AsmIntrinsicMeta::new(I::NeonAbsI8, "neon", "abs_i8", T::U8x16, &[("a", T::U8x16)], "ABS Vd.16B, Vn.16B", "Lane-wise signed absolute value `|a|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::NeonAbsI16, "neon", "abs_i16", T::U16x8, &[("a", T::U16x8)], "ABS Vd.8H, Vn.8H", "Lane-wise signed absolute value `|a|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::NeonAbsI32, "neon", "abs_i32", T::U32x4, &[("a", T::U32x4)], "ABS Vd.4S, Vn.4S", "Lane-wise signed absolute value `|a|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::NeonAbsI64, "neon", "abs_i64", T::U64x2, &[("a", T::U64x2)], "ABS Vd.2D, Vn.2D", "Lane-wise signed absolute value `|a|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::NeonUqaddU8, "neon", "uqadd_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "UQADD Vd.16B, Vn.16B, Vm.16B", "Unsigned saturating add `sat_u8(a + b)`.").lower(L::VUAddSat),
        AsmIntrinsicMeta::new(I::NeonUqaddU16, "neon", "uqadd_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "UQADD Vd.8H, Vn.8H, Vm.8H", "Unsigned saturating add `sat_u16(a + b)`.").lower(L::VUAddSat),
        AsmIntrinsicMeta::new(I::NeonUqaddU32, "neon", "uqadd_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "UQADD Vd.4S, Vn.4S, Vm.4S", "Unsigned saturating add `sat_u32(a + b)`.").lower(L::VUAddSat),
        AsmIntrinsicMeta::new(I::NeonUqaddU64, "neon", "uqadd_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "UQADD Vd.2D, Vn.2D, Vm.2D", "Unsigned saturating add `sat_u64(a + b)`.").lower(L::VUAddSat),
        AsmIntrinsicMeta::new(I::NeonSqaddI8, "neon", "sqadd_i8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "SQADD Vd.16B, Vn.16B, Vm.16B", "Signed saturating add `sat_i8(a + b)`.").lower(L::VSAddSat),
        AsmIntrinsicMeta::new(I::NeonSqaddI16, "neon", "sqadd_i16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "SQADD Vd.8H, Vn.8H, Vm.8H", "Signed saturating add `sat_i16(a + b)`.").lower(L::VSAddSat),
        AsmIntrinsicMeta::new(I::NeonSqaddI32, "neon", "sqadd_i32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "SQADD Vd.4S, Vn.4S, Vm.4S", "Signed saturating add `sat_i32(a + b)`.").lower(L::VSAddSat),
        AsmIntrinsicMeta::new(I::NeonSqaddI64, "neon", "sqadd_i64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "SQADD Vd.2D, Vn.2D, Vm.2D", "Signed saturating add `sat_i64(a + b)`.").lower(L::VSAddSat),
        AsmIntrinsicMeta::new(I::NeonUqsubU8, "neon", "uqsub_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "UQSUB Vd.16B, Vn.16B, Vm.16B", "Unsigned saturating subtract `sat_u8(a - b)`.").lower(L::VUSubSat),
        AsmIntrinsicMeta::new(I::NeonUqsubU16, "neon", "uqsub_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "UQSUB Vd.8H, Vn.8H, Vm.8H", "Unsigned saturating subtract `sat_u16(a - b)`.").lower(L::VUSubSat),
        AsmIntrinsicMeta::new(I::NeonUqsubU32, "neon", "uqsub_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "UQSUB Vd.4S, Vn.4S, Vm.4S", "Unsigned saturating subtract `sat_u32(a - b)`.").lower(L::VUSubSat),
        AsmIntrinsicMeta::new(I::NeonUqsubU64, "neon", "uqsub_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "UQSUB Vd.2D, Vn.2D, Vm.2D", "Unsigned saturating subtract `sat_u64(a - b)`.").lower(L::VUSubSat),
        AsmIntrinsicMeta::new(I::NeonSqsubI8, "neon", "sqsub_i8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "SQSUB Vd.16B, Vn.16B, Vm.16B", "Signed saturating subtract `sat_i8(a - b)`.").lower(L::VSSubSat),
        AsmIntrinsicMeta::new(I::NeonSqsubI16, "neon", "sqsub_i16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "SQSUB Vd.8H, Vn.8H, Vm.8H", "Signed saturating subtract `sat_i16(a - b)`.").lower(L::VSSubSat),
        AsmIntrinsicMeta::new(I::NeonSqsubI32, "neon", "sqsub_i32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "SQSUB Vd.4S, Vn.4S, Vm.4S", "Signed saturating subtract `sat_i32(a - b)`.").lower(L::VSSubSat),
        AsmIntrinsicMeta::new(I::NeonSqsubI64, "neon", "sqsub_i64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "SQSUB Vd.2D, Vn.2D, Vm.2D", "Signed saturating subtract `sat_i64(a - b)`.").lower(L::VSSubSat),

        // Widening & narrowing
        AsmIntrinsicMeta::new(I::NeonUmullLoU8, "neon", "umull_lo_u8", T::U16x8, &[("a", T::U8x16), ("b", T::U8x16)], "UMULL Vd.8H, Vn.8B, Vm.8B", "Widening unsigned multiply on lower 8 bytes."),
        AsmIntrinsicMeta::new(I::NeonUmullHiU8, "neon", "umull_hi_u8", T::U16x8, &[("a", T::U8x16), ("b", T::U8x16)], "UMULL2 Vd.8H, Vn.16B, Vm.16B", "Widening unsigned multiply on upper 8 bytes."),
        AsmIntrinsicMeta::new(I::NeonUmullLoU16, "neon", "umull_lo_u16", T::U32x4, &[("a", T::U16x8), ("b", T::U16x8)], "UMULL Vd.4S, Vn.4H, Vm.4H", "Widening unsigned multiply on lower 4 `u16` lanes."),
        AsmIntrinsicMeta::new(I::NeonUmullHiU16, "neon", "umull_hi_u16", T::U32x4, &[("a", T::U16x8), ("b", T::U16x8)], "UMULL2 Vd.4S, Vn.8H, Vm.8H", "Widening unsigned multiply on upper 4 `u16` lanes."),
        AsmIntrinsicMeta::new(I::NeonUmullLoU32, "neon", "umull_lo_u32", T::U64x2, &[("a", T::U32x4), ("b", T::U32x4)], "UMULL Vd.2D, Vn.2S, Vm.2S", "Widening unsigned multiply on lower 2 `u32` lanes."),
        AsmIntrinsicMeta::new(I::NeonUmullHiU32, "neon", "umull_hi_u32", T::U64x2, &[("a", T::U32x4), ("b", T::U32x4)], "UMULL2 Vd.2D, Vn.4S, Vm.4S", "Widening unsigned multiply on upper 2 `u32` lanes."),
        AsmIntrinsicMeta::new(I::NeonSmullLoI8, "neon", "smull_lo_i8", T::U16x8, &[("a", T::U8x16), ("b", T::U8x16)], "SMULL Vd.8H, Vn.8B, Vm.8B", "Widening signed multiply on lower 8 bytes."),
        AsmIntrinsicMeta::new(I::NeonSmullHiI8, "neon", "smull_hi_i8", T::U16x8, &[("a", T::U8x16), ("b", T::U8x16)], "SMULL2 Vd.8H, Vn.16B, Vm.16B", "Widening signed multiply on upper 8 bytes."),
        AsmIntrinsicMeta::new(I::NeonSmullLoI16, "neon", "smull_lo_i16", T::U32x4, &[("a", T::U16x8), ("b", T::U16x8)], "SMULL Vd.4S, Vn.4H, Vm.4H", "Widening signed multiply on lower 4 `i16` lanes."),
        AsmIntrinsicMeta::new(I::NeonSmullHiI16, "neon", "smull_hi_i16", T::U32x4, &[("a", T::U16x8), ("b", T::U16x8)], "SMULL2 Vd.4S, Vn.8H, Vm.8H", "Widening signed multiply on upper 4 `i16` lanes."),
        AsmIntrinsicMeta::new(I::NeonSmullLoI32, "neon", "smull_lo_i32", T::U64x2, &[("a", T::U32x4), ("b", T::U32x4)], "SMULL Vd.2D, Vn.2S, Vm.2S", "Widening signed multiply on lower 2 `i32` lanes."),
        AsmIntrinsicMeta::new(I::NeonSmullHiI32, "neon", "smull_hi_i32", T::U64x2, &[("a", T::U32x4), ("b", T::U32x4)], "SMULL2 Vd.2D, Vn.4S, Vm.4S", "Widening signed multiply on upper 2 `i32` lanes."),
        AsmIntrinsicMeta::new(I::NeonUmlalLoU8, "neon", "umlal_lo_u8", T::U16x8, &[("acc", T::U16x8), ("a", T::U8x16), ("b", T::U8x16)], "UMLAL Vd.8H, Vn.8B, Vm.8B", "Widening unsigned multiply-add on lower 8 bytes: `acc + a[0..8] * b[0..8]`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonUmlalHiU8, "neon", "umlal_hi_u8", T::U16x8, &[("acc", T::U16x8), ("a", T::U8x16), ("b", T::U8x16)], "UMLAL2 Vd.8H, Vn.16B, Vm.16B", "Widening unsigned multiply-add on upper 8 bytes: `acc + a[8..16] * b[8..16]`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonUmlalLoU16, "neon", "umlal_lo_u16", T::U32x4, &[("acc", T::U32x4), ("a", T::U16x8), ("b", T::U16x8)], "UMLAL Vd.4S, Vn.4H, Vm.4H", "Widening unsigned multiply-add on lower 4 `u16` lanes.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonUmlalHiU16, "neon", "umlal_hi_u16", T::U32x4, &[("acc", T::U32x4), ("a", T::U16x8), ("b", T::U16x8)], "UMLAL2 Vd.4S, Vn.8H, Vm.8H", "Widening unsigned multiply-add on upper 4 `u16` lanes.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonUmlalLoU32, "neon", "umlal_lo_u32", T::U64x2, &[("acc", T::U64x2), ("a", T::U32x4), ("b", T::U32x4)], "UMLAL Vd.2D, Vn.2S, Vm.2S", "Widening unsigned multiply-add on lower 2 `u32` lanes.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonUmlalHiU32, "neon", "umlal_hi_u32", T::U64x2, &[("acc", T::U64x2), ("a", T::U32x4), ("b", T::U32x4)], "UMLAL2 Vd.2D, Vn.4S, Vm.4S", "Widening unsigned multiply-add on upper 2 `u32` lanes.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonSmlalLoI8, "neon", "smlal_lo_i8", T::U16x8, &[("acc", T::U16x8), ("a", T::U8x16), ("b", T::U8x16)], "SMLAL Vd.8H, Vn.8B, Vm.8B", "Widening signed multiply-add on lower 8 bytes.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonSmlalHiI8, "neon", "smlal_hi_i8", T::U16x8, &[("acc", T::U16x8), ("a", T::U8x16), ("b", T::U8x16)], "SMLAL2 Vd.8H, Vn.16B, Vm.16B", "Widening signed multiply-add on upper 8 bytes.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonSmlalLoI16, "neon", "smlal_lo_i16", T::U32x4, &[("acc", T::U32x4), ("a", T::U16x8), ("b", T::U16x8)], "SMLAL Vd.4S, Vn.4H, Vm.4H", "Widening signed multiply-add on lower 4 `i16` lanes.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonSmlalHiI16, "neon", "smlal_hi_i16", T::U32x4, &[("acc", T::U32x4), ("a", T::U16x8), ("b", T::U16x8)], "SMLAL2 Vd.4S, Vn.8H, Vm.8H", "Widening signed multiply-add on upper 4 `i16` lanes.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonSmlalLoI32, "neon", "smlal_lo_i32", T::U64x2, &[("acc", T::U64x2), ("a", T::U32x4), ("b", T::U32x4)], "SMLAL Vd.2D, Vn.2S, Vm.2S", "Widening signed multiply-add on lower 2 `i32` lanes.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonSmlalHiI32, "neon", "smlal_hi_i32", T::U64x2, &[("acc", T::U64x2), ("a", T::U32x4), ("b", T::U32x4)], "SMLAL2 Vd.2D, Vn.4S, Vm.4S", "Widening signed multiply-add on upper 2 `i32` lanes.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonUaddlLoU8, "neon", "uaddl_lo_u8", T::U16x8, &[("a", T::U8x16), ("b", T::U8x16)], "UADDL Vd.8H, Vn.8B, Vm.8B", "Widening unsigned add on lower 8 bytes."),
        AsmIntrinsicMeta::new(I::NeonUaddlHiU8, "neon", "uaddl_hi_u8", T::U16x8, &[("a", T::U8x16), ("b", T::U8x16)], "UADDL2 Vd.8H, Vn.16B, Vm.16B", "Widening unsigned add on upper 8 bytes."),
        AsmIntrinsicMeta::new(I::NeonUaddlLoU16, "neon", "uaddl_lo_u16", T::U32x4, &[("a", T::U16x8), ("b", T::U16x8)], "UADDL Vd.4S, Vn.4H, Vm.4H", "Widening unsigned add on lower 4 `u16` lanes."),
        AsmIntrinsicMeta::new(I::NeonUaddlHiU16, "neon", "uaddl_hi_u16", T::U32x4, &[("a", T::U16x8), ("b", T::U16x8)], "UADDL2 Vd.4S, Vn.8H, Vm.8H", "Widening unsigned add on upper 4 `u16` lanes."),
        AsmIntrinsicMeta::new(I::NeonUaddlLoU32, "neon", "uaddl_lo_u32", T::U64x2, &[("a", T::U32x4), ("b", T::U32x4)], "UADDL Vd.2D, Vn.2S, Vm.2S", "Widening unsigned add on lower 2 `u32` lanes."),
        AsmIntrinsicMeta::new(I::NeonUaddlHiU32, "neon", "uaddl_hi_u32", T::U64x2, &[("a", T::U32x4), ("b", T::U32x4)], "UADDL2 Vd.2D, Vn.4S, Vm.4S", "Widening unsigned add on upper 2 `u32` lanes."),
        AsmIntrinsicMeta::new(I::NeonXtnLoU16, "neon", "xtn_lo_u16", T::U8x16, &[("src", T::U16x8)], "XTN Vd.8B, Vn.8H", "Truncate `u16x8` into lower 8 bytes."),
        AsmIntrinsicMeta::new(I::NeonXtnHiU16, "neon", "xtn_hi_u16", T::U8x16, &[("lo", T::U8x16), ("src", T::U16x8)], "XTN2 Vd.16B, Vn.8H", "Truncate `u16x8` into upper 8 bytes of `lo`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonXtnLoU32, "neon", "xtn_lo_u32", T::U16x8, &[("src", T::U32x4)], "XTN Vd.4H, Vn.4S", "Truncate `u32x4` into lower 4 `u16` lanes."),
        AsmIntrinsicMeta::new(I::NeonXtnHiU32, "neon", "xtn_hi_u32", T::U16x8, &[("lo", T::U16x8), ("src", T::U32x4)], "XTN2 Vd.8H, Vn.4S", "Truncate `u32x4` into upper 4 `u16` lanes of `lo`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonXtnLoU64, "neon", "xtn_lo_u64", T::U32x4, &[("src", T::U64x2)], "XTN Vd.2S, Vn.2D", "Truncate `u64x2` into lower 2 `u32` lanes."),
        AsmIntrinsicMeta::new(I::NeonXtnHiU64, "neon", "xtn_hi_u64", T::U32x4, &[("lo", T::U32x4), ("src", T::U64x2)], "XTN2 Vd.4S, Vn.2D", "Truncate `u64x2` into upper 2 `u32` lanes of `lo`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonUqxtnLoU16, "neon", "uqxtn_lo_u16", T::U8x16, &[("src", T::U16x8)], "UQXTN Vd.8B, Vn.8H", "Unsigned saturating narrow `u16x8` into lower 8 bytes."),
        AsmIntrinsicMeta::new(I::NeonUqxtnHiU16, "neon", "uqxtn_hi_u16", T::U8x16, &[("lo", T::U8x16), ("src", T::U16x8)], "UQXTN2 Vd.16B, Vn.8H", "Unsigned saturating narrow `u16x8` into upper 8 bytes of `lo`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonUqxtnLoU32, "neon", "uqxtn_lo_u32", T::U16x8, &[("src", T::U32x4)], "UQXTN Vd.4H, Vn.4S", "Unsigned saturating narrow `u32x4` into lower 4 `u16` lanes."),
        AsmIntrinsicMeta::new(I::NeonUqxtnHiU32, "neon", "uqxtn_hi_u32", T::U16x8, &[("lo", T::U16x8), ("src", T::U32x4)], "UQXTN2 Vd.8H, Vn.4S", "Unsigned saturating narrow `u32x4` into upper 4 `u16` lanes of `lo`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonUqxtnLoU64, "neon", "uqxtn_lo_u64", T::U32x4, &[("src", T::U64x2)], "UQXTN Vd.2S, Vn.2D", "Unsigned saturating narrow `u64x2` into lower 2 `u32` lanes."),
        AsmIntrinsicMeta::new(I::NeonUqxtnHiU64, "neon", "uqxtn_hi_u64", T::U32x4, &[("lo", T::U32x4), ("src", T::U64x2)], "UQXTN2 Vd.4S, Vn.2D", "Unsigned saturating narrow `u64x2` into upper 2 `u32` lanes of `lo`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonShrnLoU16, "neon", "shrn_lo_u16", T::U8x16, &[("src", T::U16x8), ("shift", T::I64)], "SHRN Vd.8B, Vn.8H, #imm", "Shift `u16x8` right by `shift` (`1..=8`) and narrow into lower 8 bytes.").imm(1, 1, 8),
        AsmIntrinsicMeta::new(I::NeonShrnHiU16, "neon", "shrn_hi_u16", T::U8x16, &[("lo", T::U8x16), ("src", T::U16x8), ("shift", T::I64)], "SHRN2 Vd.16B, Vn.8H, #imm", "Shift `u16x8` right by `shift` (`1..=8`) and narrow into upper 8 bytes of `lo`.").tied_arg0().imm(2, 1, 8),
        AsmIntrinsicMeta::new(I::NeonShrnLoU32, "neon", "shrn_lo_u32", T::U16x8, &[("src", T::U32x4), ("shift", T::I64)], "SHRN Vd.4H, Vn.4S, #imm", "Shift `u32x4` right by `shift` (`1..=16`) and narrow into lower 4 `u16` lanes.").imm(1, 1, 16),
        AsmIntrinsicMeta::new(I::NeonShrnHiU32, "neon", "shrn_hi_u32", T::U16x8, &[("lo", T::U16x8), ("src", T::U32x4), ("shift", T::I64)], "SHRN2 Vd.8H, Vn.4S, #imm", "Shift `u32x4` right by `shift` (`1..=16`) and narrow into upper 4 `u16` lanes of `lo`.").tied_arg0().imm(2, 1, 16),
        AsmIntrinsicMeta::new(I::NeonShrnLoU64, "neon", "shrn_lo_u64", T::U32x4, &[("src", T::U64x2), ("shift", T::I64)], "SHRN Vd.2S, Vn.2D, #imm", "Shift `u64x2` right by `shift` (`1..=32`) and narrow into lower 2 `u32` lanes.").imm(1, 1, 32),
        AsmIntrinsicMeta::new(I::NeonShrnHiU64, "neon", "shrn_hi_u64", T::U32x4, &[("lo", T::U32x4), ("src", T::U64x2), ("shift", T::I64)], "SHRN2 Vd.4S, Vn.2D, #imm", "Shift `u64x2` right by `shift` (`1..=32`) and narrow into upper 2 `u32` lanes of `lo`.").tied_arg0().imm(2, 1, 32),

        // Float arithmetic & rounding & conversions
        AsmIntrinsicMeta::new(I::NeonFaddF32, "neon", "fadd_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "FADD Vd.4S, Vn.4S, Vm.4S", "Lane-wise `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::NeonFaddF64, "neon", "fadd_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "FADD Vd.2D, Vn.2D, Vm.2D", "Lane-wise `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::NeonFsubF32, "neon", "fsub_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "FSUB Vd.4S, Vn.4S, Vm.4S", "Lane-wise `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::NeonFsubF64, "neon", "fsub_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "FSUB Vd.2D, Vn.2D, Vm.2D", "Lane-wise `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::NeonFmulF32, "neon", "fmul_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "FMUL Vd.4S, Vn.4S, Vm.4S", "Lane-wise `a * b`.").lower(L::VMul),
        AsmIntrinsicMeta::new(I::NeonFmulF64, "neon", "fmul_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "FMUL Vd.2D, Vn.2D, Vm.2D", "Lane-wise `a * b`.").lower(L::VMul),
        AsmIntrinsicMeta::new(I::NeonFdivF32, "neon", "fdiv_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "FDIV Vd.4S, Vn.4S, Vm.4S", "Lane-wise `a / b`.").lower(L::VDiv),
        AsmIntrinsicMeta::new(I::NeonFdivF64, "neon", "fdiv_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "FDIV Vd.2D, Vn.2D, Vm.2D", "Lane-wise `a / b`.").lower(L::VDiv),
        AsmIntrinsicMeta::new(I::NeonFmlaF32, "neon", "fmla_f32", T::F32x4, &[("acc", T::F32x4), ("a", T::F32x4), ("b", T::F32x4)], "FMLA Vd.4S, Vn.4S, Vm.4S", "Lane-wise fused multiply-add `acc + a * b`.").tied_arg0().lower(L::VFma),
        AsmIntrinsicMeta::new(I::NeonFmlaF64, "neon", "fmla_f64", T::F64x2, &[("acc", T::F64x2), ("a", T::F64x2), ("b", T::F64x2)], "FMLA Vd.2D, Vn.2D, Vm.2D", "Lane-wise fused multiply-add `acc + a * b`.").tied_arg0().lower(L::VFma),
        AsmIntrinsicMeta::new(I::NeonFmlsF32, "neon", "fmls_f32", T::F32x4, &[("acc", T::F32x4), ("a", T::F32x4), ("b", T::F32x4)], "FMLS Vd.4S, Vn.4S, Vm.4S", "Lane-wise fused multiply-subtract `acc - a * b`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonFmlsF64, "neon", "fmls_f64", T::F64x2, &[("acc", T::F64x2), ("a", T::F64x2), ("b", T::F64x2)], "FMLS Vd.2D, Vn.2D, Vm.2D", "Lane-wise fused multiply-subtract `acc - a * b`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonFabsF32, "neon", "fabs_f32", T::F32x4, &[("a", T::F32x4)], "FABS Vd.4S, Vn.4S", "Lane-wise `|a|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::NeonFabsF64, "neon", "fabs_f64", T::F64x2, &[("a", T::F64x2)], "FABS Vd.2D, Vn.2D", "Lane-wise `|a|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::NeonFnegF32, "neon", "fneg_f32", T::F32x4, &[("a", T::F32x4)], "FNEG Vd.4S, Vn.4S", "Lane-wise `-a`.").lower(L::VNeg),
        AsmIntrinsicMeta::new(I::NeonFnegF64, "neon", "fneg_f64", T::F64x2, &[("a", T::F64x2)], "FNEG Vd.2D, Vn.2D", "Lane-wise `-a`.").lower(L::VNeg),
        AsmIntrinsicMeta::new(I::NeonFsqrtF32, "neon", "fsqrt_f32", T::F32x4, &[("a", T::F32x4)], "FSQRT Vd.4S, Vn.4S", "Lane-wise `sqrt(a)`.").lower(L::VSqrt),
        AsmIntrinsicMeta::new(I::NeonFsqrtF64, "neon", "fsqrt_f64", T::F64x2, &[("a", T::F64x2)], "FSQRT Vd.2D, Vn.2D", "Lane-wise `sqrt(a)`.").lower(L::VSqrt),
        AsmIntrinsicMeta::new(I::NeonFrintnF32, "neon", "frintn_f32", T::F32x4, &[("a", T::F32x4)], "FRINTN Vd.4S, Vn.4S", "Round to nearest integer, ties to even."),
        AsmIntrinsicMeta::new(I::NeonFrintnF64, "neon", "frintn_f64", T::F64x2, &[("a", T::F64x2)], "FRINTN Vd.2D, Vn.2D", "Round to nearest integer, ties to even."),
        AsmIntrinsicMeta::new(I::NeonFrintmF32, "neon", "frintm_f32", T::F32x4, &[("a", T::F32x4)], "FRINTM Vd.4S, Vn.4S", "Round toward `-Inf` (`floor`)."),
        AsmIntrinsicMeta::new(I::NeonFrintmF64, "neon", "frintm_f64", T::F64x2, &[("a", T::F64x2)], "FRINTM Vd.2D, Vn.2D", "Round toward `-Inf` (`floor`)."),
        AsmIntrinsicMeta::new(I::NeonFrintpF32, "neon", "frintp_f32", T::F32x4, &[("a", T::F32x4)], "FRINTP Vd.4S, Vn.4S", "Round toward `+Inf` (`ceil`)."),
        AsmIntrinsicMeta::new(I::NeonFrintpF64, "neon", "frintp_f64", T::F64x2, &[("a", T::F64x2)], "FRINTP Vd.2D, Vn.2D", "Round toward `+Inf` (`ceil`)."),
        AsmIntrinsicMeta::new(I::NeonFrintzF32, "neon", "frintz_f32", T::F32x4, &[("a", T::F32x4)], "FRINTZ Vd.4S, Vn.4S", "Round toward zero (`trunc`)."),
        AsmIntrinsicMeta::new(I::NeonFrintzF64, "neon", "frintz_f64", T::F64x2, &[("a", T::F64x2)], "FRINTZ Vd.2D, Vn.2D", "Round toward zero (`trunc`)."),
        AsmIntrinsicMeta::new(I::NeonFcvtzsI32, "neon", "fcvtzs_i32", T::U32x4, &[("a", T::F32x4)], "FCVTZS Vd.4S, Vn.4S", "Truncate `f32x4` to signed 32-bit ints.").lower(L::VCast { signed: true }),
        AsmIntrinsicMeta::new(I::NeonFcvtzuU32, "neon", "fcvtzu_u32", T::U32x4, &[("a", T::F32x4)], "FCVTZU Vd.4S, Vn.4S", "Truncate `f32x4` to unsigned 32-bit ints.").lower(L::VCast { signed: false }),
        AsmIntrinsicMeta::new(I::NeonScvtfF32, "neon", "scvtf_f32", T::F32x4, &[("a", T::U32x4)], "SCVTF Vd.4S, Vn.4S", "Convert signed 32-bit ints to `f32x4`.").lower(L::VCast { signed: true }),
        AsmIntrinsicMeta::new(I::NeonUcvtfF32, "neon", "ucvtf_f32", T::F32x4, &[("a", T::U32x4)], "UCVTF Vd.4S, Vn.4S", "Convert unsigned 32-bit ints to `f32x4`.").lower(L::VCast { signed: false }),
        AsmIntrinsicMeta::new(I::NeonFcvtzsI64, "neon", "fcvtzs_i64", T::U64x2, &[("a", T::F64x2)], "FCVTZS Vd.2D, Vn.2D", "Truncate `f64x2` to signed 64-bit ints.").lower(L::VCast { signed: true }),
        AsmIntrinsicMeta::new(I::NeonFcvtzuU64, "neon", "fcvtzu_u64", T::U64x2, &[("a", T::F64x2)], "FCVTZU Vd.2D, Vn.2D", "Truncate `f64x2` to unsigned 64-bit ints.").lower(L::VCast { signed: false }),
        AsmIntrinsicMeta::new(I::NeonScvtfF64, "neon", "scvtf_f64", T::F64x2, &[("a", T::U64x2)], "SCVTF Vd.2D, Vn.2D", "Convert signed 64-bit ints to `f64x2`.").lower(L::VCast { signed: true }),
        AsmIntrinsicMeta::new(I::NeonUcvtfF64, "neon", "ucvtf_f64", T::F64x2, &[("a", T::U64x2)], "UCVTF Vd.2D, Vn.2D", "Convert unsigned 64-bit ints to `f64x2`.").lower(L::VCast { signed: false }),

        // Bitwise, shifts & bit-ops
        AsmIntrinsicMeta::new(I::NeonAnd, "neon", "and", T::SameV128, &[("a", T::SameV128), ("b", T::SameV128)], "AND Vd.16B, Vn.16B, Vm.16B", "Bitwise AND `a & b` (any 128-bit vector).").lower(L::VAnd),
        AsmIntrinsicMeta::new(I::NeonOr, "neon", "orr", T::SameV128, &[("a", T::SameV128), ("b", T::SameV128)], "ORR Vd.16B, Vn.16B, Vm.16B", "Bitwise OR `a | b` (any 128-bit vector).").lower(L::VOr),
        AsmIntrinsicMeta::new(I::NeonXor, "neon", "xor", T::SameV128, &[("a", T::SameV128), ("b", T::SameV128)], "EOR Vd.16B, Vn.16B, Vm.16B", "Bitwise XOR `a ^ b` (any 128-bit vector).").lower(L::VXor),
        AsmIntrinsicMeta::new(I::NeonBic, "neon", "bic", T::SameV128, &[("a", T::SameV128), ("b", T::SameV128)], "BIC Vd.16B, Vn.16B, Vm.16B", "Bitwise clear `a & ~b` (any 128-bit vector)."),
        AsmIntrinsicMeta::new(I::NeonNot, "neon", "not", T::SameV128, &[("a", T::SameV128)], "NOT Vd.16B, Vn.16B", "Bitwise NOT `~a` (any 128-bit vector).").lower(L::VNot),
        AsmIntrinsicMeta::new(I::NeonAndU32, "neon", "and_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "AND Vd.16B, Vn.16B, Vm.16B", "Bitwise AND `a & b`.").lower(L::VAnd),
        AsmIntrinsicMeta::new(I::NeonOrU32, "neon", "or_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "ORR Vd.16B, Vn.16B, Vm.16B", "Bitwise OR `a | b`.").lower(L::VOr),
        AsmIntrinsicMeta::new(I::NeonXorU32, "neon", "xor_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "EOR Vd.16B, Vn.16B, Vm.16B", "Bitwise XOR `a ^ b`.").lower(L::VXor),
        AsmIntrinsicMeta::new(I::NeonShlU8Imm, "neon", "shl_u8", T::U8x16, &[("a", T::U8x16), ("shift", T::I64)], "SHL Vd.16B, Vn.16B, #imm", "Lane-wise left shift by `shift` (`0..=7`).").imm(1, 0, 7).lower(L::VShlImm),
        AsmIntrinsicMeta::new(I::NeonShlU16Imm, "neon", "shl_u16", T::U16x8, &[("a", T::U16x8), ("shift", T::I64)], "SHL Vd.8H, Vn.8H, #imm", "Lane-wise left shift by `shift` (`0..=15`).").imm(1, 0, 15).lower(L::VShlImm),
        AsmIntrinsicMeta::new(I::NeonShlU32Imm, "neon", "shl_u32", T::U32x4, &[("a", T::U32x4), ("shift", T::I64)], "SHL Vd.4S, Vn.4S, #imm", "Lane-wise left shift by `shift` (`0..=31`).").imm(1, 0, 31).lower(L::VShlImm),
        AsmIntrinsicMeta::new(I::NeonShlU64Imm, "neon", "shl_u64", T::U64x2, &[("a", T::U64x2), ("shift", T::I64)], "SHL Vd.2D, Vn.2D, #imm", "Lane-wise left shift by `shift` (`0..=63`).").imm(1, 0, 63).lower(L::VShlImm),
        AsmIntrinsicMeta::new(I::NeonShrU8Imm, "neon", "shr_u8", T::U8x16, &[("a", T::U8x16), ("shift", T::I64)], "USHR Vd.16B, Vn.16B, #imm", "Lane-wise logical right shift by `shift` (`0..=7`).").imm(1, 0, 7).lower(L::VLShrImm),
        AsmIntrinsicMeta::new(I::NeonShrU16Imm, "neon", "shr_u16", T::U16x8, &[("a", T::U16x8), ("shift", T::I64)], "USHR Vd.8H, Vn.8H, #imm", "Lane-wise logical right shift by `shift` (`0..=15`).").imm(1, 0, 15).lower(L::VLShrImm),
        AsmIntrinsicMeta::new(I::NeonShrU32Imm, "neon", "shr_u32", T::U32x4, &[("a", T::U32x4), ("shift", T::I64)], "USHR Vd.4S, Vn.4S, #imm", "Lane-wise logical right shift by `shift` (`0..=31`).").imm(1, 0, 31).lower(L::VLShrImm),
        AsmIntrinsicMeta::new(I::NeonShrU64Imm, "neon", "shr_u64", T::U64x2, &[("a", T::U64x2), ("shift", T::I64)], "USHR Vd.2D, Vn.2D, #imm", "Lane-wise logical right shift by `shift` (`0..=63`).").imm(1, 0, 63).lower(L::VLShrImm),
        AsmIntrinsicMeta::new(I::NeonSshrI8Imm, "neon", "sshr_i8", T::U8x16, &[("a", T::U8x16), ("shift", T::I64)], "SSHR Vd.16B, Vn.16B, #imm", "Lane-wise arithmetic right shift by `shift` (`0..=7`).").imm(1, 0, 7).lower(L::VAShrImm),
        AsmIntrinsicMeta::new(I::NeonSshrI16Imm, "neon", "sshr_i16", T::U16x8, &[("a", T::U16x8), ("shift", T::I64)], "SSHR Vd.8H, Vn.8H, #imm", "Lane-wise arithmetic right shift by `shift` (`0..=15`).").imm(1, 0, 15).lower(L::VAShrImm),
        AsmIntrinsicMeta::new(I::NeonSshrI32Imm, "neon", "sshr_i32", T::U32x4, &[("a", T::U32x4), ("shift", T::I64)], "SSHR Vd.4S, Vn.4S, #imm", "Lane-wise arithmetic right shift by `shift` (`0..=31`).").imm(1, 0, 31).lower(L::VAShrImm),
        AsmIntrinsicMeta::new(I::NeonSshrI64Imm, "neon", "sshr_i64", T::U64x2, &[("a", T::U64x2), ("shift", T::I64)], "SSHR Vd.2D, Vn.2D, #imm", "Lane-wise arithmetic right shift by `shift` (`0..=63`).").imm(1, 0, 63).lower(L::VAShrImm),
        AsmIntrinsicMeta::new(I::NeonCntU8, "neon", "cnt_u8", T::U8x16, &[("a", T::U8x16)], "CNT Vd.16B, Vn.16B", "Per-byte population count (number of set bits in each byte)."),
        AsmIntrinsicMeta::new(I::NeonRev16U8, "neon", "rev16_u8", T::U8x16, &[("a", T::U8x16)], "REV16 Vd.16B, Vn.16B", "Reverse bytes within each 16-bit halfword."),
        AsmIntrinsicMeta::new(I::NeonRev32U8, "neon", "rev32_u8", T::U8x16, &[("a", T::U8x16)], "REV32 Vd.16B, Vn.16B", "Reverse bytes within each 32-bit word."),
        AsmIntrinsicMeta::new(I::NeonRev32U16, "neon", "rev32_u16", T::U16x8, &[("a", T::U16x8)], "REV32 Vd.8H, Vn.8H", "Reverse 16-bit halfwords within each 32-bit word."),
        AsmIntrinsicMeta::new(I::NeonRev64U8, "neon", "rev64_u8", T::U8x16, &[("a", T::U8x16)], "REV64 Vd.16B, Vn.16B", "Reverse bytes within each 64-bit doubleword."),
        AsmIntrinsicMeta::new(I::NeonRev64U16, "neon", "rev64_u16", T::U16x8, &[("a", T::U16x8)], "REV64 Vd.8H, Vn.8H", "Reverse 16-bit halfwords within each 64-bit doubleword."),
        AsmIntrinsicMeta::new(I::NeonRev64U32, "neon", "rev64_u32", T::U32x4, &[("a", T::U32x4)], "REV64 Vd.4S, Vn.4S", "Reverse 32-bit words within each 64-bit doubleword."),

        // Comparisons & branchless select
        AsmIntrinsicMeta::new(I::NeonCmeqU8, "neon", "cmeq_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "CMEQ Vd.16B, Vn.16B, Vm.16B", "Byte equality mask (`0xFF` if equal, else `0x00`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::NeonCmeqU16, "neon", "cmeq_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "CMEQ Vd.8H, Vn.8H, Vm.8H", "16-bit lane equality mask (`0xFFFF` / `0x0000`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::NeonCmeqU32, "neon", "cmeq_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "CMEQ Vd.4S, Vn.4S, Vm.4S", "32-bit lane equality mask (`0xFFFFFFFF` / `0`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::NeonCmeqU64, "neon", "cmeq_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "CMEQ Vd.2D, Vn.2D, Vm.2D", "64-bit lane equality mask (`~0` / `0`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::NeonCmgtI8, "neon", "cmgt_i8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "CMGT Vd.16B, Vn.16B, Vm.16B", "Signed `a > b` lane mask.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::NeonCmgtI16, "neon", "cmgt_i16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "CMGT Vd.8H, Vn.8H, Vm.8H", "Signed `a > b` lane mask.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::NeonCmgtI32, "neon", "cmgt_i32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "CMGT Vd.4S, Vn.4S, Vm.4S", "Signed `a > b` lane mask.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::NeonCmgtI64, "neon", "cmgt_i64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "CMGT Vd.2D, Vn.2D, Vm.2D", "Signed `a > b` lane mask.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::NeonCmgeI8, "neon", "cmge_i8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "CMGE Vd.16B, Vn.16B, Vm.16B", "Signed `a >= b` lane mask.").lower(L::VCmp(ICmpCond::Sge)),
        AsmIntrinsicMeta::new(I::NeonCmgeI16, "neon", "cmge_i16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "CMGE Vd.8H, Vn.8H, Vm.8H", "Signed `a >= b` lane mask.").lower(L::VCmp(ICmpCond::Sge)),
        AsmIntrinsicMeta::new(I::NeonCmgeI32, "neon", "cmge_i32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "CMGE Vd.4S, Vn.4S, Vm.4S", "Signed `a >= b` lane mask.").lower(L::VCmp(ICmpCond::Sge)),
        AsmIntrinsicMeta::new(I::NeonCmgeI64, "neon", "cmge_i64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "CMGE Vd.2D, Vn.2D, Vm.2D", "Signed `a >= b` lane mask.").lower(L::VCmp(ICmpCond::Sge)),
        AsmIntrinsicMeta::new(I::NeonCmhiU8, "neon", "cmhi_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "CMHI Vd.16B, Vn.16B, Vm.16B", "Unsigned `a > b` lane mask.").lower(L::VCmp(ICmpCond::Ugt)),
        AsmIntrinsicMeta::new(I::NeonCmhiU16, "neon", "cmhi_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "CMHI Vd.8H, Vn.8H, Vm.8H", "Unsigned `a > b` lane mask.").lower(L::VCmp(ICmpCond::Ugt)),
        AsmIntrinsicMeta::new(I::NeonCmhiU32, "neon", "cmhi_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "CMHI Vd.4S, Vn.4S, Vm.4S", "Unsigned `a > b` lane mask.").lower(L::VCmp(ICmpCond::Ugt)),
        AsmIntrinsicMeta::new(I::NeonCmhiU64, "neon", "cmhi_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "CMHI Vd.2D, Vn.2D, Vm.2D", "Unsigned `a > b` lane mask.").lower(L::VCmp(ICmpCond::Ugt)),
        AsmIntrinsicMeta::new(I::NeonCmhsU8, "neon", "cmhs_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "CMHS Vd.16B, Vn.16B, Vm.16B", "Unsigned `a >= b` lane mask.").lower(L::VCmp(ICmpCond::Uge)),
        AsmIntrinsicMeta::new(I::NeonCmhsU16, "neon", "cmhs_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "CMHS Vd.8H, Vn.8H, Vm.8H", "Unsigned `a >= b` lane mask.").lower(L::VCmp(ICmpCond::Uge)),
        AsmIntrinsicMeta::new(I::NeonCmhsU32, "neon", "cmhs_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "CMHS Vd.4S, Vn.4S, Vm.4S", "Unsigned `a >= b` lane mask.").lower(L::VCmp(ICmpCond::Uge)),
        AsmIntrinsicMeta::new(I::NeonCmhsU64, "neon", "cmhs_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "CMHS Vd.2D, Vn.2D, Vm.2D", "Unsigned `a >= b` lane mask.").lower(L::VCmp(ICmpCond::Uge)),
        AsmIntrinsicMeta::new(I::NeonFcmeqF32, "neon", "fcmeq_f32", T::U32x4, &[("a", T::F32x4), ("b", T::F32x4)], "FCMEQ Vd.4S, Vn.4S, Vm.4S", "Float `a == b` lane mask (`u32x4`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::NeonFcmeqF64, "neon", "fcmeq_f64", T::U64x2, &[("a", T::F64x2), ("b", T::F64x2)], "FCMEQ Vd.2D, Vn.2D, Vm.2D", "Float `a == b` lane mask (`u64x2`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::NeonFcmgtF32, "neon", "fcmgt_f32", T::U32x4, &[("a", T::F32x4), ("b", T::F32x4)], "FCMGT Vd.4S, Vn.4S, Vm.4S", "Float `a > b` lane mask (`u32x4`).").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::NeonFcmgtF64, "neon", "fcmgt_f64", T::U64x2, &[("a", T::F64x2), ("b", T::F64x2)], "FCMGT Vd.2D, Vn.2D, Vm.2D", "Float `a > b` lane mask (`u64x2`).").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::NeonFcmgeF32, "neon", "fcmge_f32", T::U32x4, &[("a", T::F32x4), ("b", T::F32x4)], "FCMGE Vd.4S, Vn.4S, Vm.4S", "Float `a >= b` lane mask (`u32x4`).").lower(L::VCmp(ICmpCond::Sge)),
        AsmIntrinsicMeta::new(I::NeonFcmgeF64, "neon", "fcmge_f64", T::U64x2, &[("a", T::F64x2), ("b", T::F64x2)], "FCMGE Vd.2D, Vn.2D, Vm.2D", "Float `a >= b` lane mask (`u64x2`).").lower(L::VCmp(ICmpCond::Sge)),
        AsmIntrinsicMeta::new(I::NeonBsl, "neon", "bsl", T::SameV128, &[("mask", T::AnyV128), ("a", T::SameV128), ("b", T::SameV128)], "BSL Vd.16B, Vn.16B, Vm.16B", "Bitwise select `(mask & a) | (~mask & b)` (any 128-bit vector).").lower(L::VSelect),

        // Lane-wise min/max & horizontal reductions
        AsmIntrinsicMeta::new(I::NeonUminU8, "neon", "umin_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "UMIN Vd.16B, Vn.16B, Vm.16B", "Unsigned lane-wise `min(a, b)`.").lower(L::VMin { unsigned: true }),
        AsmIntrinsicMeta::new(I::NeonUminU16, "neon", "umin_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "UMIN Vd.8H, Vn.8H, Vm.8H", "Unsigned lane-wise `min(a, b)`.").lower(L::VMin { unsigned: true }),
        AsmIntrinsicMeta::new(I::NeonUminU32, "neon", "umin_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "UMIN Vd.4S, Vn.4S, Vm.4S", "Unsigned lane-wise `min(a, b)`.").lower(L::VMin { unsigned: true }),
        AsmIntrinsicMeta::new(I::NeonUmaxU8, "neon", "umax_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "UMAX Vd.16B, Vn.16B, Vm.16B", "Unsigned lane-wise `max(a, b)`.").lower(L::VMax { unsigned: true }),
        AsmIntrinsicMeta::new(I::NeonUmaxU16, "neon", "umax_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "UMAX Vd.8H, Vn.8H, Vm.8H", "Unsigned lane-wise `max(a, b)`.").lower(L::VMax { unsigned: true }),
        AsmIntrinsicMeta::new(I::NeonUmaxU32, "neon", "umax_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "UMAX Vd.4S, Vn.4S, Vm.4S", "Unsigned lane-wise `max(a, b)`.").lower(L::VMax { unsigned: true }),
        AsmIntrinsicMeta::new(I::NeonSminI8, "neon", "smin_i8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "SMIN Vd.16B, Vn.16B, Vm.16B", "Signed lane-wise `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::NeonSminI16, "neon", "smin_i16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "SMIN Vd.8H, Vn.8H, Vm.8H", "Signed lane-wise `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::NeonSminI32, "neon", "smin_i32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "SMIN Vd.4S, Vn.4S, Vm.4S", "Signed lane-wise `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::NeonSmaxI8, "neon", "smax_i8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "SMAX Vd.16B, Vn.16B, Vm.16B", "Signed lane-wise `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::NeonSmaxI16, "neon", "smax_i16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "SMAX Vd.8H, Vn.8H, Vm.8H", "Signed lane-wise `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::NeonSmaxI32, "neon", "smax_i32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "SMAX Vd.4S, Vn.4S, Vm.4S", "Signed lane-wise `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::NeonFmaxnmF32, "neon", "fmaxnm_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "FMAXNM Vd.4S, Vn.4S, Vm.4S", "Lane-wise IEEE-754 `maxNum(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::NeonFmaxnmF64, "neon", "fmaxnm_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "FMAXNM Vd.2D, Vn.2D, Vm.2D", "Lane-wise IEEE-754 `maxNum(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::NeonFminnmF32, "neon", "fminnm_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "FMINNM Vd.4S, Vn.4S, Vm.4S", "Lane-wise IEEE-754 `minNum(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::NeonFminnmF64, "neon", "fminnm_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "FMINNM Vd.2D, Vn.2D, Vm.2D", "Lane-wise IEEE-754 `minNum(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::NeonFaddpF32, "neon", "faddp_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "FADDP Vd.4S, Vn.4S, Vm.4S", "Pairwise float add `[a0+a1, a2+a3, b0+b1, b2+b3]`."),
        AsmIntrinsicMeta::new(I::NeonFaddpF64, "neon", "faddp_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "FADDP Vd.2D, Vn.2D, Vm.2D", "Pairwise float add `[a0+a1, b0+b1]`."),
        AsmIntrinsicMeta::new(I::NeonAddpU8, "neon", "addp_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "ADDP Vd.16B, Vn.16B, Vm.16B", "Pairwise wrapping add of adjacent `u8` pairs across `(a, b)`."),
        AsmIntrinsicMeta::new(I::NeonAddpU16, "neon", "addp_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "ADDP Vd.8H, Vn.8H, Vm.8H", "Pairwise wrapping add of adjacent `u16` pairs across `(a, b)`."),
        AsmIntrinsicMeta::new(I::NeonAddpU32, "neon", "addp_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "ADDP Vd.4S, Vn.4S, Vm.4S", "Pairwise wrapping add of adjacent `u32` pairs across `(a, b)`."),
        AsmIntrinsicMeta::new(I::NeonAddpU64, "neon", "addp_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "ADDP Vd.2D, Vn.2D, Vm.2D", "Pairwise wrapping add `[a0+a1, b0+b1]`."),
        AsmIntrinsicMeta::new(I::NeonAddvU8, "neon", "addv_u8", T::U8, &[("a", T::U8x16)], "ADDV Bd, Vn.16B", "Horizontal wrapping sum of all 16 `u8` lanes."),
        AsmIntrinsicMeta::new(I::NeonAddvU16, "neon", "addv_u16", T::U16, &[("a", T::U16x8)], "ADDV Hd, Vn.8H", "Horizontal wrapping sum of all 8 `u16` lanes."),
        AsmIntrinsicMeta::new(I::NeonAddvU32, "neon", "addv_u32", T::U32, &[("a", T::U32x4)], "ADDV Sd, Vn.4S", "Horizontal wrapping sum of all 4 `u32` lanes."),
        AsmIntrinsicMeta::new(I::NeonUaddlvU8, "neon", "uaddlv_u8", T::U16, &[("a", T::U8x16)], "UADDLV Hd, Vn.16B", "Widening unsigned horizontal sum of 16 `u8` lanes to `u16`."),
        AsmIntrinsicMeta::new(I::NeonUaddlvU16, "neon", "uaddlv_u16", T::U32, &[("a", T::U16x8)], "UADDLV Sd, Vn.8H", "Widening unsigned horizontal sum of 8 `u16` lanes to `u32`."),
        AsmIntrinsicMeta::new(I::NeonUaddlvU32, "neon", "uaddlv_u32", T::U64, &[("a", T::U32x4)], "UADDLV Dd, Vn.4S", "Widening unsigned horizontal sum of 4 `u32` lanes to `u64`."),
        AsmIntrinsicMeta::new(I::NeonUmaxvU8, "neon", "umaxv_u8", T::U8, &[("a", T::U8x16)], "UMAXV Bd, Vn.16B", "Horizontal unsigned maximum across all 16 `u8` lanes."),
        AsmIntrinsicMeta::new(I::NeonUmaxvU16, "neon", "umaxv_u16", T::U16, &[("a", T::U16x8)], "UMAXV Hd, Vn.8H", "Horizontal unsigned maximum across all 8 `u16` lanes."),
        AsmIntrinsicMeta::new(I::NeonUmaxvU32, "neon", "umaxv_u32", T::U32, &[("a", T::U32x4)], "UMAXV Sd, Vn.4S", "Horizontal unsigned maximum across all 4 `u32` lanes."),
        AsmIntrinsicMeta::new(I::NeonUminvU8, "neon", "uminv_u8", T::U8, &[("a", T::U8x16)], "UMINV Bd, Vn.16B", "Horizontal unsigned minimum across all 16 `u8` lanes."),
        AsmIntrinsicMeta::new(I::NeonUminvU16, "neon", "uminv_u16", T::U16, &[("a", T::U16x8)], "UMINV Hd, Vn.8H", "Horizontal unsigned minimum across all 8 `u16` lanes."),
        AsmIntrinsicMeta::new(I::NeonUminvU32, "neon", "uminv_u32", T::U32, &[("a", T::U32x4)], "UMINV Sd, Vn.4S", "Horizontal unsigned minimum across all 4 `u32` lanes."),
        AsmIntrinsicMeta::new(I::NeonSmaxvI8, "neon", "smaxv_i8", T::I8, &[("a", T::U8x16)], "SMAXV Bd, Vn.16B", "Horizontal signed maximum across all 16 `i8` lanes."),
        AsmIntrinsicMeta::new(I::NeonSmaxvI16, "neon", "smaxv_i16", T::I16, &[("a", T::U16x8)], "SMAXV Hd, Vn.8H", "Horizontal signed maximum across all 8 `i16` lanes."),
        AsmIntrinsicMeta::new(I::NeonSmaxvI32, "neon", "smaxv_i32", T::I32, &[("a", T::U32x4)], "SMAXV Sd, Vn.4S", "Horizontal signed maximum across all 4 `i32` lanes."),
        AsmIntrinsicMeta::new(I::NeonSminvI8, "neon", "sminv_i8", T::I8, &[("a", T::U8x16)], "SMINV Bd, Vn.16B", "Horizontal signed minimum across all 16 `i8` lanes."),
        AsmIntrinsicMeta::new(I::NeonSminvI16, "neon", "sminv_i16", T::I16, &[("a", T::U16x8)], "SMINV Hd, Vn.8H", "Horizontal signed minimum across all 8 `i16` lanes."),
        AsmIntrinsicMeta::new(I::NeonSminvI32, "neon", "sminv_i32", T::I32, &[("a", T::U32x4)], "SMINV Sd, Vn.4S", "Horizontal signed minimum across all 4 `i32` lanes."),
        AsmIntrinsicMeta::new(I::NeonFmaxnmvF32, "neon", "fmaxnmv_f32", T::F32, &[("a", T::F32x4)], "FMAXNMV Sd, Vn.4S", "Horizontal IEEE-754 `maxNum` across all 4 `f32` lanes."),
        AsmIntrinsicMeta::new(I::NeonFminnmvF32, "neon", "fminnmv_f32", T::F32, &[("a", T::F32x4)], "FMINNMV Sd, Vn.4S", "Horizontal IEEE-754 `minNum` across all 4 `f32` lanes."),

        // Permutes & shuffles
        AsmIntrinsicMeta::new(I::NeonTblU8, "neon", "tbl_u8", T::U8x16, &[("table", T::U8x16), ("idx", T::U8x16)], "TBL Vd.16B, {Vn.16B}, Vm.16B", "Byte LUT: `table[idx[i]]` (`0` if `idx[i] >= 16`).").lower(L::VPermuteU8),
        AsmIntrinsicMeta::new(I::NeonTbxU8, "neon", "tbx_u8", T::U8x16, &[("fallback", T::U8x16), ("table", T::U8x16), ("idx", T::U8x16)], "TBX Vd.16B, {Vn.16B}, Vm.16B", "Byte LUT: `table[idx[i]]` (preserves `fallback[i]` if `idx[i] >= 16`).").tied_arg0(),
        AsmIntrinsicMeta::new(I::NeonExt, "neon", "ext", T::SameV128, &[("a", T::SameV128), ("b", T::SameV128), ("byte_idx", T::I64)], "EXT Vd.16B, Vn.16B, Vm.16B, #imm", "Extract 16 contiguous bytes starting at `byte_idx` (`0..=15`) from `a || b`.").imm(2, 0, 15),
        AsmIntrinsicMeta::new(I::NeonZip1U8, "neon", "zip1_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "ZIP1 Vd.16B, Vn.16B, Vm.16B", "Interleave lower 8 bytes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::NeonZip1U16, "neon", "zip1_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "ZIP1 Vd.8H, Vn.8H, Vm.8H", "Interleave lower 4 `u16` lanes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::NeonZip1U32, "neon", "zip1_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "ZIP1 Vd.4S, Vn.4S, Vm.4S", "Interleave lower 2 `u32` lanes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::NeonZip1U64, "neon", "zip1_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "ZIP1 Vd.2D, Vn.2D, Vm.2D", "Interleave lower `u64` lanes `[a0, b0]`."),
        AsmIntrinsicMeta::new(I::NeonZip1F32, "neon", "zip1_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "ZIP1 Vd.4S, Vn.4S, Vm.4S", "Interleave lower 2 `f32` lanes `[a0, b0, a1, b1]`."),
        AsmIntrinsicMeta::new(I::NeonZip1F64, "neon", "zip1_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "ZIP1 Vd.2D, Vn.2D, Vm.2D", "Interleave lower `f64` lanes `[a0, b0]`."),
        AsmIntrinsicMeta::new(I::NeonZip2U8, "neon", "zip2_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "ZIP2 Vd.16B, Vn.16B, Vm.16B", "Interleave upper 8 bytes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::NeonZip2U16, "neon", "zip2_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "ZIP2 Vd.8H, Vn.8H, Vm.8H", "Interleave upper 4 `u16` lanes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::NeonZip2U32, "neon", "zip2_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "ZIP2 Vd.4S, Vn.4S, Vm.4S", "Interleave upper 2 `u32` lanes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::NeonZip2U64, "neon", "zip2_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "ZIP2 Vd.2D, Vn.2D, Vm.2D", "Interleave upper `u64` lanes `[a1, b1]`."),
        AsmIntrinsicMeta::new(I::NeonZip2F32, "neon", "zip2_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "ZIP2 Vd.4S, Vn.4S, Vm.4S", "Interleave upper 2 `f32` lanes `[a2, b2, a3, b3]`."),
        AsmIntrinsicMeta::new(I::NeonZip2F64, "neon", "zip2_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "ZIP2 Vd.2D, Vn.2D, Vm.2D", "Interleave upper `f64` lanes `[a1, b1]`."),
        AsmIntrinsicMeta::new(I::NeonUzp1U8, "neon", "uzp1_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "UZP1 Vd.16B, Vn.16B, Vm.16B", "De-interleave even bytes from `a` then `b`."),
        AsmIntrinsicMeta::new(I::NeonUzp1U16, "neon", "uzp1_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "UZP1 Vd.8H, Vn.8H, Vm.8H", "De-interleave even `u16` lanes from `a` then `b`."),
        AsmIntrinsicMeta::new(I::NeonUzp1U32, "neon", "uzp1_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "UZP1 Vd.4S, Vn.4S, Vm.4S", "De-interleave even `u32` lanes `[a0, a2, b0, b2]`."),
        AsmIntrinsicMeta::new(I::NeonUzp1U64, "neon", "uzp1_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "UZP1 Vd.2D, Vn.2D, Vm.2D", "De-interleave even `u64` lanes `[a0, b0]`."),
        AsmIntrinsicMeta::new(I::NeonUzp1F32, "neon", "uzp1_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "UZP1 Vd.4S, Vn.4S, Vm.4S", "De-interleave even `f32` lanes `[a0, a2, b0, b2]`."),
        AsmIntrinsicMeta::new(I::NeonUzp1F64, "neon", "uzp1_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "UZP1 Vd.2D, Vn.2D, Vm.2D", "De-interleave even `f64` lanes `[a0, b0]`."),
        AsmIntrinsicMeta::new(I::NeonUzp2U8, "neon", "uzp2_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "UZP2 Vd.16B, Vn.16B, Vm.16B", "De-interleave odd bytes from `a` then `b`."),
        AsmIntrinsicMeta::new(I::NeonUzp2U16, "neon", "uzp2_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "UZP2 Vd.8H, Vn.8H, Vm.8H", "De-interleave odd `u16` lanes from `a` then `b`."),
        AsmIntrinsicMeta::new(I::NeonUzp2U32, "neon", "uzp2_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "UZP2 Vd.4S, Vn.4S, Vm.4S", "De-interleave odd `u32` lanes `[a1, a3, b1, b3]`."),
        AsmIntrinsicMeta::new(I::NeonUzp2U64, "neon", "uzp2_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "UZP2 Vd.2D, Vn.2D, Vm.2D", "De-interleave odd `u64` lanes `[a1, b1]`."),
        AsmIntrinsicMeta::new(I::NeonUzp2F32, "neon", "uzp2_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "UZP2 Vd.4S, Vn.4S, Vm.4S", "De-interleave odd `f32` lanes `[a1, a3, b1, b3]`."),
        AsmIntrinsicMeta::new(I::NeonUzp2F64, "neon", "uzp2_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "UZP2 Vd.2D, Vn.2D, Vm.2D", "De-interleave odd `f64` lanes `[a1, b1]`."),
        AsmIntrinsicMeta::new(I::NeonTrn1U8, "neon", "trn1_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "TRN1 Vd.16B, Vn.16B, Vm.16B", "Transpose even bytes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::NeonTrn1U16, "neon", "trn1_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "TRN1 Vd.8H, Vn.8H, Vm.8H", "Transpose even `u16` lanes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::NeonTrn1U32, "neon", "trn1_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "TRN1 Vd.4S, Vn.4S, Vm.4S", "Transpose even `u32` lanes `[a0, b0, a2, b2]`."),
        AsmIntrinsicMeta::new(I::NeonTrn1U64, "neon", "trn1_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "TRN1 Vd.2D, Vn.2D, Vm.2D", "Transpose even `u64` lanes `[a0, b0]`."),
        AsmIntrinsicMeta::new(I::NeonTrn1F32, "neon", "trn1_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "TRN1 Vd.4S, Vn.4S, Vm.4S", "Transpose even `f32` lanes `[a0, b0, a2, b2]`."),
        AsmIntrinsicMeta::new(I::NeonTrn1F64, "neon", "trn1_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "TRN1 Vd.2D, Vn.2D, Vm.2D", "Transpose even `f64` lanes `[a0, b0]`."),
        AsmIntrinsicMeta::new(I::NeonTrn2U8, "neon", "trn2_u8", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "TRN2 Vd.16B, Vn.16B, Vm.16B", "Transpose odd bytes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::NeonTrn2U16, "neon", "trn2_u16", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "TRN2 Vd.8H, Vn.8H, Vm.8H", "Transpose odd `u16` lanes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::NeonTrn2U32, "neon", "trn2_u32", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "TRN2 Vd.4S, Vn.4S, Vm.4S", "Transpose odd `u32` lanes `[a1, b1, a3, b3]`."),
        AsmIntrinsicMeta::new(I::NeonTrn2U64, "neon", "trn2_u64", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "TRN2 Vd.2D, Vn.2D, Vm.2D", "Transpose odd `u64` lanes `[a1, b1]`."),
        AsmIntrinsicMeta::new(I::NeonTrn2F32, "neon", "trn2_f32", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "TRN2 Vd.4S, Vn.4S, Vm.4S", "Transpose odd `f32` lanes `[a1, b1, a3, b3]`."),
        AsmIntrinsicMeta::new(I::NeonTrn2F64, "neon", "trn2_f64", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "TRN2 Vd.2D, Vn.2D, Vm.2D", "Transpose odd `f64` lanes `[a1, b1]`."),

        // --- x86-64 Scalar (`x64.*`) ---
        AsmIntrinsicMeta::new(I::X86LdrU8, "x64", "ldr_u8", T::U8, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOVZX r32, byte [r64 + disp]", "Load `u8` at `cur + byte_off`.").mem_read(1).lower(L::Load),
        AsmIntrinsicMeta::new(I::X86LdrU16, "x64", "ldr_u16", T::U16, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOVZX r32, word [r64 + disp]", "Load `u16` at `cur + byte_off`.").mem_read(2).lower(L::Load),
        AsmIntrinsicMeta::new(I::X86LdrU32, "x64", "ldr_u32", T::U32, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOV r32, dword [r64 + disp]", "Load `u32` at `cur + byte_off`.").mem_read(4).lower(L::Load),
        AsmIntrinsicMeta::new(I::X86LdrF32, "x64", "ldr_f32", T::F32, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOVSS xmm, dword [r64 + disp]", "Load `f32` at `cur + byte_off`.").mem_read(4).lower(L::Load),
        AsmIntrinsicMeta::new(I::X86LdrU64, "x64", "ldr_u64", T::U64, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOV r64, qword [r64 + disp]", "Load `u64` at `cur + byte_off`.").mem_read(8).lower(L::Load),
        AsmIntrinsicMeta::new(I::X86LdrF64, "x64", "ldr_f64", T::F64, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOVSD xmm, qword [r64 + disp]", "Load `f64` at `cur + byte_off`.").mem_read(8).lower(L::Load),
        AsmIntrinsicMeta::new(I::X86StrU8, "x64", "str_u8", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U8)], "MOV byte [r64 + disp], r8", "Store `val` at `cur + byte_off`.").mem_write(1).lower(L::Store),
        AsmIntrinsicMeta::new(I::X86StrU16, "x64", "str_u16", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U16)], "MOV word [r64 + disp], r16", "Store `val` at `cur + byte_off`.").mem_write(2).lower(L::Store),
        AsmIntrinsicMeta::new(I::X86StrU32, "x64", "str_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U32)], "MOV dword [r64 + disp], r32", "Store `val` at `cur + byte_off`.").mem_write(4).lower(L::Store),
        AsmIntrinsicMeta::new(I::X86StrF32, "x64", "str_f32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F32)], "MOVSS dword [r64 + disp], xmm", "Store `val` at `cur + byte_off`.").mem_write(4).lower(L::Store),
        AsmIntrinsicMeta::new(I::X86StrU64, "x64", "str_u64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U64)], "MOV qword [r64 + disp], r64", "Store `val` at `cur + byte_off`.").mem_write(8).lower(L::Store),
        AsmIntrinsicMeta::new(I::X86StrF64, "x64", "str_f64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F64)], "MOVSD qword [r64 + disp], xmm", "Store `val` at `cur + byte_off`.").mem_write(8).lower(L::Store),
        AsmIntrinsicMeta::new(I::X86Sfence, "x64", "sfence", T::Void, &[], "SFENCE", "Store fence ordering prior non-temporal stores (`movntdq` / `vmovntdq`).").side_effect().lower(L::StoreFence),
        AsmIntrinsicMeta::new(I::X86PrefetchT0, "x64", "prefetcht0", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64)], "PREFETCHT0 [r64 + disp]", "Prefetch cache line into all cache levels (non-faulting hint).").side_effect().lower(L::Prefetch),
        AsmIntrinsicMeta::new(I::X86PrefetchNta, "x64", "prefetchnta", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64)], "PREFETCHNTA [r64 + disp]", "Non-temporal prefetch cache line (minimizes cache pollution; non-faulting hint).").side_effect().lower(L::Prefetch),
        AsmIntrinsicMeta::new(I::X86FabsF32, "x64", "fabs_f32", T::F32, &[("x", T::F32)], "ANDPS xmm, 0x7FFFFFFF", "Absolute value `|x|`.").lower(L::FAbs),
        AsmIntrinsicMeta::new(I::X86FabsF64, "x64", "fabs_f64", T::F64, &[("x", T::F64)], "ANDPD xmm, 0x7FFFFFFFFFFFFFFF", "Absolute value `|x|`.").lower(L::FAbs),
        AsmIntrinsicMeta::new(I::X86Sqrtss, "x64", "sqrtss", T::F32, &[("x", T::F32)], "SQRTSS xmm, xmm", "Square root `sqrt(x)`.").lower(L::FSqrt),
        AsmIntrinsicMeta::new(I::X86Sqrtsd, "x64", "sqrtsd", T::F64, &[("x", T::F64)], "SQRTSD xmm, xmm", "Square root `sqrt(x)`.").lower(L::FSqrt),
        AsmIntrinsicMeta::new(I::X86Minss, "x64", "minss", T::F32, &[("a", T::F32), ("b", T::F32)], "MINSS xmm, xmm", "Scalar minimum `min(a, b)`.").lower(L::FMin),
        AsmIntrinsicMeta::new(I::X86Minsd, "x64", "minsd", T::F64, &[("a", T::F64), ("b", T::F64)], "MINSD xmm, xmm", "Scalar minimum `min(a, b)`.").lower(L::FMin),
        AsmIntrinsicMeta::new(I::X86Maxss, "x64", "maxss", T::F32, &[("a", T::F32), ("b", T::F32)], "MAXSS xmm, xmm", "Scalar maximum `max(a, b)`.").lower(L::FMax),
        AsmIntrinsicMeta::new(I::X86Maxsd, "x64", "maxsd", T::F64, &[("a", T::F64), ("b", T::F64)], "MAXSD xmm, xmm", "Scalar maximum `max(a, b)`.").lower(L::FMax),
        AsmIntrinsicMeta::new(I::X86Roundss, "x64", "roundss", T::F32, &[("x", T::F32), ("mode", T::I64)], "ROUNDSS xmm, xmm, imm8", "Round `f32` to integer (`mode`: 8=nearest, 9=floor, 10=ceil, 11=trunc).").imm(1, 0, 15),
        AsmIntrinsicMeta::new(I::X86Roundsd, "x64", "roundsd", T::F64, &[("x", T::F64), ("mode", T::I64)], "ROUNDSD xmm, xmm, imm8", "Round `f64` to integer (`mode`: 8=nearest, 9=floor, 10=ceil, 11=trunc).").imm(1, 0, 15),
        AsmIntrinsicMeta::new(I::X86CmovU32, "x64", "cmov_u32", T::U32, &[("cond", T::Bool), ("a", T::U32), ("b", T::U32)], "CMOVNE r32, r32", "Branchless select: `a` if `cond`, else `b`.").lower(L::Select),
        AsmIntrinsicMeta::new(I::X86CmovI32, "x64", "cmov_i32", T::I32, &[("cond", T::Bool), ("a", T::I32), ("b", T::I32)], "CMOVNE r32, r32", "Branchless select: `a` if `cond`, else `b`.").lower(L::Select),
        AsmIntrinsicMeta::new(I::X86CmovF32, "x64", "cmov_f32", T::F32, &[("cond", T::Bool), ("a", T::F32), ("b", T::F32)], "CMOVNE r32, r32", "Branchless select: `a` if `cond`, else `b`.").lower(L::SelectFloat),
        AsmIntrinsicMeta::new(I::X86CmovU64, "x64", "cmov_u64", T::U64, &[("cond", T::Bool), ("a", T::U64), ("b", T::U64)], "CMOVNE r64, r64", "Branchless select: `a` if `cond`, else `b`.").lower(L::Select),
        AsmIntrinsicMeta::new(I::X86CmovI64, "x64", "cmov_i64", T::I64, &[("cond", T::Bool), ("a", T::I64), ("b", T::I64)], "CMOVNE r64, r64", "Branchless select: `a` if `cond`, else `b`.").lower(L::Select),
        AsmIntrinsicMeta::new(I::X86CmovF64, "x64", "cmov_f64", T::F64, &[("cond", T::Bool), ("a", T::F64), ("b", T::F64)], "CMOVNE r64, r64", "Branchless select: `a` if `cond`, else `b`.").lower(L::SelectFloat),
        AsmIntrinsicMeta::new(I::X86ClzU32, "x64", "clz_u32", T::U32, &[("x", T::U32)], "BSR + XOR 31", "Count leading zero bits in `u32` (returns 32 if `x == 0`).").lower(L::Clz),
        AsmIntrinsicMeta::new(I::X86ClzU64, "x64", "clz_u64", T::U64, &[("x", T::U64)], "BSR + XOR 63", "Count leading zero bits in `u64` (returns 64 if `x == 0`).").lower(L::Clz),
        AsmIntrinsicMeta::new(I::X86CtzU32, "x64", "ctz_u32", T::U32, &[("x", T::U32)], "BSF r32, r32", "Count trailing zero bits in `u32` (returns 32 if `x == 0`).").lower(L::Ctz),
        AsmIntrinsicMeta::new(I::X86CtzU64, "x64", "ctz_u64", T::U64, &[("x", T::U64)], "BSF r64, r64", "Count trailing zero bits in `u64` (returns 64 if `x == 0`).").lower(L::Ctz),
        AsmIntrinsicMeta::new(I::X86PopcntU32, "x64", "popcnt_u32", T::U32, &[("x", T::U32)], "POPCNT r32, r32", "Count set bits in `u32`.").lower(L::Popcnt),
        AsmIntrinsicMeta::new(I::X86PopcntU64, "x64", "popcnt_u64", T::U64, &[("x", T::U64)], "POPCNT r64, r64", "Count set bits in `u64`.").lower(L::Popcnt),
        AsmIntrinsicMeta::new(I::X86BswapU32, "x64", "bswap_u32", T::U32, &[("x", T::U32)], "BSWAP r32", "Reverse byte order (endian swap) of `u32`."),
        AsmIntrinsicMeta::new(I::X86BswapU64, "x64", "bswap_u64", T::U64, &[("x", T::U64)], "BSWAP r64", "Reverse byte order (endian swap) of `u64`."),

        // --- x86-64 SSE4.2 (`sse.*`) ---
        // Bitcasts
        AsmIntrinsicMeta::new(I::SseAsU8x16, "sse", "as_u8x16", T::U8x16, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `u8x16`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::SseAsU16x8, "sse", "as_u16x8", T::U16x8, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `u16x8`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::SseAsU32x4, "sse", "as_u32x4", T::U32x4, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `u32x4`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::SseAsU64x2, "sse", "as_u64x2", T::U64x2, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `u64x2`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::SseAsF32x4, "sse", "as_f32x4", T::F32x4, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `f32x4`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::SseAsF64x2, "sse", "as_f64x2", T::F64x2, &[("v", T::AnyV128)], "bitcast", "Zero-cost reinterpret of any 128-bit vector as `f64x2`.").lower(L::BitCast),
        // Memory
        AsmIntrinsicMeta::new(I::SseMovdquLoadU8, "sse", "movdqu_load_u8", T::U8x16, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOVDQU xmm, [r64 + disp]", "Unaligned load of `u8x16` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::SseMovdquLoadU16, "sse", "movdqu_load_u16", T::U16x8, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOVDQU xmm, [r64 + disp]", "Unaligned load of `u16x8` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::SseMovdquLoadU32, "sse", "movdqu_load_u32", T::U32x4, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOVDQU xmm, [r64 + disp]", "Unaligned load of `u32x4` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::SseMovdquLoadU64, "sse", "movdqu_load_u64", T::U64x2, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOVDQU xmm, [r64 + disp]", "Unaligned load of `u64x2` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::SseMovdquLoadF32, "sse", "movdqu_load_f32", T::F32x4, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOVUPS xmm, [r64 + disp]", "Unaligned load of `f32x4` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::SseMovdquLoadF64, "sse", "movdqu_load_f64", T::F64x2, &[("cur", T::Cursor), ("byte_off", T::I64)], "MOVUPD xmm, [r64 + disp]", "Unaligned load of `f64x2` at `cur + byte_off`.").mem_read(16).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::SseMovdquStoreU8, "sse", "movdqu_store_u8", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U8x16)], "MOVDQU [r64 + disp], xmm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::SseMovdquStoreU16, "sse", "movdqu_store_u16", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U16x8)], "MOVDQU [r64 + disp], xmm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::SseMovdquStoreU32, "sse", "movdqu_store_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U32x4)], "MOVDQU [r64 + disp], xmm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::SseMovdquStoreU64, "sse", "movdqu_store_u64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U64x2)], "MOVDQU [r64 + disp], xmm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::SseMovdquStoreF32, "sse", "movdqu_store_f32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F32x4)], "MOVUPS [r64 + disp], xmm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::SseMovdquStoreF64, "sse", "movdqu_store_f64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F64x2)], "MOVUPD [r64 + disp], xmm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(16).lower(L::VStore),
        AsmIntrinsicMeta::new(I::SseMovntdqStoreU8, "sse", "movntdq_store_u8", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U8x16)], "MOVNTDQ [r64 + disp], xmm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(16).lower(L::VStreamStore),
        AsmIntrinsicMeta::new(I::SseMovntdqStoreU16, "sse", "movntdq_store_u16", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U16x8)], "MOVNTDQ [r64 + disp], xmm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(16).lower(L::VStreamStore),
        AsmIntrinsicMeta::new(I::SseMovntdqStoreU32, "sse", "movntdq_store_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U32x4)], "MOVNTDQ [r64 + disp], xmm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(16).lower(L::VStreamStore),
        AsmIntrinsicMeta::new(I::SseMovntdqStoreU64, "sse", "movntdq_store_u64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U64x2)], "MOVNTDQ [r64 + disp], xmm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(16).lower(L::VStreamStore),
        AsmIntrinsicMeta::new(I::SseMovntpsStoreF32, "sse", "movntps_store_f32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F32x4)], "MOVNTPS [r64 + disp], xmm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(16).lower(L::VStreamStore),
        AsmIntrinsicMeta::new(I::SseMovntpdStoreF64, "sse", "movntpd_store_f64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F64x2)], "MOVNTPD [r64 + disp], xmm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(16).lower(L::VStreamStore),
        // Create / Extract / Insert
        AsmIntrinsicMeta::new(I::SseSet1U8, "sse", "set1_u8", T::U8x16, &[("val", T::U8)], "MOVD + PUNPCKLBW + PSHUFD", "Broadcast `val` to all 16 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::SseSet1U16, "sse", "set1_u16", T::U16x8, &[("val", T::U16)], "MOVD + PSHUFLW + PSHUFD", "Broadcast `val` to all 8 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::SseSet1U32, "sse", "set1_u32", T::U32x4, &[("val", T::U32)], "MOVD + SHUFPS", "Broadcast `val` to all 4 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::SseSet1U64, "sse", "set1_u64", T::U64x2, &[("val", T::U64)], "MOVQ + PUNPCKLQDQ", "Broadcast `val` to both 64-bit lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::SseSet1F32, "sse", "set1_f32", T::F32x4, &[("val", T::F32)], "SHUFPS xmm, xmm, 0", "Broadcast `val` to all 4 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::SseSet1F64, "sse", "set1_f64", T::F64x2, &[("val", T::F64)], "PUNPCKLQDQ xmm, xmm", "Broadcast `val` to both 64-bit lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::SseConstF32x4, "sse", "const_f32x4", T::F32x4, &[("v0", T::F32), ("v1", T::F32), ("v2", T::F32), ("v3", T::F32)], "MOVUPS xmm, [rsp]", "Build `f32x4` from lanes `[v0, v1, v2, v3]`.").lower(L::VConstF32x4),
        AsmIntrinsicMeta::new(I::SseConstF64x2, "sse", "const_f64x2", T::F64x2, &[("v0", T::F64), ("v1", T::F64)], "MOVLHPS xmm, xmm", "Build `f64x2` from lanes `[v0, v1]`.").lower(L::VConstF64x2),
        AsmIntrinsicMeta::new(I::SsePextrb, "sse", "pextrb", T::U8, &[("vec", T::U8x16), ("lane", T::I64)], "PEXTRB r32, xmm, imm8", "Extract byte lane `lane` (`0..=15`).").imm(1, 0, 15).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::SsePextrw, "sse", "pextrw", T::U16, &[("vec", T::U16x8), ("lane", T::I64)], "PEXTRW r32, xmm, imm8", "Extract `u16` lane `lane` (`0..=7`).").imm(1, 0, 7).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::SsePextrd, "sse", "pextrd", T::U32, &[("vec", T::U32x4), ("lane", T::I64)], "PEXTRD r32, xmm, imm8", "Extract `u32` lane `lane` (`0..=3`).").imm(1, 0, 3).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::SsePextrq, "sse", "pextrq", T::U64, &[("vec", T::U64x2), ("lane", T::I64)], "PEXTRQ r64, xmm, imm8", "Extract `u64` lane `lane` (`0..=1`).").imm(1, 0, 1).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::SseExtractF32, "sse", "extract_f32", T::F32, &[("vec", T::F32x4), ("lane", T::I64)], "PSHUFD xmm, xmm, imm8", "Extract `f32` lane `lane` (`0..=3`).").imm(1, 0, 3).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::SseExtractF64, "sse", "extract_f64", T::F64, &[("vec", T::F64x2), ("lane", T::I64)], "PSHUFD xmm, xmm, 0xEE", "Extract `f64` lane `lane` (`0..=1`).").imm(1, 0, 1).lower(L::VExtractLane),
        AsmIntrinsicMeta::new(I::SsePinsrb, "sse", "pinsrb", T::U8x16, &[("vec", T::U8x16), ("val", T::U8), ("lane", T::I64)], "PINSRB xmm, r32, imm8", "Insert byte `val` into lane `lane` (`0..=15`).").tied_arg0().imm(2, 0, 15).lower(L::VInsertLane),
        AsmIntrinsicMeta::new(I::SsePinsrw, "sse", "pinsrw", T::U16x8, &[("vec", T::U16x8), ("val", T::U16), ("lane", T::I64)], "PINSRW xmm, r32, imm8", "Insert `u16` `val` into lane `lane` (`0..=7`).").tied_arg0().imm(2, 0, 7).lower(L::VInsertLane),
        AsmIntrinsicMeta::new(I::SsePinsrd, "sse", "pinsrd", T::U32x4, &[("vec", T::U32x4), ("val", T::U32), ("lane", T::I64)], "PINSRD xmm, r32, imm8", "Insert `u32` `val` into lane `lane` (`0..=3`).").tied_arg0().imm(2, 0, 3).lower(L::VInsertLane),
        AsmIntrinsicMeta::new(I::SsePinsrq, "sse", "pinsrq", T::U64x2, &[("vec", T::U64x2), ("val", T::U64), ("lane", T::I64)], "PINSRQ xmm, r64, imm8", "Insert `u64` `val` into lane `lane` (`0..=1`).").tied_arg0().imm(2, 0, 1).lower(L::VInsertLane),
        AsmIntrinsicMeta::new(I::SseInsertF32, "sse", "insert_f32", T::F32x4, &[("vec", T::F32x4), ("val", T::F32), ("lane", T::I64)], "INSERTPS xmm, xmm, imm8", "Insert `f32` `val` into lane `lane` (`0..=3`).").tied_arg0().imm(2, 0, 3).lower(L::VInsertLane),
        AsmIntrinsicMeta::new(I::SseInsertF64, "sse", "insert_f64", T::F64x2, &[("vec", T::F64x2), ("val", T::F64), ("lane", T::I64)], "MOVSD / MOVLHPS", "Insert `f64` `val` into lane `lane` (`0..=1`).").tied_arg0().imm(2, 0, 1).lower(L::VInsertLane),
        // Integer arithmetic
        AsmIntrinsicMeta::new(I::SsePaddb, "sse", "paddb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PADDB xmm, xmm", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::SsePaddw, "sse", "paddw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PADDW xmm, xmm", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::SsePaddd, "sse", "paddd", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PADDD xmm, xmm", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::SsePaddq, "sse", "paddq", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "PADDQ xmm, xmm", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::SsePsubb, "sse", "psubb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PSUBB xmm, xmm", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::SsePsubw, "sse", "psubw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PSUBW xmm, xmm", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::SsePsubd, "sse", "psubd", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PSUBD xmm, xmm", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::SsePsubq, "sse", "psubq", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "PSUBQ xmm, xmm", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::SsePmullw, "sse", "pmullw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PMULLW xmm, xmm", "Lane-wise wrapping `a * b` (low 16 bits).").lower(L::VMul),
        AsmIntrinsicMeta::new(I::SsePmulld, "sse", "pmulld", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PMULLD xmm, xmm", "Lane-wise wrapping `a * b` (low 32 bits).").lower(L::VMul),
        AsmIntrinsicMeta::new(I::SsePmulhw, "sse", "pmulhw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PMULHW xmm, xmm", "Signed `i16 * i16 -> i32`, keeping high 16 bits."),
        AsmIntrinsicMeta::new(I::SsePmulhuw, "sse", "pmulhuw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PMULHUW xmm, xmm", "Unsigned `u16 * u16 -> u32`, keeping high 16 bits."),
        AsmIntrinsicMeta::new(I::SsePmuludq, "sse", "pmuludq", T::U64x2, &[("a", T::U32x4), ("b", T::U32x4)], "PMULUDQ xmm, xmm", "Unsigned widening multiply of even `u32` lanes `(a0*b0, a2*b2)` into `u64x2`."),
        AsmIntrinsicMeta::new(I::SsePmuldq, "sse", "pmuldq", T::U64x2, &[("a", T::U32x4), ("b", T::U32x4)], "PMULDQ xmm, xmm", "Signed widening multiply of even `i32` lanes `(a0*b0, a2*b2)` into `u64x2`."),
        AsmIntrinsicMeta::new(I::SsePaddusb, "sse", "paddusb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PADDUSB xmm, xmm", "Unsigned saturating add `sat_u8(a + b)`.").lower(L::VUAddSat),
        AsmIntrinsicMeta::new(I::SsePaddusw, "sse", "paddusw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PADDUSW xmm, xmm", "Unsigned saturating add `sat_u16(a + b)`.").lower(L::VUAddSat),
        AsmIntrinsicMeta::new(I::SsePaddsb, "sse", "paddsb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PADDSB xmm, xmm", "Signed saturating add `sat_i8(a + b)`.").lower(L::VSAddSat),
        AsmIntrinsicMeta::new(I::SsePaddsw, "sse", "paddsw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PADDSW xmm, xmm", "Signed saturating add `sat_i16(a + b)`.").lower(L::VSAddSat),
        AsmIntrinsicMeta::new(I::SsePsubusb, "sse", "psubusb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PSUBUSB xmm, xmm", "Unsigned saturating subtract `sat_u8(a - b)`.").lower(L::VUSubSat),
        AsmIntrinsicMeta::new(I::SsePsubusw, "sse", "psubusw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PSUBUSW xmm, xmm", "Unsigned saturating subtract `sat_u16(a - b)`.").lower(L::VUSubSat),
        AsmIntrinsicMeta::new(I::SsePsubsb, "sse", "psubsb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PSUBSB xmm, xmm", "Signed saturating subtract `sat_i8(a - b)`.").lower(L::VSSubSat),
        AsmIntrinsicMeta::new(I::SsePsubsw, "sse", "psubsw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PSUBSW xmm, xmm", "Signed saturating subtract `sat_i16(a - b)`.").lower(L::VSSubSat),
        AsmIntrinsicMeta::new(I::SsePabsb, "sse", "pabsb", T::U8x16, &[("a", T::U8x16)], "PABSB xmm, xmm", "Lane-wise signed absolute value `|i8|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::SsePabsw, "sse", "pabsw", T::U16x8, &[("a", T::U16x8)], "PABSW xmm, xmm", "Lane-wise signed absolute value `|i16|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::SsePabsd, "sse", "pabsd", T::U32x4, &[("a", T::U32x4)], "PABSD xmm, xmm", "Lane-wise signed absolute value `|i32|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::SsePavgb, "sse", "pavgb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PAVGB xmm, xmm", "Unsigned rounding average `(a + b + 1) >> 1` per byte."),
        AsmIntrinsicMeta::new(I::SsePavgw, "sse", "pavgw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PAVGW xmm, xmm", "Unsigned rounding average `(a + b + 1) >> 1` per `u16`."),
        AsmIntrinsicMeta::new(I::SsePmaddwd, "sse", "pmaddwd", T::U32x4, &[("a", T::U16x8), ("b", T::U16x8)], "PMADDWD xmm, xmm", "Multiply pairs of `i16` and horizontally add adjacent `i32` products."),
        AsmIntrinsicMeta::new(I::SsePmaddubsw, "sse", "pmaddubsw", T::U16x8, &[("a", T::U8x16), ("b", T::U8x16)], "PMADDUBSW xmm, xmm", "Multiply unsigned `a` bytes by signed `b` bytes and saturating-add adjacent pairs into `i16x8`."),
        AsmIntrinsicMeta::new(I::SsePsadbw, "sse", "psadbw", T::U64x2, &[("a", T::U8x16), ("b", T::U8x16)], "PSADBW xmm, xmm", "Sum of absolute differences of 8-byte halves into two `u64` lanes."),
        AsmIntrinsicMeta::new(I::SsePhaddw, "sse", "phaddw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PHADDW xmm, xmm", "Horizontal pairwise add of adjacent `u16` lanes from `a` then `b`."),
        AsmIntrinsicMeta::new(I::SsePhaddd, "sse", "phaddd", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PHADDD xmm, xmm", "Horizontal pairwise add of adjacent `u32` lanes from `a` then `b`."),
        AsmIntrinsicMeta::new(I::SsePhsubw, "sse", "phsubw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PHSUBW xmm, xmm", "Horizontal pairwise subtract of adjacent `u16` lanes from `a` then `b`."),
        AsmIntrinsicMeta::new(I::SsePhsubd, "sse", "phsubd", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PHSUBD xmm, xmm", "Horizontal pairwise subtract of adjacent `u32` lanes from `a` then `b`."),
        // Float arithmetic, rounding & conversions
        AsmIntrinsicMeta::new(I::SseAddps, "sse", "addps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "ADDPS xmm, xmm", "Lane-wise `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::SseSubps, "sse", "subps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "SUBPS xmm, xmm", "Lane-wise `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::SseMulps, "sse", "mulps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "MULPS xmm, xmm", "Lane-wise `a * b`.").lower(L::VMul),
        AsmIntrinsicMeta::new(I::SseDivps, "sse", "divps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "DIVPS xmm, xmm", "Lane-wise `a / b`.").lower(L::VDiv),
        AsmIntrinsicMeta::new(I::SseMinps, "sse", "minps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "MINPS xmm, xmm", "Lane-wise `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::SseMaxps, "sse", "maxps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "MAXPS xmm, xmm", "Lane-wise `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::SseSqrtps, "sse", "sqrtps", T::F32x4, &[("a", T::F32x4)], "SQRTPS xmm, xmm", "Lane-wise `sqrt(a)`.").lower(L::VSqrt),
        AsmIntrinsicMeta::new(I::SseAddpd, "sse", "addpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "ADDPD xmm, xmm", "Lane-wise `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::SseSubpd, "sse", "subpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "SUBPD xmm, xmm", "Lane-wise `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::SseMulpd, "sse", "mulpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "MULPD xmm, xmm", "Lane-wise `a * b`.").lower(L::VMul),
        AsmIntrinsicMeta::new(I::SseDivpd, "sse", "divpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "DIVPD xmm, xmm", "Lane-wise `a / b`.").lower(L::VDiv),
        AsmIntrinsicMeta::new(I::SseMinpd, "sse", "minpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "MINPD xmm, xmm", "Lane-wise `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::SseMaxpd, "sse", "maxpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "MAXPD xmm, xmm", "Lane-wise `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::SseSqrtpd, "sse", "sqrtpd", T::F64x2, &[("a", T::F64x2)], "SQRTPD xmm, xmm", "Lane-wise `sqrt(a)`.").lower(L::VSqrt),
        AsmIntrinsicMeta::new(I::SseHaddps, "sse", "haddps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "HADDPS xmm, xmm", "Horizontal add `[a0+a1, a2+a3, b0+b1, b2+b3]`."),
        AsmIntrinsicMeta::new(I::SseHsubps, "sse", "hsubps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "HSUBPS xmm, xmm", "Horizontal sub `[a0-a1, a2-a3, b0-b1, b2-b3]`."),
        AsmIntrinsicMeta::new(I::SseHaddpd, "sse", "haddpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "HADDPD xmm, xmm", "Horizontal add `[a0+a1, b0+b1]`."),
        AsmIntrinsicMeta::new(I::SseHsubpd, "sse", "hsubpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "HSUBPD xmm, xmm", "Horizontal sub `[a0-a1, b0-b1]`."),
        AsmIntrinsicMeta::new(I::SseRcpps, "sse", "rcpps", T::F32x4, &[("a", T::F32x4)], "RCPPS xmm, xmm", "Approximate reciprocal `1.0 / a` (~12-bit precision)."),
        AsmIntrinsicMeta::new(I::SseRsqrtps, "sse", "rsqrtps", T::F32x4, &[("a", T::F32x4)], "RSQRTPS xmm, xmm", "Approximate reciprocal square root `1.0 / sqrt(a)` (~12-bit precision)."),
        AsmIntrinsicMeta::new(I::SseRoundps, "sse", "roundps", T::F32x4, &[("a", T::F32x4), ("mode", T::I64)], "ROUNDPS xmm, xmm, imm8", "Round `f32x4` (`mode`: 8=nearest, 9=floor, 10=ceil, 11=trunc).").imm(1, 0, 15),
        AsmIntrinsicMeta::new(I::SseRoundpd, "sse", "roundpd", T::F64x2, &[("a", T::F64x2), ("mode", T::I64)], "ROUNDPD xmm, xmm, imm8", "Round `f64x2` (`mode`: 8=nearest, 9=floor, 10=ceil, 11=trunc).").imm(1, 0, 15),
        AsmIntrinsicMeta::new(I::SseCvtdq2ps, "sse", "cvtdq2ps", T::F32x4, &[("a", T::U32x4)], "CVTDQ2PS xmm, xmm", "Convert signed `i32x4` to `f32x4`.").lower(L::VCast { signed: true }),
        AsmIntrinsicMeta::new(I::SseCvttps2dq, "sse", "cvttps2dq", T::U32x4, &[("a", T::F32x4)], "CVTTPS2DQ xmm, xmm", "Truncate `f32x4` to signed `i32x4`.").lower(L::VCast { signed: true }),
        AsmIntrinsicMeta::new(I::SseCvtps2dq, "sse", "cvtps2dq", T::U32x4, &[("a", T::F32x4)], "CVTPS2DQ xmm, xmm", "Convert `f32x4` to signed `i32x4` (round-to-nearest-even)."),
        AsmIntrinsicMeta::new(I::SseCvtdq2pd, "sse", "cvtdq2pd", T::F64x2, &[("a", T::U32x4)], "CVTDQ2PD xmm, xmm", "Convert lower 2 signed `i32` lanes to `f64x2`."),
        AsmIntrinsicMeta::new(I::SseCvttpd2dq, "sse", "cvttpd2dq", T::U32x4, &[("a", T::F64x2)], "CVTTPD2DQ xmm, xmm", "Truncate `f64x2` to lower 2 signed `i32` lanes (upper 2 zeroed)."),
        AsmIntrinsicMeta::new(I::SseCvtps2pd, "sse", "cvtps2pd", T::F64x2, &[("a", T::F32x4)], "CVTPS2PD xmm, xmm", "Convert lower 2 `f32` lanes to `f64x2`."),
        AsmIntrinsicMeta::new(I::SseCvtpd2ps, "sse", "cvtpd2ps", T::F32x4, &[("a", T::F64x2)], "CVTPD2PS xmm, xmm", "Convert `f64x2` to lower 2 `f32` lanes (upper 2 zeroed)."),
        // Bitwise & shifts
        AsmIntrinsicMeta::new(I::SsePand, "sse", "pand", T::SameV128, &[("a", T::SameV128), ("b", T::SameV128)], "PAND xmm, xmm", "Bitwise AND `a & b` (any 128-bit vector).").lower(L::VAnd),
        AsmIntrinsicMeta::new(I::SsePor, "sse", "por", T::SameV128, &[("a", T::SameV128), ("b", T::SameV128)], "POR xmm, xmm", "Bitwise OR `a | b` (any 128-bit vector).").lower(L::VOr),
        AsmIntrinsicMeta::new(I::SsePxor, "sse", "pxor", T::SameV128, &[("a", T::SameV128), ("b", T::SameV128)], "PXOR xmm, xmm", "Bitwise XOR `a ^ b` (any 128-bit vector).").lower(L::VXor),
        AsmIntrinsicMeta::new(I::SsePandn, "sse", "pandn", T::SameV128, &[("a", T::SameV128), ("b", T::SameV128)], "PANDN xmm, xmm", "Bitwise AND-NOT `(~a) & b` (any 128-bit vector)."),
        AsmIntrinsicMeta::new(I::SsePsllwImm, "sse", "psllw_imm", T::U16x8, &[("a", T::U16x8), ("shift", T::I64)], "PSLLW xmm, imm8", "Lane-wise left shift by `shift` (`0..=15`).").imm(1, 0, 15).lower(L::VShlImm),
        AsmIntrinsicMeta::new(I::SsePsrlwImm, "sse", "psrlw_imm", T::U16x8, &[("a", T::U16x8), ("shift", T::I64)], "PSRLW xmm, imm8", "Lane-wise logical right shift by `shift` (`0..=15`).").imm(1, 0, 15).lower(L::VLShrImm),
        AsmIntrinsicMeta::new(I::SsePsrawImm, "sse", "psraw_imm", T::U16x8, &[("a", T::U16x8), ("shift", T::I64)], "PSRAW xmm, imm8", "Lane-wise arithmetic right shift by `shift` (`0..=15`).").imm(1, 0, 15).lower(L::VAShrImm),
        AsmIntrinsicMeta::new(I::SsePslldImm, "sse", "pslld_imm", T::U32x4, &[("a", T::U32x4), ("shift", T::I64)], "PSLLD xmm, imm8", "Lane-wise left shift by `shift` (`0..=31`).").imm(1, 0, 31).lower(L::VShlImm),
        AsmIntrinsicMeta::new(I::SsePsrldImm, "sse", "psrld_imm", T::U32x4, &[("a", T::U32x4), ("shift", T::I64)], "PSRLD xmm, imm8", "Lane-wise logical right shift by `shift` (`0..=31`).").imm(1, 0, 31).lower(L::VLShrImm),
        AsmIntrinsicMeta::new(I::SsePsradImm, "sse", "psrad_imm", T::U32x4, &[("a", T::U32x4), ("shift", T::I64)], "PSRAD xmm, imm8", "Lane-wise arithmetic right shift by `shift` (`0..=31`).").imm(1, 0, 31).lower(L::VAShrImm),
        AsmIntrinsicMeta::new(I::SsePsllqImm, "sse", "psllq_imm", T::U64x2, &[("a", T::U64x2), ("shift", T::I64)], "PSLLQ xmm, imm8", "Lane-wise left shift by `shift` (`0..=63`).").imm(1, 0, 63).lower(L::VShlImm),
        AsmIntrinsicMeta::new(I::SsePsrlqImm, "sse", "psrlq_imm", T::U64x2, &[("a", T::U64x2), ("shift", T::I64)], "PSRLQ xmm, imm8", "Lane-wise logical right shift by `shift` (`0..=63`).").imm(1, 0, 63).lower(L::VLShrImm),
        AsmIntrinsicMeta::new(I::SsePslldq, "sse", "pslldq", T::SameV128, &[("a", T::SameV128), ("bytes", T::I64)], "PSLLDQ xmm, imm8", "Shift 128-bit vector left by `bytes` (`0..=16`), zero-filling low bytes.").imm(1, 0, 16),
        AsmIntrinsicMeta::new(I::SsePsrldq, "sse", "psrldq", T::SameV128, &[("a", T::SameV128), ("bytes", T::I64)], "PSRLDQ xmm, imm8", "Shift 128-bit vector right by `bytes` (`0..=16`), zero-filling high bytes.").imm(1, 0, 16),
        // Comparisons, min/max, select & test
        AsmIntrinsicMeta::new(I::SsePcmpeqb, "sse", "pcmpeqb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PCMPEQB xmm, xmm", "Byte equality mask (`0xFF` if equal, else `0x00`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::SsePcmpeqw, "sse", "pcmpeqw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PCMPEQW xmm, xmm", "`u16` equality mask (`0xFFFF` if equal, else `0`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::SsePcmpeqd, "sse", "pcmpeqd", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PCMPEQD xmm, xmm", "`u32` equality mask (`0xFFFFFFFF` if equal, else `0`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::SsePcmpeqq, "sse", "pcmpeqq", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "PCMPEQQ xmm, xmm", "`u64` equality mask (all-ones if equal, else `0`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::SsePcmpgtb, "sse", "pcmpgtb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PCMPGTB xmm, xmm", "Signed `i8` greater-than mask `a > b`.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::SsePcmpgtw, "sse", "pcmpgtw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PCMPGTW xmm, xmm", "Signed `i16` greater-than mask `a > b`.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::SsePcmpgtd, "sse", "pcmpgtd", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PCMPGTD xmm, xmm", "Signed `i32` greater-than mask `a > b`.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::SsePcmpgtq, "sse", "pcmpgtq", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "PCMPGTQ xmm, xmm", "Signed `i64` greater-than mask `a > b`.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::SseCmpeqps, "sse", "cmpeqps", T::U32x4, &[("a", T::F32x4), ("b", T::F32x4)], "CMPPS xmm, xmm, 0", "Float `a == b` mask.").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::SseCmpltps, "sse", "cmpltps", T::U32x4, &[("a", T::F32x4), ("b", T::F32x4)], "CMPPS xmm, xmm, 1", "Float `a < b` mask.").lower(L::VCmp(ICmpCond::Slt)),
        AsmIntrinsicMeta::new(I::SseCmpleps, "sse", "cmpleps", T::U32x4, &[("a", T::F32x4), ("b", T::F32x4)], "CMPPS xmm, xmm, 2", "Float `a <= b` mask.").lower(L::VCmp(ICmpCond::Sle)),
        AsmIntrinsicMeta::new(I::SseCmpgtps, "sse", "cmpgtps", T::U32x4, &[("a", T::F32x4), ("b", T::F32x4)], "CMPPS xmm, xmm, 6", "Float `a > b` mask.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::SseCmpgeps, "sse", "cmpgeps", T::U32x4, &[("a", T::F32x4), ("b", T::F32x4)], "CMPPS xmm, xmm, 5", "Float `a >= b` mask.").lower(L::VCmp(ICmpCond::Sge)),
        AsmIntrinsicMeta::new(I::SseCmpneqps, "sse", "cmpneqps", T::U32x4, &[("a", T::F32x4), ("b", T::F32x4)], "CMPPS xmm, xmm, 4", "Float `a != b` mask.").lower(L::VCmp(ICmpCond::Ne)),
        AsmIntrinsicMeta::new(I::SseCmpeqpd, "sse", "cmpeqpd", T::U64x2, &[("a", T::F64x2), ("b", T::F64x2)], "CMPPD xmm, xmm, 0", "Float `a == b` mask.").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::SseCmpltpd, "sse", "cmpltpd", T::U64x2, &[("a", T::F64x2), ("b", T::F64x2)], "CMPPD xmm, xmm, 1", "Float `a < b` mask.").lower(L::VCmp(ICmpCond::Slt)),
        AsmIntrinsicMeta::new(I::SseCmplepd, "sse", "cmplepd", T::U64x2, &[("a", T::F64x2), ("b", T::F64x2)], "CMPPD xmm, xmm, 2", "Float `a <= b` mask.").lower(L::VCmp(ICmpCond::Sle)),
        AsmIntrinsicMeta::new(I::SseCmpgtpd, "sse", "cmpgtpd", T::U64x2, &[("a", T::F64x2), ("b", T::F64x2)], "CMPPD xmm, xmm, 6", "Float `a > b` mask.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::SseCmpgepd, "sse", "cmpgepd", T::U64x2, &[("a", T::F64x2), ("b", T::F64x2)], "CMPPD xmm, xmm, 5", "Float `a >= b` mask.").lower(L::VCmp(ICmpCond::Sge)),
        AsmIntrinsicMeta::new(I::SseCmpneqpd, "sse", "cmpneqpd", T::U64x2, &[("a", T::F64x2), ("b", T::F64x2)], "CMPPD xmm, xmm, 4", "Float `a != b` mask.").lower(L::VCmp(ICmpCond::Ne)),
        AsmIntrinsicMeta::new(I::SsePminub, "sse", "pminub", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PMINUB xmm, xmm", "Lane-wise unsigned `min(a, b)`.").lower(L::VMin { unsigned: true }),
        AsmIntrinsicMeta::new(I::SsePmaxub, "sse", "pmaxub", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PMAXUB xmm, xmm", "Lane-wise unsigned `max(a, b)`.").lower(L::VMax { unsigned: true }),
        AsmIntrinsicMeta::new(I::SsePminsb, "sse", "pminsb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PMINSB xmm, xmm", "Lane-wise signed `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::SsePmaxsb, "sse", "pmaxsb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PMAXSB xmm, xmm", "Lane-wise signed `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::SsePminuw, "sse", "pminuw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PMINUW xmm, xmm", "Lane-wise unsigned `min(a, b)`.").lower(L::VMin { unsigned: true }),
        AsmIntrinsicMeta::new(I::SsePmaxuw, "sse", "pmaxuw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PMAXUW xmm, xmm", "Lane-wise unsigned `max(a, b)`.").lower(L::VMax { unsigned: true }),
        AsmIntrinsicMeta::new(I::SsePminsw, "sse", "pminsw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PMINSW xmm, xmm", "Lane-wise signed `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::SsePmaxsw, "sse", "pmaxsw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PMAXSW xmm, xmm", "Lane-wise signed `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::SsePminud, "sse", "pminud", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PMINUD xmm, xmm", "Lane-wise unsigned `min(a, b)`.").lower(L::VMin { unsigned: true }),
        AsmIntrinsicMeta::new(I::SsePmaxud, "sse", "pmaxud", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PMAXUD xmm, xmm", "Lane-wise unsigned `max(a, b)`.").lower(L::VMax { unsigned: true }),
        AsmIntrinsicMeta::new(I::SsePminsd, "sse", "pminsd", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PMINSD xmm, xmm", "Lane-wise signed `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::SsePmaxsd, "sse", "pmaxsd", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PMAXSD xmm, xmm", "Lane-wise signed `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::SsePmovmskb, "sse", "pmovmskb", T::U32, &[("a", T::U8x16)], "PMOVMSKB r32, xmm", "Pack high bit of each byte into a 16-bit bitmask.").lower(L::VMoveMask),
        AsmIntrinsicMeta::new(I::SseMovmskps, "sse", "movmskps", T::U32, &[("a", T::F32x4)], "MOVMSKPS r32, xmm", "Pack sign bit of each `f32` lane into a 4-bit bitmask.").lower(L::VMoveMask),
        AsmIntrinsicMeta::new(I::SseMovmskpd, "sse", "movmskpd", T::U32, &[("a", T::F64x2)], "MOVMSKPD r32, xmm", "Pack sign bit of each `f64` lane into a 2-bit bitmask.").lower(L::VMoveMask),
        AsmIntrinsicMeta::new(I::SseSelect, "sse", "select", T::SameV128, &[("mask", T::AnyV128), ("a", T::SameV128), ("b", T::SameV128)], "XORPS + ANDPS + XORPS", "Bitwise select `(mask & a) | (~mask & b)` (any 128-bit vector).").lower(L::VSelect),
        AsmIntrinsicMeta::new(I::SsePblendvb, "sse", "pblendvb", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16), ("mask", T::U8x16)], "PBLENDVB xmm, xmm, xmm0", "Byte blend: `b[i]` if `mask[i] & 0x80 != 0`, else `a[i]`."),
        AsmIntrinsicMeta::new(I::SseBlendvps, "sse", "blendvps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4), ("mask", T::F32x4)], "BLENDVPS xmm, xmm, xmm0", "`f32` blend: `b[i]` if sign bit of `mask[i]` is 1, else `a[i]`."),
        AsmIntrinsicMeta::new(I::SseBlendvpd, "sse", "blendvpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2), ("mask", T::F64x2)], "BLENDVPD xmm, xmm, xmm0", "`f64` blend: `b[i]` if sign bit of `mask[i]` is 1, else `a[i]`."),
        AsmIntrinsicMeta::new(I::SsePblendw, "sse", "pblendw", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8), ("imm", T::I64)], "PBLENDW xmm, xmm, imm8", "Blend `u16` lanes: `b[i]` if `(imm >> i) & 1 != 0`, else `a[i]`.").imm(2, 0, 255),
        AsmIntrinsicMeta::new(I::SsePtestAllZeros, "sse", "ptest_all_zeros", T::Bool, &[("a", T::AnyV128), ("mask", T::AnyV128)], "PTEST + SETZ", "True iff `(a & mask) == 0` across all 128 bits."),
        AsmIntrinsicMeta::new(I::SsePtestAllOnes, "sse", "ptest_all_ones", T::Bool, &[("a", T::AnyV128), ("mask", T::AnyV128)], "PTEST + SETC", "True iff `(~a & mask) == 0` (all bits in `mask` are set in `a`)."),
        // Widening / narrowing / packing
        AsmIntrinsicMeta::new(I::SsePmovzxbw, "sse", "pmovzxbw", T::U16x8, &[("a", T::U8x16)], "PMOVZXBW xmm, xmm", "Zero-extend lower 8 `u8` lanes to `u16x8`."),
        AsmIntrinsicMeta::new(I::SsePmovzxbd, "sse", "pmovzxbd", T::U32x4, &[("a", T::U8x16)], "PMOVZXBD xmm, xmm", "Zero-extend lower 4 `u8` lanes to `u32x4`."),
        AsmIntrinsicMeta::new(I::SsePmovzxbq, "sse", "pmovzxbq", T::U64x2, &[("a", T::U8x16)], "PMOVZXBQ xmm, xmm", "Zero-extend lower 2 `u8` lanes to `u64x2`."),
        AsmIntrinsicMeta::new(I::SsePmovzxwd, "sse", "pmovzxwd", T::U32x4, &[("a", T::U16x8)], "PMOVZXWD xmm, xmm", "Zero-extend lower 4 `u16` lanes to `u32x4`."),
        AsmIntrinsicMeta::new(I::SsePmovzxwq, "sse", "pmovzxwq", T::U64x2, &[("a", T::U16x8)], "PMOVZXWQ xmm, xmm", "Zero-extend lower 2 `u16` lanes to `u64x2`."),
        AsmIntrinsicMeta::new(I::SsePmovzxdq, "sse", "pmovzxdq", T::U64x2, &[("a", T::U32x4)], "PMOVZXDQ xmm, xmm", "Zero-extend lower 2 `u32` lanes to `u64x2`."),
        AsmIntrinsicMeta::new(I::SsePmovsxbw, "sse", "pmovsxbw", T::U16x8, &[("a", T::U8x16)], "PMOVSXBW xmm, xmm", "Sign-extend lower 8 `i8` lanes to `u16x8`."),
        AsmIntrinsicMeta::new(I::SsePmovsxbd, "sse", "pmovsxbd", T::U32x4, &[("a", T::U8x16)], "PMOVSXBD xmm, xmm", "Sign-extend lower 4 `i8` lanes to `u32x4`."),
        AsmIntrinsicMeta::new(I::SsePmovsxbq, "sse", "pmovsxbq", T::U64x2, &[("a", T::U8x16)], "PMOVSXBQ xmm, xmm", "Sign-extend lower 2 `i8` lanes to `u64x2`."),
        AsmIntrinsicMeta::new(I::SsePmovsxwd, "sse", "pmovsxwd", T::U32x4, &[("a", T::U16x8)], "PMOVSXWD xmm, xmm", "Sign-extend lower 4 `i16` lanes to `u32x4`."),
        AsmIntrinsicMeta::new(I::SsePmovsxwq, "sse", "pmovsxwq", T::U64x2, &[("a", T::U16x8)], "PMOVSXWQ xmm, xmm", "Sign-extend lower 2 `i16` lanes to `u64x2`."),
        AsmIntrinsicMeta::new(I::SsePmovsxdq, "sse", "pmovsxdq", T::U64x2, &[("a", T::U32x4)], "PMOVSXDQ xmm, xmm", "Sign-extend lower 2 `i32` lanes to `u64x2`."),
        AsmIntrinsicMeta::new(I::SsePackuswb, "sse", "packuswb", T::U8x16, &[("a", T::U16x8), ("b", T::U16x8)], "PACKUSWB xmm, xmm", "Pack `i16` lanes of `a` then `b` into `u8x16` with unsigned saturation (`[0, 255]`)."),
        AsmIntrinsicMeta::new(I::SsePacksswb, "sse", "packsswb", T::U8x16, &[("a", T::U16x8), ("b", T::U16x8)], "PACKSSWB xmm, xmm", "Pack `i16` lanes of `a` then `b` into `i8x16` with signed saturation (`[-128, 127]`)."),
        AsmIntrinsicMeta::new(I::SsePackusdw, "sse", "packusdw", T::U16x8, &[("a", T::U32x4), ("b", T::U32x4)], "PACKUSDW xmm, xmm", "Pack `i32` lanes of `a` then `b` into `u16x8` with unsigned saturation (`[0, 65535]`)."),
        AsmIntrinsicMeta::new(I::SsePackssdw, "sse", "packssdw", T::U16x8, &[("a", T::U32x4), ("b", T::U32x4)], "PACKSSDW xmm, xmm", "Pack `i32` lanes of `a` then `b` into `i16x8` with signed saturation (`[-32768, 32767]`)."),
        // Permutes, shuffles & unpacks
        AsmIntrinsicMeta::new(I::SsePshufb, "sse", "pshufb", T::U8x16, &[("table", T::U8x16), ("idx", T::U8x16)], "PSHUFB xmm, xmm", "Byte LUT: `table[idx[i] & 0xF]` (`0` if `idx[i] & 0x80 != 0`)."),
        AsmIntrinsicMeta::new(I::SsePshufd, "sse", "pshufd", T::U32x4, &[("a", T::U32x4), ("imm", T::I64)], "PSHUFD xmm, xmm, imm8", "Shuffle `u32` lanes selected by 2-bit fields of `imm` (`0..=255`).").imm(1, 0, 255),
        AsmIntrinsicMeta::new(I::SsePshuflw, "sse", "pshuflw", T::U16x8, &[("a", T::U16x8), ("imm", T::I64)], "PSHUFLW xmm, xmm, imm8", "Shuffle lower 4 `u16` lanes selected by 2-bit fields of `imm` (upper 4 unchanged).").imm(1, 0, 255),
        AsmIntrinsicMeta::new(I::SsePshufhw, "sse", "pshufhw", T::U16x8, &[("a", T::U16x8), ("imm", T::I64)], "PSHUFHW xmm, xmm, imm8", "Shuffle upper 4 `u16` lanes selected by 2-bit fields of `imm` (lower 4 unchanged).").imm(1, 0, 255),
        AsmIntrinsicMeta::new(I::SseShufps, "sse", "shufps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4), ("imm", T::I64)], "SHUFPS xmm, xmm, imm8", "Select lower 2 `f32` lanes from `a` and upper 2 from `b` via 2-bit fields of `imm`.").imm(2, 0, 255),
        AsmIntrinsicMeta::new(I::SseShufpd, "sse", "shufpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2), ("imm", T::I64)], "SHUFPD xmm, xmm, imm8", "Select lane 0 from `a` (`imm & 1`) and lane 1 from `b` (`(imm >> 1) & 1`).").imm(2, 0, 3),
        AsmIntrinsicMeta::new(I::SsePalignr, "sse", "palignr", T::SameV128, &[("hi", T::SameV128), ("lo", T::SameV128), ("imm", T::I64)], "PALIGNR xmm, xmm, imm8", "Concatenate `[hi : lo]` and extract 16 bytes shifted right by `imm` (`0..=31`).").imm(2, 0, 31),
        AsmIntrinsicMeta::new(I::SsePunpcklbw, "sse", "punpcklbw", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PUNPCKLBW xmm, xmm", "Interleave lower 8 bytes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::SsePunpckhbw, "sse", "punpckhbw", T::U8x16, &[("a", T::U8x16), ("b", T::U8x16)], "PUNPCKHBW xmm, xmm", "Interleave upper 8 bytes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::SsePunpcklwd, "sse", "punpcklwd", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PUNPCKLWD xmm, xmm", "Interleave lower 4 `u16` lanes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::SsePunpckhwd, "sse", "punpckhwd", T::U16x8, &[("a", T::U16x8), ("b", T::U16x8)], "PUNPCKHWD xmm, xmm", "Interleave upper 4 `u16` lanes of `a` and `b`."),
        AsmIntrinsicMeta::new(I::SsePunpckldq, "sse", "punpckldq", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PUNPCKLDQ xmm, xmm", "Interleave lower 2 `u32` lanes `[a0, b0, a1, b1]`."),
        AsmIntrinsicMeta::new(I::SsePunpckhdq, "sse", "punpckhdq", T::U32x4, &[("a", T::U32x4), ("b", T::U32x4)], "PUNPCKHDQ xmm, xmm", "Interleave upper 2 `u32` lanes `[a2, b2, a3, b3]`."),
        AsmIntrinsicMeta::new(I::SsePunpcklqdq, "sse", "punpcklqdq", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "PUNPCKLQDQ xmm, xmm", "Interleave lower `u64` lanes `[a0, b0]`."),
        AsmIntrinsicMeta::new(I::SsePunpckhqdq, "sse", "punpckhqdq", T::U64x2, &[("a", T::U64x2), ("b", T::U64x2)], "PUNPCKHQDQ xmm, xmm", "Interleave upper `u64` lanes `[a1, b1]`."),
        AsmIntrinsicMeta::new(I::SseUnpcklps, "sse", "unpcklps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "UNPCKLPS xmm, xmm", "Interleave lower 2 `f32` lanes `[a0, b0, a1, b1]`."),
        AsmIntrinsicMeta::new(I::SseUnpckhps, "sse", "unpckhps", T::F32x4, &[("a", T::F32x4), ("b", T::F32x4)], "UNPCKHPS xmm, xmm", "Interleave upper 2 `f32` lanes `[a2, b2, a3, b3]`."),
        AsmIntrinsicMeta::new(I::SseUnpcklpd, "sse", "unpcklpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "UNPCKLPD xmm, xmm", "Interleave lower `f64` lanes `[a0, b0]`."),
        AsmIntrinsicMeta::new(I::SseUnpckhpd, "sse", "unpckhpd", T::F64x2, &[("a", T::F64x2), ("b", T::F64x2)], "UNPCKHPD xmm, xmm", "Interleave upper `f64` lanes `[a1, b1]`."),

        // --- x86-64 AVX2 (`avx2.*`) ---
        // Bitcasts
        AsmIntrinsicMeta::new(I::Avx2AsU8x32, "avx2", "as_u8x32", T::U8x32, &[("v", T::AnyV256)], "bitcast", "Zero-cost reinterpret of any 256-bit vector as `u8x32`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::Avx2AsU16x16, "avx2", "as_u16x16", T::U16x16, &[("v", T::AnyV256)], "bitcast", "Zero-cost reinterpret of any 256-bit vector as `u16x16`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::Avx2AsU32x8, "avx2", "as_u32x8", T::U32x8, &[("v", T::AnyV256)], "bitcast", "Zero-cost reinterpret of any 256-bit vector as `u32x8`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::Avx2AsU64x4, "avx2", "as_u64x4", T::U64x4, &[("v", T::AnyV256)], "bitcast", "Zero-cost reinterpret of any 256-bit vector as `u64x4`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::Avx2AsF32x8, "avx2", "as_f32x8", T::F32x8, &[("v", T::AnyV256)], "bitcast", "Zero-cost reinterpret of any 256-bit vector as `f32x8`.").lower(L::BitCast),
        AsmIntrinsicMeta::new(I::Avx2AsF64x4, "avx2", "as_f64x4", T::F64x4, &[("v", T::AnyV256)], "bitcast", "Zero-cost reinterpret of any 256-bit vector as `f64x4`.").lower(L::BitCast),
        // Memory
        AsmIntrinsicMeta::new(I::Avx2VmovdquLoadU8, "avx2", "vmovdqu_load_u8", T::U8x32, &[("cur", T::Cursor), ("byte_off", T::I64)], "VMOVDQU ymm, [r64 + disp]", "Unaligned load of `u8x32` at `cur + byte_off`.").mem_read(32).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::Avx2VmovdquLoadU16, "avx2", "vmovdqu_load_u16", T::U16x16, &[("cur", T::Cursor), ("byte_off", T::I64)], "VMOVDQU ymm, [r64 + disp]", "Unaligned load of `u16x16` at `cur + byte_off`.").mem_read(32).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::Avx2VmovdquLoadU32, "avx2", "vmovdqu_load_u32", T::U32x8, &[("cur", T::Cursor), ("byte_off", T::I64)], "VMOVDQU ymm, [r64 + disp]", "Unaligned load of `u32x8` at `cur + byte_off`.").mem_read(32).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::Avx2VmovdquLoadU64, "avx2", "vmovdqu_load_u64", T::U64x4, &[("cur", T::Cursor), ("byte_off", T::I64)], "VMOVDQU ymm, [r64 + disp]", "Unaligned load of `u64x4` at `cur + byte_off`.").mem_read(32).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::Avx2VmovdquLoadF32, "avx2", "vmovdqu_load_f32", T::F32x8, &[("cur", T::Cursor), ("byte_off", T::I64)], "VMOVUPS ymm, [r64 + disp]", "Unaligned load of `f32x8` at `cur + byte_off`.").mem_read(32).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::Avx2VmovdquLoadF64, "avx2", "vmovdqu_load_f64", T::F64x4, &[("cur", T::Cursor), ("byte_off", T::I64)], "VMOVUPD ymm, [r64 + disp]", "Unaligned load of `f64x4` at `cur + byte_off`.").mem_read(32).lower(L::VLoad),
        AsmIntrinsicMeta::new(I::Avx2VmovdquStoreU8, "avx2", "vmovdqu_store_u8", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U8x32)], "VMOVDQU [r64 + disp], ymm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(32).lower(L::VStore),
        AsmIntrinsicMeta::new(I::Avx2VmovdquStoreU16, "avx2", "vmovdqu_store_u16", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U16x16)], "VMOVDQU [r64 + disp], ymm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(32).lower(L::VStore),
        AsmIntrinsicMeta::new(I::Avx2VmovdquStoreU32, "avx2", "vmovdqu_store_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U32x8)], "VMOVDQU [r64 + disp], ymm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(32).lower(L::VStore),
        AsmIntrinsicMeta::new(I::Avx2VmovdquStoreU64, "avx2", "vmovdqu_store_u64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U64x4)], "VMOVDQU [r64 + disp], ymm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(32).lower(L::VStore),
        AsmIntrinsicMeta::new(I::Avx2VmovdquStoreF32, "avx2", "vmovdqu_store_f32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F32x8)], "VMOVUPS [r64 + disp], ymm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(32).lower(L::VStore),
        AsmIntrinsicMeta::new(I::Avx2VmovdquStoreF64, "avx2", "vmovdqu_store_f64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F64x4)], "VMOVUPD [r64 + disp], ymm", "Unaligned store of `val` at `cur + byte_off`.").mem_write(32).lower(L::VStore),
        AsmIntrinsicMeta::new(I::Avx2VmovntdqStoreU8, "avx2", "vmovntdq_store_u8", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U8x32)], "VMOVNTDQ [r64 + disp], ymm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(32).lower(L::VStreamStore),
        AsmIntrinsicMeta::new(I::Avx2VmovntdqStoreU16, "avx2", "vmovntdq_store_u16", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U16x16)], "VMOVNTDQ [r64 + disp], ymm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(32).lower(L::VStreamStore),
        AsmIntrinsicMeta::new(I::Avx2VmovntdqStoreU32, "avx2", "vmovntdq_store_u32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U32x8)], "VMOVNTDQ [r64 + disp], ymm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(32).lower(L::VStreamStore),
        AsmIntrinsicMeta::new(I::Avx2VmovntdqStoreU64, "avx2", "vmovntdq_store_u64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::U64x4)], "VMOVNTDQ [r64 + disp], ymm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(32).lower(L::VStreamStore),
        AsmIntrinsicMeta::new(I::Avx2VmovntpsStoreF32, "avx2", "vmovntps_store_f32", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F32x8)], "VMOVNTPS [r64 + disp], ymm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(32).lower(L::VStreamStore),
        AsmIntrinsicMeta::new(I::Avx2VmovntpdStoreF64, "avx2", "vmovntpd_store_f64", T::Void, &[("cur", T::Cursor), ("byte_off", T::I64), ("val", T::F64x4)], "VMOVNTPD [r64 + disp], ymm", "Non-temporal streaming store (follow with `x64.sfence()`).").mem_write(32).lower(L::VStreamStore),
        // Broadcast & 128-bit lane extract/insert
        AsmIntrinsicMeta::new(I::Avx2Vpbroadcastb, "avx2", "vpbroadcastb", T::U8x32, &[("val", T::U8)], "VPBROADCASTB ymm, xmm", "Broadcast `val` to all 32 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::Avx2Vpbroadcastw, "avx2", "vpbroadcastw", T::U16x16, &[("val", T::U16)], "VPBROADCASTW ymm, xmm", "Broadcast `val` to all 16 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::Avx2Vpbroadcastd, "avx2", "vpbroadcastd", T::U32x8, &[("val", T::U32)], "VPBROADCASTD ymm, xmm", "Broadcast `val` to all 8 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::Avx2Vpbroadcastq, "avx2", "vpbroadcastq", T::U64x4, &[("val", T::U64)], "VPBROADCASTQ ymm, xmm", "Broadcast `val` to all 4 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::Avx2Vbroadcastss, "avx2", "vbroadcastss", T::F32x8, &[("val", T::F32)], "VBROADCASTSS ymm, xmm", "Broadcast `val` to all 8 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::Avx2Vbroadcastsd, "avx2", "vbroadcastsd", T::F64x4, &[("val", T::F64)], "VBROADCASTSD ymm, xmm", "Broadcast `val` to all 4 lanes.").lower(L::VSplat),
        AsmIntrinsicMeta::new(I::Avx2Vbroadcasti128U8, "avx2", "vbroadcasti128_u8", T::U8x32, &[("v", T::U8x16)], "VINSERTI128 ymm, ymm, xmm, 1", "Duplicate 128-bit `u8x16` into both halves of `u8x32`."),
        AsmIntrinsicMeta::new(I::Avx2Vbroadcasti128U32, "avx2", "vbroadcasti128_u32", T::U32x8, &[("v", T::U32x4)], "VINSERTI128 ymm, ymm, xmm, 1", "Duplicate 128-bit `u32x4` into both halves of `u32x8`."),
        AsmIntrinsicMeta::new(I::Avx2Vbroadcastf128F32, "avx2", "vbroadcastf128_f32", T::F32x8, &[("v", T::F32x4)], "VINSERTF128 ymm, ymm, xmm, 1", "Duplicate 128-bit `f32x4` into both halves of `f32x8`."),
        AsmIntrinsicMeta::new(I::Avx2Vextracti128U8, "avx2", "vextracti128_u8", T::U8x16, &[("v", T::U8x32), ("lane", T::I64)], "VEXTRACTI128 xmm, ymm, imm8", "Extract 128-bit half `lane` (`0` = low, `1` = high) as `u8x16`.").imm(1, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vextracti128U16, "avx2", "vextracti128_u16", T::U16x8, &[("v", T::U16x16), ("lane", T::I64)], "VEXTRACTI128 xmm, ymm, imm8", "Extract 128-bit half `lane` (`0` = low, `1` = high) as `u16x8`.").imm(1, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vextracti128U32, "avx2", "vextracti128_u32", T::U32x4, &[("v", T::U32x8), ("lane", T::I64)], "VEXTRACTI128 xmm, ymm, imm8", "Extract 128-bit half `lane` (`0` = low, `1` = high) as `u32x4`.").imm(1, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vextracti128U64, "avx2", "vextracti128_u64", T::U64x2, &[("v", T::U64x4), ("lane", T::I64)], "VEXTRACTI128 xmm, ymm, imm8", "Extract 128-bit half `lane` (`0` = low, `1` = high) as `u64x2`.").imm(1, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vextractf128F32, "avx2", "vextractf128_f32", T::F32x4, &[("v", T::F32x8), ("lane", T::I64)], "VEXTRACTF128 xmm, ymm, imm8", "Extract 128-bit half `lane` (`0` = low, `1` = high) as `f32x4`.").imm(1, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vextractf128F64, "avx2", "vextractf128_f64", T::F64x2, &[("v", T::F64x4), ("lane", T::I64)], "VEXTRACTF128 xmm, ymm, imm8", "Extract 128-bit half `lane` (`0` = low, `1` = high) as `f64x2`.").imm(1, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vinserti128U8, "avx2", "vinserti128_u8", T::U8x32, &[("v", T::U8x32), ("half", T::U8x16), ("lane", T::I64)], "VINSERTI128 ymm, ymm, xmm, imm8", "Replace 128-bit half `lane` (`0` or `1`) of `v` with `half`.").imm(2, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vinserti128U16, "avx2", "vinserti128_u16", T::U16x16, &[("v", T::U16x16), ("half", T::U16x8), ("lane", T::I64)], "VINSERTI128 ymm, ymm, xmm, imm8", "Replace 128-bit half `lane` (`0` or `1`) of `v` with `half`.").imm(2, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vinserti128U32, "avx2", "vinserti128_u32", T::U32x8, &[("v", T::U32x8), ("half", T::U32x4), ("lane", T::I64)], "VINSERTI128 ymm, ymm, xmm, imm8", "Replace 128-bit half `lane` (`0` or `1`) of `v` with `half`.").imm(2, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vinserti128U64, "avx2", "vinserti128_u64", T::U64x4, &[("v", T::U64x4), ("half", T::U64x2), ("lane", T::I64)], "VINSERTI128 ymm, ymm, xmm, imm8", "Replace 128-bit half `lane` (`0` or `1`) of `v` with `half`.").imm(2, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vinsertf128F32, "avx2", "vinsertf128_f32", T::F32x8, &[("v", T::F32x8), ("half", T::F32x4), ("lane", T::I64)], "VINSERTF128 ymm, ymm, xmm, imm8", "Replace 128-bit half `lane` (`0` or `1`) of `v` with `half`.").imm(2, 0, 1),
        AsmIntrinsicMeta::new(I::Avx2Vinsertf128F64, "avx2", "vinsertf128_f64", T::F64x4, &[("v", T::F64x4), ("half", T::F64x2), ("lane", T::I64)], "VINSERTF128 ymm, ymm, xmm, imm8", "Replace 128-bit half `lane` (`0` or `1`) of `v` with `half`.").imm(2, 0, 1),
        // Integer arithmetic
        AsmIntrinsicMeta::new(I::Avx2Vpaddb, "avx2", "vpaddb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPADDB ymm, ymm, ymm", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::Avx2Vpaddw, "avx2", "vpaddw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPADDW ymm, ymm, ymm", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::Avx2Vpaddd, "avx2", "vpaddd", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPADDD ymm, ymm, ymm", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::Avx2Vpaddq, "avx2", "vpaddq", T::U64x4, &[("a", T::U64x4), ("b", T::U64x4)], "VPADDQ ymm, ymm, ymm", "Lane-wise wrapping `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::Avx2Vpsubb, "avx2", "vpsubb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPSUBB ymm, ymm, ymm", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::Avx2Vpsubw, "avx2", "vpsubw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPSUBW ymm, ymm, ymm", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::Avx2Vpsubd, "avx2", "vpsubd", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPSUBD ymm, ymm, ymm", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::Avx2Vpsubq, "avx2", "vpsubq", T::U64x4, &[("a", T::U64x4), ("b", T::U64x4)], "VPSUBQ ymm, ymm, ymm", "Lane-wise wrapping `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::Avx2Vpmullw, "avx2", "vpmullw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPMULLW ymm, ymm, ymm", "Lane-wise wrapping `a * b` (low 16 bits).").lower(L::VMul),
        AsmIntrinsicMeta::new(I::Avx2Vpmulld, "avx2", "vpmulld", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPMULLD ymm, ymm, ymm", "Lane-wise wrapping `a * b` (low 32 bits).").lower(L::VMul),
        AsmIntrinsicMeta::new(I::Avx2Vpmulhw, "avx2", "vpmulhw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPMULHW ymm, ymm, ymm", "Signed `i16 * i16 -> i32`, keeping high 16 bits."),
        AsmIntrinsicMeta::new(I::Avx2Vpmulhuw, "avx2", "vpmulhuw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPMULHUW ymm, ymm, ymm", "Unsigned `u16 * u16 -> u32`, keeping high 16 bits."),
        AsmIntrinsicMeta::new(I::Avx2Vpmuludq, "avx2", "vpmuludq", T::U64x4, &[("a", T::U32x8), ("b", T::U32x8)], "VPMULUDQ ymm, ymm, ymm", "Unsigned widening multiply of even `u32` lanes into `u64x4`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmuldq, "avx2", "vpmuldq", T::U64x4, &[("a", T::U32x8), ("b", T::U32x8)], "VPMULDQ ymm, ymm, ymm", "Signed widening multiply of even `i32` lanes into `u64x4`."),
        AsmIntrinsicMeta::new(I::Avx2Vpaddusb, "avx2", "vpaddusb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPADDUSB ymm, ymm, ymm", "Unsigned saturating add `sat_u8(a + b)`.").lower(L::VUAddSat),
        AsmIntrinsicMeta::new(I::Avx2Vpaddusw, "avx2", "vpaddusw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPADDUSW ymm, ymm, ymm", "Unsigned saturating add `sat_u16(a + b)`.").lower(L::VUAddSat),
        AsmIntrinsicMeta::new(I::Avx2Vpaddsb, "avx2", "vpaddsb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPADDSB ymm, ymm, ymm", "Signed saturating add `sat_i8(a + b)`.").lower(L::VSAddSat),
        AsmIntrinsicMeta::new(I::Avx2Vpaddsw, "avx2", "vpaddsw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPADDSW ymm, ymm, ymm", "Signed saturating add `sat_i16(a + b)`.").lower(L::VSAddSat),
        AsmIntrinsicMeta::new(I::Avx2Vpsubusb, "avx2", "vpsubusb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPSUBUSB ymm, ymm, ymm", "Unsigned saturating subtract `sat_u8(a - b)`.").lower(L::VUSubSat),
        AsmIntrinsicMeta::new(I::Avx2Vpsubusw, "avx2", "vpsubusw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPSUBUSW ymm, ymm, ymm", "Unsigned saturating subtract `sat_u16(a - b)`.").lower(L::VUSubSat),
        AsmIntrinsicMeta::new(I::Avx2Vpsubsb, "avx2", "vpsubsb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPSUBSB ymm, ymm, ymm", "Signed saturating subtract `sat_i8(a - b)`.").lower(L::VSSubSat),
        AsmIntrinsicMeta::new(I::Avx2Vpsubsw, "avx2", "vpsubsw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPSUBSW ymm, ymm, ymm", "Signed saturating subtract `sat_i16(a - b)`.").lower(L::VSSubSat),
        AsmIntrinsicMeta::new(I::Avx2Vpabsb, "avx2", "vpabsb", T::U8x32, &[("a", T::U8x32)], "VPABSB ymm, ymm", "Lane-wise signed absolute value `|i8|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::Avx2Vpabsw, "avx2", "vpabsw", T::U16x16, &[("a", T::U16x16)], "VPABSW ymm, ymm", "Lane-wise signed absolute value `|i16|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::Avx2Vpabsd, "avx2", "vpabsd", T::U32x8, &[("a", T::U32x8)], "VPABSD ymm, ymm", "Lane-wise signed absolute value `|i32|`.").lower(L::VAbs),
        AsmIntrinsicMeta::new(I::Avx2Vpavgb, "avx2", "vpavgb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPAVGB ymm, ymm, ymm", "Unsigned rounding average `(a + b + 1) >> 1` per byte."),
        AsmIntrinsicMeta::new(I::Avx2Vpavgw, "avx2", "vpavgw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPAVGW ymm, ymm, ymm", "Unsigned rounding average `(a + b + 1) >> 1` per `u16`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmaddwd, "avx2", "vpmaddwd", T::U32x8, &[("a", T::U16x16), ("b", T::U16x16)], "VPMADDWD ymm, ymm, ymm", "Multiply pairs of `i16` and horizontally add adjacent `i32` products."),
        AsmIntrinsicMeta::new(I::Avx2Vpmaddubsw, "avx2", "vpmaddubsw", T::U16x16, &[("a", T::U8x32), ("b", T::U8x32)], "VPMADDUBSW ymm, ymm, ymm", "Multiply unsigned `a` bytes by signed `b` bytes and saturating-add adjacent pairs into `i16x16`."),
        AsmIntrinsicMeta::new(I::Avx2Vpsadbw, "avx2", "vpsadbw", T::U64x4, &[("a", T::U8x32), ("b", T::U8x32)], "VPSADBW ymm, ymm, ymm", "Sum of absolute differences of 8-byte blocks into four `u64` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vphaddw, "avx2", "vphaddw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPHADDW ymm, ymm, ymm", "Per-128-bit-lane horizontal pairwise add of `u16` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vphaddd, "avx2", "vphaddd", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPHADDD ymm, ymm, ymm", "Per-128-bit-lane horizontal pairwise add of `u32` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vphsubw, "avx2", "vphsubw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPHSUBW ymm, ymm, ymm", "Per-128-bit-lane horizontal pairwise subtract of `u16` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vphsubd, "avx2", "vphsubd", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPHSUBD ymm, ymm, ymm", "Per-128-bit-lane horizontal pairwise subtract of `u32` lanes."),
        // Float arithmetic, FMA3, rounding & conversions
        AsmIntrinsicMeta::new(I::Avx2Vaddps, "avx2", "vaddps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VADDPS ymm, ymm, ymm", "Lane-wise `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::Avx2Vsubps, "avx2", "vsubps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VSUBPS ymm, ymm, ymm", "Lane-wise `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::Avx2Vmulps, "avx2", "vmulps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VMULPS ymm, ymm, ymm", "Lane-wise `a * b`.").lower(L::VMul),
        AsmIntrinsicMeta::new(I::Avx2Vdivps, "avx2", "vdivps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VDIVPS ymm, ymm, ymm", "Lane-wise `a / b`.").lower(L::VDiv),
        AsmIntrinsicMeta::new(I::Avx2Vminps, "avx2", "vminps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VMINPS ymm, ymm, ymm", "Lane-wise `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::Avx2Vmaxps, "avx2", "vmaxps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VMAXPS ymm, ymm, ymm", "Lane-wise `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::Avx2Vsqrtps, "avx2", "vsqrtps", T::F32x8, &[("a", T::F32x8)], "VSQRTPS ymm, ymm", "Lane-wise `sqrt(a)`.").lower(L::VSqrt),
        AsmIntrinsicMeta::new(I::Avx2Vaddpd, "avx2", "vaddpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VADDPD ymm, ymm, ymm", "Lane-wise `a + b`.").lower(L::VAdd),
        AsmIntrinsicMeta::new(I::Avx2Vsubpd, "avx2", "vsubpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VSUBPD ymm, ymm, ymm", "Lane-wise `a - b`.").lower(L::VSub),
        AsmIntrinsicMeta::new(I::Avx2Vmulpd, "avx2", "vmulpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VMULPD ymm, ymm, ymm", "Lane-wise `a * b`.").lower(L::VMul),
        AsmIntrinsicMeta::new(I::Avx2Vdivpd, "avx2", "vdivpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VDIVPD ymm, ymm, ymm", "Lane-wise `a / b`.").lower(L::VDiv),
        AsmIntrinsicMeta::new(I::Avx2Vminpd, "avx2", "vminpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VMINPD ymm, ymm, ymm", "Lane-wise `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::Avx2Vmaxpd, "avx2", "vmaxpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VMAXPD ymm, ymm, ymm", "Lane-wise `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::Avx2Vsqrtpd, "avx2", "vsqrtpd", T::F64x4, &[("a", T::F64x4)], "VSQRTPD ymm, ymm", "Lane-wise `sqrt(a)`.").lower(L::VSqrt),
        AsmIntrinsicMeta::new(I::Avx2Vfmadd231ps, "avx2", "vfmadd231ps", T::F32x8, &[("acc", T::F32x8), ("a", T::F32x8), ("b", T::F32x8)], "VFMADD231PS ymm, ymm, ymm", "Lane-wise fused multiply-add `a * b + acc`.").tied_arg0().lower(L::VFma),
        AsmIntrinsicMeta::new(I::Avx2Vfmadd231pd, "avx2", "vfmadd231pd", T::F64x4, &[("acc", T::F64x4), ("a", T::F64x4), ("b", T::F64x4)], "VFMADD231PD ymm, ymm, ymm", "Lane-wise fused multiply-add `a * b + acc`.").tied_arg0().lower(L::VFma),
        AsmIntrinsicMeta::new(I::Avx2Vfmsub231ps, "avx2", "vfmsub231ps", T::F32x8, &[("acc", T::F32x8), ("a", T::F32x8), ("b", T::F32x8)], "VFMSUB231PS ymm, ymm, ymm", "Lane-wise fused multiply-subtract `a * b - acc`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::Avx2Vfmsub231pd, "avx2", "vfmsub231pd", T::F64x4, &[("acc", T::F64x4), ("a", T::F64x4), ("b", T::F64x4)], "VFMSUB231PD ymm, ymm, ymm", "Lane-wise fused multiply-subtract `a * b - acc`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::Avx2Vfnmadd231ps, "avx2", "vfnmadd231ps", T::F32x8, &[("acc", T::F32x8), ("a", T::F32x8), ("b", T::F32x8)], "VFNMADD231PS ymm, ymm, ymm", "Lane-wise fused negative multiply-add `acc - a * b`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::Avx2Vfnmadd231pd, "avx2", "vfnmadd231pd", T::F64x4, &[("acc", T::F64x4), ("a", T::F64x4), ("b", T::F64x4)], "VFNMADD231PD ymm, ymm, ymm", "Lane-wise fused negative multiply-add `acc - a * b`.").tied_arg0(),
        AsmIntrinsicMeta::new(I::Avx2Vhaddps, "avx2", "vhaddps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VHADDPS ymm, ymm, ymm", "Per-128-bit-lane horizontal `f32` add."),
        AsmIntrinsicMeta::new(I::Avx2Vhsubps, "avx2", "vhsubps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VHSUBPS ymm, ymm, ymm", "Per-128-bit-lane horizontal `f32` subtract."),
        AsmIntrinsicMeta::new(I::Avx2Vhaddpd, "avx2", "vhaddpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VHADDPD ymm, ymm, ymm", "Per-128-bit-lane horizontal `f64` add."),
        AsmIntrinsicMeta::new(I::Avx2Vhsubpd, "avx2", "vhsubpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VHSUBPD ymm, ymm, ymm", "Per-128-bit-lane horizontal `f64` subtract."),
        AsmIntrinsicMeta::new(I::Avx2Vrcpps, "avx2", "vrcpps", T::F32x8, &[("a", T::F32x8)], "VRCPPS ymm, ymm", "Approximate reciprocal `1.0 / a` (~12-bit precision)."),
        AsmIntrinsicMeta::new(I::Avx2Vrsqrtps, "avx2", "vrsqrtps", T::F32x8, &[("a", T::F32x8)], "VRSQRTPS ymm, ymm", "Approximate reciprocal square root `1.0 / sqrt(a)` (~12-bit precision)."),
        AsmIntrinsicMeta::new(I::Avx2Vroundps, "avx2", "vroundps", T::F32x8, &[("a", T::F32x8), ("mode", T::I64)], "VROUNDPS ymm, ymm, imm8", "Round `f32x8` (`mode`: 8=nearest, 9=floor, 10=ceil, 11=trunc).").imm(1, 0, 15),
        AsmIntrinsicMeta::new(I::Avx2Vroundpd, "avx2", "vroundpd", T::F64x4, &[("a", T::F64x4), ("mode", T::I64)], "VROUNDPD ymm, ymm, imm8", "Round `f64x4` (`mode`: 8=nearest, 9=floor, 10=ceil, 11=trunc).").imm(1, 0, 15),
        AsmIntrinsicMeta::new(I::Avx2Vcvtdq2ps, "avx2", "vcvtdq2ps", T::F32x8, &[("a", T::U32x8)], "VCVTDQ2PS ymm, ymm", "Convert signed `i32x8` to `f32x8`.").lower(L::VCast { signed: true }),
        AsmIntrinsicMeta::new(I::Avx2Vcvttps2dq, "avx2", "vcvttps2dq", T::U32x8, &[("a", T::F32x8)], "VCVTTPS2DQ ymm, ymm", "Truncate `f32x8` to signed `i32x8`.").lower(L::VCast { signed: true }),
        AsmIntrinsicMeta::new(I::Avx2Vcvtps2dq, "avx2", "vcvtps2dq", T::U32x8, &[("a", T::F32x8)], "VCVTPS2DQ ymm, ymm", "Convert `f32x8` to signed `i32x8` (round-to-nearest-even)."),
        AsmIntrinsicMeta::new(I::Avx2Vcvtdq2pd, "avx2", "vcvtdq2pd", T::F64x4, &[("a", T::U32x4)], "VCVTDQ2PD ymm, xmm", "Convert 4 signed `i32` lanes (`u32x4`) to `f64x4`."),
        AsmIntrinsicMeta::new(I::Avx2Vcvttpd2dq, "avx2", "vcvttpd2dq", T::U32x4, &[("a", T::F64x4)], "VCVTTPD2DQ xmm, ymm", "Truncate `f64x4` to 4 signed `i32` lanes (`u32x4`)."),
        AsmIntrinsicMeta::new(I::Avx2Vcvtps2pd, "avx2", "vcvtps2pd", T::F64x4, &[("a", T::F32x4)], "VCVTPS2PD ymm, xmm", "Convert `f32x4` to `f64x4`."),
        AsmIntrinsicMeta::new(I::Avx2Vcvtpd2ps, "avx2", "vcvtpd2ps", T::F32x4, &[("a", T::F64x4)], "VCVTPD2PS xmm, ymm", "Convert `f64x4` to `f32x4`."),
        // Bitwise & shifts
        AsmIntrinsicMeta::new(I::Avx2Vpand, "avx2", "vpand", T::SameV256, &[("a", T::SameV256), ("b", T::SameV256)], "VPAND ymm, ymm, ymm", "Bitwise AND `a & b` (any 256-bit vector).").lower(L::VAnd),
        AsmIntrinsicMeta::new(I::Avx2Vpor, "avx2", "vpor", T::SameV256, &[("a", T::SameV256), ("b", T::SameV256)], "VPOR ymm, ymm, ymm", "Bitwise OR `a | b` (any 256-bit vector).").lower(L::VOr),
        AsmIntrinsicMeta::new(I::Avx2Vpxor, "avx2", "vpxor", T::SameV256, &[("a", T::SameV256), ("b", T::SameV256)], "VPXOR ymm, ymm, ymm", "Bitwise XOR `a ^ b` (any 256-bit vector).").lower(L::VXor),
        AsmIntrinsicMeta::new(I::Avx2Vpandn, "avx2", "vpandn", T::SameV256, &[("a", T::SameV256), ("b", T::SameV256)], "VPANDN ymm, ymm, ymm", "Bitwise AND-NOT `(~a) & b` (any 256-bit vector)."),
        AsmIntrinsicMeta::new(I::Avx2VpsllwImm, "avx2", "vpsllw_imm", T::U16x16, &[("a", T::U16x16), ("shift", T::I64)], "VPSLLW ymm, ymm, imm8", "Lane-wise left shift by `shift` (`0..=15`).").imm(1, 0, 15).lower(L::VShlImm),
        AsmIntrinsicMeta::new(I::Avx2VpsrlwImm, "avx2", "vpsrlw_imm", T::U16x16, &[("a", T::U16x16), ("shift", T::I64)], "VPSRLW ymm, ymm, imm8", "Lane-wise logical right shift by `shift` (`0..=15`).").imm(1, 0, 15).lower(L::VLShrImm),
        AsmIntrinsicMeta::new(I::Avx2VpsrawImm, "avx2", "vpsraw_imm", T::U16x16, &[("a", T::U16x16), ("shift", T::I64)], "VPSRAW ymm, ymm, imm8", "Lane-wise arithmetic right shift by `shift` (`0..=15`).").imm(1, 0, 15).lower(L::VAShrImm),
        AsmIntrinsicMeta::new(I::Avx2VpslldImm, "avx2", "vpslld_imm", T::U32x8, &[("a", T::U32x8), ("shift", T::I64)], "VPSLLD ymm, ymm, imm8", "Lane-wise left shift by `shift` (`0..=31`).").imm(1, 0, 31).lower(L::VShlImm),
        AsmIntrinsicMeta::new(I::Avx2VpsrldImm, "avx2", "vpsrld_imm", T::U32x8, &[("a", T::U32x8), ("shift", T::I64)], "VPSRLD ymm, ymm, imm8", "Lane-wise logical right shift by `shift` (`0..=31`).").imm(1, 0, 31).lower(L::VLShrImm),
        AsmIntrinsicMeta::new(I::Avx2VpsradImm, "avx2", "vpsrad_imm", T::U32x8, &[("a", T::U32x8), ("shift", T::I64)], "VPSRAD ymm, ymm, imm8", "Lane-wise arithmetic right shift by `shift` (`0..=31`).").imm(1, 0, 31).lower(L::VAShrImm),
        AsmIntrinsicMeta::new(I::Avx2VpsllqImm, "avx2", "vpsllq_imm", T::U64x4, &[("a", T::U64x4), ("shift", T::I64)], "VPSLLQ ymm, ymm, imm8", "Lane-wise left shift by `shift` (`0..=63`).").imm(1, 0, 63).lower(L::VShlImm),
        AsmIntrinsicMeta::new(I::Avx2VpsrlqImm, "avx2", "vpsrlq_imm", T::U64x4, &[("a", T::U64x4), ("shift", T::I64)], "VPSRLQ ymm, ymm, imm8", "Lane-wise logical right shift by `shift` (`0..=63`).").imm(1, 0, 63).lower(L::VLShrImm),
        AsmIntrinsicMeta::new(I::Avx2Vpsllvd, "avx2", "vpsllvd", T::U32x8, &[("a", T::U32x8), ("counts", T::U32x8)], "VPSLLVD ymm, ymm, ymm", "Per-lane variable left shift `a[i] << counts[i]`.").lower(L::VShl),
        AsmIntrinsicMeta::new(I::Avx2Vpsrlvd, "avx2", "vpsrlvd", T::U32x8, &[("a", T::U32x8), ("counts", T::U32x8)], "VPSRLVD ymm, ymm, ymm", "Per-lane variable logical right shift `a[i] >> counts[i]`.").lower(L::VLShr),
        AsmIntrinsicMeta::new(I::Avx2Vpsravd, "avx2", "vpsravd", T::U32x8, &[("a", T::U32x8), ("counts", T::U32x8)], "VPSRAVD ymm, ymm, ymm", "Per-lane variable arithmetic right shift `a[i] >> counts[i]`.").lower(L::VAShr),
        AsmIntrinsicMeta::new(I::Avx2Vpsllvq, "avx2", "vpsllvq", T::U64x4, &[("a", T::U64x4), ("counts", T::U64x4)], "VPSLLVQ ymm, ymm, ymm", "Per-lane variable left shift `a[i] << counts[i]`.").lower(L::VShl),
        AsmIntrinsicMeta::new(I::Avx2Vpsrlvq, "avx2", "vpsrlvq", T::U64x4, &[("a", T::U64x4), ("counts", T::U64x4)], "VPSRLVQ ymm, ymm, ymm", "Per-lane variable logical right shift `a[i] >> counts[i]`.").lower(L::VLShr),
        AsmIntrinsicMeta::new(I::Avx2Vpslldq, "avx2", "vpslldq", T::SameV256, &[("a", T::SameV256), ("bytes", T::I64)], "VPSLLDQ ymm, ymm, imm8", "Shift each 128-bit lane left by `bytes` (`0..=16`), zero-filling low bytes.").imm(1, 0, 16),
        AsmIntrinsicMeta::new(I::Avx2Vpsrldq, "avx2", "vpsrldq", T::SameV256, &[("a", T::SameV256), ("bytes", T::I64)], "VPSRLDQ ymm, ymm, imm8", "Shift each 128-bit lane right by `bytes` (`0..=16`), zero-filling high bytes.").imm(1, 0, 16),
        // Comparisons, min/max, blend & test
        AsmIntrinsicMeta::new(I::Avx2Vpcmpeqb, "avx2", "vpcmpeqb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPCMPEQB ymm, ymm, ymm", "Byte equality mask (`0xFF` if equal, else `0x00`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::Avx2Vpcmpeqw, "avx2", "vpcmpeqw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPCMPEQW ymm, ymm, ymm", "`u16` equality mask (`0xFFFF` if equal, else `0`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::Avx2Vpcmpeqd, "avx2", "vpcmpeqd", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPCMPEQD ymm, ymm, ymm", "`u32` equality mask (`0xFFFFFFFF` if equal, else `0`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::Avx2Vpcmpeqq, "avx2", "vpcmpeqq", T::U64x4, &[("a", T::U64x4), ("b", T::U64x4)], "VPCMPEQQ ymm, ymm, ymm", "`u64` equality mask (all-ones if equal, else `0`).").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::Avx2Vpcmpgtb, "avx2", "vpcmpgtb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPCMPGTB ymm, ymm, ymm", "Signed `i8` greater-than mask `a > b`.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::Avx2Vpcmpgtw, "avx2", "vpcmpgtw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPCMPGTW ymm, ymm, ymm", "Signed `i16` greater-than mask `a > b`.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::Avx2Vpcmpgtd, "avx2", "vpcmpgtd", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPCMPGTD ymm, ymm, ymm", "Signed `i32` greater-than mask `a > b`.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::Avx2Vpcmpgtq, "avx2", "vpcmpgtq", T::U64x4, &[("a", T::U64x4), ("b", T::U64x4)], "VPCMPGTQ ymm, ymm, ymm", "Signed `i64` greater-than mask `a > b`.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpeqps, "avx2", "vcmpeqps", T::U32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VCMPPS ymm, ymm, ymm, 0", "Float `a == b` mask.").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpltps, "avx2", "vcmpltps", T::U32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VCMPPS ymm, ymm, ymm, 1", "Float `a < b` mask.").lower(L::VCmp(ICmpCond::Slt)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpleps, "avx2", "vcmpleps", T::U32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VCMPPS ymm, ymm, ymm, 2", "Float `a <= b` mask.").lower(L::VCmp(ICmpCond::Sle)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpgtps, "avx2", "vcmpgtps", T::U32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VCMPPS ymm, ymm, ymm, 6", "Float `a > b` mask.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpgeps, "avx2", "vcmpgeps", T::U32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VCMPPS ymm, ymm, ymm, 5", "Float `a >= b` mask.").lower(L::VCmp(ICmpCond::Sge)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpneqps, "avx2", "vcmpneqps", T::U32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VCMPPS ymm, ymm, ymm, 4", "Float `a != b` mask.").lower(L::VCmp(ICmpCond::Ne)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpeqpd, "avx2", "vcmpeqpd", T::U64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VCMPPD ymm, ymm, ymm, 0", "Float `a == b` mask.").lower(L::VCmp(ICmpCond::Eq)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpltpd, "avx2", "vcmpltpd", T::U64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VCMPPD ymm, ymm, ymm, 1", "Float `a < b` mask.").lower(L::VCmp(ICmpCond::Slt)),
        AsmIntrinsicMeta::new(I::Avx2Vcmplepd, "avx2", "vcmplepd", T::U64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VCMPPD ymm, ymm, ymm, 2", "Float `a <= b` mask.").lower(L::VCmp(ICmpCond::Sle)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpgtpd, "avx2", "vcmpgtpd", T::U64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VCMPPD ymm, ymm, ymm, 6", "Float `a > b` mask.").lower(L::VCmp(ICmpCond::Sgt)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpgepd, "avx2", "vcmpgepd", T::U64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VCMPPD ymm, ymm, ymm, 5", "Float `a >= b` mask.").lower(L::VCmp(ICmpCond::Sge)),
        AsmIntrinsicMeta::new(I::Avx2Vcmpneqpd, "avx2", "vcmpneqpd", T::U64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VCMPPD ymm, ymm, ymm, 4", "Float `a != b` mask.").lower(L::VCmp(ICmpCond::Ne)),
        AsmIntrinsicMeta::new(I::Avx2Vpminub, "avx2", "vpminub", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPMINUB ymm, ymm, ymm", "Lane-wise unsigned `min(a, b)`.").lower(L::VMin { unsigned: true }),
        AsmIntrinsicMeta::new(I::Avx2Vpmaxub, "avx2", "vpmaxub", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPMAXUB ymm, ymm, ymm", "Lane-wise unsigned `max(a, b)`.").lower(L::VMax { unsigned: true }),
        AsmIntrinsicMeta::new(I::Avx2Vpminsb, "avx2", "vpminsb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPMINSB ymm, ymm, ymm", "Lane-wise signed `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::Avx2Vpmaxsb, "avx2", "vpmaxsb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPMAXSB ymm, ymm, ymm", "Lane-wise signed `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::Avx2Vpminuw, "avx2", "vpminuw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPMINUW ymm, ymm, ymm", "Lane-wise unsigned `min(a, b)`.").lower(L::VMin { unsigned: true }),
        AsmIntrinsicMeta::new(I::Avx2Vpmaxuw, "avx2", "vpmaxuw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPMAXUW ymm, ymm, ymm", "Lane-wise unsigned `max(a, b)`.").lower(L::VMax { unsigned: true }),
        AsmIntrinsicMeta::new(I::Avx2Vpminsw, "avx2", "vpminsw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPMINSW ymm, ymm, ymm", "Lane-wise signed `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::Avx2Vpmaxsw, "avx2", "vpmaxsw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPMAXSW ymm, ymm, ymm", "Lane-wise signed `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::Avx2Vpminud, "avx2", "vpminud", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPMINUD ymm, ymm, ymm", "Lane-wise unsigned `min(a, b)`.").lower(L::VMin { unsigned: true }),
        AsmIntrinsicMeta::new(I::Avx2Vpmaxud, "avx2", "vpmaxud", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPMAXUD ymm, ymm, ymm", "Lane-wise unsigned `max(a, b)`.").lower(L::VMax { unsigned: true }),
        AsmIntrinsicMeta::new(I::Avx2Vpminsd, "avx2", "vpminsd", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPMINSD ymm, ymm, ymm", "Lane-wise signed `min(a, b)`.").lower(L::VMin { unsigned: false }),
        AsmIntrinsicMeta::new(I::Avx2Vpmaxsd, "avx2", "vpmaxsd", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPMAXSD ymm, ymm, ymm", "Lane-wise signed `max(a, b)`.").lower(L::VMax { unsigned: false }),
        AsmIntrinsicMeta::new(I::Avx2Vpmovmskb, "avx2", "vpmovmskb", T::U32, &[("a", T::U8x32)], "VPMOVMSKB r32, ymm", "Pack high bit of each byte into a 32-bit bitmask.").lower(L::VMoveMask),
        AsmIntrinsicMeta::new(I::Avx2Vmovmskps, "avx2", "vmovmskps", T::U32, &[("a", T::F32x8)], "VMOVMSKPS r32, ymm", "Pack sign bit of each `f32` lane into an 8-bit bitmask.").lower(L::VMoveMask),
        AsmIntrinsicMeta::new(I::Avx2Vmovmskpd, "avx2", "vmovmskpd", T::U32, &[("a", T::F64x4)], "VMOVMSKPD r32, ymm", "Pack sign bit of each `f64` lane into a 4-bit bitmask.").lower(L::VMoveMask),
        AsmIntrinsicMeta::new(I::Avx2Vpblendvb, "avx2", "vpblendvb", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32), ("mask", T::U8x32)], "VPBLENDVB ymm, ymm, ymm, ymm", "Byte blend: `b[i]` if `mask[i] & 0x80 != 0`, else `a[i]`."),
        AsmIntrinsicMeta::new(I::Avx2Vblendvps, "avx2", "vblendvps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8), ("mask", T::F32x8)], "VBLENDVPS ymm, ymm, ymm, ymm", "`f32` blend: `b[i]` if sign bit of `mask[i]` is 1, else `a[i]`."),
        AsmIntrinsicMeta::new(I::Avx2Vblendvpd, "avx2", "vblendvpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4), ("mask", T::F64x4)], "VBLENDVPD ymm, ymm, ymm, ymm", "`f64` blend: `b[i]` if sign bit of `mask[i]` is 1, else `a[i]`."),
        AsmIntrinsicMeta::new(I::Avx2Vpblendw, "avx2", "vpblendw", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16), ("imm", T::I64)], "VPBLENDW ymm, ymm, ymm, imm8", "Per-128-bit-lane `u16` blend controlled by bits `0..7` of `imm`.").imm(2, 0, 255),
        AsmIntrinsicMeta::new(I::Avx2Vpblendd, "avx2", "vpblendd", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8), ("imm", T::I64)], "VPBLENDD ymm, ymm, ymm, imm8", "Blend 8 `u32` lanes: `b[i]` if `(imm >> i) & 1 != 0`, else `a[i]`.").imm(2, 0, 255),
        AsmIntrinsicMeta::new(I::Avx2VptestAllZeros, "avx2", "vptest_all_zeros", T::Bool, &[("a", T::AnyV256), ("mask", T::AnyV256)], "VPTEST + SETZ", "True iff `(a & mask) == 0` across all 256 bits."),
        AsmIntrinsicMeta::new(I::Avx2VptestAllOnes, "avx2", "vptest_all_ones", T::Bool, &[("a", T::AnyV256), ("mask", T::AnyV256)], "VPTEST + SETC", "True iff `(~a & mask) == 0` (all bits in `mask` are set in `a`)."),
        // Widening / narrowing / packing
        AsmIntrinsicMeta::new(I::Avx2Vpmovzxbw, "avx2", "vpmovzxbw", T::U16x16, &[("a", T::U8x16)], "VPMOVZXBW ymm, xmm", "Zero-extend 16 `u8` lanes to `u16x16`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovzxbd, "avx2", "vpmovzxbd", T::U32x8, &[("a", T::U8x16)], "VPMOVZXBD ymm, xmm", "Zero-extend lower 8 `u8` lanes to `u32x8`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovzxbq, "avx2", "vpmovzxbq", T::U64x4, &[("a", T::U8x16)], "VPMOVZXBQ ymm, xmm", "Zero-extend lower 4 `u8` lanes to `u64x4`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovzxwd, "avx2", "vpmovzxwd", T::U32x8, &[("a", T::U16x8)], "VPMOVZXWD ymm, xmm", "Zero-extend 8 `u16` lanes to `u32x8`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovzxwq, "avx2", "vpmovzxwq", T::U64x4, &[("a", T::U16x8)], "VPMOVZXWQ ymm, xmm", "Zero-extend lower 4 `u16` lanes to `u64x4`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovzxdq, "avx2", "vpmovzxdq", T::U64x4, &[("a", T::U32x4)], "VPMOVZXDQ ymm, xmm", "Zero-extend 4 `u32` lanes to `u64x4`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovsxbw, "avx2", "vpmovsxbw", T::U16x16, &[("a", T::U8x16)], "VPMOVSXBW ymm, xmm", "Sign-extend 16 `i8` lanes to `u16x16`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovsxbd, "avx2", "vpmovsxbd", T::U32x8, &[("a", T::U8x16)], "VPMOVSXBD ymm, xmm", "Sign-extend lower 8 `i8` lanes to `u32x8`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovsxbq, "avx2", "vpmovsxbq", T::U64x4, &[("a", T::U8x16)], "VPMOVSXBQ ymm, xmm", "Sign-extend lower 4 `i8` lanes to `u64x4`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovsxwd, "avx2", "vpmovsxwd", T::U32x8, &[("a", T::U16x8)], "VPMOVSXWD ymm, xmm", "Sign-extend 8 `i16` lanes to `u32x8`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovsxwq, "avx2", "vpmovsxwq", T::U64x4, &[("a", T::U16x8)], "VPMOVSXWQ ymm, xmm", "Sign-extend lower 4 `i16` lanes to `u64x4`."),
        AsmIntrinsicMeta::new(I::Avx2Vpmovsxdq, "avx2", "vpmovsxdq", T::U64x4, &[("a", T::U32x4)], "VPMOVSXDQ ymm, xmm", "Sign-extend 4 `i32` lanes to `u64x4`."),
        AsmIntrinsicMeta::new(I::Avx2Vpackuswb, "avx2", "vpackuswb", T::U8x32, &[("a", T::U16x16), ("b", T::U16x16)], "VPACKUSWB ymm, ymm, ymm", "Per-128-bit-lane saturating pack of `i16` to `u8`."),
        AsmIntrinsicMeta::new(I::Avx2Vpacksswb, "avx2", "vpacksswb", T::U8x32, &[("a", T::U16x16), ("b", T::U16x16)], "VPACKSSWB ymm, ymm, ymm", "Per-128-bit-lane saturating pack of `i16` to `i8`."),
        AsmIntrinsicMeta::new(I::Avx2Vpackusdw, "avx2", "vpackusdw", T::U16x16, &[("a", T::U32x8), ("b", T::U32x8)], "VPACKUSDW ymm, ymm, ymm", "Per-128-bit-lane saturating pack of `i32` to `u16`."),
        AsmIntrinsicMeta::new(I::Avx2Vpackssdw, "avx2", "vpackssdw", T::U16x16, &[("a", T::U32x8), ("b", T::U32x8)], "VPACKSSDW ymm, ymm, ymm", "Per-128-bit-lane saturating pack of `i32` to `i16`."),
        // Permutes, shuffles & unpacks
        AsmIntrinsicMeta::new(I::Avx2Vpshufb, "avx2", "vpshufb", T::U8x32, &[("table", T::U8x32), ("idx", T::U8x32)], "VPSHUFB ymm, ymm, ymm", "Per-128-bit-lane byte LUT: `lane[idx[i] & 0xF]` (`0` if `idx[i] & 0x80 != 0`)."),
        AsmIntrinsicMeta::new(I::Avx2Vpshufd, "avx2", "vpshufd", T::U32x8, &[("a", T::U32x8), ("imm", T::I64)], "VPSHUFD ymm, ymm, imm8", "Per-128-bit-lane `u32` shuffle via 2-bit fields of `imm`.").imm(1, 0, 255),
        AsmIntrinsicMeta::new(I::Avx2Vpshuflw, "avx2", "vpshuflw", T::U16x16, &[("a", T::U16x16), ("imm", T::I64)], "VPSHUFLW ymm, ymm, imm8", "Per-128-bit-lane shuffle of lower 4 `u16` lanes.").imm(1, 0, 255),
        AsmIntrinsicMeta::new(I::Avx2Vpshufhw, "avx2", "vpshufhw", T::U16x16, &[("a", T::U16x16), ("imm", T::I64)], "VPSHUFHW ymm, ymm, imm8", "Per-128-bit-lane shuffle of upper 4 `u16` lanes.").imm(1, 0, 255),
        AsmIntrinsicMeta::new(I::Avx2Vshufps, "avx2", "vshufps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8), ("imm", T::I64)], "VSHUFPS ymm, ymm, ymm, imm8", "Per-128-bit-lane `f32` shuffle from `a` and `b`.").imm(2, 0, 255),
        AsmIntrinsicMeta::new(I::Avx2Vshufpd, "avx2", "vshufpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4), ("imm", T::I64)], "VSHUFPD ymm, ymm, ymm, imm8", "Per-128-bit-lane `f64` shuffle (`imm` bits `0..3`).").imm(2, 0, 15),
        AsmIntrinsicMeta::new(I::Avx2Vpalignr, "avx2", "vpalignr", T::SameV256, &[("hi", T::SameV256), ("lo", T::SameV256), ("imm", T::I64)], "VPALIGNR ymm, ymm, ymm, imm8", "Per-128-bit-lane `[hi : lo] >> imm` bytes (`0..=31`).").imm(2, 0, 31),
        AsmIntrinsicMeta::new(I::Avx2Vperm2i128, "avx2", "vperm2i128", T::SameV256, &[("a", T::SameV256), ("b", T::SameV256), ("imm", T::I64)], "VPERM2I128 ymm, ymm, ymm, imm8", "Permute 128-bit halves from `a` and `b` (`imm` nibbles select `a.lo/a.hi/b.lo/b.hi` or zero).").imm(2, 0, 255),
        AsmIntrinsicMeta::new(I::Avx2Vpermq, "avx2", "vpermq", T::U64x4, &[("a", T::U64x4), ("imm", T::I64)], "VPERMQ ymm, ymm, imm8", "Cross-lane permute of 4 `u64` lanes via 2-bit fields of `imm`.").imm(1, 0, 255),
        AsmIntrinsicMeta::new(I::Avx2Vpermpd, "avx2", "vpermpd", T::F64x4, &[("a", T::F64x4), ("imm", T::I64)], "VPERMPD ymm, ymm, imm8", "Cross-lane permute of 4 `f64` lanes via 2-bit fields of `imm`.").imm(1, 0, 255),
        AsmIntrinsicMeta::new(I::Avx2Vpermd, "avx2", "vpermd", T::U32x8, &[("idx", T::U32x8), ("src", T::U32x8)], "VPERMD ymm, ymm, ymm", "Cross-lane permute `src[idx[i] & 7]` across all 8 `u32` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vpermps, "avx2", "vpermps", T::F32x8, &[("idx", T::U32x8), ("src", T::F32x8)], "VPERMPS ymm, ymm, ymm", "Cross-lane permute `src[idx[i] & 7]` across all 8 `f32` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vpunpcklbw, "avx2", "vpunpcklbw", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPUNPCKLBW ymm, ymm, ymm", "Per-128-bit-lane interleave of lower 8 bytes."),
        AsmIntrinsicMeta::new(I::Avx2Vpunpckhbw, "avx2", "vpunpckhbw", T::U8x32, &[("a", T::U8x32), ("b", T::U8x32)], "VPUNPCKHBW ymm, ymm, ymm", "Per-128-bit-lane interleave of upper 8 bytes."),
        AsmIntrinsicMeta::new(I::Avx2Vpunpcklwd, "avx2", "vpunpcklwd", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPUNPCKLWD ymm, ymm, ymm", "Per-128-bit-lane interleave of lower 4 `u16` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vpunpckhwd, "avx2", "vpunpckhwd", T::U16x16, &[("a", T::U16x16), ("b", T::U16x16)], "VPUNPCKHWD ymm, ymm, ymm", "Per-128-bit-lane interleave of upper 4 `u16` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vpunpckldq, "avx2", "vpunpckldq", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPUNPCKLDQ ymm, ymm, ymm", "Per-128-bit-lane interleave of lower 2 `u32` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vpunpckhdq, "avx2", "vpunpckhdq", T::U32x8, &[("a", T::U32x8), ("b", T::U32x8)], "VPUNPCKHDQ ymm, ymm, ymm", "Per-128-bit-lane interleave of upper 2 `u32` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vpunpcklqdq, "avx2", "vpunpcklqdq", T::U64x4, &[("a", T::U64x4), ("b", T::U64x4)], "VPUNPCKLQDQ ymm, ymm, ymm", "Per-128-bit-lane interleave of lower `u64` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vpunpckhqdq, "avx2", "vpunpckhqdq", T::U64x4, &[("a", T::U64x4), ("b", T::U64x4)], "VPUNPCKHQDQ ymm, ymm, ymm", "Per-128-bit-lane interleave of upper `u64` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vunpcklps, "avx2", "vunpcklps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VUNPCKLPS ymm, ymm, ymm", "Per-128-bit-lane interleave of lower 2 `f32` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vunpckhps, "avx2", "vunpckhps", T::F32x8, &[("a", T::F32x8), ("b", T::F32x8)], "VUNPCKHPS ymm, ymm, ymm", "Per-128-bit-lane interleave of upper 2 `f32` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vunpcklpd, "avx2", "vunpcklpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VUNPCKLPD ymm, ymm, ymm", "Per-128-bit-lane interleave of lower `f64` lanes."),
        AsmIntrinsicMeta::new(I::Avx2Vunpckhpd, "avx2", "vunpckhpd", T::F64x4, &[("a", T::F64x4), ("b", T::F64x4)], "VUNPCKHPD ymm, ymm, ymm", "Per-128-bit-lane interleave of upper `f64` lanes."),

        // --- Privileged OS / Hardware Intrinsics ---
        AsmIntrinsicMeta::new(I::X86Inb, "x64", "inb", T::U8, &[("port", T::U16)], "IN al, dx", "Read 8-bit value from x86 I/O port.").privileged(),
        AsmIntrinsicMeta::new(I::X86Inw, "x64", "inw", T::U16, &[("port", T::U16)], "IN ax, dx", "Read 16-bit value from x86 I/O port.").privileged(),
        AsmIntrinsicMeta::new(I::X86Inl, "x64", "inl", T::U32, &[("port", T::U16)], "IN eax, dx", "Read 32-bit value from x86 I/O port.").privileged(),
        AsmIntrinsicMeta::new(I::X86Outb, "x64", "outb", T::Void, &[("port", T::U16), ("val", T::U8)], "OUT dx, al", "Write 8-bit value to x86 I/O port.").privileged(),
        AsmIntrinsicMeta::new(I::X86Outw, "x64", "outw", T::Void, &[("port", T::U16), ("val", T::U16)], "OUT dx, ax", "Write 16-bit value to x86 I/O port.").privileged(),
        AsmIntrinsicMeta::new(I::X86Outl, "x64", "outl", T::Void, &[("port", T::U16), ("val", T::U32)], "OUT dx, eax", "Write 32-bit value to x86 I/O port.").privileged(),
        AsmIntrinsicMeta::new(I::X86Cli, "x64", "cli", T::Void, &[], "CLI", "Clear interrupt flag (disable maskable interrupts).").privileged(),
        AsmIntrinsicMeta::new(I::X86Sti, "x64", "sti", T::Void, &[], "STI", "Set interrupt flag (enable maskable interrupts).").privileged(),
        AsmIntrinsicMeta::new(I::X86Hlt, "x64", "hlt", T::Void, &[], "HLT", "Halt CPU until next interrupt.").privileged(),
        AsmIntrinsicMeta::new(I::X86ReadCr0, "x64", "read_cr0", T::U64, &[], "MOV r64, cr0", "Read x86-64 CR0 control register.").privileged(),
        AsmIntrinsicMeta::new(I::X86WriteCr0, "x64", "write_cr0", T::Void, &[("val", T::U64)], "MOV cr0, r64", "Write x86-64 CR0 control register.").privileged(),
        AsmIntrinsicMeta::new(I::X86ReadCr2, "x64", "read_cr2", T::U64, &[], "MOV r64, cr2", "Read x86-64 CR2 page-fault linear address register.").privileged(),
        AsmIntrinsicMeta::new(I::X86ReadCr3, "x64", "read_cr3", T::U64, &[], "MOV r64, cr3", "Read x86-64 CR3 page-table base register.").privileged(),
        AsmIntrinsicMeta::new(I::X86WriteCr3, "x64", "write_cr3", T::Void, &[("val", T::U64)], "MOV cr3, r64", "Write x86-64 CR3 page-table base register.").privileged(),
        AsmIntrinsicMeta::new(I::X86ReadCr4, "x64", "read_cr4", T::U64, &[], "MOV r64, cr4", "Read x86-64 CR4 control register.").privileged(),
        AsmIntrinsicMeta::new(I::X86WriteCr4, "x64", "write_cr4", T::Void, &[("val", T::U64)], "MOV cr4, r64", "Write x86-64 CR4 control register.").privileged(),
        AsmIntrinsicMeta::new(I::X86Lgdt, "x64", "lgdt", T::Void, &[("desc_addr", T::U64)], "LGDT [r64]", "Load Global Descriptor Table register from 10-byte descriptor address.").privileged(),
        AsmIntrinsicMeta::new(I::X86Lidt, "x64", "lidt", T::Void, &[("desc_addr", T::U64)], "LIDT [r64]", "Load Interrupt Descriptor Table register from 10-byte descriptor address.").privileged(),
        AsmIntrinsicMeta::new(I::X86Ltr, "x64", "ltr", T::Void, &[("sel", T::U16)], "LTR r16", "Load Task Register selector.").privileged(),
        AsmIntrinsicMeta::new(I::X86Invlpg, "x64", "invlpg", T::Void, &[("addr", T::U64)], "INVLPG [r64]", "Invalidate TLB entry for virtual address.").privileged(),
        AsmIntrinsicMeta::new(I::X86Rdmsr, "x64", "rdmsr", T::U64, &[("msr", T::U32)], "RDMSR", "Read 64-bit Model-Specific Register.").privileged(),
        AsmIntrinsicMeta::new(I::X86Wrmsr, "x64", "wrmsr", T::Void, &[("msr", T::U32), ("val", T::U64)], "WRMSR", "Write 64-bit Model-Specific Register.").privileged(),
        AsmIntrinsicMeta::new(I::X86Rdtsc, "x64", "rdtsc", T::U64, &[], "RDTSC", "Read 64-bit Time Stamp Counter.").side_effect(),
        AsmIntrinsicMeta::new(I::X86Swapgs, "x64", "swapgs", T::Void, &[], "SWAPGS", "Swap GS base with IA32_KERNEL_GS_BASE MSR.").privileged(),
        AsmIntrinsicMeta::new(I::X86ContextSwitch, "x64", "context_switch", T::Void, &[("old_sp_ptr", T::U64), ("new_sp", T::U64)], "PUSH/MOV RSP/POP/RET", "Save callee-saved GPRs and resume RIP, store RSP to `*old_sp_ptr`, load `new_sp`, restore GPRs and return.").privileged(),
        AsmIntrinsicMeta::new(I::X86Rdgsbase, "x64", "rdgsbase", T::U64, &[], "RDGSBASE r64", "Read GS segment base register (requires CR4.FSGSBASE).").privileged(),
        AsmIntrinsicMeta::new(I::X86Wrgsbase, "x64", "wrgsbase", T::Void, &[("val", T::U64)], "WRGSBASE r64", "Write GS segment base register (requires CR4.FSGSBASE).").privileged(),
        AsmIntrinsicMeta::new(I::X86Rdfsbase, "x64", "rdfsbase", T::U64, &[], "RDFSBASE r64", "Read FS segment base register (requires CR4.FSGSBASE).").privileged(),
        AsmIntrinsicMeta::new(I::X86Wrfsbase, "x64", "wrfsbase", T::Void, &[("val", T::U64)], "WRFSBASE r64", "Write FS segment base register (requires CR4.FSGSBASE).").privileged(),
        AsmIntrinsicMeta::new(I::X86ReadGsU64, "x64", "read_gs_u64", T::U64, &[("off", T::U32)], "MOV r64, gs:[r64]", "Read 64-bit word at `gs:[off]` (per-CPU fast access).").privileged(),
        AsmIntrinsicMeta::new(I::X86WriteGsU64, "x64", "write_gs_u64", T::Void, &[("off", T::U32), ("val", T::U64)], "MOV gs:[r64], r64", "Write 64-bit word at `gs:[off]` (per-CPU fast access).").privileged(),
        AsmIntrinsicMeta::new(I::X86Cpuid, "x64", "cpuid", T::Void, &[("leaf", T::U32), ("subleaf", T::U32), ("out_ptr", T::U64)], "CPUID", "Execute CPUID(leaf, subleaf) and write `[eax, ebx, ecx, edx]` to `out_ptr`.").privileged(),
        AsmIntrinsicMeta::new(I::X86ReadRflags, "x64", "read_rflags", T::U64, &[], "PUSHFQ; POP r64", "Read 64-bit RFLAGS register.").privileged(),
        AsmIntrinsicMeta::new(I::X86WriteRflags, "x64", "write_rflags", T::Void, &[("val", T::U64)], "PUSH r64; POPFQ", "Write 64-bit RFLAGS register.").privileged(),
        AsmIntrinsicMeta::new(I::X86ReadRsp, "x64", "read_rsp", T::U64, &[], "MOV r64, rsp", "Read current stack pointer RSP.").privileged(),
        AsmIntrinsicMeta::new(I::X86Int3, "x64", "int3", T::Void, &[], "INT3", "Trigger software breakpoint (#BP).").privileged(),
        AsmIntrinsicMeta::new(I::X86Mfence, "x64", "mfence", T::Void, &[], "MFENCE", "Full memory fence.").privileged(),
        AsmIntrinsicMeta::new(I::X86Lfence, "x64", "lfence", T::Void, &[], "LFENCE", "Load and speculation fence.").privileged(),
        AsmIntrinsicMeta::new(I::X86Pause, "x64", "pause", T::Void, &[], "PAUSE", "Spin-wait hint.").privileged(),
        AsmIntrinsicMeta::new(I::X86ReloadSegments, "x64", "reload_segments", T::Void, &[("code_sel", T::U16), ("data_sel", T::U16)], "RETFQ; MOV DS/ES/FS/GS/SS", "Reload CS via far return and data segment selectors after LGDT.").privileged(),
        AsmIntrinsicMeta::new(I::X86SwitchStackAndJump, "x64", "switch_stack_and_jump", T::Void, &[("new_rsp", T::U64), ("entry", T::U64), ("arg0", T::U64)], "MOV RSP; JMP r64", "Switch RSP to 16-byte aligned `new_rsp`, pass `arg0`, and jump to `entry`.").privileged(),
        AsmIntrinsicMeta::new(I::X86IretqUser, "x64", "iretq_user", T::Void, &[("rip", T::U64), ("user_rsp", T::U64), ("rflags", T::U64), ("cs_ss", T::U64)], "PUSH SS/RSP/RFLAGS/CS/RIP; IRETQ", "Transition via IRETQ using `cs = cs_ss & 0xFFFF`, `ss = (cs_ss >> 16) & 0xFFFF`.").privileged(),
        AsmIntrinsicMeta::new(I::X86Sysretq, "x64", "sysretq", T::Void, &[("rip", T::U64), ("rflags", T::U64), ("user_rsp", T::U64)], "SYSRETQ", "Return to Ring 3 via SYSRETQ.").privileged(),
        AsmIntrinsicMeta::new(I::X86SyscallTrampoline, "x64", "syscall_trampoline", T::Void, &[("handler_fn", T::U64), ("gs_user_rsp_off", T::U32), ("gs_kern_rsp_off", T::U32)], "SWAPGS; MOV RSP, gs:[...]; CALL; SWAPGS; SYSRETQ", "Complete `@naked` Ring 3 syscall entry/exit trampoline calling `handler_fn(frame_ptr)`.").privileged(),
        AsmIntrinsicMeta::new(I::X86Fxsave, "x64", "fxsave", T::Void, &[("buf", T::U64)], "FXSAVE [r64]", "Save x87/SSE state to 16-byte aligned 512-byte buffer.").privileged(),
        AsmIntrinsicMeta::new(I::X86Fxrstor, "x64", "fxrstor", T::Void, &[("buf", T::U64)], "FXRSTOR [r64]", "Restore x87/SSE state from 16-byte aligned 512-byte buffer.").privileged(),
        AsmIntrinsicMeta::new(I::X86Xsave, "x64", "xsave", T::Void, &[("buf", T::U64), ("mask", T::U64)], "XSAVE [r64]", "Save extended processor state to 64-byte aligned buffer.").privileged(),
        AsmIntrinsicMeta::new(I::X86Xrstor, "x64", "xrstor", T::Void, &[("buf", T::U64), ("mask", T::U64)], "XRSTOR [r64]", "Restore extended processor state from 64-byte aligned buffer.").privileged(),
        AsmIntrinsicMeta::new(I::X86Xgetbv, "x64", "xgetbv", T::U64, &[("idx", T::U32)], "XGETBV", "Read extended control register XCR[idx].").privileged(),
        AsmIntrinsicMeta::new(I::X86Xsetbv, "x64", "xsetbv", T::Void, &[("idx", T::U32), ("val", T::U64)], "XSETBV", "Write extended control register XCR[idx].").privileged(),

        AsmIntrinsicMeta::new(I::Arm64Wfi, "arm64", "wfi", T::Void, &[], "WFI", "Wait for interrupt.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64Wfe, "arm64", "wfe", T::Void, &[], "WFE", "Wait for event.").side_effect(),
        AsmIntrinsicMeta::new(I::Arm64Sev, "arm64", "sev", T::Void, &[], "SEV", "Send event to all cores.").side_effect(),
        AsmIntrinsicMeta::new(I::Arm64Isb, "arm64", "isb", T::Void, &[], "ISB", "Instruction synchronization barrier.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64DsbSy, "arm64", "dsb_sy", T::Void, &[], "DSB SY", "Full-system data synchronization barrier.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64DmbSy, "arm64", "dmb_sy", T::Void, &[], "DMB SY", "Full-system data memory barrier.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64DaifSet, "arm64", "daif_set", T::Void, &[("imm", T::U8)], "MSR DAIFSet, #imm4", "Mask AArch64 DAIF exception bits.").imm(0, 0, 15).privileged(),
        AsmIntrinsicMeta::new(I::Arm64DaifClr, "arm64", "daif_clr", T::Void, &[("imm", T::U8)], "MSR DAIFClr, #imm4", "Unmask AArch64 DAIF exception bits.").imm(0, 0, 15).privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadTpidrEl1, "arm64", "read_tpidr_el1", T::U64, &[], "MRS Xd, TPIDR_EL1", "Read per-CPU kernel pointer register TPIDR_EL1.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteTpidrEl1, "arm64", "write_tpidr_el1", T::Void, &[("val", T::U64)], "MSR TPIDR_EL1, Xn", "Write per-CPU kernel pointer register TPIDR_EL1.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadVbarEl1, "arm64", "read_vbar_el1", T::U64, &[], "MRS Xd, VBAR_EL1", "Read EL1 exception vector base address register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteVbarEl1, "arm64", "write_vbar_el1", T::Void, &[("val", T::U64)], "MSR VBAR_EL1, Xn", "Write EL1 exception vector base address register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadTtbr0El1, "arm64", "read_ttbr0_el1", T::U64, &[], "MRS Xd, TTBR0_EL1", "Read EL1 translation table base register 0.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteTtbr0El1, "arm64", "write_ttbr0_el1", T::Void, &[("val", T::U64)], "MSR TTBR0_EL1, Xn", "Write EL1 translation table base register 0.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadSctlrEl1, "arm64", "read_sctlr_el1", T::U64, &[], "MRS Xd, SCTLR_EL1", "Read EL1 system control register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteSctlrEl1, "arm64", "write_sctlr_el1", T::Void, &[("val", T::U64)], "MSR SCTLR_EL1, Xn", "Write EL1 system control register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadCntpct, "arm64", "read_cntpct", T::U64, &[], "MRS Xd, CNTPCT_EL0", "Read physical counter timer register.").side_effect(),
        AsmIntrinsicMeta::new(I::Arm64TlbiVmalle1, "arm64", "tlbi_vmalle1", T::Void, &[], "TLBI VMALLE1", "Invalidate all EL1 TLB entries.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ContextSwitch, "arm64", "context_switch", T::Void, &[("old_sp_ptr", T::U64), ("new_sp", T::U64)], "STP/MOV SP/LDP/RET", "Save callee-saved GPRs and resume PC, store SP to `*old_sp_ptr`, load `new_sp`, restore GPRs and return.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadEsrEl1, "arm64", "read_esr_el1", T::U64, &[], "MRS Xd, ESR_EL1", "Read EL1 exception syndrome register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadFarEl1, "arm64", "read_far_el1", T::U64, &[], "MRS Xd, FAR_EL1", "Read EL1 fault address register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadElrEl1, "arm64", "read_elr_el1", T::U64, &[], "MRS Xd, ELR_EL1", "Read EL1 exception link register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteElrEl1, "arm64", "write_elr_el1", T::Void, &[("val", T::U64)], "MSR ELR_EL1, Xn", "Write EL1 exception link register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadSpsrEl1, "arm64", "read_spsr_el1", T::U64, &[], "MRS Xd, SPSR_EL1", "Read EL1 saved program status register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteSpsrEl1, "arm64", "write_spsr_el1", T::Void, &[("val", T::U64)], "MSR SPSR_EL1, Xn", "Write EL1 saved program status register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadSpEl0, "arm64", "read_sp_el0", T::U64, &[], "MRS Xd, SP_EL0", "Read EL0 stack pointer register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteSpEl0, "arm64", "write_sp_el0", T::Void, &[("val", T::U64)], "MSR SP_EL0, Xn", "Write EL0 stack pointer register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadCurrentEl, "arm64", "read_current_el", T::U64, &[], "MRS Xd, CurrentEL", "Read current exception level register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadMpidrEl1, "arm64", "read_mpidr_el1", T::U64, &[], "MRS Xd, MPIDR_EL1", "Read multiprocessor affinity register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadTtbr1El1, "arm64", "read_ttbr1_el1", T::U64, &[], "MRS Xd, TTBR1_EL1", "Read EL1 translation table base register 1.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteTtbr1El1, "arm64", "write_ttbr1_el1", T::Void, &[("val", T::U64)], "MSR TTBR1_EL1, Xn", "Write EL1 translation table base register 1.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadTcrEl1, "arm64", "read_tcr_el1", T::U64, &[], "MRS Xd, TCR_EL1", "Read EL1 translation control register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteTcrEl1, "arm64", "write_tcr_el1", T::Void, &[("val", T::U64)], "MSR TCR_EL1, Xn", "Write EL1 translation control register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadMairEl1, "arm64", "read_mair_el1", T::U64, &[], "MRS Xd, MAIR_EL1", "Read EL1 memory attribute indirection register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteMairEl1, "arm64", "write_mair_el1", T::Void, &[("val", T::U64)], "MSR MAIR_EL1, Xn", "Write EL1 memory attribute indirection register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64ReadCntfrqEl0, "arm64", "read_cntfrq_el0", T::U64, &[], "MRS Xd, CNTFRQ_EL0", "Read generic timer counter frequency.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteCntpTvalEl0, "arm64", "write_cntp_tval_el0", T::Void, &[("val", T::U64)], "MSR CNTP_TVAL_EL0, Xn", "Write physical timer countdown value.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64WriteCntpCtlEl0, "arm64", "write_cntp_ctl_el0", T::Void, &[("val", T::U64)], "MSR CNTP_CTL_EL0, Xn", "Write physical timer control register.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64TlbiVae1, "arm64", "tlbi_vae1", T::Void, &[("va_page", T::U64)], "TLBI VAE1, Xn", "Invalidate EL1 TLB entry for virtual page `(va >> 12)`.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64DcCivac, "arm64", "dc_civac", T::Void, &[("addr", T::U64)], "DC CIVAC, Xn", "Clean and invalidate data cache line by VA.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64IcIallu, "arm64", "ic_iallu", T::Void, &[], "IC IALLU", "Invalidate all instruction caches to PoU.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64Smc, "arm64", "smc", T::U64, &[("x0", T::U64), ("x1", T::U64), ("x2", T::U64), ("x3", T::U64)], "SMC #0", "Invoke Secure Monitor Call (PSCI) and return X0.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64Hvc, "arm64", "hvc", T::U64, &[("x0", T::U64), ("x1", T::U64), ("x2", T::U64), ("x3", T::U64)], "HVC #0", "Invoke Hypervisor Call (QEMU virt PSCI) and return X0.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64SwitchStackAndJump, "arm64", "switch_stack_and_jump", T::Void, &[("new_sp", T::U64), ("entry", T::U64), ("arg0", T::U64)], "MOV SP; BR Xn", "Switch SP to 16-byte aligned `new_sp`, pass `arg0` in X0, and jump to `entry`.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64EretUser, "arm64", "eret_user", T::Void, &[("elr", T::U64), ("spsr", T::U64), ("sp_el0", T::U64)], "MSR ELR/SPSR/SP_EL0; ERET", "Transition to EL0 via ERET.").privileged(),
        AsmIntrinsicMeta::new(I::Arm64VectorTable16, "arm64", "vector_table_16", T::Void, &[("sync_el1", T::U64), ("irq_el1", T::U64), ("sync_el0", T::U64), ("irq_el0", T::U64)], "16x128B VBAR_EL1 TABLE", "Emit 2048-byte AArch64 VBAR_EL1 vector table inside `@naked @align(2048)`.").privileged(),
    ]
};

impl AsmIntrinsic {
    #[inline]
    pub const fn meta(self) -> &'static AsmIntrinsicMeta {
        &ASM_INTRINSICS[self as usize]
    }

    pub fn for_namespace(ns: &'static str) -> impl Iterator<Item = &'static AsmIntrinsicMeta> {
        ASM_INTRINSICS.iter().filter(move |m| m.ns == ns)
    }

    pub fn ufcs_for_vec(
        target: AsmTarget,
        recv_ty: AsmTy,
    ) -> impl Iterator<Item = &'static AsmIntrinsicMeta> {
        ASM_INTRINSICS.iter().filter(move |m| {
            m.op.is_allowed_on(target)
                && m.params.first().is_some_and(|&(_, pt)| {
                    pt == recv_ty
                        || (matches!(pt, AsmTy::SameV128 | AsmTy::AnyV128) && recv_ty.is_v128())
                        || (matches!(pt, AsmTy::SameV256 | AsmTy::AnyV256) && recv_ty.is_v256())
                })
        })
    }

    pub fn find_ufcs_for_vec(target: AsmTarget, recv_ty: AsmTy, name: &str) -> Option<Self> {
        Self::ufcs_for_vec(target, recv_ty)
            .find(|m| m.name == name)
            .map(|m| m.op)
    }

    pub fn from_ns_name(ns: &str, name: &str) -> Option<Self> {
        ASM_INTRINSICS
            .iter()
            .find(|m| m.ns == ns && m.name == name)
            .map(|m| m.op)
    }

    pub const fn is_allowed_on(self, target: AsmTarget) -> bool {
        match (self.meta().ns.as_bytes(), target) {
            (b"arm64" | b"neon", AsmTarget::Arm64) => true,
            (b"x64" | b"sse", AsmTarget::X64 | AsmTarget::Avx2) => true,
            (b"avx2", AsmTarget::Avx2) => true,
            _ => false,
        }
    }

    /// Returns `Some((access_bytes, is_store))` for memory-accessing intrinsics.
    #[inline]
    pub const fn mem_access(self) -> Option<(u32, bool)> {
        self.meta().mem
    }

    #[inline]
    pub const fn reg_constraint(self) -> AsmRegConstraint {
        self.meta().reg_constraint
    }

    #[inline]
    pub const fn is_pure(self) -> bool {
        self.meta().mem.is_none() && !self.meta().has_side_effect
    }
}

#[derive(Clone, Copy, Debug)]
struct CursorState {
    elem_bytes: u32,
    min_remaining: u64,
    is_mut: bool,
    advanced: bool,
    reassigned: bool,
    decl_span: Span,
    guard_span: Span,
}

#[derive(Clone, Debug, Default)]
struct CursorEnv(Vec<(LocalId, CursorState)>);

impl CursorEnv {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn insert(&mut self, id: LocalId, state: CursorState) {
        if let Some(cs) = self.get_mut(id) {
            *cs = state;
            return;
        }
        self.0.push((id, state));
    }

    #[inline]
    fn get(&self, id: LocalId) -> Option<CursorState> {
        for &(k, v) in &self.0 {
            if k == id {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    fn get_mut(&mut self, id: LocalId) -> Option<&mut CursorState> {
        for (k, v) in &mut self.0 {
            if *k == id {
                return Some(v);
            }
        }
        None
    }

    fn join_from(&mut self, other: &CursorEnv) {
        for (i, entry) in self.0.iter_mut().enumerate() {
            let o = other.0[i].1;
            if o.min_remaining < entry.1.min_remaining {
                entry.1.min_remaining = o.min_remaining;
                entry.1.guard_span = o.guard_span;
            }
            entry.1.advanced &= o.advanced;
            entry.1.reassigned |= o.reassigned;
        }
    }
}

type GuardList = Vec<(LocalId, u64, Span)>;

struct AsmVerifier<'a, I: SymInterner> {
    index: &'a ProgramIndex,
    interner: &'a I,
    ast: &'a AstArena,
    typed: &'a TypedBody,
    diags: &'a mut DiagBag,
    loop_guards: Option<GuardList>,
    defer_depth: u32,
}

/// Level 1 eBPF-style abstract-interpretation verifier for `asm <target>.<name>`.
/// Proves statically that every cursor load/store is in bounds, respects mutability,
/// and that cursor-guarded loops make strict forward progress.
pub fn verify_asm_body<I: SymInterner>(
    index: &ProgramIndex,
    interner: &I,
    ast: &AstArena,
    typed: &TypedBody,
    root_stmts: IdRange,
    _sig: &FnSig,
    diags: &mut DiagBag,
) {
    let mut env = CursorEnv::new();
    // Pre-register any cursor locals (their initial remaining guarantee is 0 until refined).
    for (i, loc) in typed.locals.iter().enumerate() {
        if let TypeKind::Cursor { elem, is_mut } = typed.type_meta(index, loc.ty).kind {
            let elem_bytes = typed.type_meta(index, elem).size;
            env.insert(
                LocalId(i as u32),
                CursorState {
                    elem_bytes,
                    min_remaining: 0,
                    is_mut,
                    advanced: false,
                    reassigned: false,
                    decl_span: loc.span,
                    guard_span: Span::DUMMY,
                },
            );
        }
    }
    let mut v = AsmVerifier {
        index,
        interner,
        ast,
        typed,
        diags,
        loop_guards: None,
        defer_depth: 0,
    };
    v.verify_stmts(root_stmts, &mut env);
}

impl<'a, I: SymInterner> AsmVerifier<'a, I> {
    fn const_int(&self, eid: ExprId) -> Option<i64> {
        if let Some(ConstVal::Int(n)) = self.typed.expr_consts.get(&eid.0).copied() {
            return Some(n);
        }
        match self.ast.expr(eid).kind {
            ExprKind::Int(v, _) => i64::try_from(v).ok(),
            ExprKind::IntWide(idx, _) => i64::try_from(self.ast.wide_ints[idx as usize]).ok(),
            ExprKind::Unary(UnOp::Neg, inner) => match self.ast.expr(inner).kind {
                ExprKind::Int(v, _) => i64::try_from(-(v as i128)).ok(),
                ExprKind::IntWide(idx, _) => match self.ast.wide_ints[idx as usize].checked_neg() {
                    Some(n) => i64::try_from(n).ok(),
                    None => None,
                },
                _ => None,
            },
            _ => None,
        }
    }

    fn cursor_local(&self, eid: ExprId) -> Option<LocalId> {
        self.typed.expr_locals.get(eid.0 as usize).copied().flatten()
    }

    fn peel_parens(&self, mut eid: ExprId) -> ExprId {
        while let ExprKind::Paren(inner) = self.ast.expr(eid).kind {
            eid = inner;
        }
        eid
    }

    /// Flow-sensitively verifies a condition expression, returning the cursor
    /// environment proven when `cond` evaluates to `true` while mutating `env`
    /// to the conservative post-condition environment across all outcomes.
    fn verify_cond(
        &mut self,
        cond: ExprId,
        env: &mut CursorEnv,
        mut guards: Option<&mut GuardList>,
    ) -> CursorEnv {
        let cond_span = self.ast.expr(cond).span;
        match self.ast.expr(cond).kind {
            ExprKind::Paren(inner) => self.verify_cond(inner, env, guards),
            ExprKind::Binary(BinOp::And, lhs, rhs) => {
                let lhs_guards = match &mut guards {
                    Some(g) => Some(&mut **g),
                    None => None,
                };
                let mut rhs_env = self.verify_cond(lhs, env, lhs_guards);
                let true_env = self.verify_cond(rhs, &mut rhs_env, guards);
                env.join_from(&rhs_env);
                true_env
            }
            ExprKind::Binary(op @ (BinOp::Ge | BinOp::Gt | BinOp::Le | BinOp::Lt), lhs, rhs) => {
                let guard_info = match op {
                    BinOp::Ge | BinOp::Gt => {
                        if let Some(cid) = self.is_cursor_remaining(lhs)
                            && let Some(n) = self.const_int(rhs)
                        {
                            let min_n = if op == BinOp::Gt { n.checked_add(1) } else { Some(n) };
                            Some((cid, min_n))
                        } else {
                            None
                        }
                    }
                    BinOp::Le | BinOp::Lt => {
                        if let Some(cid) = self.is_cursor_remaining(rhs)
                            && let Some(n) = self.const_int(lhs)
                        {
                            let min_n = if op == BinOp::Lt { n.checked_add(1) } else { Some(n) };
                            Some((cid, min_n))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((cid, min_opt)) = guard_info {
                    let mut true_env = env.clone();
                    if let Some(min_n) = min_opt
                        && min_n > 0
                    {
                        let min_n = min_n as u64;
                        if let Some(cs) = true_env.get_mut(cid)
                            && min_n > cs.min_remaining
                        {
                            cs.min_remaining = min_n;
                            cs.guard_span = cond_span;
                        }
                        if let Some(g) = guards {
                            let mut found = false;
                            for entry in g.iter_mut() {
                                if entry.0 == cid {
                                    if min_n > entry.1 {
                                        entry.1 = min_n;
                                        entry.2 = cond_span;
                                    }
                                    found = true;
                                    break;
                                }
                            }
                            if !found {
                                g.push((cid, min_n, cond_span));
                            }
                        }
                    }
                    return true_env;
                }
                self.verify_expr(cond, env);
                env.clone()
            }
            _ => {
                self.verify_expr(cond, env);
                env.clone()
            }
        }
    }

    fn is_cursor_remaining(&self, eid: ExprId) -> Option<LocalId> {
        if matches!(
            self.typed.field_targets.get(eid.0 as usize),
            Some(ResolvedField::CursorRemaining)
        ) && let ExprKind::Field(base, _) = self.ast.expr(eid).kind
            && matches!(self.ast.expr(base).kind, ExprKind::Ident(_))
        {
            return self.cursor_local(base);
        }
        None
    }

    fn verify_stmts(&mut self, stmts: IdRange, env: &mut CursorEnv) {
        let sids = &self.ast.stmt_ids[stmts.as_usize()];
        for &sid in sids {
            self.verify_stmt(sid, env);
        }
    }

    fn verify_stmt(&mut self, sid: StmtId, env: &mut CursorEnv) {
        let st = self.ast.stmt(sid);
        match st.kind {
            StmtKind::VarDecl { init, .. } => {
                self.verify_expr(init, env);
            }
            StmtKind::Assign { target, value, .. } => {
                self.verify_expr(target, env);
                self.verify_expr(value, env);
                if let Some(cid) = self.cursor_local(self.peel_parens(target))
                    && let Some(cs) = env.get_mut(cid)
                {
                    if self.defer_depth > 0 {
                        self.diags.error(
                            st.span,
                            "asm.safety",
                            "cannot reassign a cursor inside `defer`",
                        );
                    }
                    cs.min_remaining = 0;
                    cs.guard_span = Span::DUMMY;
                    cs.advanced = false;
                    cs.reassigned = true;
                }
            }
            StmtKind::MultiAssign { targets, values } => {
                let eids = &self.ast.expr_ids[values.as_usize()];
                for &eid in eids {
                    self.verify_expr(eid, env);
                }
                for ti in targets.as_usize() {
                    if let Some(lid) = self.typed.multi_target_locals.get(ti).copied().flatten()
                        && let Some(cs) = env.get_mut(lid)
                    {
                        if self.defer_depth > 0 {
                            self.diags.error(
                                st.span,
                                "asm.safety",
                                "cannot reassign a cursor inside `defer`",
                            );
                        }
                        cs.min_remaining = 0;
                        cs.guard_span = Span::DUMMY;
                        cs.advanced = false;
                        cs.reassigned = true;
                    }
                }
            }
            StmtKind::StructDestruct { value, .. } => {
                self.verify_expr(value, env);
            }
            StmtKind::Expr(e) => {
                self.verify_expr(e, env);
            }
            StmtKind::Defer(e) => {
                let prev_guards = self.loop_guards.take();
                self.defer_depth += 1;
                if env.0.is_empty() {
                    self.verify_expr(e, env);
                } else {
                    let mut defer_env = env.clone();
                    for entry in &mut defer_env.0 {
                        entry.1.min_remaining = 0;
                        entry.1.guard_span = Span::DUMMY;
                    }
                    self.verify_expr(e, &mut defer_env);
                }
                self.defer_depth -= 1;
                self.loop_guards = prev_guards;
            }
            StmtKind::Return(vals) => {
                let eids = &self.ast.expr_ids[vals.as_usize()];
                for &eid in eids {
                    self.verify_expr(eid, env);
                }
            }
            StmtKind::LoopCond { cond, body } => {
                let mut cond_env = env.clone();
                // Zero all cursors before verifying `cond` so multi-iteration
                // conditions and loop bodies cannot rely on pre-loop bounds.
                for entry in &mut cond_env.0 {
                    entry.1.min_remaining = 0;
                    entry.1.guard_span = Span::DUMMY;
                    entry.1.advanced = false;
                    entry.1.reassigned = false;
                }
                let mut guards = GuardList::new();
                let mut body_env = self.verify_cond(cond, &mut cond_env, Some(&mut guards));
                for &(cid, _, _) in &guards {
                    if let Some(cs) = body_env.get_mut(cid) {
                        cs.advanced = false;
                    }
                }
                let prev_guards = std::mem::replace(&mut self.loop_guards, Some(guards));
                self.verify_stmts(body, &mut body_env);
                let guards = self.loop_guards.take().unwrap();
                self.loop_guards = prev_guards;
                // Require strict forward progress on guarded cursors so loops cannot spin forever.
                for &(cid, _, gspan) in &guards {
                    if let Some(cs) = body_env.get(cid)
                        && (!cs.advanced || cs.reassigned)
                    {
                        let cname = self
                            .interner
                            .resolve_sym(self.typed.locals[cid.0 as usize].name);
                        let mut diag = Diagnostic::error(
                            st.span,
                            format!(
                                "cursor `{cname}` guards this loop but is never advanced with `{cname}.advance(N)` inside the loop body"
                            ),
                        )
                        .with_rule("asm.safety")
                        .with_primary_label(format!("missing `{cname}.advance(N)`"));
                        if gspan != Span::DUMMY {
                            diag = diag.with_label(gspan, format!("`{cname}` guards this loop here"));
                        }
                        self.diags.emit(diag);
                    }
                }
                // After loop exits, reset all cursors conservatively and propagate reassignment.
                for (i, entry) in env.0.iter_mut().enumerate() {
                    entry.1.min_remaining = 0;
                    entry.1.guard_span = Span::DUMMY;
                    if cond_env.0[i].1.reassigned || body_env.0[i].1.reassigned {
                        entry.1.reassigned = true;
                        entry.1.advanced = false;
                    }
                }
            }
            StmtKind::LoopFor(fl_idx) => {
                let fl = self.ast.for_loops[fl_idx as usize];
                self.verify_expr(fl.iter, env);
                let mut body_env = env.clone();
                for entry in &mut body_env.0 {
                    entry.1.min_remaining = 0;
                    entry.1.guard_span = Span::DUMMY;
                    entry.1.reassigned = false;
                }
                let prev_guards = self.loop_guards.take();
                let (filter_env, mut loop_env) = if let Some(f) = fl.filter {
                    let true_env = self.verify_cond(f, &mut body_env, None);
                    (Some(body_env), true_env)
                } else {
                    (None, body_env)
                };
                self.verify_stmts(fl.body, &mut loop_env);
                self.loop_guards = prev_guards;
                for (i, entry) in env.0.iter_mut().enumerate() {
                    entry.1.min_remaining = 0;
                    entry.1.guard_span = Span::DUMMY;
                    let f_reas = match &filter_env {
                        Some(fe) => fe.0[i].1.reassigned,
                        None => false,
                    };
                    if f_reas || loop_env.0[i].1.reassigned {
                        entry.1.reassigned = true;
                        entry.1.advanced = false;
                    }
                }
            }
            StmtKind::ParLoop(pl_idx) => {
                let pl = self.ast.par_loops[pl_idx as usize];
                self.verify_expr(pl.iter, env);
                let mut body_env = env.clone();
                for entry in &mut body_env.0 {
                    entry.1.min_remaining = 0;
                    entry.1.guard_span = Span::DUMMY;
                    entry.1.reassigned = false;
                }
                let prev_guards = self.loop_guards.take();
                let (filter_env, mut loop_env) = if let Some(f) = pl.filter {
                    let true_env = self.verify_cond(f, &mut body_env, None);
                    (Some(body_env), true_env)
                } else {
                    (None, body_env)
                };
                self.verify_stmts(pl.body, &mut loop_env);
                self.loop_guards = prev_guards;
                for (i, entry) in env.0.iter_mut().enumerate() {
                    entry.1.min_remaining = 0;
                    entry.1.guard_span = Span::DUMMY;
                    let f_reas = match &filter_env {
                        Some(fe) => fe.0[i].1.reassigned,
                        None => false,
                    };
                    if f_reas || loop_env.0[i].1.reassigned {
                        entry.1.reassigned = true;
                        entry.1.advanced = false;
                    }
                }
            }
            StmtKind::LoopInfinite { body } => {
                let mut body_env = env.clone();
                for entry in &mut body_env.0 {
                    entry.1.min_remaining = 0;
                    entry.1.guard_span = Span::DUMMY;
                    entry.1.reassigned = false;
                }
                let prev_guards = self.loop_guards.take();
                self.verify_stmts(body, &mut body_env);
                self.loop_guards = prev_guards;
                for (i, entry) in env.0.iter_mut().enumerate() {
                    entry.1.min_remaining = 0;
                    entry.1.guard_span = Span::DUMMY;
                    if body_env.0[i].1.reassigned {
                        entry.1.reassigned = true;
                        entry.1.advanced = false;
                    }
                }
            }
            StmtKind::Unsafe { body } | StmtKind::Profile { body, .. } => {
                self.verify_stmts(body, env);
            }
            StmtKind::Parallel { body } => {
                let prev_guards = self.loop_guards.take();
                let sids = &self.ast.stmt_ids[body.as_usize()];
                if env.0.is_empty() || sids.is_empty() {
                    self.verify_stmts(body, env);
                } else {
                    let base = env.clone();
                    let mut joined = base.clone();
                    for &bsid in sids {
                        let mut branch_env = base.clone();
                        self.verify_stmt(bsid, &mut branch_env);
                        for (i, entry) in joined.0.iter_mut().enumerate() {
                            let bv = branch_env.0[i].1;
                            let base_rem = base.0[i].1.min_remaining;
                            let drop = base_rem.saturating_sub(bv.min_remaining);
                            if drop > 0 {
                                entry.1.min_remaining = entry.1.min_remaining.saturating_sub(drop);
                                entry.1.guard_span = if entry.1.min_remaining == 0 {
                                    Span::DUMMY
                                } else {
                                    bv.guard_span
                                };
                            }
                            if bv.reassigned {
                                entry.1.min_remaining = 0;
                                entry.1.guard_span = Span::DUMMY;
                                entry.1.reassigned = true;
                                entry.1.advanced = false;
                            } else if bv.advanced && !entry.1.reassigned {
                                entry.1.advanced = true;
                            }
                        }
                    }
                    *env = joined;
                }
                self.loop_guards = prev_guards;
            }
            StmtKind::With { expr, alias, body, .. } => {
                self.verify_expr(expr, env);
                let aliased_cur = if alias.is_some() {
                    match self.cursor_local(self.peel_parens(expr)) {
                        Some(id) if env.get(id).is_some() => Some(id),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(cid) = aliased_cur {
                    self.diags.error(
                        st.span,
                        "asm.safety",
                        "cannot alias a cursor via `with ... as ...`",
                    );
                    if let Some(cs) = env.get_mut(cid) {
                        cs.min_remaining = 0;
                        cs.guard_span = Span::DUMMY;
                        cs.advanced = false;
                        cs.reassigned = true;
                    }
                }
                self.verify_stmts(body, env);
                if let Some(cid) = aliased_cur
                    && let Some(cs) = env.get_mut(cid)
                {
                    cs.min_remaining = 0;
                    cs.guard_span = Span::DUMMY;
                    cs.advanced = false;
                    cs.reassigned = true;
                }
            }
            StmtKind::Break => {}
            StmtKind::Continue => {
                if let Some(ref guards) = self.loop_guards {
                    for &(cid, _, gspan) in guards {
                        if let Some(cs) = env.get(cid)
                            && (!cs.advanced || cs.reassigned)
                        {
                            let cname = self
                                .interner
                                .resolve_sym(self.typed.locals[cid.0 as usize].name);
                            let mut diag = Diagnostic::error(
                                st.span,
                                format!(
                                    "`continue` skips advancing loop-guard cursor `{cname}` with `{cname}.advance(N)`"
                                ),
                            )
                            .with_rule("asm.safety")
                            .with_primary_label(format!(
                                "`{cname}` is not guaranteed advanced before `continue`"
                            ));
                            if gspan != Span::DUMMY {
                                diag = diag.with_label(
                                    gspan,
                                    format!("`{cname}` guards this loop here"),
                                );
                            }
                            self.diags.emit(diag);
                        }
                    }
                }
            }
        }
    }

    fn verify_expr(&mut self, eid: ExprId, env: &mut CursorEnv) {
        let e = self.ast.expr(eid);
        match e.kind {
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                ..
            } => {
                let mut then_env = self.verify_cond(cond, env, None);
                self.verify_stmts(then_stmts, &mut then_env);
                if else_stmts.len > 0 {
                    self.verify_stmts(else_stmts, env);
                }
                // Conservative join after `if`: minimum guaranteed remaining across branches.
                env.join_from(&then_env);
            }
            ExprKind::Call { callee, args, spread } => {
                let arg_list = &self.ast.call_args[args.as_usize()];
                for a in arg_list {
                    self.verify_expr(a.expr, env);
                }
                if let Some(StructSpread::Base(base)) = spread {
                    self.verify_expr(base, env);
                }
                let rc = self
                    .typed
                    .call_targets
                    .get(eid.0 as usize)
                    .copied()
                    .unwrap_or(ResolvedCall::None);
                match rc {
                    ResolvedCall::CursorAdvance { recv, .. } => {
                        if self.defer_depth > 0 {
                            self.diags.error(
                                e.span,
                                "asm.safety",
                                "cannot advance a cursor inside `defer`",
                            );
                            return;
                        }
                        let Some(cid) = self.cursor_local(recv) else {
                            self.verify_expr(recv, env);
                            self.diags.error(
                                e.span,
                                "asm.safety",
                                "`.advance(N)` must be called on a local cursor variable",
                            );
                            return;
                        };
                        let Some(k) = arg_list.first().and_then(|a| self.const_int(a.expr)) else {
                            self.diags.error(
                                e.span,
                                "asm.safety",
                                "`.advance(N)` requires a positive compile-time constant `N`",
                            );
                            return;
                        };
                        if k <= 0 {
                            self.diags.error(
                                e.span,
                                "asm.safety",
                                "`.advance(N)` requires `N > 0`",
                            );
                            return;
                        }
                        let k = k as u64;
                        if let Some(cs) = env.get_mut(cid) {
                            if k > cs.min_remaining {
                                let mut diag = Diagnostic::error(
                                    e.span,
                                    format!(
                                        "cannot prove `.advance({k})` is in bounds; cursor is only guaranteed >= {} elements here",
                                        cs.min_remaining
                                    ),
                                )
                                .with_rule("asm.safety")
                                .with_primary_label(format!("needs >= {k} elements"));
                                if cs.guard_span != Span::DUMMY {
                                    diag = diag.with_label(
                                        cs.guard_span,
                                        format!(
                                            "enclosing guard only proves >= {} remaining elements here",
                                            cs.min_remaining
                                        ),
                                    );
                                } else if cs.decl_span != Span::DUMMY {
                                    diag = diag.with_label(
                                        cs.decl_span,
                                        "cursor declared here (no enclosing `remaining >= N` guard)",
                                    );
                                }
                                self.diags.emit(diag);
                            } else {
                                cs.min_remaining -= k;
                                if !cs.reassigned {
                                    cs.advanced = true;
                                }
                            }
                        }
                    }
                    ResolvedCall::AsmIntrinsic { op, recv } => {
                        if let Some(r) = recv {
                            self.verify_expr(r, env);
                        }
                        if let Some((pidx, lo, hi)) = op.meta().imm_arg {
                            let imm_expr = match recv {
                                Some(r) if pidx == 0 => Some(r),
                                Some(_) => arg_list.get((pidx as usize) - 1).map(|a| a.expr),
                                None => arg_list.get(pidx as usize).map(|a| a.expr),
                            };
                            if let Some(ie) = imm_expr {
                                match self.const_int(ie) {
                                    Some(v) if v >= lo && v <= hi => {}
                                    Some(v) => {
                                        let pname = op.meta().params[pidx as usize].0;
                                        self.diags.error(
                                            self.ast.expr(ie).span,
                                            "asm.intrinsic",
                                            format!(
                                                "`{}.{}` immediate `{pname}` = {v} out of range [{lo}, {hi}]",
                                                op.meta().ns,
                                                op.meta().name
                                            ),
                                        );
                                    }
                                    None => {
                                        let pname = op.meta().params[pidx as usize].0;
                                        self.diags.error(
                                            self.ast.expr(ie).span,
                                            "asm.intrinsic",
                                            format!(
                                                "`{}.{}` immediate `{pname}` must be a compile-time constant in [{lo}, {hi}]",
                                                op.meta().ns,
                                                op.meta().name
                                            ),
                                        );
                                    }
                                }
                            }
                        }
                        if op.meta().lower == AsmLower::Prefetch && arg_list.len() >= 2 {
                            if self.cursor_local(arg_list[0].expr).is_none() {
                                self.diags.error(
                                    e.span,
                                    "asm.safety",
                                    "prefetch intrinsic requires a tracked local `Cursor` as its first argument",
                                );
                            }
                            match self.const_int(arg_list[1].expr) {
                                Some(off) if (0..=(i32::MAX as i64 - 64)).contains(&off) => {}
                                Some(off) => {
                                    self.diags.error(
                                        e.span,
                                        "asm.safety",
                                        format!("prefetch byte offset `{off}` out of valid range [0, i32::MAX - 64]"),
                                    );
                                }
                                None => {
                                    self.diags.error(
                                        e.span,
                                        "asm.safety",
                                        "prefetch byte offset must be a compile-time constant",
                                    );
                                }
                            }
                        }
                        if let Some((access_bytes, is_store)) = op.mem_access() {
                            if arg_list.len() < 2 {
                                return;
                            }
                            let cur_expr = arg_list[0].expr;
                            let off_expr = arg_list[1].expr;
                            let Some(cid) = self.cursor_local(cur_expr) else {
                                self.diags.error(
                                    e.span,
                                    "asm.safety",
                                    "memory intrinsic requires a tracked local `Cursor` as its first argument",
                                );
                                return;
                            };
                            let Some(off) = self.const_int(off_expr) else {
                                self.diags.error(
                                    e.span,
                                    "asm.safety",
                                    "memory intrinsic byte offset must be a compile-time constant",
                                );
                                return;
                            };
                            if off < 0 || off > (i32::MAX as i64 - 64) {
                                self.diags.error(
                                    e.span,
                                    "asm.safety",
                                    format!("byte offset `{off}` out of valid range [0, i32::MAX - 64]"),
                                );
                                return;
                            }
                            if let Some(cs) = env.get(cid) {
                                if is_store && !cs.is_mut {
                                    let mut diag = Diagnostic::error(
                                        e.span,
                                        "cannot store through an immutable cursor",
                                    )
                                    .with_rule("asm.safety")
                                    .with_primary_label("store requires a mutable cursor");
                                    if cs.decl_span != Span::DUMMY {
                                        diag = diag.with_label(
                                            cs.decl_span,
                                            "cursor created from immutable slice here",
                                        );
                                    }
                                    self.diags.emit(diag);
                                    return;
                                }
                                let avail_bytes = cs.min_remaining.saturating_mul(cs.elem_bytes as u64);
                                let req_bytes = (off as u64).saturating_add(access_bytes as u64);
                                if req_bytes > avail_bytes {
                                    let mut diag = Diagnostic::error(
                                        e.span,
                                        format!(
                                            "cannot prove {access_bytes}-byte memory access at byte offset {off} is in bounds; cursor is only guaranteed >= {avail_bytes} bytes here (guard with `loop cur.remaining >= N:`)"
                                        ),
                                    )
                                    .with_rule("asm.safety")
                                    .with_primary_label(format!(
                                        "requires {req_bytes} bytes, only >= {avail_bytes} bytes proven"
                                    ));
                                    if cs.guard_span != Span::DUMMY {
                                        diag = diag.with_label(
                                            cs.guard_span,
                                            format!(
                                                "enclosing guard only proves >= {} elements ({avail_bytes} bytes)",
                                                cs.min_remaining
                                            ),
                                        );
                                    } else if cs.decl_span != Span::DUMMY {
                                        diag = diag.with_label(
                                            cs.decl_span,
                                            "cursor declared here (add a `cur.remaining >= N` guard)",
                                        );
                                    }
                                    self.diags.emit(diag);
                                }
                            }
                        }
                    }
                    _ => {
                        self.verify_expr(callee, env);
                    }
                }
            }
            ExprKind::Binary(BinOp::And, _, _) => {
                let _ = self.verify_cond(eid, env, None);
            }
            ExprKind::Binary(BinOp::Or, l, r) => {
                self.verify_expr(l, env);
                let mut rhs_env = env.clone();
                self.verify_expr(r, &mut rhs_env);
                env.join_from(&rhs_env);
            }
            ExprKind::Binary(_, l, r) => {
                self.verify_expr(l, env);
                self.verify_expr(r, env);
            }
            ExprKind::Unary(_, inner)
            | ExprKind::Cast(inner, _, _)
            | ExprKind::Field(inner, _)
            | ExprKind::Paren(inner)
            | ExprKind::Try(inner)
            | ExprKind::Spawn(inner)
            | ExprKind::Is { scrutinee: inner, .. } => {
                self.verify_expr(inner, env);
            }
            ExprKind::Index(a, b) => {
                self.verify_expr(a, env);
                self.verify_expr(b, env);
            }
            ExprKind::Coalesce(a, b) => {
                self.verify_expr(a, env);
                let mut rhs_env = env.clone();
                self.verify_expr(b, &mut rhs_env);
                env.join_from(&rhs_env);
            }
            ExprKind::CoalesceBlock(a, stmts) => {
                self.verify_expr(a, env);
                let mut fb_env = env.clone();
                self.verify_stmts(stmts, &mut fb_env);
                env.join_from(&fb_env);
            }
            ExprKind::Unsafe { body } => {
                self.verify_stmts(body, env);
            }
            ExprKind::With { expr, alias, body, .. } => {
                self.verify_expr(expr, env);
                let aliased_cur = if alias.is_some() {
                    match self.cursor_local(self.peel_parens(expr)) {
                        Some(id) if env.get(id).is_some() => Some(id),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(cid) = aliased_cur {
                    self.diags.error(
                        e.span,
                        "asm.safety",
                        "cannot alias a cursor via `with ... as ...`",
                    );
                    if let Some(cs) = env.get_mut(cid) {
                        cs.min_remaining = 0;
                        cs.guard_span = Span::DUMMY;
                        cs.advanced = false;
                        cs.reassigned = true;
                    }
                }
                self.verify_stmts(body, env);
                if let Some(cid) = aliased_cur
                    && let Some(cs) = env.get_mut(cid)
                {
                    cs.min_remaining = 0;
                    cs.guard_span = Span::DUMMY;
                    cs.advanced = false;
                    cs.reassigned = true;
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.verify_expr(scrutinee, env);
                let arm_list = &self.ast.match_arms[arms.as_usize()];
                if env.0.is_empty() {
                    for arm in arm_list {
                        if let Some(g) = arm.guard {
                            self.verify_expr(g, env);
                        }
                        self.verify_stmts(arm.body, env);
                    }
                } else if !arm_list.is_empty() {
                    let mut fallthrough_env = env.clone();
                    let mut joined: Option<CursorEnv> = None;
                    let mut has_catchall = false;
                    for arm in arm_list {
                        if arm.guard.is_none() {
                            let pat = self.ast.pat(arm.pat);
                            let is_catchall = match pat.kind {
                                PatKind::Wildcard => true,
                                PatKind::Ident(sym) => {
                                    self.interner.resolve_sym(sym) != "None"
                                        && self
                                            .index
                                            .resolve_const_in_file(pat.span.file, sym)
                                            .is_none()
                                }
                                _ => false,
                            };
                            if is_catchall {
                                has_catchall = true;
                            }
                        }
                        let mut arm_env = if let Some(g) = arm.guard {
                            let mut guard_env = fallthrough_env.clone();
                            let true_env = self.verify_cond(g, &mut guard_env, None);
                            fallthrough_env.join_from(&guard_env);
                            true_env
                        } else {
                            fallthrough_env.clone()
                        };
                        self.verify_stmts(arm.body, &mut arm_env);
                        if let Some(ref mut j) = joined {
                            j.join_from(&arm_env);
                        } else {
                            joined = Some(arm_env);
                        }
                    }
                    let sty = self
                        .typed
                        .expr_types
                        .get(scrutinee.0 as usize)
                        .copied()
                        .unwrap_or(TypeId::ERROR);
                    let exhaustive_type = sty == TypeId::BOOL
                        || (sty != TypeId::ERROR
                            && matches!(
                                self.typed.type_meta(self.index, sty).kind,
                                TypeKind::Enum(_) | TypeKind::Option(_) | TypeKind::Result(..)
                            ));
                    if let Some(mut j) = joined {
                        if !has_catchall && !exhaustive_type {
                            j.join_from(&fallthrough_env);
                        }
                        *env = j;
                    }
                }
            }
            ExprKind::Tuple(elems) | ExprKind::ArrayLit(elems) => {
                let eids = &self.ast.expr_ids[elems.as_usize()];
                for &id in eids {
                    self.verify_expr(id, env);
                }
            }
            ExprKind::GenericInit { args, .. } => {
                for a in &self.ast.call_args[args.as_usize()] {
                    self.verify_expr(a.expr, env);
                }
            }
            ExprKind::SliceRange { lo, hi } => {
                if let Some(l) = lo {
                    self.verify_expr(l, env);
                }
                if let Some(h) = hi {
                    self.verify_expr(h, env);
                }
            }
            ExprKind::Int(_, _)
            | ExprKind::IntWide(_, _)
            | ExprKind::Float(_, _)
            | ExprKind::Bool(_)
            | ExprKind::Char(_)
            | ExprKind::Byte(_)
            | ExprKind::Str(_)
            | ExprKind::Ident(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asm_intrinsic_catalog_is_consistent() {
        assert_eq!(
            ASM_INTRINSICS.len(),
            (AsmIntrinsic::Arm64VectorTable16 as usize) + 1
        );
        for (idx, meta) in ASM_INTRINSICS.iter().enumerate() {
            assert_eq!(
                meta.op as usize, idx,
                "ASM_INTRINSICS[{idx}] variant {:?} out of discriminant order",
                meta.op
            );
            assert_eq!(
                AsmIntrinsic::from_ns_name(meta.ns, meta.name),
                Some(meta.op),
                "from_ns_name({:?}, {:?}) mismatch",
                meta.ns,
                meta.name
            );
            assert!(!meta.hw_insn.is_empty());
            assert!(!meta.doc.is_empty());
            if let Some((pidx, lo, hi)) = meta.imm_arg {
                assert!(
                    (pidx as usize) < meta.params.len(),
                    "{:?} imm_arg index {pidx} out of bounds",
                    meta.op
                );
                assert!(lo <= hi, "{:?} invalid imm_arg range [{lo}, {hi}]", meta.op);
            }
            if meta.mem.is_some() {
                assert!(
                    meta.params.len() >= 2 && meta.params[0].1 == AsmTy::Cursor,
                    "{:?} mem intrinsic must take (Cursor, byte_off, ...)",
                    meta.op
                );
            }
        }
    }

    #[test]
    fn asm_intrinsic_ufcs_lookup_is_unambiguous() {
        for target in [AsmTarget::Arm64, AsmTarget::X64, AsmTarget::Avx2] {
            for vec_ty in [
                AsmTy::U8x16,
                AsmTy::U16x8,
                AsmTy::U32x4,
                AsmTy::U64x2,
                AsmTy::F32x4,
                AsmTy::F64x2,
                AsmTy::U8x32,
                AsmTy::U16x16,
                AsmTy::U32x8,
                AsmTy::U64x4,
                AsmTy::F32x8,
                AsmTy::F64x4,
            ] {
                let mut seen = std::collections::HashSet::new();
                for m in AsmIntrinsic::ufcs_for_vec(target, vec_ty) {
                    assert!(
                        seen.insert(m.name),
                        "duplicate UFCS intrinsic `{}` for target {:?} and {:?}",
                        m.name,
                        target,
                        vec_ty
                    );
                    assert_eq!(
                        AsmIntrinsic::find_ufcs_for_vec(target, vec_ty, m.name),
                        Some(m.op)
                    );
                }
            }
        }
    }
}
