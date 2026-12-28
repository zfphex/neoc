//! Structured-assembly intrinsic catalog and Level 1 eBPF-style compile-time
//! memory-safety verifier (`verify_asm_body`).
//!
//! Runs cross-platform on every `asm <target>.<name>` function regardless of host
//! architecture, proving in microseconds that every cursor load/store is statically
//! in bounds, respects mutability, and that cursor loops make strict forward progress.

use crate::ast::{AsmTarget, AstArena, BinOp, ExprId, ExprKind, IdRange, StmtId, StmtKind};
use crate::ir::{IrType, V128Lane, V256Lane};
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
    U16,
    U32,
    I32,
    U64,
    I64,
    F32,
    Cursor,
    U8x16,
    U16x8,
    U32x4,
    F32x4,
    U8x32,
    U32x8,
    F32x8,
    U8x16x4,
}

impl AsmTy {
    #[inline]
    pub const fn to_type_id(self) -> TypeId {
        match self {
            Self::Void => TypeId::VOID,
            Self::Bool => TypeId::BOOL,
            Self::U8 => TypeId::U8,
            Self::U16 => TypeId::U16,
            Self::U32 => TypeId::U32,
            Self::I32 => TypeId::I32,
            Self::U64 => TypeId::U64,
            Self::I64 => TypeId::I64,
            Self::F32 => TypeId::F32,
            Self::Cursor | Self::U8x16x4 => TypeId::ERROR,
            Self::U8x16 => TypeId::ASM_U8X16,
            Self::U16x8 => TypeId::ASM_U16X8,
            Self::U32x4 => TypeId::ASM_U32X4,
            Self::F32x4 => TypeId::ASM_F32X4,
            Self::U8x32 => TypeId::ASM_U8X32,
            Self::U32x8 => TypeId::ASM_U32X8,
            Self::F32x8 => TypeId::ASM_F32X8,
        }
    }

    #[inline]
    pub const fn from_ir_vec(ir: IrType) -> Option<Self> {
        match ir {
            IrType::V128(V128Lane::I8x16) => Some(Self::U8x16),
            IrType::V128(V128Lane::I16x8) => Some(Self::U16x8),
            IrType::V128(V128Lane::I32x4) => Some(Self::U32x4),
            IrType::V128(V128Lane::F32x4) => Some(Self::F32x4),
            IrType::V256(V256Lane::I8x32) => Some(Self::U8x32),
            IrType::V256(V256Lane::I32x8) => Some(Self::U32x8),
            IrType::V256(V256Lane::F32x8) => Some(Self::F32x8),
            _ => None,
        }
    }

    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Void => "void",
            Self::Bool => "bool",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::U64 => "u64",
            Self::I64 => "i64",
            Self::F32 => "f32",
            Self::Cursor => "Cursor[T]",
            Self::U8x16 => "u8x16",
            Self::U16x8 => "u16x8",
            Self::U32x4 => "u32x4",
            Self::F32x4 => "f32x4",
            Self::U8x32 => "u8x32",
            Self::U32x8 => "u32x8",
            Self::F32x8 => "f32x8",
            Self::U8x16x4 => "(u8x16, u8x16, u8x16, u8x16)",
        }
    }

    #[inline]
    pub const fn is_vec(self) -> bool {
        matches!(
            self,
            Self::U8x16
                | Self::U16x8
                | Self::U32x4
                | Self::F32x4
                | Self::U8x32
                | Self::U32x8
                | Self::F32x8
        )
    }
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
}

impl AsmIntrinsicMeta {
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
            "AArch64 NEON 128-bit SIMD hardware intrinsics (`u8x16`, `u16x8`, `u32x4`, `f32x4`; available inside `asm arm64.*`).",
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
/// Variants MUST remain grouped by target (`Arm64`/`Neon`, `X86`/`Sse`, `Avx2`) because
/// `is_allowed_on` relies on contiguous `u8` discriminant ranges.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AsmIntrinsic {
    // --- AArch64 Scalar (`arm64.*`) ---
    Arm64LdrU8,
    Arm64LdrU32,
    Arm64LdrF32,
    Arm64LdrU64,
    Arm64StrU8,
    Arm64StrU32,
    Arm64StrF32,
    Arm64StrU64,
    Arm64FabsF32,
    Arm64FsqrtF32,
    Arm64FmaddF32,
    Arm64FmaxnmF32,
    Arm64FminnmF32,
    Arm64CselU32,
    Arm64CselI32,
    Arm64CselF32,

    // --- AArch64 NEON (`neon.*`) ---
    NeonLd1U8,
    NeonLd1U32,
    NeonLd1F32,
    NeonSt1U8,
    NeonSt1U32,
    NeonSt1F32,
    NeonStnpU32,
    NeonLd4U8,
    NeonSt4U8,
    NeonDupU8,
    NeonDupU16,
    NeonDupU32,
    NeonDupF32,
    NeonConstF32x4,
    NeonLaneF32,
    NeonLaneU32,
    NeonAddU32,
    NeonSubU32,
    NeonMulU32,
    NeonAndU32,
    NeonOrU32,
    NeonXorU32,
    NeonShrU32Imm,
    NeonShlU32Imm,
    NeonCmeqU8,
    NeonTblU8,
    NeonUmlalLoU8,
    NeonUmlalHiU8,
    NeonShrnLoU16,
    NeonShrnHiU16,
    NeonFaddF32,
    NeonFsubF32,
    NeonFmulF32,
    NeonFdivF32,
    NeonFabsF32,
    NeonFsqrtF32,
    NeonFmaxnmF32,
    NeonFminnmF32,
    NeonFmlaF32,
    NeonFcvtzsI32,
    NeonFcvtzuU32,
    NeonScvtfF32,

    // --- x86-64 Scalar (`x86.*`) ---
    X86LdrU8,
    X86LdrU32,
    X86LdrF32,
    X86LdrU64,
    X86StrU8,
    X86StrU32,
    X86StrF32,
    X86StrU64,
    X86Sfence,

    // --- x86-64 SSE4.2 (`sse.*`) ---
    SseMovdquLoadU8,
    SseMovdquLoadU32,
    SseMovdquLoadF32,
    SseMovdquStoreU8,
    SseMovdquStoreU32,
    SseMovdquStoreF32,
    SseMovntdqStoreU32,
    SseSet1U8,
    SseSet1U32,
    SseSet1F32,
    SsePaddd,
    SsePsubd,
    SsePmulld,
    SsePand,
    SsePor,
    SsePxor,
    SsePsrldImm,
    SsePslldImm,
    SsePcmpeqb,
    SsePmovmskb,
    SsePshufb,
    SseAddps,
    SseSubps,
    SseMulps,
    SseMinps,
    SseMaxps,
    SseSqrtps,
    SseCvttps2dq,

    // --- x86-64 AVX2 (`avx2.*`) ---
    Avx2VmovdquLoadU8,
    Avx2VmovdquLoadU32,
    Avx2VmovdquLoadF32,
    Avx2VmovdquStoreU8,
    Avx2VmovdquStoreU32,
    Avx2VmovdquStoreF32,
    Avx2VmovntdqStoreU32,
    Avx2Vpbroadcastb,
    Avx2Vpbroadcastd,
    Avx2Vbroadcastss,
    Avx2Vpaddd,
    Avx2Vpsubd,
    Avx2Vpmulld,
    Avx2Vpand,
    Avx2Vpor,
    Avx2Vpxor,
    Avx2VpsrldImm,
    Avx2VpslldImm,
    Avx2Vpcmpeqb,
    Avx2Vpmovmskb,
    Avx2Vaddps,
    Avx2Vsubps,
    Avx2Vmulps,
    Avx2Vminps,
    Avx2Vmaxps,
    Avx2Vsqrtps,
    Avx2Vfmadd231ps,
    Avx2Vcvttps2dq,
}

macro_rules! asm_meta {
    ($op:ident, $ns:literal, $name:literal, $ret:ident, [$(($pn:literal, $pt:ident)),* $(,)?], $hw:literal, $doc:literal) => {
        AsmIntrinsicMeta {
            op: AsmIntrinsic::$op,
            ns: $ns,
            name: $name,
            params: &[$(($pn, AsmTy::$pt)),*],
            ret: AsmTy::$ret,
            hw_insn: $hw,
            doc: $doc,
        }
    };
}

/// Complete catalog of all 1-to-1 assembly intrinsics, indexed directly by `AsmIntrinsic as usize`.
pub const ASM_INTRINSICS: &[AsmIntrinsicMeta] = &[
    // --- AArch64 Scalar (`arm64.*`) ---
    asm_meta!(Arm64LdrU8, "arm64", "ldr_u8", U8, [("cur", Cursor), ("byte_off", I64)], "LDRB Wt, [Xn, #imm]", "Load `u8` at `cur + byte_off`."),
    asm_meta!(Arm64LdrU32, "arm64", "ldr_u32", U32, [("cur", Cursor), ("byte_off", I64)], "LDR Wt, [Xn, #imm]", "Load `u32` at `cur + byte_off`."),
    asm_meta!(Arm64LdrF32, "arm64", "ldr_f32", F32, [("cur", Cursor), ("byte_off", I64)], "LDR St, [Xn, #imm]", "Load `f32` at `cur + byte_off`."),
    asm_meta!(Arm64LdrU64, "arm64", "ldr_u64", U64, [("cur", Cursor), ("byte_off", I64)], "LDR Xt, [Xn, #imm]", "Load `u64` at `cur + byte_off`."),
    asm_meta!(Arm64StrU8, "arm64", "str_u8", Void, [("cur", Cursor), ("byte_off", I64), ("val", U8)], "STRB Wt, [Xn, #imm]", "Store `val` at `cur + byte_off`."),
    asm_meta!(Arm64StrU32, "arm64", "str_u32", Void, [("cur", Cursor), ("byte_off", I64), ("val", U32)], "STR Wt, [Xn, #imm]", "Store `val` at `cur + byte_off`."),
    asm_meta!(Arm64StrF32, "arm64", "str_f32", Void, [("cur", Cursor), ("byte_off", I64), ("val", F32)], "STR St, [Xn, #imm]", "Store `val` at `cur + byte_off`."),
    asm_meta!(Arm64StrU64, "arm64", "str_u64", Void, [("cur", Cursor), ("byte_off", I64), ("val", U64)], "STR Xt, [Xn, #imm]", "Store `val` at `cur + byte_off`."),
    asm_meta!(Arm64FabsF32, "arm64", "fabs_f32", F32, [("x", F32)], "FABS Sd, Sn", "Absolute value `|x|`."),
    asm_meta!(Arm64FsqrtF32, "arm64", "fsqrt_f32", F32, [("x", F32)], "FSQRT Sd, Sn", "Square root `sqrt(x)`."),
    asm_meta!(Arm64FmaddF32, "arm64", "fmadd_f32", F32, [("a", F32), ("b", F32), ("c", F32)], "FMADD Sd, Sn, Sm, Sa", "Fused multiply-add `a * b + c`."),
    asm_meta!(Arm64FmaxnmF32, "arm64", "fmaxnm_f32", F32, [("a", F32), ("b", F32)], "FMAXNM Sd, Sn, Sm", "IEEE-754 `maxNum(a, b)` (prefers non-NaN)."),
    asm_meta!(Arm64FminnmF32, "arm64", "fminnm_f32", F32, [("a", F32), ("b", F32)], "FMINNM Sd, Sn, Sm", "IEEE-754 `minNum(a, b)` (prefers non-NaN)."),
    asm_meta!(Arm64CselU32, "arm64", "csel_u32", U32, [("cond", Bool), ("a", U32), ("b", U32)], "CSEL Wd, Wn, Wm, NE", "Branchless select: `a` if `cond`, else `b`."),
    asm_meta!(Arm64CselI32, "arm64", "csel_i32", I32, [("cond", Bool), ("a", I32), ("b", I32)], "CSEL Wd, Wn, Wm, NE", "Branchless select: `a` if `cond`, else `b`."),
    asm_meta!(Arm64CselF32, "arm64", "csel_f32", F32, [("cond", Bool), ("a", F32), ("b", F32)], "FCSEL Sd, Sn, Sm, NE", "Branchless select: `a` if `cond`, else `b`."),

    // --- AArch64 NEON (`neon.*`) ---
    asm_meta!(NeonLd1U8, "neon", "ld1_u8", U8x16, [("cur", Cursor), ("byte_off", I64)], "LDR Qt, [Xn, #imm]", "Unaligned load of `u8x16` at `cur + byte_off`."),
    asm_meta!(NeonLd1U32, "neon", "ld1_u32", U32x4, [("cur", Cursor), ("byte_off", I64)], "LDR Qt, [Xn, #imm]", "Unaligned load of `u32x4` at `cur + byte_off`."),
    asm_meta!(NeonLd1F32, "neon", "ld1_f32", F32x4, [("cur", Cursor), ("byte_off", I64)], "LDR Qt, [Xn, #imm]", "Unaligned load of `f32x4` at `cur + byte_off`."),
    asm_meta!(NeonSt1U8, "neon", "st1_u8", Void, [("cur", Cursor), ("byte_off", I64), ("val", U8x16)], "STR Qt, [Xn, #imm]", "Unaligned store of `val` at `cur + byte_off`."),
    asm_meta!(NeonSt1U32, "neon", "st1_u32", Void, [("cur", Cursor), ("byte_off", I64), ("val", U32x4)], "STR Qt, [Xn, #imm]", "Unaligned store of `val` at `cur + byte_off`."),
    asm_meta!(NeonSt1F32, "neon", "st1_f32", Void, [("cur", Cursor), ("byte_off", I64), ("val", F32x4)], "STR Qt, [Xn, #imm]", "Unaligned store of `val` at `cur + byte_off`."),
    asm_meta!(NeonStnpU32, "neon", "stnp_u32", Void, [("cur", Cursor), ("byte_off", I64), ("v0", U32x4), ("v1", U32x4)], "STNP Qt1, Qt2, [Xn, #imm]", "Non-temporal streaming store pair `(v0, v1)` at `cur + byte_off`."),
    asm_meta!(NeonLd4U8, "neon", "ld4_u8", U8x16x4, [("cur", Cursor), ("byte_off", I64)], "LD4 {Vt.16B-Vt3.16B}, [Xn]", "Load and de-interleave 4×`u8x16` channels (e.g. 16 RGBA pixels) at `cur + byte_off`."),
    asm_meta!(NeonSt4U8, "neon", "st4_u8", Void, [("cur", Cursor), ("byte_off", I64), ("v0", U8x16), ("v1", U8x16), ("v2", U8x16), ("v3", U8x16)], "ST4 {Vt.16B-Vt3.16B}, [Xn]", "Interleave 4×`u8x16` channels and store at `cur + byte_off`."),
    asm_meta!(NeonDupU8, "neon", "dup_u8", U8x16, [("val", U8)], "DUP Vd.16B, Wn", "Broadcast `val` to all 16 lanes."),
    asm_meta!(NeonDupU16, "neon", "dup_u16", U16x8, [("val", U16)], "DUP Vd.8H, Wn", "Broadcast `val` to all 8 lanes."),
    asm_meta!(NeonDupU32, "neon", "dup_u32", U32x4, [("val", U32)], "DUP Vd.4S, Wn", "Broadcast `val` to all 4 lanes."),
    asm_meta!(NeonDupF32, "neon", "dup_f32", F32x4, [("val", F32)], "DUP Vd.4S, Vn.S[0]", "Broadcast `val` to all 4 lanes."),
    asm_meta!(NeonConstF32x4, "neon", "const_f32x4", F32x4, [("v0", F32), ("v1", F32), ("v2", F32), ("v3", F32)], "LDR Qd, [sp]", "Build `f32x4` from lanes `[v0, v1, v2, v3]`."),
    asm_meta!(NeonLaneF32, "neon", "lane_f32", F32, [("vec", F32x4), ("lane", I64)], "DUP Sd, Vn.S[lane]", "Extract lane `lane` (`0..=3`)."),
    asm_meta!(NeonLaneU32, "neon", "lane_u32", U32, [("vec", U32x4), ("lane", I64)], "UMOV Wd, Vn.S[lane]", "Extract lane `lane` (`0..=3`)."),
    asm_meta!(NeonAddU32, "neon", "add_u32", U32x4, [("a", U32x4), ("b", U32x4)], "ADD Vd.4S, Vn.4S, Vm.4S", "Lane-wise wrapping `a + b`."),
    asm_meta!(NeonSubU32, "neon", "sub_u32", U32x4, [("a", U32x4), ("b", U32x4)], "SUB Vd.4S, Vn.4S, Vm.4S", "Lane-wise wrapping `a - b`."),
    asm_meta!(NeonMulU32, "neon", "mul_u32", U32x4, [("a", U32x4), ("b", U32x4)], "MUL Vd.4S, Vn.4S, Vm.4S", "Lane-wise wrapping `a * b`."),
    asm_meta!(NeonAndU32, "neon", "and_u32", U32x4, [("a", U32x4), ("b", U32x4)], "AND Vd.16B, Vn.16B, Vm.16B", "Bitwise AND `a & b`."),
    asm_meta!(NeonOrU32, "neon", "or_u32", U32x4, [("a", U32x4), ("b", U32x4)], "ORR Vd.16B, Vn.16B, Vm.16B", "Bitwise OR `a | b`."),
    asm_meta!(NeonXorU32, "neon", "xor_u32", U32x4, [("a", U32x4), ("b", U32x4)], "EOR Vd.16B, Vn.16B, Vm.16B", "Bitwise XOR `a ^ b`."),
    asm_meta!(NeonShrU32Imm, "neon", "shr_u32", U32x4, [("a", U32x4), ("shift", I64)], "USHR Vd.4S, Vn.4S, #imm", "Lane-wise logical right shift by `shift` (`0..=31`)."),
    asm_meta!(NeonShlU32Imm, "neon", "shl_u32", U32x4, [("a", U32x4), ("shift", I64)], "SHL Vd.4S, Vn.4S, #imm", "Lane-wise left shift by `shift` (`0..=31`)."),
    asm_meta!(NeonCmeqU8, "neon", "cmeq_u8", U8x16, [("a", U8x16), ("b", U8x16)], "CMEQ Vd.16B, Vn.16B, Vm.16B", "Byte equality mask (`0xFF` if equal, else `0x00`)."),
    asm_meta!(NeonTblU8, "neon", "tbl_u8", U8x16, [("table", U8x16), ("idx", U8x16)], "TBL Vd.16B, {Vn.16B}, Vm.16B", "Byte LUT: `table[idx[i]]` (`0` if `idx[i] >= 16`)."),
    asm_meta!(NeonUmlalLoU8, "neon", "umlal_lo_u8", U16x8, [("acc", U16x8), ("a", U8x16), ("b", U8x16)], "UMLAL Vd.8H, Vn.8B, Vm.8B", "Widening multiply-add on lower 8 bytes: `acc + a[0..8] * b[0..8]`."),
    asm_meta!(NeonUmlalHiU8, "neon", "umlal_hi_u8", U16x8, [("acc", U16x8), ("a", U8x16), ("b", U8x16)], "UMLAL2 Vd.8H, Vn.16B, Vm.16B", "Widening multiply-add on upper 8 bytes: `acc + a[8..16] * b[8..16]`."),
    asm_meta!(NeonShrnLoU16, "neon", "shrn_lo_u16", U8x16, [("src", U16x8), ("shift", I64)], "SHRN Vd.8B, Vn.8H, #imm", "Shift `u16x8` right by `shift` (`1..=8`) and narrow into lower 8 bytes."),
    asm_meta!(NeonShrnHiU16, "neon", "shrn_hi_u16", U8x16, [("lo", U8x16), ("src", U16x8), ("shift", I64)], "SHRN2 Vd.16B, Vn.8H, #imm", "Shift `u16x8` right by `shift` (`1..=8`) and narrow into upper 8 bytes of `lo`."),
    asm_meta!(NeonFaddF32, "neon", "fadd_f32", F32x4, [("a", F32x4), ("b", F32x4)], "FADD Vd.4S, Vn.4S, Vm.4S", "Lane-wise `a + b`."),
    asm_meta!(NeonFsubF32, "neon", "fsub_f32", F32x4, [("a", F32x4), ("b", F32x4)], "FSUB Vd.4S, Vn.4S, Vm.4S", "Lane-wise `a - b`."),
    asm_meta!(NeonFmulF32, "neon", "fmul_f32", F32x4, [("a", F32x4), ("b", F32x4)], "FMUL Vd.4S, Vn.4S, Vm.4S", "Lane-wise `a * b`."),
    asm_meta!(NeonFdivF32, "neon", "fdiv_f32", F32x4, [("a", F32x4), ("b", F32x4)], "FDIV Vd.4S, Vn.4S, Vm.4S", "Lane-wise `a / b`."),
    asm_meta!(NeonFabsF32, "neon", "fabs_f32", F32x4, [("a", F32x4)], "FABS Vd.4S, Vn.4S", "Lane-wise `|a|`."),
    asm_meta!(NeonFsqrtF32, "neon", "fsqrt_f32", F32x4, [("a", F32x4)], "FSQRT Vd.4S, Vn.4S", "Lane-wise `sqrt(a)`."),
    asm_meta!(NeonFmaxnmF32, "neon", "fmaxnm_f32", F32x4, [("a", F32x4), ("b", F32x4)], "FMAXNM Vd.4S, Vn.4S, Vm.4S", "Lane-wise IEEE-754 `maxNum(a, b)`."),
    asm_meta!(NeonFminnmF32, "neon", "fminnm_f32", F32x4, [("a", F32x4), ("b", F32x4)], "FMINNM Vd.4S, Vn.4S, Vm.4S", "Lane-wise IEEE-754 `minNum(a, b)`."),
    asm_meta!(NeonFmlaF32, "neon", "fmla_f32", F32x4, [("acc", F32x4), ("a", F32x4), ("b", F32x4)], "FMLA Vd.4S, Vn.4S, Vm.4S", "Lane-wise fused multiply-add `acc + a * b`."),
    asm_meta!(NeonFcvtzsI32, "neon", "fcvtzs_i32", U32x4, [("a", F32x4)], "FCVTZS Vd.4S, Vn.4S", "Truncate `f32x4` to signed 32-bit ints."),
    asm_meta!(NeonFcvtzuU32, "neon", "fcvtzu_u32", U32x4, [("a", F32x4)], "FCVTZU Vd.4S, Vn.4S", "Truncate `f32x4` to unsigned 32-bit ints."),
    asm_meta!(NeonScvtfF32, "neon", "scvtf_f32", F32x4, [("a", U32x4)], "SCVTF Vd.4S, Vn.4S", "Convert signed 32-bit ints to `f32x4`."),

    // --- x86-64 Scalar (`x64.*`) ---
    asm_meta!(X86LdrU8, "x64", "ldr_u8", U8, [("cur", Cursor), ("byte_off", I64)], "MOVZX r32, byte [r64 + disp]", "Load `u8` at `cur + byte_off`."),
    asm_meta!(X86LdrU32, "x64", "ldr_u32", U32, [("cur", Cursor), ("byte_off", I64)], "MOV r32, dword [r64 + disp]", "Load `u32` at `cur + byte_off`."),
    asm_meta!(X86LdrF32, "x64", "ldr_f32", F32, [("cur", Cursor), ("byte_off", I64)], "MOVSS xmm, dword [r64 + disp]", "Load `f32` at `cur + byte_off`."),
    asm_meta!(X86LdrU64, "x64", "ldr_u64", U64, [("cur", Cursor), ("byte_off", I64)], "MOV r64, qword [r64 + disp]", "Load `u64` at `cur + byte_off`."),
    asm_meta!(X86StrU8, "x64", "str_u8", Void, [("cur", Cursor), ("byte_off", I64), ("val", U8)], "MOV byte [r64 + disp], r8", "Store `val` at `cur + byte_off`."),
    asm_meta!(X86StrU32, "x64", "str_u32", Void, [("cur", Cursor), ("byte_off", I64), ("val", U32)], "MOV dword [r64 + disp], r32", "Store `val` at `cur + byte_off`."),
    asm_meta!(X86StrF32, "x64", "str_f32", Void, [("cur", Cursor), ("byte_off", I64), ("val", F32)], "MOVSS dword [r64 + disp], xmm", "Store `val` at `cur + byte_off`."),
    asm_meta!(X86StrU64, "x64", "str_u64", Void, [("cur", Cursor), ("byte_off", I64), ("val", U64)], "MOV qword [r64 + disp], r64", "Store `val` at `cur + byte_off`."),
    asm_meta!(X86Sfence, "x64", "sfence", Void, [], "SFENCE", "Store fence ordering prior non-temporal stores (`movntdq` / `vmovntdq`)."),

    // --- x86-64 SSE4.2 (`sse.*`) ---
    asm_meta!(SseMovdquLoadU8, "sse", "movdqu_load_u8", U8x16, [("cur", Cursor), ("byte_off", I64)], "MOVDQU xmm, [r64 + disp]", "Unaligned load of `u8x16` at `cur + byte_off`."),
    asm_meta!(SseMovdquLoadU32, "sse", "movdqu_load_u32", U32x4, [("cur", Cursor), ("byte_off", I64)], "MOVDQU xmm, [r64 + disp]", "Unaligned load of `u32x4` at `cur + byte_off`."),
    asm_meta!(SseMovdquLoadF32, "sse", "movdqu_load_f32", F32x4, [("cur", Cursor), ("byte_off", I64)], "MOVUPS xmm, [r64 + disp]", "Unaligned load of `f32x4` at `cur + byte_off`."),
    asm_meta!(SseMovdquStoreU8, "sse", "movdqu_store_u8", Void, [("cur", Cursor), ("byte_off", I64), ("val", U8x16)], "MOVDQU [r64 + disp], xmm", "Unaligned store of `val` at `cur + byte_off`."),
    asm_meta!(SseMovdquStoreU32, "sse", "movdqu_store_u32", Void, [("cur", Cursor), ("byte_off", I64), ("val", U32x4)], "MOVDQU [r64 + disp], xmm", "Unaligned store of `val` at `cur + byte_off`."),
    asm_meta!(SseMovdquStoreF32, "sse", "movdqu_store_f32", Void, [("cur", Cursor), ("byte_off", I64), ("val", F32x4)], "MOVUPS [r64 + disp], xmm", "Unaligned store of `val` at `cur + byte_off`."),
    asm_meta!(SseMovntdqStoreU32, "sse", "movntdq_store_u32", Void, [("cur", Cursor), ("byte_off", I64), ("val", U32x4)], "MOVNTDQ [r64 + disp], xmm", "Non-temporal streaming store (follow with `x64.sfence()`)."),
    asm_meta!(SseSet1U8, "sse", "set1_u8", U8x16, [("val", U8)], "MOVD + PSHUFB", "Broadcast `val` to all 16 lanes."),
    asm_meta!(SseSet1U32, "sse", "set1_u32", U32x4, [("val", U32)], "MOVD + PSHUFD", "Broadcast `val` to all 4 lanes."),
    asm_meta!(SseSet1F32, "sse", "set1_f32", F32x4, [("val", F32)], "SHUFPS xmm, xmm, 0", "Broadcast `val` to all 4 lanes."),
    asm_meta!(SsePaddd, "sse", "paddd", U32x4, [("a", U32x4), ("b", U32x4)], "PADDD xmm, xmm", "Lane-wise wrapping `a + b`."),
    asm_meta!(SsePsubd, "sse", "psubd", U32x4, [("a", U32x4), ("b", U32x4)], "PSUBD xmm, xmm", "Lane-wise wrapping `a - b`."),
    asm_meta!(SsePmulld, "sse", "pmulld", U32x4, [("a", U32x4), ("b", U32x4)], "PMULLD xmm, xmm", "Lane-wise wrapping `a * b`."),
    asm_meta!(SsePand, "sse", "pand", U32x4, [("a", U32x4), ("b", U32x4)], "PAND xmm, xmm", "Bitwise AND `a & b`."),
    asm_meta!(SsePor, "sse", "por", U32x4, [("a", U32x4), ("b", U32x4)], "POR xmm, xmm", "Bitwise OR `a | b`."),
    asm_meta!(SsePxor, "sse", "pxor", U32x4, [("a", U32x4), ("b", U32x4)], "PXOR xmm, xmm", "Bitwise XOR `a ^ b`."),
    asm_meta!(SsePsrldImm, "sse", "psrld_imm", U32x4, [("a", U32x4), ("shift", I64)], "PSRLD xmm, imm8", "Lane-wise logical right shift by `shift` (`0..=31`)."),
    asm_meta!(SsePslldImm, "sse", "pslld_imm", U32x4, [("a", U32x4), ("shift", I64)], "PSLLD xmm, imm8", "Lane-wise left shift by `shift` (`0..=31`)."),
    asm_meta!(SsePcmpeqb, "sse", "pcmpeqb", U8x16, [("a", U8x16), ("b", U8x16)], "PCMPEQB xmm, xmm", "Byte equality mask (`0xFF` if equal, else `0x00`)."),
    asm_meta!(SsePmovmskb, "sse", "pmovmskb", U32, [("a", U8x16)], "PMOVMSKB r32, xmm", "Pack high bit of each byte into a 16-bit bitmask."),
    asm_meta!(SsePshufb, "sse", "pshufb", U8x16, [("table", U8x16), ("idx", U8x16)], "PSHUFB xmm, xmm", "Byte LUT: `table[idx[i] & 0xF]` (`0` if `idx[i] & 0x80 != 0`)."),
    asm_meta!(SseAddps, "sse", "addps", F32x4, [("a", F32x4), ("b", F32x4)], "ADDPS xmm, xmm", "Lane-wise `a + b`."),
    asm_meta!(SseSubps, "sse", "subps", F32x4, [("a", F32x4), ("b", F32x4)], "SUBPS xmm, xmm", "Lane-wise `a - b`."),
    asm_meta!(SseMulps, "sse", "mulps", F32x4, [("a", F32x4), ("b", F32x4)], "MULPS xmm, xmm", "Lane-wise `a * b`."),
    asm_meta!(SseMinps, "sse", "minps", F32x4, [("a", F32x4), ("b", F32x4)], "MINPS xmm, xmm", "Lane-wise `min(a, b)`."),
    asm_meta!(SseMaxps, "sse", "maxps", F32x4, [("a", F32x4), ("b", F32x4)], "MAXPS xmm, xmm", "Lane-wise `max(a, b)`."),
    asm_meta!(SseSqrtps, "sse", "sqrtps", F32x4, [("a", F32x4)], "SQRTPS xmm, xmm", "Lane-wise `sqrt(a)`."),
    asm_meta!(SseCvttps2dq, "sse", "cvttps2dq", U32x4, [("a", F32x4)], "CVTTPS2DQ xmm, xmm", "Truncate `f32x4` to signed 32-bit ints."),

    // --- x86-64 AVX2 (`avx2.*`) ---
    asm_meta!(Avx2VmovdquLoadU8, "avx2", "vmovdqu_load_u8", U8x32, [("cur", Cursor), ("byte_off", I64)], "VMOVDQU ymm, [r64 + disp]", "Unaligned load of `u8x32` at `cur + byte_off`."),
    asm_meta!(Avx2VmovdquLoadU32, "avx2", "vmovdqu_load_u32", U32x8, [("cur", Cursor), ("byte_off", I64)], "VMOVDQU ymm, [r64 + disp]", "Unaligned load of `u32x8` at `cur + byte_off`."),
    asm_meta!(Avx2VmovdquLoadF32, "avx2", "vmovdqu_load_f32", F32x8, [("cur", Cursor), ("byte_off", I64)], "VMOVUPS ymm, [r64 + disp]", "Unaligned load of `f32x8` at `cur + byte_off`."),
    asm_meta!(Avx2VmovdquStoreU8, "avx2", "vmovdqu_store_u8", Void, [("cur", Cursor), ("byte_off", I64), ("val", U8x32)], "VMOVDQU [r64 + disp], ymm", "Unaligned store of `val` at `cur + byte_off`."),
    asm_meta!(Avx2VmovdquStoreU32, "avx2", "vmovdqu_store_u32", Void, [("cur", Cursor), ("byte_off", I64), ("val", U32x8)], "VMOVDQU [r64 + disp], ymm", "Unaligned store of `val` at `cur + byte_off`."),
    asm_meta!(Avx2VmovdquStoreF32, "avx2", "vmovdqu_store_f32", Void, [("cur", Cursor), ("byte_off", I64), ("val", F32x8)], "VMOVUPS [r64 + disp], ymm", "Unaligned store of `val` at `cur + byte_off`."),
    asm_meta!(Avx2VmovntdqStoreU32, "avx2", "vmovntdq_store_u32", Void, [("cur", Cursor), ("byte_off", I64), ("val", U32x8)], "VMOVNTDQ [r64 + disp], ymm", "Non-temporal streaming store (follow with `x64.sfence()`)."),
    asm_meta!(Avx2Vpbroadcastb, "avx2", "vpbroadcastb", U8x32, [("val", U8)], "VPBROADCASTB ymm, xmm", "Broadcast `val` to all 32 lanes."),
    asm_meta!(Avx2Vpbroadcastd, "avx2", "vpbroadcastd", U32x8, [("val", U32)], "VPBROADCASTD ymm, xmm", "Broadcast `val` to all 8 lanes."),
    asm_meta!(Avx2Vbroadcastss, "avx2", "vbroadcastss", F32x8, [("val", F32)], "VBROADCASTSS ymm, xmm", "Broadcast `val` to all 8 lanes."),
    asm_meta!(Avx2Vpaddd, "avx2", "vpaddd", U32x8, [("a", U32x8), ("b", U32x8)], "VPADDD ymm, ymm, ymm", "Lane-wise wrapping `a + b`."),
    asm_meta!(Avx2Vpsubd, "avx2", "vpsubd", U32x8, [("a", U32x8), ("b", U32x8)], "VPSUBD ymm, ymm, ymm", "Lane-wise wrapping `a - b`."),
    asm_meta!(Avx2Vpmulld, "avx2", "vpmulld", U32x8, [("a", U32x8), ("b", U32x8)], "VPMULLD ymm, ymm, ymm", "Lane-wise wrapping `a * b`."),
    asm_meta!(Avx2Vpand, "avx2", "vpand", U32x8, [("a", U32x8), ("b", U32x8)], "VPAND ymm, ymm, ymm", "Bitwise AND `a & b`."),
    asm_meta!(Avx2Vpor, "avx2", "vpor", U32x8, [("a", U32x8), ("b", U32x8)], "VPOR ymm, ymm, ymm", "Bitwise OR `a | b`."),
    asm_meta!(Avx2Vpxor, "avx2", "vpxor", U32x8, [("a", U32x8), ("b", U32x8)], "VPXOR ymm, ymm, ymm", "Bitwise XOR `a ^ b`."),
    asm_meta!(Avx2VpsrldImm, "avx2", "vpsrld_imm", U32x8, [("a", U32x8), ("shift", I64)], "VPSRLD ymm, ymm, imm8", "Lane-wise logical right shift by `shift` (`0..=31`)."),
    asm_meta!(Avx2VpslldImm, "avx2", "vpslld_imm", U32x8, [("a", U32x8), ("shift", I64)], "VPSLLD ymm, ymm, imm8", "Lane-wise left shift by `shift` (`0..=31`)."),
    asm_meta!(Avx2Vpcmpeqb, "avx2", "vpcmpeqb", U8x32, [("a", U8x32), ("b", U8x32)], "VPCMPEQB ymm, ymm, ymm", "Byte equality mask (`0xFF` if equal, else `0x00`)."),
    asm_meta!(Avx2Vpmovmskb, "avx2", "vpmovmskb", U32, [("a", U8x32)], "VPMOVMSKB r32, ymm", "Pack high bit of each byte into a 32-bit bitmask."),
    asm_meta!(Avx2Vaddps, "avx2", "vaddps", F32x8, [("a", F32x8), ("b", F32x8)], "VADDPS ymm, ymm, ymm", "Lane-wise `a + b`."),
    asm_meta!(Avx2Vsubps, "avx2", "vsubps", F32x8, [("a", F32x8), ("b", F32x8)], "VSUBPS ymm, ymm, ymm", "Lane-wise `a - b`."),
    asm_meta!(Avx2Vmulps, "avx2", "vmulps", F32x8, [("a", F32x8), ("b", F32x8)], "VMULPS ymm, ymm, ymm", "Lane-wise `a * b`."),
    asm_meta!(Avx2Vminps, "avx2", "vminps", F32x8, [("a", F32x8), ("b", F32x8)], "VMINPS ymm, ymm, ymm", "Lane-wise `min(a, b)`."),
    asm_meta!(Avx2Vmaxps, "avx2", "vmaxps", F32x8, [("a", F32x8), ("b", F32x8)], "VMAXPS ymm, ymm, ymm", "Lane-wise `max(a, b)`."),
    asm_meta!(Avx2Vsqrtps, "avx2", "vsqrtps", F32x8, [("a", F32x8)], "VSQRTPS ymm, ymm", "Lane-wise `sqrt(a)`."),
    asm_meta!(Avx2Vfmadd231ps, "avx2", "vfmadd231ps", F32x8, [("acc", F32x8), ("a", F32x8), ("b", F32x8)], "VFMADD231PS ymm, ymm, ymm", "Lane-wise fused multiply-add `acc + a * b`."),
    asm_meta!(Avx2Vcvttps2dq, "avx2", "vcvttps2dq", U32x8, [("a", F32x8)], "VCVTTPS2DQ ymm, ymm", "Truncate `f32x8` to signed 32-bit ints."),
];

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
                && m.params.first().is_some_and(|&(_, pt)| pt == recv_ty)
        })
    }

    pub fn find_ufcs_for_vec(target: AsmTarget, recv_ty: AsmTy, name: &str) -> Option<Self> {
        Self::ufcs_for_vec(target, recv_ty)
            .find(|m| m.name == name)
            .map(|m| m.op)
    }
    pub fn from_ns_name(ns: &str, name: &str) -> Option<Self> {
        match (ns, name) {
            // arm64.*
            ("arm64", "ldr_u8") => Some(Self::Arm64LdrU8),
            ("arm64", "ldr_u32") => Some(Self::Arm64LdrU32),
            ("arm64", "ldr_f32") => Some(Self::Arm64LdrF32),
            ("arm64", "ldr_u64") => Some(Self::Arm64LdrU64),
            ("arm64", "str_u8") => Some(Self::Arm64StrU8),
            ("arm64", "str_u32") => Some(Self::Arm64StrU32),
            ("arm64", "str_f32") => Some(Self::Arm64StrF32),
            ("arm64", "str_u64") => Some(Self::Arm64StrU64),
            ("arm64", "fabs_f32") => Some(Self::Arm64FabsF32),
            ("arm64", "fsqrt_f32") => Some(Self::Arm64FsqrtF32),
            ("arm64", "fmadd_f32") => Some(Self::Arm64FmaddF32),
            ("arm64", "fmaxnm_f32") => Some(Self::Arm64FmaxnmF32),
            ("arm64", "fminnm_f32") => Some(Self::Arm64FminnmF32),
            ("arm64", "csel_u32") => Some(Self::Arm64CselU32),
            ("arm64", "csel_i32") => Some(Self::Arm64CselI32),
            ("arm64", "csel_f32") => Some(Self::Arm64CselF32),

            // neon.*
            ("neon", "ld1_u8") => Some(Self::NeonLd1U8),
            ("neon", "ld1_u32") => Some(Self::NeonLd1U32),
            ("neon", "ld1_f32") => Some(Self::NeonLd1F32),
            ("neon", "st1_u8") => Some(Self::NeonSt1U8),
            ("neon", "st1_u32") => Some(Self::NeonSt1U32),
            ("neon", "st1_f32") => Some(Self::NeonSt1F32),
            ("neon", "stnp_u32") => Some(Self::NeonStnpU32),
            ("neon", "ld4_u8") => Some(Self::NeonLd4U8),
            ("neon", "st4_u8") => Some(Self::NeonSt4U8),
            ("neon", "dup_u8") => Some(Self::NeonDupU8),
            ("neon", "dup_u16") => Some(Self::NeonDupU16),
            ("neon", "dup_u32") => Some(Self::NeonDupU32),
            ("neon", "dup_f32") => Some(Self::NeonDupF32),
            ("neon", "const_f32x4") => Some(Self::NeonConstF32x4),
            ("neon", "lane_f32") => Some(Self::NeonLaneF32),
            ("neon", "lane_u32") => Some(Self::NeonLaneU32),
            ("neon", "add_u32") => Some(Self::NeonAddU32),
            ("neon", "sub_u32") => Some(Self::NeonSubU32),
            ("neon", "mul_u32") => Some(Self::NeonMulU32),
            ("neon", "and_u32") => Some(Self::NeonAndU32),
            ("neon", "or_u32") => Some(Self::NeonOrU32),
            ("neon", "xor_u32") => Some(Self::NeonXorU32),
            ("neon", "shr_u32") => Some(Self::NeonShrU32Imm),
            ("neon", "shl_u32") => Some(Self::NeonShlU32Imm),
            ("neon", "cmeq_u8") => Some(Self::NeonCmeqU8),
            ("neon", "tbl_u8") => Some(Self::NeonTblU8),
            ("neon", "umlal_lo_u8") => Some(Self::NeonUmlalLoU8),
            ("neon", "umlal_hi_u8") => Some(Self::NeonUmlalHiU8),
            ("neon", "shrn_lo_u16") => Some(Self::NeonShrnLoU16),
            ("neon", "shrn_hi_u16") => Some(Self::NeonShrnHiU16),
            ("neon", "fadd_f32") => Some(Self::NeonFaddF32),
            ("neon", "fsub_f32") => Some(Self::NeonFsubF32),
            ("neon", "fmul_f32") => Some(Self::NeonFmulF32),
            ("neon", "fdiv_f32") => Some(Self::NeonFdivF32),
            ("neon", "fabs_f32") => Some(Self::NeonFabsF32),
            ("neon", "fsqrt_f32") => Some(Self::NeonFsqrtF32),
            ("neon", "fmaxnm_f32") => Some(Self::NeonFmaxnmF32),
            ("neon", "fminnm_f32") => Some(Self::NeonFminnmF32),
            ("neon", "fmla_f32") => Some(Self::NeonFmlaF32),
            ("neon", "fcvtzs_i32") => Some(Self::NeonFcvtzsI32),
            ("neon", "fcvtzu_u32") => Some(Self::NeonFcvtzuU32),
            ("neon", "scvtf_f32") => Some(Self::NeonScvtfF32),

            // x64.*
            ("x64", "ldr_u8") => Some(Self::X86LdrU8),
            ("x64", "ldr_u32") => Some(Self::X86LdrU32),
            ("x64", "ldr_f32") => Some(Self::X86LdrF32),
            ("x64", "ldr_u64") => Some(Self::X86LdrU64),
            ("x64", "str_u8") => Some(Self::X86StrU8),
            ("x64", "str_u32") => Some(Self::X86StrU32),
            ("x64", "str_f32") => Some(Self::X86StrF32),
            ("x64", "str_u64") => Some(Self::X86StrU64),
            ("x64", "sfence") => Some(Self::X86Sfence),

            // sse.*
            ("sse", "movdqu_load_u8") => Some(Self::SseMovdquLoadU8),
            ("sse", "movdqu_load_u32") => Some(Self::SseMovdquLoadU32),
            ("sse", "movdqu_load_f32") => Some(Self::SseMovdquLoadF32),
            ("sse", "movdqu_store_u8") => Some(Self::SseMovdquStoreU8),
            ("sse", "movdqu_store_u32") => Some(Self::SseMovdquStoreU32),
            ("sse", "movdqu_store_f32") => Some(Self::SseMovdquStoreF32),
            ("sse", "movntdq_store_u32") => Some(Self::SseMovntdqStoreU32),
            ("sse", "set1_u8") => Some(Self::SseSet1U8),
            ("sse", "set1_u32") => Some(Self::SseSet1U32),
            ("sse", "set1_f32") => Some(Self::SseSet1F32),
            ("sse", "paddd") => Some(Self::SsePaddd),
            ("sse", "psubd") => Some(Self::SsePsubd),
            ("sse", "pmulld") => Some(Self::SsePmulld),
            ("sse", "pand") => Some(Self::SsePand),
            ("sse", "por") => Some(Self::SsePor),
            ("sse", "pxor") => Some(Self::SsePxor),
            ("sse", "psrld_imm") => Some(Self::SsePsrldImm),
            ("sse", "pslld_imm") => Some(Self::SsePslldImm),
            ("sse", "pcmpeqb") => Some(Self::SsePcmpeqb),
            ("sse", "pmovmskb") => Some(Self::SsePmovmskb),
            ("sse", "pshufb") => Some(Self::SsePshufb),
            ("sse", "addps") => Some(Self::SseAddps),
            ("sse", "subps") => Some(Self::SseSubps),
            ("sse", "mulps") => Some(Self::SseMulps),
            ("sse", "minps") => Some(Self::SseMinps),
            ("sse", "maxps") => Some(Self::SseMaxps),
            ("sse", "sqrtps") => Some(Self::SseSqrtps),
            ("sse", "cvttps2dq") => Some(Self::SseCvttps2dq),

            // avx2.*
            ("avx2", "vmovdqu_load_u8") => Some(Self::Avx2VmovdquLoadU8),
            ("avx2", "vmovdqu_load_u32") => Some(Self::Avx2VmovdquLoadU32),
            ("avx2", "vmovdqu_load_f32") => Some(Self::Avx2VmovdquLoadF32),
            ("avx2", "vmovdqu_store_u8") => Some(Self::Avx2VmovdquStoreU8),
            ("avx2", "vmovdqu_store_u32") => Some(Self::Avx2VmovdquStoreU32),
            ("avx2", "vmovdqu_store_f32") => Some(Self::Avx2VmovdquStoreF32),
            ("avx2", "vmovntdq_store_u32") => Some(Self::Avx2VmovntdqStoreU32),
            ("avx2", "vpbroadcastb") => Some(Self::Avx2Vpbroadcastb),
            ("avx2", "vpbroadcastd") => Some(Self::Avx2Vpbroadcastd),
            ("avx2", "vbroadcastss") => Some(Self::Avx2Vbroadcastss),
            ("avx2", "vpaddd") => Some(Self::Avx2Vpaddd),
            ("avx2", "vpsubd") => Some(Self::Avx2Vpsubd),
            ("avx2", "vpmulld") => Some(Self::Avx2Vpmulld),
            ("avx2", "vpand") => Some(Self::Avx2Vpand),
            ("avx2", "vpor") => Some(Self::Avx2Vpor),
            ("avx2", "vpxor") => Some(Self::Avx2Vpxor),
            ("avx2", "vpsrld_imm") => Some(Self::Avx2VpsrldImm),
            ("avx2", "vpslld_imm") => Some(Self::Avx2VpslldImm),
            ("avx2", "vpcmpeqb") => Some(Self::Avx2Vpcmpeqb),
            ("avx2", "vpmovmskb") => Some(Self::Avx2Vpmovmskb),
            ("avx2", "vaddps") => Some(Self::Avx2Vaddps),
            ("avx2", "vsubps") => Some(Self::Avx2Vsubps),
            ("avx2", "vmulps") => Some(Self::Avx2Vmulps),
            ("avx2", "vminps") => Some(Self::Avx2Vminps),
            ("avx2", "vmaxps") => Some(Self::Avx2Vmaxps),
            ("avx2", "vsqrtps") => Some(Self::Avx2Vsqrtps),
            ("avx2", "vfmadd231ps") => Some(Self::Avx2Vfmadd231ps),
            ("avx2", "vcvttps2dq") => Some(Self::Avx2Vcvttps2dq),
            _ => None,
        }
    }

    pub const fn is_allowed_on(self, target: AsmTarget) -> bool {
        let d = self as u8;
        if d <= Self::NeonScvtfF32 as u8 {
            matches!(target, AsmTarget::Arm64)
        } else if d <= Self::SseCvttps2dq as u8 {
            matches!(target, AsmTarget::X64 | AsmTarget::Avx2)
        } else {
            matches!(target, AsmTarget::Avx2)
        }
    }

    /// Returns `Some((access_bytes, is_store))` for memory-accessing intrinsics.
    pub const fn mem_access(self) -> Option<(u32, bool)> {
        match self {
            Self::Arm64LdrU8 | Self::X86LdrU8 => Some((1, false)),
            Self::Arm64StrU8 | Self::X86StrU8 => Some((1, true)),
            Self::Arm64LdrU32 | Self::Arm64LdrF32 | Self::X86LdrU32 | Self::X86LdrF32 => {
                Some((4, false))
            }
            Self::Arm64StrU32 | Self::Arm64StrF32 | Self::X86StrU32 | Self::X86StrF32 => {
                Some((4, true))
            }
            Self::Arm64LdrU64 | Self::X86LdrU64 => Some((8, false)),
            Self::Arm64StrU64 | Self::X86StrU64 => Some((8, true)),
            Self::NeonLd1U8
            | Self::NeonLd1U32
            | Self::NeonLd1F32
            | Self::SseMovdquLoadU8
            | Self::SseMovdquLoadU32
            | Self::SseMovdquLoadF32 => Some((16, false)),
            Self::NeonSt1U8
            | Self::NeonSt1U32
            | Self::NeonSt1F32
            | Self::SseMovdquStoreU8
            | Self::SseMovdquStoreU32
            | Self::SseMovdquStoreF32
            | Self::SseMovntdqStoreU32 => Some((16, true)),
            Self::NeonStnpU32
            | Self::Avx2VmovdquStoreU8
            | Self::Avx2VmovdquStoreU32
            | Self::Avx2VmovdquStoreF32
            | Self::Avx2VmovntdqStoreU32 => Some((32, true)),
            Self::Avx2VmovdquLoadU8 | Self::Avx2VmovdquLoadU32 | Self::Avx2VmovdquLoadF32 => {
                Some((32, false))
            }
            Self::NeonLd4U8 => Some((64, false)),
            Self::NeonSt4U8 => Some((64, true)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CursorState {
    elem_bytes: u32,
    min_remaining: u64,
    is_mut: bool,
    advanced: bool,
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
}

type GuardList = Vec<(LocalId, u64, Span)>;

struct AsmVerifier<'a, I: SymInterner> {
    interner: &'a I,
    ast: &'a AstArena,
    typed: &'a TypedBody,
    diags: &'a mut DiagBag,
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
            let elem_bytes = typed.type_meta(index, elem).size.max(1);
            env.insert(
                LocalId(i as u32),
                CursorState {
                    elem_bytes,
                    min_remaining: 0,
                    is_mut,
                    advanced: false,
                    decl_span: loc.span,
                    guard_span: Span::DUMMY,
                },
            );
        }
    }
    let mut v = AsmVerifier {
        interner,
        ast,
        typed,
        diags,
    };
    v.verify_stmts(root_stmts, &mut env);
}

impl<'a, I: SymInterner> AsmVerifier<'a, I> {
    fn const_int(&self, eid: ExprId) -> Option<i64> {
        if let Some(ConstVal::Int(n)) = self.typed.expr_consts.get(eid.0 as usize).copied().flatten() {
            return Some(n);
        }
        match self.ast.expr(eid).kind {
            ExprKind::Int(v) => Some(v as i64),
            ExprKind::IntWide(idx) => i64::try_from(self.ast.wide_ints[idx as usize]).ok(),
            ExprKind::Unary(crate::ast::UnOp::Neg, inner) => {
                self.const_int(inner).map(|n| -n)
            }
            _ => None,
        }
    }

    fn cursor_local(&self, eid: ExprId) -> Option<LocalId> {
        self.typed.expr_locals.get(eid.0 as usize).copied().flatten()
    }

    /// Extracts `(cursor_local, min_n, guard_span)` from guard expressions like
    /// `cur.remaining >= N`, `cur.remaining > N`, or `N <= cur.remaining`.
    fn extract_cursor_guards(&self, cond: ExprId, out: &mut GuardList) {
        let cond_span = self.ast.expr(cond).span;
        match self.ast.expr(cond).kind {
            ExprKind::Binary(BinOp::And, lhs, rhs) => {
                self.extract_cursor_guards(lhs, out);
                self.extract_cursor_guards(rhs, out);
            }
            ExprKind::Binary(op @ (BinOp::Ge | BinOp::Gt), lhs, rhs) => {
                if let Some(cid) = self.is_cursor_remaining(lhs)
                    && let Some(n) = self.const_int(rhs)
                {
                    let min_n = if op == BinOp::Gt { n + 1 } else { n };
                    if min_n > 0 {
                        out.push((cid, min_n as u64, cond_span));
                    }
                }
            }
            ExprKind::Binary(op @ (BinOp::Le | BinOp::Lt), lhs, rhs) => {
                if let Some(cid) = self.is_cursor_remaining(rhs)
                    && let Some(n) = self.const_int(lhs)
                {
                    let min_n = if op == BinOp::Lt { n + 1 } else { n };
                    if min_n > 0 {
                        out.push((cid, min_n as u64, cond_span));
                    }
                }
            }
            _ => {}
        }
    }

    fn is_cursor_remaining(&self, eid: ExprId) -> Option<LocalId> {
        if matches!(
            self.typed.field_targets.get(eid.0 as usize),
            Some(ResolvedField::CursorRemaining)
        ) && let ExprKind::Field(base, _) = self.ast.expr(eid).kind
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
                if let Some(cid) = self.cursor_local(target) {
                    if let Some(cs) = env.get_mut(cid) {
                        cs.min_remaining = 0;
                    }
                }
            }
            StmtKind::MultiAssign { targets, values } => {
                let eids = &self.ast.expr_ids[values.as_usize()];
                for &eid in eids {
                    self.verify_expr(eid, env);
                }
                for ti in targets.as_usize() {
                    if let Some(lid) = self.typed.multi_target_locals.get(ti).copied().flatten() {
                        if let Some(cs) = env.get_mut(lid) {
                            cs.min_remaining = 0;
                        }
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
                if env.0.is_empty() {
                    self.verify_expr(e, env);
                } else {
                    let mut defer_env = env.clone();
                    for entry in &mut defer_env.0 {
                        entry.1.min_remaining = 0;
                    }
                    self.verify_expr(e, &mut defer_env);
                }
            }
            StmtKind::Return(vals) => {
                let eids = &self.ast.expr_ids[vals.as_usize()];
                for &eid in eids {
                    self.verify_expr(eid, env);
                }
            }
            StmtKind::LoopCond { cond, body } => {
                self.verify_expr(cond, env);
                let mut guards = GuardList::new();
                self.extract_cursor_guards(cond, &mut guards);
                let mut body_env = env.clone();
                // Zero all unguarded cursors before entering the loop so multi-iteration
                // walks cannot rely on pre-loop bounds.
                for entry in &mut body_env.0 {
                    entry.1.min_remaining = 0;
                    entry.1.guard_span = Span::DUMMY;
                }
                for &(cid, min_n, gspan) in &guards {
                    if let Some(cs) = body_env.get_mut(cid) {
                        cs.min_remaining = min_n;
                        cs.guard_span = gspan;
                        cs.advanced = false;
                    }
                }
                self.verify_stmts(body, &mut body_env);
                // Require strict forward progress on guarded cursors so loops cannot spin forever.
                for &(cid, _, gspan) in &guards {
                    if let Some(cs) = body_env.get(cid)
                        && !cs.advanced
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
                // After loop exits, reset all cursors conservatively.
                for entry in &mut env.0 {
                    entry.1.min_remaining = 0;
                    entry.1.guard_span = Span::DUMMY;
                }
            }
            StmtKind::LoopFor(fl_idx) => {
                let fl = self.ast.for_loops[fl_idx as usize];
                self.verify_expr(fl.iter, env);
                if let Some(f) = fl.filter {
                    self.verify_expr(f, env);
                }
                let mut body_env = env.clone();
                for entry in &mut body_env.0 {
                    entry.1.min_remaining = 0;
                }
                self.verify_stmts(fl.body, &mut body_env);
                for entry in &mut env.0 {
                    entry.1.min_remaining = 0;
                }
            }
            StmtKind::ParLoop(pl_idx) => {
                let pl = self.ast.par_loops[pl_idx as usize];
                self.verify_expr(pl.iter, env);
                if let Some(f) = pl.filter {
                    self.verify_expr(f, env);
                }
                let mut body_env = env.clone();
                for entry in &mut body_env.0 {
                    entry.1.min_remaining = 0;
                }
                self.verify_stmts(pl.body, &mut body_env);
                for entry in &mut env.0 {
                    entry.1.min_remaining = 0;
                }
            }
            StmtKind::LoopInfinite { body } => {
                let mut body_env = env.clone();
                for entry in &mut body_env.0 {
                    entry.1.min_remaining = 0;
                }
                self.verify_stmts(body, &mut body_env);
                for entry in &mut env.0 {
                    entry.1.min_remaining = 0;
                }
            }
            StmtKind::Unsafe { body } | StmtKind::Parallel { body } | StmtKind::Profile { body, .. } => {
                self.verify_stmts(body, env);
            }
            StmtKind::With { expr, body, .. } => {
                self.verify_expr(expr, env);
                self.verify_stmts(body, env);
            }
            StmtKind::Break | StmtKind::Continue => {}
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
                self.verify_expr(cond, env);
                let mut guards = GuardList::new();
                self.extract_cursor_guards(cond, &mut guards);
                let mut then_env = env.clone();
                for &(cid, min_n, gspan) in &guards {
                    if let Some(cs) = then_env.get_mut(cid)
                        && min_n > cs.min_remaining
                    {
                        cs.min_remaining = min_n;
                        cs.guard_span = gspan;
                    }
                }
                self.verify_stmts(then_stmts, &mut then_env);

                let mut else_env = env.clone();
                if else_stmts.len > 0 {
                    self.verify_stmts(else_stmts, &mut else_env);
                }
                // Conservative join after `if`: minimum guaranteed remaining across branches.
                for (i, entry) in env.0.iter_mut().enumerate() {
                    let t = then_env.0[i].1;
                    let el = else_env.0[i].1;
                    if t.min_remaining <= el.min_remaining {
                        entry.1.min_remaining = t.min_remaining;
                        entry.1.guard_span = t.guard_span;
                    } else {
                        entry.1.min_remaining = el.min_remaining;
                        entry.1.guard_span = el.guard_span;
                    }
                    entry.1.advanced |= t.advanced && el.advanced;
                }
            }
            ExprKind::Call { callee, args, .. } => {
                let arg_list = &self.ast.call_args[args.as_usize()];
                for a in arg_list {
                    self.verify_expr(a.expr, env);
                }
                let rc = self
                    .typed
                    .call_targets
                    .get(eid.0 as usize)
                    .copied()
                    .unwrap_or(ResolvedCall::None);
                match rc {
                    ResolvedCall::CursorAdvance { recv, .. } => {
                        let Some(cid) = self.cursor_local(recv) else {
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
                                cs.advanced = true;
                            }
                        }
                    }
                    ResolvedCall::AsmIntrinsic { op, recv } => {
                        if let Some(r) = recv {
                            self.verify_expr(r, env);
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
            ExprKind::Index(a, b) | ExprKind::Coalesce(a, b) => {
                self.verify_expr(a, env);
                self.verify_expr(b, env);
            }
            ExprKind::CoalesceBlock(a, stmts) => {
                self.verify_expr(a, env);
                let mut fb_env = env.clone();
                self.verify_stmts(stmts, &mut fb_env);
                for (i, entry) in env.0.iter_mut().enumerate() {
                    entry.1.min_remaining = entry.1.min_remaining.min(fb_env.0[i].1.min_remaining);
                }
            }
            ExprKind::Unsafe { body } => {
                self.verify_stmts(body, env);
            }
            ExprKind::With { expr, body, .. } => {
                self.verify_expr(expr, env);
                self.verify_stmts(body, env);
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
                    let saved = env.clone();
                    let mut joined: Option<CursorEnv> = None;
                    for arm in arm_list {
                        let mut arm_env = saved.clone();
                        if let Some(g) = arm.guard {
                            self.verify_expr(g, &mut arm_env);
                        }
                        self.verify_stmts(arm.body, &mut arm_env);
                        if let Some(ref mut j) = joined {
                            for (i, entry) in j.0.iter_mut().enumerate() {
                                entry.1.min_remaining =
                                    entry.1.min_remaining.min(arm_env.0[i].1.min_remaining);
                                entry.1.advanced &= arm_env.0[i].1.advanced;
                            }
                        } else {
                            joined = Some(arm_env);
                        }
                    }
                    if let Some(j) = joined {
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
            ExprKind::Int(_)
            | ExprKind::IntWide(_)
            | ExprKind::Float(_)
            | ExprKind::Bool(_)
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
            (AsmIntrinsic::Avx2Vcvttps2dq as usize) + 1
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
        }
    }

    #[test]
    fn asm_intrinsic_ufcs_lookup_is_unambiguous() {
        for target in [AsmTarget::Arm64, AsmTarget::X64, AsmTarget::Avx2] {
            for vec_ty in [
                AsmTy::U8x16,
                AsmTy::U16x8,
                AsmTy::U32x4,
                AsmTy::F32x4,
                AsmTy::U8x32,
                AsmTy::U32x8,
                AsmTy::F32x8,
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
