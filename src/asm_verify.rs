//! Structured-assembly intrinsic catalog and Level 1 eBPF-style compile-time
//! memory-safety verifier (`verify_asm_body`).
//!
//! Runs cross-platform on every `asm <target>.<name>` function regardless of host
//! architecture, proving in microseconds that every cursor load/store is statically
//! in bounds, respects mutability, and that cursor loops make strict forward progress.

use crate::ast::{AsmTarget, AstArena, BinOp, ExprId, ExprKind, IdRange, StmtId, StmtKind};
use crate::sema::{ConstVal, FnSig, LocalId, ProgramIndex, ResolvedCall, ResolvedField, TypeKind, TypedBody};
use crate::span::{DiagBag, SymInterner};
use rustc_hash::FxHashMap;

/// 1-to-1 target-scoped hardware instructions callable inside `asm <target>.<name>`.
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

impl AsmIntrinsic {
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
        match self {
            Self::Arm64LdrU8
            | Self::Arm64LdrU32
            | Self::Arm64LdrF32
            | Self::Arm64LdrU64
            | Self::Arm64StrU8
            | Self::Arm64StrU32
            | Self::Arm64StrF32
            | Self::Arm64StrU64
            | Self::Arm64FabsF32
            | Self::Arm64FsqrtF32
            | Self::Arm64FmaddF32
            | Self::Arm64FmaxnmF32
            | Self::Arm64FminnmF32
            | Self::Arm64CselU32
            | Self::Arm64CselI32
            | Self::Arm64CselF32
            | Self::NeonLd1U8
            | Self::NeonLd1U32
            | Self::NeonLd1F32
            | Self::NeonSt1U8
            | Self::NeonSt1U32
            | Self::NeonSt1F32
            | Self::NeonStnpU32
            | Self::NeonLd4U8
            | Self::NeonSt4U8
            | Self::NeonDupU8
            | Self::NeonDupU16
            | Self::NeonDupU32
            | Self::NeonDupF32
            | Self::NeonConstF32x4
            | Self::NeonLaneF32
            | Self::NeonLaneU32
            | Self::NeonAddU32
            | Self::NeonSubU32
            | Self::NeonMulU32
            | Self::NeonAndU32
            | Self::NeonOrU32
            | Self::NeonXorU32
            | Self::NeonShrU32Imm
            | Self::NeonShlU32Imm
            | Self::NeonCmeqU8
            | Self::NeonTblU8
            | Self::NeonUmlalLoU8
            | Self::NeonUmlalHiU8
            | Self::NeonShrnLoU16
            | Self::NeonShrnHiU16
            | Self::NeonFaddF32
            | Self::NeonFsubF32
            | Self::NeonFmulF32
            | Self::NeonFdivF32
            | Self::NeonFabsF32
            | Self::NeonFsqrtF32
            | Self::NeonFmaxnmF32
            | Self::NeonFminnmF32
            | Self::NeonFmlaF32
            | Self::NeonFcvtzsI32
            | Self::NeonFcvtzuU32
            | Self::NeonScvtfF32 => matches!(target, AsmTarget::Arm64),

            Self::X86LdrU8
            | Self::X86LdrU32
            | Self::X86LdrF32
            | Self::X86LdrU64
            | Self::X86StrU8
            | Self::X86StrU32
            | Self::X86StrF32
            | Self::X86StrU64
            | Self::X86Sfence
            | Self::SseMovdquLoadU8
            | Self::SseMovdquLoadU32
            | Self::SseMovdquLoadF32
            | Self::SseMovdquStoreU8
            | Self::SseMovdquStoreU32
            | Self::SseMovdquStoreF32
            | Self::SseMovntdqStoreU32
            | Self::SseSet1U8
            | Self::SseSet1U32
            | Self::SseSet1F32
            | Self::SsePaddd
            | Self::SsePsubd
            | Self::SsePmulld
            | Self::SsePand
            | Self::SsePor
            | Self::SsePxor
            | Self::SsePsrldImm
            | Self::SsePslldImm
            | Self::SsePcmpeqb
            | Self::SsePmovmskb
            | Self::SsePshufb
            | Self::SseAddps
            | Self::SseSubps
            | Self::SseMulps
            | Self::SseMinps
            | Self::SseMaxps
            | Self::SseSqrtps
            | Self::SseCvttps2dq => matches!(target, AsmTarget::X64 | AsmTarget::Avx2),

            Self::Avx2VmovdquLoadU8
            | Self::Avx2VmovdquLoadU32
            | Self::Avx2VmovdquLoadF32
            | Self::Avx2VmovdquStoreU8
            | Self::Avx2VmovdquStoreU32
            | Self::Avx2VmovdquStoreF32
            | Self::Avx2VmovntdqStoreU32
            | Self::Avx2Vpbroadcastb
            | Self::Avx2Vpbroadcastd
            | Self::Avx2Vbroadcastss
            | Self::Avx2Vpaddd
            | Self::Avx2Vpsubd
            | Self::Avx2Vpmulld
            | Self::Avx2Vpand
            | Self::Avx2Vpor
            | Self::Avx2Vpxor
            | Self::Avx2VpsrldImm
            | Self::Avx2VpslldImm
            | Self::Avx2Vpcmpeqb
            | Self::Avx2Vpmovmskb
            | Self::Avx2Vaddps
            | Self::Avx2Vsubps
            | Self::Avx2Vmulps
            | Self::Avx2Vminps
            | Self::Avx2Vmaxps
            | Self::Avx2Vsqrtps
            | Self::Avx2Vfmadd231ps
            | Self::Avx2Vcvttps2dq => matches!(target, AsmTarget::Avx2),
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
}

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
    let mut env: FxHashMap<LocalId, CursorState> = FxHashMap::default();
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
            ExprKind::Unary(crate::ast::UnOp::Neg, inner) => {
                self.const_int(inner).map(|n| -n)
            }
            _ => None,
        }
    }

    fn cursor_local(&self, eid: ExprId) -> Option<LocalId> {
        self.typed.expr_locals.get(eid.0 as usize).copied().flatten()
    }

    /// Extracts `(cursor_local, min_n)` from guard expressions like
    /// `cur.remaining >= N`, `cur.remaining > N`, or `N <= cur.remaining`.
    fn extract_cursor_guards(&self, cond: ExprId, out: &mut Vec<(LocalId, u64)>) {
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
                        out.push((cid, min_n as u64));
                    }
                }
            }
            ExprKind::Binary(op @ (BinOp::Le | BinOp::Lt), lhs, rhs) => {
                if let Some(cid) = self.is_cursor_remaining(rhs)
                    && let Some(n) = self.const_int(lhs)
                {
                    let min_n = if op == BinOp::Lt { n + 1 } else { n };
                    if min_n > 0 {
                        out.push((cid, min_n as u64));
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

    fn verify_stmts(&mut self, stmts: IdRange, env: &mut FxHashMap<LocalId, CursorState>) {
        let sids = &self.ast.stmt_ids[stmts.as_usize()];
        for &sid in sids {
            self.verify_stmt(sid, env);
        }
    }

    fn verify_stmt(&mut self, sid: StmtId, env: &mut FxHashMap<LocalId, CursorState>) {
        let st = self.ast.stmt(sid);
        match st.kind {
            StmtKind::VarDecl { init, .. } => {
                self.verify_expr(init, env);
            }
            StmtKind::Assign { target, value, .. } => {
                self.verify_expr(target, env);
                self.verify_expr(value, env);
            }
            StmtKind::MultiAssign { values, .. } => {
                let eids = &self.ast.expr_ids[values.as_usize()];
                for &eid in eids {
                    self.verify_expr(eid, env);
                }
            }
            StmtKind::Expr(e) | StmtKind::Defer(e) => {
                self.verify_expr(e, env);
            }
            StmtKind::Return(vals) => {
                let eids = &self.ast.expr_ids[vals.as_usize()];
                for &eid in eids {
                    self.verify_expr(eid, env);
                }
            }
            StmtKind::LoopCond { cond, body } => {
                self.verify_expr(cond, env);
                let mut guards = Vec::new();
                self.extract_cursor_guards(cond, &mut guards);
                let mut body_env = env.clone();
                for &(cid, min_n) in &guards {
                    if let Some(cs) = body_env.get_mut(&cid) {
                        cs.min_remaining = min_n;
                        cs.advanced = false;
                    }
                }
                self.verify_stmts(body, &mut body_env);
                // Require strict forward progress on guarded cursors so loops cannot spin forever.
                for &(cid, _) in &guards {
                    if let Some(cs) = body_env.get(&cid)
                        && !cs.advanced
                    {
                        let cname = self
                            .interner
                            .resolve_sym(self.typed.locals[cid.0 as usize].name);
                        self.diags.error(
                            st.span,
                            "asm.safety",
                            format!(
                                "cursor `{cname}` guards this loop but is never advanced with `{cname}.advance(N)` inside the loop body"
                            ),
                        );
                    }
                }
                // After loop exits, reset guarded cursors to 0 (conservative).
                for &(cid, _) in &guards {
                    if let Some(cs) = env.get_mut(&cid) {
                        cs.min_remaining = 0;
                    }
                }
            }
            StmtKind::LoopFor { iter, body, .. } => {
                self.verify_expr(iter, env);
                let mut body_env = env.clone();
                self.verify_stmts(body, &mut body_env);
                for (cid, cs) in env.iter_mut() {
                    cs.min_remaining = body_env
                        .get(cid)
                        .map_or(0, |s| s.min_remaining.min(cs.min_remaining));
                }
            }
            StmtKind::LoopInfinite { body } | StmtKind::Unsafe { body } => {
                let mut body_env = env.clone();
                self.verify_stmts(body, &mut body_env);
            }
            StmtKind::Break | StmtKind::Continue => {}
            _ => {}
        }
    }

    fn verify_expr(&mut self, eid: ExprId, env: &mut FxHashMap<LocalId, CursorState>) {
        let e = self.ast.expr(eid);
        match e.kind {
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                ..
            } => {
                self.verify_expr(cond, env);
                let mut guards = Vec::new();
                self.extract_cursor_guards(cond, &mut guards);
                let mut then_env = env.clone();
                for &(cid, min_n) in &guards {
                    if let Some(cs) = then_env.get_mut(&cid) {
                        cs.min_remaining = cs.min_remaining.max(min_n);
                    }
                }
                self.verify_stmts(then_stmts, &mut then_env);

                let mut else_env = env.clone();
                if else_stmts.len > 0 {
                    self.verify_stmts(else_stmts, &mut else_env);
                }
                // Conservative join after `if`: minimum guaranteed remaining across branches.
                for (cid, cs) in env.iter_mut() {
                    let t_rem = then_env.get(cid).map_or(0, |s| s.min_remaining);
                    let e_rem = else_env.get(cid).map_or(0, |s| s.min_remaining);
                    cs.min_remaining = t_rem.min(e_rem);
                    cs.advanced |= then_env.get(cid).is_some_and(|s| s.advanced)
                        && else_env.get(cid).is_some_and(|s| s.advanced);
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
                        if let Some(cs) = env.get_mut(&cid) {
                            if k > cs.min_remaining {
                                self.diags.error(
                                    e.span,
                                    "asm.safety",
                                    format!(
                                        "cannot prove `.advance({k})` is in bounds; cursor is only guaranteed >= {} elements here",
                                        cs.min_remaining
                                    ),
                                );
                            } else {
                                cs.min_remaining -= k;
                                cs.advanced = true;
                            }
                        }
                    }
                    ResolvedCall::AsmIntrinsic(op) => {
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
                            if off < 0 {
                                self.diags.error(
                                    e.span,
                                    "asm.safety",
                                    format!("negative byte offset `{off}` is not allowed"),
                                );
                                return;
                            }
                            if let Some(&cs) = env.get(&cid) {
                                if is_store && !cs.is_mut {
                                    self.diags.error(
                                        e.span,
                                        "asm.safety",
                                        "cannot store through an immutable cursor",
                                    );
                                    return;
                                }
                                let avail_bytes = cs.min_remaining.saturating_mul(cs.elem_bytes as u64);
                                let req_bytes = (off as u64).saturating_add(access_bytes as u64);
                                if req_bytes > avail_bytes {
                                    self.diags.error(
                                        e.span,
                                        "asm.safety",
                                        format!(
                                            "cannot prove {access_bytes}-byte memory access at byte offset {off} is in bounds; cursor is only guaranteed >= {avail_bytes} bytes here (guard with `loop cur.remaining >= N:`)"
                                        ),
                                    );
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
            ExprKind::Unary(_, inner) | ExprKind::Cast(inner, _, _) | ExprKind::Field(inner, _) => {
                self.verify_expr(inner, env);
            }
            ExprKind::Index(a, b) => {
                self.verify_expr(a, env);
                self.verify_expr(b, env);
            }
            ExprKind::Tuple(elems) | ExprKind::ArrayLit(elems) => {
                let eids = &self.ast.expr_ids[elems.as_usize()];
                for &id in eids {
                    self.verify_expr(id, env);
                }
            }
            _ => {}
        }
    }
}
