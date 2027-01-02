//! Single flat typed SSA IR (`IrFunc`), IR Builder, Printer,
//! Firewall #1 (`verify_ir`), and Firewall #3 (`interp_ir` reference oracle).
//!
//! Design goals:
//! - One contiguous `Vec<Inst>` per function (blocks are `(inst_start, inst_len)` ranges:
//!   zero per-block heap allocations).
//! - Basic-block parameters instead of phi nodes.
//! - Direct support for 128-bit vector types (`V128`) for Phase 4 `@simd` and `sys`.

use crate::link::OriginTag;
use crate::span::Span;
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValueId(pub u32);

impl ValueId {
    pub const NONE: Self = Self(u32::MAX);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DataId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum V128Lane {
    I8x16,
    I16x8,
    I32x4,
    I64x2,
    F32x4,
    F64x2,
}

impl V128Lane {
    #[inline]
    pub const fn lanes(self) -> usize {
        match self {
            Self::I8x16 => 16,
            Self::I16x8 => 8,
            Self::I32x4 | Self::F32x4 => 4,
            Self::I64x2 | Self::F64x2 => 2,
        }
    }

    #[inline]
    pub const fn elem_bytes(self) -> usize {
        16 / self.lanes()
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32x4 | Self::F64x2)
    }

    #[inline]
    pub const fn int_mask_lane(self) -> Self {
        match self {
            Self::I8x16 => Self::I8x16,
            Self::I16x8 => Self::I16x8,
            Self::I32x4 | Self::F32x4 => Self::I32x4,
            Self::I64x2 | Self::F64x2 => Self::I64x2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum V256Lane {
    I8x32,
    I16x16,
    I32x8,
    I64x4,
    F32x8,
    F64x4,
}

impl V256Lane {
    #[inline]
    pub const fn lanes(self) -> usize {
        match self {
            Self::I8x32 => 32,
            Self::I16x16 => 16,
            Self::I32x8 | Self::F32x8 => 8,
            Self::I64x4 | Self::F64x4 => 4,
        }
    }

    #[inline]
    pub const fn elem_bytes(self) -> usize {
        32 / self.lanes()
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32x8 | Self::F64x4)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VReduceOp {
    Sum,
    Prod,
    Min,
    Max,
    BitOr,
    BitAnd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum IrType {
    #[default]
    Void,
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    Ptr,
    V128(V128Lane),
    V256(V256Lane),
}

impl IrType {
    #[inline]
    pub const fn is_int(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::Ptr
        )
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    #[inline]
    pub const fn is_64(self) -> bool {
        matches!(self, Self::I64 | Self::F64 | Self::Ptr)
    }

    #[inline]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::Void => 0,
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 | Self::Ptr => 8,
            Self::V128(_) => 16,
            Self::V256(_) => 32,
        }
    }

    #[inline(always)]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Void => 0,
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 3,
            Self::I64 => 4,
            Self::F32 => 5,
            Self::F64 => 6,
            Self::Ptr => 7,
            Self::V128(V128Lane::I8x16) => 8,
            Self::V128(V128Lane::I16x8) => 9,
            Self::V128(V128Lane::I32x4) => 10,
            Self::V128(V128Lane::I64x2) => 11,
            Self::V128(V128Lane::F32x4) => 12,
            Self::V128(V128Lane::F64x2) => 13,
            Self::V256(V256Lane::I8x32) => 14,
            Self::V256(V256Lane::I16x16) => 15,
            Self::V256(V256Lane::I32x8) => 16,
            Self::V256(V256Lane::I64x4) => 17,
            Self::V256(V256Lane::F32x8) => 18,
            Self::V256(V256Lane::F64x4) => 19,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ICmpCond {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl ICmpCond {
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Slt => Self::Sge,
            Self::Sle => Self::Sgt,
            Self::Sgt => Self::Sle,
            Self::Sge => Self::Slt,
            Self::Ult => Self::Uge,
            Self::Ule => Self::Ugt,
            Self::Ugt => Self::Ule,
            Self::Uge => Self::Ult,
        }
    }

    #[inline(always)]
    pub const fn swap(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
            Self::Slt => Self::Sgt,
            Self::Sle => Self::Sge,
            Self::Sgt => Self::Slt,
            Self::Sge => Self::Sle,
            Self::Ult => Self::Ugt,
            Self::Ule => Self::Uge,
            Self::Ugt => Self::Ult,
            Self::Uge => Self::Ule,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FCmpCond {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ArgRange {
    pub start: u32,
    pub len: u16,
}

impl ArgRange {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub fn as_usize(self) -> std::ops::Range<usize> {
        self.start as usize..(self.start as usize + self.len as usize)
    }
}

/// Atomic read-modify-write operation kind for `Op::AtomicRmw`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AtomicRmwKind {
    Swap = 0,
    Add = 1,
    Sub = 2,
    Or = 3,
    And = 4,
    Xor = 5,
}

/// Bit 31 of `Op::TrapBounds::loc_id`: `0` = trap if `idx >= len` (`Ult`), `1` = trap if `idx > len` (`Ule`).
pub const TRAP_BOUNDS_ULE: u32 = 1 << 31;

/// Per-trap source location and optional contract message for `Op::TrapBounds`.
#[derive(Clone, Copy, Debug)]
pub struct TrapLoc {
    pub file_did: DataId,
    pub packed_line_col: u32,
    /// `DataId(u32::MAX)` for standard bounds traps; otherwise null-terminated contract detail C string in rodata.
    pub contract_did: DataId,
}

/// Kind tags for compile-time `Op::Assume { a, b, kind }` fact seeds.
pub const ASSUME_ULE: u8 = 0;
pub const ASSUME_ULT: u8 = 1;
pub const ASSUME_SLE: u8 = 2;
pub const ASSUME_SLT: u8 = 3;
pub const ASSUME_EQ: u8 = 4;
pub const ASSUME_NE: u8 = 5;
pub const ASSUME_ZMASK: u8 = 6;

pub const IR_FLAG_HAS_DATA: u8 = 1 << 0;
pub const IR_FLAG_HAS_SLOTS: u8 = 1 << 1;
pub const IR_FLAG_HAS_CALL_INDIRECT: u8 = 1 << 2;
pub const IR_FLAG_HAS_ALIGN_QUERY: u8 = 1 << 3;
pub const IR_FLAG_HAS_CALLS: u8 = 1 << 4;
pub const IR_FLAG_HAS_FN_ADDR: u8 = 1 << 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Nop,
    ConstInt(i64),
    ConstFloat(u64), // f64/f32 bits
    Copy(ValueId),

    // Integer ALU
    Add(ValueId, ValueId),
    Sub(ValueId, ValueId),
    Mul(ValueId, ValueId),
    SAddTrap(ValueId, ValueId),
    UAddTrap(ValueId, ValueId),
    SSubTrap(ValueId, ValueId),
    USubTrap(ValueId, ValueId),
    SMulTrap(ValueId, ValueId),
    UMulTrap(ValueId, ValueId),
    SDiv(ValueId, ValueId),
    UDiv(ValueId, ValueId),
    SRem(ValueId, ValueId),
    URem(ValueId, ValueId),
    And(ValueId, ValueId),
    Or(ValueId, ValueId),
    Xor(ValueId, ValueId),
    Shl(ValueId, ValueId),
    LShr(ValueId, ValueId),
    AShr(ValueId, ValueId),
    Neg(ValueId),
    Not(ValueId),
    /// Count trailing zero bits (`I32` or `I64` operand -> `I32` result; returns 32/64 for 0).
    Ctz(ValueId),
    /// Count leading zero bits (`I32` or `I64` operand -> `I32` result; returns 32/64 for 0).
    Clz(ValueId),
    /// Count set bits (`I32` or `I64` operand -> `I32` result).
    Popcnt(ValueId),

    // Float ALU
    FAdd(ValueId, ValueId),
    FSub(ValueId, ValueId),
    FMul(ValueId, ValueId),
    FDiv(ValueId, ValueId),
    FNeg(ValueId),
    /// Scalar absolute value (`F32` / `F64`).
    FAbs(ValueId),
    /// Scalar float min/max (`F32` / `F64`, NaN-ignoring `fminnm`/`fmaxnm` on AArch64).
    FMin(ValueId, ValueId),
    FMax(ValueId, ValueId),
    /// Scalar square root (`F32` / `F64`).
    FSqrt(ValueId),
    FFloor(ValueId),
    FCeil(ValueId),
    FRound(ValueId),
    FTrunc(ValueId),
    /// Scalar fused multiply-add: `a * b + c` (`F32` / `F64`).
    FFma(ValueId, ValueId, ValueId),

    // Comparisons (produce I8 0/1)
    ICmp(ICmpCond, ValueId, ValueId),
    FCmp(FCmpCond, ValueId, ValueId),
    /// Branchless scalar select: `if cond != 0 { a } else { b }` (integer/ptr types).
    Select {
        cond: ValueId,
        a: ValueId,
        b: ValueId,
    },

    // Conversions
    SExt(ValueId),
    ZExt(ValueId),
    Trunc(ValueId),
    IntToFloat {
        src: ValueId,
        signed: bool,
    },
    FloatToInt {
        src: ValueId,
        signed: bool,
    },
    FloatCast(ValueId),
    /// Bit-preserving reinterpret between equal-width scalar or vector IR types.
    BitCast(ValueId),

    // Memory & Static Data
    SlotAddr(SlotId),
    DataAddr(DataId),
    /// Loads a zero-overhead Objective-C `SEL` pointer from `__DATA,__objc_selrefs`
    /// (AOT Mach-O) or a link-time-resolved slot (JIT). `DataId` holds the NUL-terminated selector name.
    ObjcSelRef(DataId),
    /// Loads a zero-overhead Objective-C foreign `Class` pointer from `__DATA,__objc_classrefs`
    /// (AOT Mach-O) or a link-time-resolved slot (JIT). `DataId` holds the NUL-terminated class name.
    ObjcClassRef(DataId),
    /// Loads the address of an external C global data symbol from GOT (AOT) or a link-time slot (JIT).
    ExternDataAddr(DataId),
    /// Loads the code address of compiled function `fn_id` (PIC PC-relative in JIT & AOT).
    FnAddr(u32),
    Load {
        ptr: ValueId,
        offset: i32,
    },
    /// Structural container metadata load (`slice.ptr`, `slice.len`, `vec.ptr`, `vec.len`,
    /// `table.count`, `table.col_ptr`). Disjoint from element data buffers; clobbered only
    /// by calls, bulk memory ops, or writes to the same header base/slot.
    LoadMeta {
        ptr: ValueId,
        offset: i32,
    },
    Store {
        ptr: ValueId,
        offset: i32,
        val: ValueId,
    },
    Memcpy {
        dst: ValueId,
        src: ValueId,
        size: u32,
    },
    MemZero {
        dst: ValueId,
        size: u32,
    },

    // 128-bit SIMD Vector Ops (`@simd` & `sys` kernels)
    /// Loads 16 bytes from `[ptr + offset]` into a `V128` register.
    VLoad {
        ptr: ValueId,
        offset: i32,
    },
    /// Stores 16 bytes from a `V128` register to `[ptr + offset]`.
    VStore {
        ptr: ValueId,
        offset: i32,
        val: ValueId,
    },
    /// Non-temporal streaming store of 16 bytes from a `V128` register to `[ptr + offset]`
    /// (`movntdq` on x86-64 when 16B-aligned, `stnp` on AArch64).
    /// When `aligned` is true, x86-64 emits a branchless `movntdq` directly.
    VStreamStore {
        ptr: ValueId,
        offset: i32,
        val: ValueId,
        aligned: bool,
    },
    /// Store fence for non-temporal streaming stores (`sfence` on x86-64, no-op on AArch64).
    StoreFence,
    /// Spin-loop CPU relax hint (`yield` on AArch64, `pause` on x86-64).
    CpuRelax,
    /// Inline atomic memory fence (`dmb ishld`/`dmb ish` on AArch64, `mfence` for SeqCst on x86-64).
    AtomicFence(u8),
    /// Inline atomic load (`ldrb`/`ldr`/`ldarb`/`ldar` on AArch64, `mov` on x86-64). Width from `inst.ty`.
    AtomicLoad {
        ptr: ValueId,
        ord: u8,
    },
    /// Inline atomic store (`strb`/`str`/`stlrb`/`stlr` on AArch64, `mov` [+ `mfence`] on x86-64).
    AtomicStore {
        ptr: ValueId,
        val: ValueId,
        width: u8,
        ord: u8,
    },
    /// Inline atomic RMW (`ldadd`/`ldset`/`ldclr`/`swp` on AArch64 LSE; `xchg`/`lock xadd`/`lock or`/`lock and`/CAS on x86-64).
    /// Width from `inst.ty` (`I8`/`I32`/`I64`). When `inst.dst == ValueId::NONE`, return value is discarded.
    AtomicRmw {
        kind: AtomicRmwKind,
        ptr: ValueId,
        val: ValueId,
        ord: u8,
    },
    /// Inline atomic compare-and-exchange (`lock cmpxchg` on x86-64, `ldaxr`/`stlxr` on AArch64).
    /// Produces `I8` (`1` if exchanged, `0` otherwise).
    AtomicCas {
        ptr: ValueId,
        expected: ValueId,
        desired: ValueId,
        width: u8,
        ord: u8,
    },
    /// Inline relaxed 64-bit atomic load from `[ptr + offset]` (`mov` / `ldr`).
    LoadRelaxed64 {
        ptr: ValueId,
        offset: i32,
    },
    /// Volatile load from `[ptr + offset]` (never eliminated, CSE'd, or reordered).
    VolatileLoad {
        ptr: ValueId,
        offset: i32,
    },
    /// Volatile store to `[ptr + offset]` (never eliminated or reordered).
    VolatileStore {
        ptr: ValueId,
        offset: i32,
        val: ValueId,
    },
    /// Inline relaxed 64-bit atomic store to `[ptr + offset]` (`mov` / `str`).
    StoreRelaxed64 {
        ptr: ValueId,
        offset: i32,
        val: ValueId,
    },
    /// Inline release 64-bit atomic store to `[ptr + offset]` (`mov` / `stlr`).
    StoreRelease64 {
        ptr: ValueId,
        offset: i32,
        val: ValueId,
    },
    /// Inline relaxed 64-bit atomic bitwise-OR into `[ptr + offset]` (`lock or` / `stset`).
    AtomicOrRelaxed64 {
        ptr: ValueId,
        offset: i32,
        val: ValueId,
    },
    /// Extracts the sign bit (MSB) of each lane of a `V128` register into a `u32` bitmask.
    VMoveMask(ValueId),
    /// 16-byte parallel lookup (`pshufb` / `tbl`): lane `i` = `idx[i] < 16 ? lut[idx[i]] : 0`.
    /// When `bounded` is true, `idx` is statically guaranteed `< 16` so x86-64 emits raw `pshufb`.
    VPermuteU8 {
        lut: ValueId,
        idx: ValueId,
        bounded: bool,
    },
    /// Broadcasts a scalar `f32`/`i32` into all 4 lanes of a `V128`.
    VSplat(ValueId),
    VAdd(ValueId, ValueId),
    VSub(ValueId, ValueId),
    VMul(ValueId, ValueId),
    VDiv(ValueId, ValueId),
    /// Unsigned saturating vector add (`UQADD` on NEON, `PADDUSB`/`PADDUSW` on SSE2).
    VUAddSat(ValueId, ValueId),
    /// Signed saturating vector add (`SQADD` on NEON, `PADDSB`/`PADDSW` on SSE2).
    VSAddSat(ValueId, ValueId),
    /// Unsigned saturating vector sub (`UQSUB` on NEON, `PSUBUSB`/`PSUBUSW` on SSE2).
    VUSubSat(ValueId, ValueId),
    /// Signed saturating vector sub (`SQSUB` on NEON, `PSUBSB`/`PSUBSW` on SSE2).
    VSSubSat(ValueId, ValueId),
    /// Lane-wise select: `(mask & a) | (~mask & b)` (`where` lane masking in `sys`).
    VSelect {
        mask: ValueId,
        a: ValueId,
        b: ValueId,
    },
    /// Lane-wise compare producing a `V128` lane mask.
    VCmp(ICmpCond, ValueId, ValueId),
    /// Lane-wise unary negation.
    VNeg(ValueId),
    /// 128-bit bitwise AND / OR / XOR / NOT.
    VAnd(ValueId, ValueId),
    VOr(ValueId, ValueId),
    VXor(ValueId, ValueId),
    VNot(ValueId),
    /// Lane-wise integer shifts (`I8x16`, `I16x8`, `I32x4`, `I64x2`).
    VShl(ValueId, ValueId),
    VLShr(ValueId, ValueId),
    VAShr(ValueId, ValueId),
    /// Lane-wise immediate integer shifts (`I16x8`, `I32x4`, `I64x2`) folded from `VSplat(ConstInt)`.
    VShlImm(ValueId, u8),
    VLShrImm(ValueId, u8),
    VAShrImm(ValueId, u8),
    /// Lane-wise fused multiply-add `a * b + c` (`F32x4`, `F64x2`).
    VFma(ValueId, ValueId, ValueId),
    /// Lane-wise square root (`F32x4`, `F64x2`).
    VSqrt(ValueId),
    /// Lane-wise absolute value (`F32x4`, `F64x2`, and signed integer lanes).
    VAbs(ValueId),
    /// Lane-wise min / max (`unsigned` applies to integer lanes).
    VMin(ValueId, ValueId, bool),
    VMax(ValueId, ValueId, bool),
    /// `[base + 0, base + 1, ..., base + lanes - 1]` for tail masking and index expressions.
    VStep(ValueId),
    /// Partial load of `lanes * src_bytes` bytes with zero/sign extension to `inst.ty`.
    VLoadExtend {
        ptr: ValueId,
        offset: i32,
        src_bytes: u8,
        signed: bool,
    },
    /// Narrow each lane of `val` to `dst_bytes` and store `lanes * dst_bytes` bytes.
    VTruncStore {
        ptr: ValueId,
        offset: i32,
        val: ValueId,
        dst_bytes: u8,
    },
    /// Lane-wise numeric conversion preserving lane count (`I32x4 <-> F32x4`, `I64x2 <-> F64x2`).
    VCast {
        val: ValueId,
        signed: bool,
    },
    /// Deterministic tree reduction across all lanes of `val`.
    VReduce {
        op: VReduceOp,
        val: ValueId,
        unsigned: bool,
    },

    /// Extracts a single scalar lane `lane` from a `V128` vector in-register (`DUP`/`UMOV` on ARM64).
    VExtractLane {
        vec: ValueId,
        lane: u8,
    },
    /// Inserts scalar `val` into lane `lane` of `vec` in-register (`INS` on ARM64).
    VInsertLane {
        vec: ValueId,
        val: ValueId,
        lane: u8,
    },
    /// Generic target-specific assembly intrinsic (`args` stored in `func.args[args_start..args_start+argc]`).
    AsmOp {
        op: crate::asm_verify::AsmIntrinsic,
        args_start: u32,
        argc: u8,
        imm: u8,
    },
    /// `ld2`/`ld3`/`ld4` (or `ldnp` pair when `non_temporal` is true): returns channel/reg 0 (`vT`).
    Arm64LdN {
        ptr: ValueId,
        offset: i32,
        count: u8,
        non_temporal: bool,
    },
    /// Extracts channel `lane` (`1..count`) from a preceding `Arm64LdN` (`vT + lane`, zero instructions).
    Arm64LdNLane {
        ld: ValueId,
        lane: u8,
    },
    /// `st2`/`st3`/`st4 {vT.<T>..vT+count-1.<T>}, [ptr + offset]`: interleaving store of `count` vectors.
    /// The vectors are stored consecutively at `func.args[vals_start..vals_start+count]`.
    Arm64StN {
        ptr: ValueId,
        offset: i32,
        vals_start: u32,
        count: u8,
    },

    // Calls, Multi-Return Reads & Traps
    Call {
        target_fn: u32,
        args: ArgRange,
        call_conv: CallConv,
    },
    CallIndirect {
        callee: ValueId,
        args: ArgRange,
        call_conv: CallConv,
    },
    CallRuntime {
        func: crate::runtime::RuntimeFn,
        args: ArgRange,
    },
    /// Reads secondary return register `idx` (1..4) immediately after `Op::Call`.
    CallRet(u8),
    /// Inline bounds check: traps with exact `file:line:col` + `idx` + `len` if out of bounds.
    /// `loc_id & !TRAP_BOUNDS_ULE` indexes `func.trap_locs`; bit 31 selects `idx > len` vs `idx >= len`.
    TrapBounds {
        idx: ValueId,
        len: ValueId,
        loc_id: u32,
    },
    /// Compile-time fact seed consumed by `opt.rs` into `ValFact` and deleted (`Op::Nop`).
    Assume {
        a: ValueId,
        b: ValueId,
        kind: u8,
    },
    /// Lexical end-of-scope lifetime marker for a stack slot (zero machine code emitted).
    SlotDead(SlotId),
    Trap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst {
    pub dst: ValueId,
    pub ty: IrType,
    pub op: Op,
}

impl Inst {
    #[inline(always)]
    pub const fn is_nop(self) -> bool {
        matches!(self.op, Op::Nop)
    }

    #[inline(always)]
    pub fn has_side_effects(self) -> bool {
        match self.op {
            Op::Store { .. }
            | Op::Memcpy { .. }
            | Op::MemZero { .. }
            | Op::VStore { .. }
            | Op::VStreamStore { .. }
            | Op::VTruncStore { .. }
            | Op::StoreFence
            | Op::CpuRelax
            | Op::AtomicFence(_)
            | Op::AtomicLoad { .. }
            | Op::AtomicStore { .. }
            | Op::AtomicRmw { .. }
            | Op::AtomicCas { .. }
            | Op::LoadRelaxed64 { .. }
            | Op::VolatileLoad { .. }
            | Op::VolatileStore { .. }
            | Op::StoreRelaxed64 { .. }
            | Op::StoreRelease64 { .. }
            | Op::AtomicOrRelaxed64 { .. }
            | Op::Arm64StN { .. }
            | Op::Call { .. }
            | Op::CallIndirect { .. }
            | Op::CallRuntime { .. }
            | Op::CallRet(_)
            | Op::TrapBounds { .. }
            | Op::Assume { .. }
            | Op::SlotDead(_)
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
            | Op::URem(..) => true,
            Op::AsmOp { op, .. } => !op.is_pure(),
            _ => false,
        }
    }

    #[inline(always)]
    pub fn clobbers_mem(self) -> bool {
        match self.op {
            Op::Store { .. }
            | Op::Memcpy { .. }
            | Op::MemZero { .. }
            | Op::VStore { .. }
            | Op::VStreamStore { .. }
            | Op::VTruncStore { .. }
            | Op::StoreFence
            | Op::AtomicFence(_)
            | Op::AtomicLoad { .. }
            | Op::AtomicStore { .. }
            | Op::AtomicRmw { .. }
            | Op::AtomicCas { .. }
            | Op::VolatileLoad { .. }
            | Op::VolatileStore { .. }
            | Op::StoreRelaxed64 { .. }
            | Op::StoreRelease64 { .. }
            | Op::AtomicOrRelaxed64 { .. }
            | Op::Arm64StN { .. }
            | Op::Call { .. }
            | Op::CallIndirect { .. }
            | Op::CallRuntime { .. } => true,
            Op::AsmOp { op, .. } => !op.is_pure(),
            _ => false,
        }
    }

    #[inline]
    pub fn rewrite_uses_id(&mut self, repl: &[ValueId], args_pool: &mut [ValueId]) {
        match &mut self.op {
            Op::Nop
            | Op::ConstInt(_)
            | Op::ConstFloat(_)
            | Op::SlotAddr(_)
            | Op::SlotDead(_)
            | Op::DataAddr(_)
            | Op::ObjcSelRef(_)
            | Op::ObjcClassRef(_)
            | Op::ExternDataAddr(_)
            | Op::FnAddr(_)
            | Op::StoreFence
            | Op::CpuRelax
            | Op::AtomicFence(_)
            | Op::CallRet(_)
            | Op::Trap => {}
            Op::Copy(a)
            | Op::Neg(a)
            | Op::Not(a)
            | Op::Ctz(a)
            | Op::Clz(a)
            | Op::Popcnt(a)
            | Op::FNeg(a)
            | Op::FAbs(a)
            | Op::FSqrt(a)
            | Op::FFloor(a)
            | Op::FCeil(a)
            | Op::FRound(a)
            | Op::FTrunc(a)
            | Op::SExt(a)
            | Op::ZExt(a)
            | Op::Trunc(a)
            | Op::FloatCast(a)
            | Op::BitCast(a)
            | Op::IntToFloat { src: a, .. }
            | Op::FloatToInt { src: a, .. }
            | Op::Load { ptr: a, .. }
            | Op::LoadMeta { ptr: a, .. }
            | Op::VLoad { ptr: a, .. }
            | Op::VLoadExtend { ptr: a, .. }
            | Op::LoadRelaxed64 { ptr: a, .. }
            | Op::VolatileLoad { ptr: a, .. }
            | Op::AtomicLoad { ptr: a, .. }
            | Op::MemZero { dst: a, .. }
            | Op::VMoveMask(a)
            | Op::VSplat(a)
            | Op::VNeg(a)
            | Op::VNot(a)
            | Op::VShlImm(a, _)
            | Op::VLShrImm(a, _)
            | Op::VAShrImm(a, _)
            | Op::VSqrt(a)
            | Op::VAbs(a)
            | Op::VStep(a)
            | Op::VCast { val: a, .. }
            | Op::VReduce { val: a, .. }
            | Op::VExtractLane { vec: a, .. }
            | Op::Arm64LdN { ptr: a, .. }
            | Op::Arm64LdNLane { ld: a, .. } => {
                *a = repl[a.0 as usize];
            }
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::SAddTrap(a, b)
            | Op::UAddTrap(a, b)
            | Op::SSubTrap(a, b)
            | Op::USubTrap(a, b)
            | Op::SMulTrap(a, b)
            | Op::UMulTrap(a, b)
            | Op::SDiv(a, b)
            | Op::UDiv(a, b)
            | Op::SRem(a, b)
            | Op::URem(a, b)
            | Op::And(a, b)
            | Op::Or(a, b)
            | Op::Xor(a, b)
            | Op::Shl(a, b)
            | Op::LShr(a, b)
            | Op::AShr(a, b)
            | Op::FAdd(a, b)
            | Op::FSub(a, b)
            | Op::FMul(a, b)
            | Op::FDiv(a, b)
            | Op::FMin(a, b)
            | Op::FMax(a, b)
            | Op::ICmp(_, a, b)
            | Op::FCmp(_, a, b)
            | Op::Store { ptr: a, val: b, .. }
            | Op::VStore { ptr: a, val: b, .. }
            | Op::VStreamStore { ptr: a, val: b, .. }
            | Op::VTruncStore { ptr: a, val: b, .. }
            | Op::VolatileStore { ptr: a, val: b, .. }
            | Op::StoreRelaxed64 { ptr: a, val: b, .. }
            | Op::StoreRelease64 { ptr: a, val: b, .. }
            | Op::AtomicOrRelaxed64 { ptr: a, val: b, .. }
            | Op::AtomicStore { ptr: a, val: b, .. }
            | Op::AtomicRmw { ptr: a, val: b, .. }
            | Op::Memcpy { dst: a, src: b, .. }
            | Op::VPermuteU8 { lut: a, idx: b, .. }
            | Op::VAdd(a, b)
            | Op::VSub(a, b)
            | Op::VMul(a, b)
            | Op::VDiv(a, b)
            | Op::VUAddSat(a, b)
            | Op::VSAddSat(a, b)
            | Op::VUSubSat(a, b)
            | Op::VSSubSat(a, b)
            | Op::VCmp(_, a, b)
            | Op::VAnd(a, b)
            | Op::VOr(a, b)
            | Op::VXor(a, b)
            | Op::VShl(a, b)
            | Op::VLShr(a, b)
            | Op::VAShr(a, b)
            | Op::VMin(a, b, _)
            | Op::VMax(a, b, _)
            | Op::VInsertLane { vec: a, val: b, .. }
            | Op::TrapBounds { idx: a, len: b, .. }
            | Op::Assume { a, b, .. } => {
                *a = repl[a.0 as usize];
                *b = repl[b.0 as usize];
            }
            Op::FFma(a, b, c)
            | Op::VFma(a, b, c)
            | Op::Select { cond: a, a: b, b: c }
            | Op::VSelect { mask: a, a: b, b: c }
            | Op::AtomicCas { ptr: a, expected: b, desired: c, .. } => {
                *a = repl[a.0 as usize];
                *b = repl[b.0 as usize];
                *c = repl[c.0 as usize];
            }
            Op::Call { args, .. } | Op::CallRuntime { args, .. } => {
                for v in &mut args_pool[args.as_usize()] {
                    *v = repl[v.0 as usize];
                }
            }
            Op::CallIndirect { callee, args, .. } => {
                *callee = repl[callee.0 as usize];
                for v in &mut args_pool[args.as_usize()] {
                    *v = repl[v.0 as usize];
                }
            }
            Op::AsmOp { args_start, argc, .. } => {
                let s = *args_start as usize;
                for v in &mut args_pool[s..s + (*argc as usize)] {
                    *v = repl[v.0 as usize];
                }
            }
            Op::Arm64StN { ptr, vals_start, count, .. } => {
                *ptr = repl[ptr.0 as usize];
                let s = *vals_start as usize;
                for v in &mut args_pool[s..s + (*count as usize)] {
                    *v = repl[v.0 as usize];
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CallConv {
    #[default]
    Default,
    ExternC,
    /// AAPCS64 C-ABI call/function whose first IR arg/param is the indirect result pointer passed in `X8`.
    ExternCSretX8,
    ExternWin64,
    ExternSysV,
    Interrupt,
    InterruptErrorCode,
    Naked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Term {
    None,
    Br {
        target: BlockId,
        args: ArgRange,
    },
    BrIf {
        cond: ValueId,
        then_bb: BlockId,
        then_args: ArgRange,
        else_bb: BlockId,
        else_args: ArgRange,
    },
    Ret(ArgRange),
    TailCall {
        target_fn: u32,
        args: ArgRange,
        call_conv: CallConv,
    },
    Unreachable,
}

#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub params_start: u32,
    pub params_len: u16,
    pub insts_start: u32,
    pub insts_len: u32,
    pub term: Term,
    pub is_cold: bool,
}

impl Block {
    #[inline]
    pub fn params_range(&self) -> std::ops::Range<usize> {
        self.params_start as usize..(self.params_start as usize + self.params_len as usize)
    }

    #[inline]
    pub fn insts_range(&self) -> std::ops::Range<usize> {
        self.insts_start as usize..(self.insts_start as usize + self.insts_len as usize)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StackSlot {
    pub size: u32,
    pub align: u32,
    /// Compiler-generated call-scoped temporary (e.g. `set ..Struct` props) that
    /// cannot escape across `CallConv::Default` calls.
    pub no_escape: bool,
}

/// Flat per-function SSA IR reusable inside `WorkerScratch`.
#[derive(Clone, Debug, Default)]
pub struct IrFunc {
    pub fn_id: u32,
    pub call_conv: CallConv,
    pub no_simd: bool,
    pub target_is_win64: bool,
    pub ret_types: Vec<IrType>,
    pub param_types: Vec<IrType>,
    pub value_types: Vec<IrType>,
    pub block_params: Vec<ValueId>,
    pub insts: Vec<Inst>,
    pub args: Vec<ValueId>,
    pub blocks: Vec<Block>,
    pub slots: Vec<StackSlot>,
    /// Per-trap source locations and optional contract messages for `Op::TrapBounds`.
    pub trap_locs: Vec<TrapLoc>,
    /// Bitflags (`IR_FLAG_*`) set during emission to skip unused analyses in O(1).
    pub ir_flags: u8,
    /// `val_def[v]` = instruction index defining `v` (`u32::MAX` for block params).
    pub val_def: Vec<u32>,
    pub record_meta: bool,
    pub cur_span: Span,
    pub cur_origin: OriginTag,
    pub inst_meta: Vec<(Span, OriginTag)>,
    pub val_name_spans: Vec<(u32, u16)>,
    pub val_name_buf: String,
}

impl IrFunc {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.fn_id = 0;
        self.call_conv = CallConv::Default;
        self.no_simd = false;
        self.target_is_win64 = false;
        self.ret_types.clear();
        self.param_types.clear();
        self.value_types.clear();
        self.block_params.clear();
        self.insts.clear();
        self.args.clear();
        self.blocks.clear();
        self.slots.clear();
        self.trap_locs.clear();
        self.ir_flags = 0;
        self.val_def.clear();
        self.cur_span = Span::DUMMY;
        self.cur_origin = OriginTag::UserWork;
        self.inst_meta.clear();
        self.val_name_spans.clear();
        self.val_name_buf.clear();
    }

    #[inline]
    pub fn set_val_name(&mut self, v: ValueId, name: &str) {
        if !self.record_meta || v == ValueId::NONE || name.is_empty() {
            return;
        }
        let idx = v.0 as usize;
        if self.val_name_spans.len() <= idx {
            self.val_name_spans.resize(idx + 1, (0, 0));
        }
        let off = self.val_name_buf.len() as u32;
        let len = name.len().min(u16::MAX as usize) as u16;
        self.val_name_buf.push_str(&name[..len as usize]);
        self.val_name_spans[idx] = (off, len);
    }

    #[inline]
    pub fn val_name(&self, v: ValueId) -> Option<&str> {
        let &(off, len) = self.val_name_spans.get(v.0 as usize)?;
        if len == 0 {
            return None;
        }
        Some(&self.val_name_buf[off as usize..off as usize + len as usize])
    }

    #[inline]
    pub fn val_ty(&self, v: ValueId) -> IrType {
        self.value_types[v.0 as usize]
    }

    #[inline]
    pub fn new_value(&mut self, ty: IrType) -> ValueId {
        let id = ValueId(self.value_types.len() as u32);
        self.value_types.push(ty);
        self.val_def.push(u32::MAX);
        id
    }

    pub fn new_slot(&mut self, size: u32, align: u32) -> SlotId {
        let id = SlotId(self.slots.len() as u32);
        self.slots.push(StackSlot {
            size,
            align: align.max(1),
            no_escape: false,
        });
        self.ir_flags |= IR_FLAG_HAS_SLOTS;
        id
    }

    pub fn new_no_escape_slot(&mut self, size: u32, align: u32) -> SlotId {
        let id = SlotId(self.slots.len() as u32);
        self.slots.push(StackSlot {
            size,
            align: align.max(1),
            no_escape: true,
        });
        self.ir_flags |= IR_FLAG_HAS_SLOTS;
        id
    }

    pub fn push_args(&mut self, vals: &[ValueId]) -> ArgRange {
        let start = self.args.len() as u32;
        self.args.extend_from_slice(vals);
        ArgRange {
            start,
            len: vals.len() as u16,
        }
    }

    /// Creates a new basic block with the given parameter types.
    /// The block's instructions are attached when `begin_block` is called.
    pub fn create_block(&mut self, param_tys: &[IrType]) -> BlockId {
        let params_start = self.block_params.len() as u32;
        for &ty in param_tys {
            let v = self.new_value(ty);
            self.block_params.push(v);
        }
        let bid = BlockId(self.blocks.len() as u32);
        self.blocks.push(Block {
            params_start,
            params_len: param_tys.len() as u16,
            insts_start: 0,
            insts_len: 0,
            term: Term::None,
            is_cold: false,
        });
        bid
    }

    /// Starts emitting contiguous instructions into `bb`.
    pub fn begin_block(&mut self, bb: BlockId) {
        let start = self.insts.len() as u32;
        self.blocks[bb.0 as usize].insts_start = start;
        self.blocks[bb.0 as usize].insts_len = 0;
    }

    /// Appends one instruction to the currently open block `bb`.
    #[inline]
    pub fn push_inst(&mut self, bb: BlockId, ty: IrType, op: Op) -> ValueId {
        let dst = if ty == IrType::Void {
            ValueId::NONE
        } else {
            self.new_value(ty)
        };
        debug_assert_eq!(
            self.blocks[bb.0 as usize].insts_start + self.blocks[bb.0 as usize].insts_len,
            self.insts.len() as u32,
            "blocks must be populated contiguously"
        );
        let inst_idx = self.insts.len() as u32;
        if dst != ValueId::NONE {
            self.val_def[dst.0 as usize] = inst_idx;
        }
        match op {
            Op::DataAddr(_) | Op::ObjcSelRef(_) | Op::ObjcClassRef(_) | Op::ExternDataAddr(_) => {
                self.ir_flags |= IR_FLAG_HAS_DATA;
            }
            Op::SlotAddr(_) => self.ir_flags |= IR_FLAG_HAS_SLOTS,
            Op::FnAddr(_) => self.ir_flags |= IR_FLAG_HAS_FN_ADDR,
            Op::CallIndirect { .. } => self.ir_flags |= IR_FLAG_HAS_CALL_INDIRECT | IR_FLAG_HAS_CALLS,
            Op::Call { .. } | Op::CallRuntime { .. } => self.ir_flags |= IR_FLAG_HAS_CALLS,
            _ => {}
        }
        self.insts.push(Inst { dst, ty, op });
        if self.record_meta {
            let origin = match op {
                Op::SAddTrap(..)
                | Op::UAddTrap(..)
                | Op::SSubTrap(..)
                | Op::USubTrap(..)
                | Op::SMulTrap(..)
                | Op::UMulTrap(..) => OriginTag::OverflowTrap,
                Op::TrapBounds { .. }
                | Op::CallRuntime {
                    func: crate::runtime::RuntimeFn::TrapBounds
                        | crate::runtime::RuntimeFn::TrapBoundsAt
                        | crate::runtime::RuntimeFn::TrapBoundsLoc
                        | crate::runtime::RuntimeFn::TrapContractLoc
                        | crate::runtime::RuntimeFn::TrapUtf8
                        | crate::runtime::RuntimeFn::TrapUtf8Loc,
                    ..
                } => OriginTag::BoundsCheck,
                Op::CallRuntime {
                    func: crate::runtime::RuntimeFn::TrapOverflow,
                    ..
                } => OriginTag::OverflowTrap,
                _ => self.cur_origin,
            };
            self.inst_meta.push((self.cur_span, origin));
        }
        self.blocks[bb.0 as usize].insts_len += 1;
        dst
    }

    #[inline]
    pub fn set_term(&mut self, bb: BlockId, term: Term) {
        self.blocks[bb.0 as usize].term = term;
    }

    #[inline]
    pub fn block_param(&self, bb: BlockId, idx: usize) -> ValueId {
        let b = &self.blocks[bb.0 as usize];
        self.block_params[b.params_start as usize + idx]
    }

    #[inline]
    pub fn block_params(&self, bb: BlockId) -> &[ValueId] {
        let b = &self.blocks[bb.0 as usize];
        &self.block_params[b.params_range()]
    }

    /// Visits every `ValueId` used by `inst`.
    #[inline]
    pub fn for_each_inst_use(&self, inst: Inst, mut f: impl FnMut(ValueId)) {
        match inst.op {
            Op::Nop
            | Op::ConstInt(_)
            | Op::ConstFloat(_)
            | Op::SlotAddr(_)
            | Op::SlotDead(_)
            | Op::DataAddr(_)
            | Op::ObjcSelRef(_)
            | Op::ObjcClassRef(_)
            | Op::ExternDataAddr(_)
            | Op::FnAddr(_)
            | Op::StoreFence
            | Op::CpuRelax
            | Op::AtomicFence(_)
            | Op::CallRet(_)
            | Op::Trap => {}
            Op::Copy(a)
            | Op::Neg(a)
            | Op::Not(a)
            | Op::Ctz(a)
            | Op::Clz(a)
            | Op::Popcnt(a)
            | Op::FNeg(a)
            | Op::FAbs(a)
            | Op::FSqrt(a)
            | Op::FFloor(a)
            | Op::FCeil(a)
            | Op::FRound(a)
            | Op::FTrunc(a)
            | Op::SExt(a)
            | Op::ZExt(a)
            | Op::Trunc(a)
            | Op::FloatCast(a)
            | Op::BitCast(a)
            | Op::IntToFloat { src: a, .. }
            | Op::FloatToInt { src: a, .. }
            | Op::Load { ptr: a, .. }
            | Op::LoadMeta { ptr: a, .. }
            | Op::VLoad { ptr: a, .. }
            | Op::VLoadExtend { ptr: a, .. }
            | Op::LoadRelaxed64 { ptr: a, .. }
            | Op::VolatileLoad { ptr: a, .. }
            | Op::AtomicLoad { ptr: a, .. }
            | Op::MemZero { dst: a, .. }
            | Op::VMoveMask(a)
            | Op::VSplat(a)
            | Op::VNeg(a)
            | Op::VNot(a)
            | Op::VShlImm(a, _)
            | Op::VLShrImm(a, _)
            | Op::VAShrImm(a, _)
            | Op::VSqrt(a)
            | Op::VAbs(a)
            | Op::VStep(a)
            | Op::VCast { val: a, .. }
            | Op::VReduce { val: a, .. }
            | Op::VExtractLane { vec: a, .. }
            | Op::Arm64LdN { ptr: a, .. }
            | Op::Arm64LdNLane { ld: a, .. } => f(a),
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::SAddTrap(a, b)
            | Op::UAddTrap(a, b)
            | Op::SSubTrap(a, b)
            | Op::USubTrap(a, b)
            | Op::SMulTrap(a, b)
            | Op::UMulTrap(a, b)
            | Op::SDiv(a, b)
            | Op::UDiv(a, b)
            | Op::SRem(a, b)
            | Op::URem(a, b)
            | Op::And(a, b)
            | Op::Or(a, b)
            | Op::Xor(a, b)
            | Op::Shl(a, b)
            | Op::LShr(a, b)
            | Op::AShr(a, b)
            | Op::FAdd(a, b)
            | Op::FSub(a, b)
            | Op::FMul(a, b)
            | Op::FDiv(a, b)
            | Op::FMin(a, b)
            | Op::FMax(a, b)
            | Op::ICmp(_, a, b)
            | Op::FCmp(_, a, b)
            | Op::Store { ptr: a, val: b, .. }
            | Op::VStore { ptr: a, val: b, .. }
            | Op::VStreamStore { ptr: a, val: b, .. }
            | Op::VTruncStore { ptr: a, val: b, .. }
            | Op::VolatileStore { ptr: a, val: b, .. }
            | Op::StoreRelaxed64 { ptr: a, val: b, .. }
            | Op::StoreRelease64 { ptr: a, val: b, .. }
            | Op::AtomicOrRelaxed64 { ptr: a, val: b, .. }
            | Op::AtomicStore { ptr: a, val: b, .. }
            | Op::AtomicRmw { ptr: a, val: b, .. }
            | Op::Memcpy { dst: a, src: b, .. }
            | Op::VPermuteU8 { lut: a, idx: b, .. }
            | Op::VAdd(a, b)
            | Op::VSub(a, b)
            | Op::VMul(a, b)
            | Op::VDiv(a, b)
            | Op::VUAddSat(a, b)
            | Op::VSAddSat(a, b)
            | Op::VUSubSat(a, b)
            | Op::VSSubSat(a, b)
            | Op::VCmp(_, a, b)
            | Op::VAnd(a, b)
            | Op::VOr(a, b)
            | Op::VXor(a, b)
            | Op::VShl(a, b)
            | Op::VLShr(a, b)
            | Op::VAShr(a, b)
            | Op::VMin(a, b, _)
            | Op::VMax(a, b, _)
            | Op::VInsertLane { vec: a, val: b, .. }
            | Op::TrapBounds { idx: a, len: b, .. }
            | Op::Assume { a, b, .. } => {
                f(a);
                f(b);
            }
            Op::FFma(a, b, c)
            | Op::VFma(a, b, c)
            | Op::Select { cond: a, a: b, b: c }
            | Op::VSelect { mask: a, a: b, b: c }
            | Op::AtomicCas { ptr: a, expected: b, desired: c, .. } => {
                f(a);
                f(b);
                f(c);
            }
            Op::Call { args, .. } | Op::CallRuntime { args, .. } => {
                for &v in &self.args[args.as_usize()] {
                    f(v);
                }
            }
            Op::CallIndirect { callee, args, .. } => {
                f(callee);
                for &v in &self.args[args.as_usize()] {
                    f(v);
                }
            }
            Op::AsmOp { args_start, argc, .. } => {
                let s = args_start as usize;
                for &v in &self.args[s..s + (argc as usize)] {
                    f(v);
                }
            }
            Op::Arm64StN { ptr, vals_start, count, .. } => {
                f(ptr);
                let s = vals_start as usize;
                for &v in &self.args[s..s + (count as usize)] {
                    f(v);
                }
            }
        }
    }

    /// Visits every `ValueId` used by `term`.
    #[inline]
    pub fn for_each_term_use(&self, term: Term, mut f: impl FnMut(ValueId)) {
        match term {
            Term::None | Term::Unreachable => {}
            Term::Br { args, .. } | Term::TailCall { args, .. } | Term::Ret(args) => {
                for &a in &self.args[args.as_usize()] {
                    f(a);
                }
            }
            Term::BrIf {
                cond,
                then_args,
                else_args,
                ..
            } => {
                f(cond);
                for &a in &self.args[then_args.as_usize()] {
                    f(a);
                }
                for &a in &self.args[else_args.as_usize()] {
                    f(a);
                }
            }
        }
    }

    /// Pretty-prints `IrFunc` for debugging and verifier error reports.
    pub fn dump(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "fn #{} -> {:?}:", self.fn_id, self.ret_types);
        for (bi, b) in self.blocks.iter().enumerate() {
            let _ = write!(s, "  bb{bi}(");
            for (pi, &v) in self.block_params[b.params_range()].iter().enumerate() {
                if pi > 0 {
                    s.push_str(", ");
                }
                let _ = write!(s, "v{}:{:?}", v.0, self.val_ty(v));
            }
            s.push_str("):\n");
            for &inst in &self.insts[b.insts_range()] {
                if inst.dst != ValueId::NONE {
                    let _ = write!(s, "    v{}:{:?} = ", inst.dst.0, inst.ty);
                } else {
                    s.push_str("    ");
                }
                match inst.op {
                    Op::Arm64StN { ptr, offset, vals_start, count } => {
                        let vs = &self.args[vals_start as usize..vals_start as usize + (count as usize)];
                        let _ = writeln!(s, "Arm64StN({count}) {{ ptr: {ptr:?}, offset: {offset}, vals: {vs:?} }}");
                    }
                    Op::AsmOp { op, args_start, argc, imm } => {
                        let vs = &self.args[args_start as usize..args_start as usize + (argc as usize)];
                        let _ = writeln!(s, "AsmOp({op:?}, args: {vs:?}, imm: {imm})");
                    }
                    _ => {
                        let _ = writeln!(s, "{:?}", inst.op);
                    }
                }
            }
            let _ = writeln!(s, "    {:?}", b.term);
        }
        s
    }
}

// ---------------------------------------------------------------------------
// Firewall #1: Mandatory IR Verifier (`verify_ir`)
// ---------------------------------------------------------------------------

/// Reusable scratch buffers for `verify_ir_with` (zero per-call heap allocations once warmed).
#[derive(Debug, Default)]
pub struct VerifyScratch {
    pub def_block: Vec<u32>,
    pub def_pos: Vec<u32>,
    pub dom: DomEulerScratch,
}

/// Verifies structural, type, and SSA invariants of `func`.
pub fn verify_ir(func: &IrFunc) -> Result<(), String> {
    let mut sc = VerifyScratch::default();
    verify_ir_with(func, &mut sc)
}

/// Zero-allocation (once warmed) IR verifier reusing `VerifyScratch`.
pub fn verify_ir_with(func: &IrFunc, sc: &mut VerifyScratch) -> Result<(), String> {
    if func.blocks.is_empty() {
        return Err("IrFunc has no entry block".into());
    }
    let nvals = func.value_types.len();
    sc.def_block.clear();
    sc.def_block.resize(nvals, u32::MAX);
    sc.def_pos.clear();
    sc.def_pos.resize(nvals, 0);

    // Check entry block params match function signature.
    let entry = &func.blocks[0];
    if entry.params_len as usize != func.param_types.len() {
        return Err(format!(
            "entry block param count ({}) != param_types ({})",
            entry.params_len,
            func.param_types.len()
        ));
    }
    for (i, &v) in func.block_params[entry.params_range()].iter().enumerate() {
        if (v.0 as usize) >= nvals {
            return Err(format!("bb0: param v{} out of range", v.0));
        }
        if func.val_ty(v) != func.param_types[i] {
            return Err(format!("entry param {i} type mismatch"));
        }
    }

    let single_block = func.blocks.len() == 1;

    // Pass 1: single-definition tracking, bounds checks, instruction types, and terminators.
    // For single-block functions, also verify def-before-use inline and skip dominators.
    for (bi, b) in func.blocks.iter().enumerate() {
        for &v in &func.block_params[b.params_range()] {
            let idx = v.0 as usize;
            if idx >= nvals {
                return Err(format!("bb{bi}: param v{} out of range", v.0));
            }
            if sc.def_block[idx] != u32::MAX {
                return Err(format!("SSA violation: v{} defined more than once", v.0));
            }
            sc.def_block[idx] = bi as u32;
            sc.def_pos[idx] = 0;
        }
        let end = (b.insts_start as usize) + (b.insts_len as usize);
        if end > func.insts.len() {
            return Err(format!("bb{bi}: inst slice out of bounds"));
        }
        for (ii, &inst) in func.insts[b.insts_range()].iter().enumerate() {
            match inst.op {
                Op::Arm64StN { vals_start, count, .. } => {
                    if (vals_start as usize) + (count as usize) > func.args.len() {
                        return Err(format!("bb{bi}: Arm64StN vals_start out of range"));
                    }
                }
                Op::AsmOp { args_start, argc, .. } => {
                    if (args_start as usize) + (argc as usize) > func.args.len() {
                        return Err(format!("bb{bi}: AsmOp args_start out of range"));
                    }
                }
                _ => {}
            }
            let mut bad_use = ValueId::NONE;
            let mut bad_kind: u8 = 0; // 1 = OOB, 2 = undef / use-before-def (single-block)
            func.for_each_inst_use(inst, |u| {
                if bad_kind == 0 {
                    let idx = u.0 as usize;
                    if idx >= nvals {
                        bad_use = u;
                        bad_kind = 1;
                    } else if single_block && sc.def_block[idx] == u32::MAX {
                        bad_use = u;
                        bad_kind = 2;
                    }
                }
            });
            if bad_kind == 1 {
                return Err(format!("bb{bi}: use of out-of-range v{}", bad_use.0));
            } else if bad_kind == 2 {
                return Err(format!("bb{bi}: use of undefined/uninitialized v{}", bad_use.0));
            }
            verify_inst_types(func, bi, inst)?;
            if inst.dst != ValueId::NONE {
                let idx = inst.dst.0 as usize;
                if idx >= nvals {
                    return Err(format!("bb{bi}: dst v{} out of range", inst.dst.0));
                }
                if func.val_ty(inst.dst) != inst.ty {
                    return Err(format!("bb{bi}: dst v{} type mismatch", inst.dst.0));
                }
                if !inst.is_nop() {
                    let global_ii = b.insts_start + ii as u32;
                    let vd = func.val_def.get(idx).copied().unwrap_or(u32::MAX);
                    if vd != global_ii {
                        return Err(format!(
                            "bb{bi}: stale val_def[v{}] = {vd} (expected {global_ii})",
                            inst.dst.0
                        ));
                    }
                }
                if sc.def_block[idx] != u32::MAX {
                    return Err(format!("SSA violation: v{} defined more than once", inst.dst.0));
                }
                sc.def_block[idx] = bi as u32;
                sc.def_pos[idx] = (ii as u32) + 1;
            }
        }

        // Verify terminator & edge argument counts/types.
        match b.term {
            Term::None => return Err(format!("bb{bi}: missing terminator")),
            Term::Unreachable => {}
            Term::Ret(args) => {
                let rvals = &func.args[args.as_usize()];
                if rvals.len() != func.ret_types.len() {
                    return Err(format!(
                        "bb{bi}: ret arity {} != expected {}",
                        rvals.len(),
                        func.ret_types.len()
                    ));
                }
                for (i, (&v, &rt)) in rvals.iter().zip(&func.ret_types).enumerate() {
                    let idx = v.0 as usize;
                    if idx >= nvals {
                        return Err(format!("bb{bi}: ret[{i}] v{} out of range", v.0));
                    }
                    if single_block && sc.def_block[idx] == u32::MAX {
                        return Err(format!("bb{bi}: ret[{i}] uses undefined v{}", v.0));
                    }
                    if func.val_ty(v) != rt {
                        return Err(format!(
                            "bb{bi}: ret[{i}] v{} has type {:?}, expected {:?}",
                            v.0,
                            func.val_ty(v),
                            rt
                        ));
                    }
                }
            }
            Term::Br { target, args } => {
                verify_edge(func, bi, target, args)?;
                if single_block {
                    for &v in &func.args[args.as_usize()] {
                        if sc.def_block[v.0 as usize] == u32::MAX {
                            return Err(format!("bb{bi}: br arg uses undefined v{}", v.0));
                        }
                    }
                }
            }
            Term::BrIf {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let cidx = cond.0 as usize;
                if cidx >= nvals {
                    return Err(format!("bb{bi}: br_if cond v{} out of range", cond.0));
                }
                if single_block && sc.def_block[cidx] == u32::MAX {
                    return Err(format!("bb{bi}: br_if cond uses undefined v{}", cond.0));
                }
                if !func.val_ty(cond).is_int() {
                    return Err(format!(
                        "bb{bi}: br_if cond v{} must be integer/bool",
                        cond.0
                    ));
                }
                verify_edge(func, bi, then_bb, then_args)?;
                verify_edge(func, bi, else_bb, else_args)?;
                if single_block {
                    for &v in &func.args[then_args.as_usize()] {
                        if sc.def_block[v.0 as usize] == u32::MAX {
                            return Err(format!("bb{bi}: br_if then arg uses undefined v{}", v.0));
                        }
                    }
                    for &v in &func.args[else_args.as_usize()] {
                        if sc.def_block[v.0 as usize] == u32::MAX {
                            return Err(format!("bb{bi}: br_if else arg uses undefined v{}", v.0));
                        }
                    }
                }
            }
            Term::TailCall { args, .. } => {
                for &a in &func.args[args.as_usize()] {
                    let idx = a.0 as usize;
                    if idx >= nvals {
                        return Err(format!("bb{bi}: tail_call arg v{} out of range", a.0));
                    }
                    if single_block && sc.def_block[idx] == u32::MAX {
                        return Err(format!("bb{bi}: tail_call arg uses undefined v{}", a.0));
                    }
                }
            }
        }
    }

    if single_block {
        return Ok(());
    }

    // Pass 2: compute dominators into reusable scratch and verify SSA dominance
    // over reachable blocks.
    compute_dom_euler(func, &mut sc.dom);
    let def_block = &sc.def_block;
    let def_pos = &sc.def_pos;
    let dom = &sc.dom;

    for &bi32 in &dom.rpo {
        let bi = bi32 as usize;
        let b = &func.blocks[bi];
        for (ii, &inst) in func.insts[b.insts_range()].iter().enumerate() {
            let pos = (ii as u32) + 1;
            let mut bad_use = ValueId::NONE;
            let mut bad_kind: u8 = 0; // 1 = undef, 2 = same-block before def, 3 = non-dom
            let mut bad_db: u32 = 0;
            func.for_each_inst_use(inst, |u| {
                if bad_kind == 0 {
                    let db = def_block[u.0 as usize];
                    if db == u32::MAX {
                        bad_use = u;
                        bad_kind = 1;
                    } else if db as usize == bi {
                        if def_pos[u.0 as usize] >= pos {
                            bad_use = u;
                            bad_kind = 2;
                        }
                    } else if !dom.dominates(db as usize, bi) {
                        bad_use = u;
                        bad_db = db;
                        bad_kind = 3;
                    }
                }
            });
            match bad_kind {
                1 => return Err(format!("bb{bi}: use of undefined v{}", bad_use.0)),
                2 => {
                    return Err(format!(
                        "bb{bi}: v{} used before definition in same block",
                        bad_use.0
                    ));
                }
                3 => {
                    return Err(format!(
                        "bb{bi}: use of v{} defined in non-dominating bb{bad_db}",
                        bad_use.0
                    ));
                }
                _ => {}
            }
        }
        let term_pos = b.insts_len + 1;
        let check_term_use = |v: ValueId| -> Result<(), String> {
            let db = def_block[v.0 as usize];
            if db == u32::MAX {
                return Err(format!("bb{bi}: use of undefined v{}", v.0));
            }
            let dbi = db as usize;
            if dbi == bi {
                if def_pos[v.0 as usize] >= term_pos {
                    return Err(format!(
                        "bb{bi}: v{} used before definition in same block",
                        v.0
                    ));
                }
            } else if !dom.dominates(dbi, bi) {
                return Err(format!(
                    "bb{bi}: use of v{} defined in non-dominating bb{dbi}",
                    v.0
                ));
            }
            Ok(())
        };
        match b.term {
            Term::Ret(args) | Term::TailCall { args, .. } | Term::Br { args, .. } => {
                for &v in &func.args[args.as_usize()] {
                    check_term_use(v)?;
                }
            }
            Term::BrIf {
                cond,
                then_args,
                else_args,
                ..
            } => {
                check_term_use(cond)?;
                for &v in &func.args[then_args.as_usize()] {
                    check_term_use(v)?;
                }
                for &v in &func.args[else_args.as_usize()] {
                    check_term_use(v)?;
                }
            }
            Term::None | Term::Unreachable => {}
        }
    }

    Ok(())
}

/// Reusable scratch buffers for Cooper–Harvey–Kennedy immediate dominators + Euler tour `(dom_in, dom_out)`.
#[derive(Debug, Default)]
pub struct DomEulerScratch {
    pub rpo: Vec<u32>,
    pub dfs_stack: Vec<(u32, u8)>,
    pub rpo_idx: Vec<u32>,
    pub pred_counts: Vec<u32>,
    pub idom: Vec<u32>,
    pub dom_first_child: Vec<u32>,
    pub dom_next_sib: Vec<u32>,
    pub dom_in: Vec<u32>,
    pub dom_out: Vec<u32>,
    pub has_backedge: bool,
}

impl DomEulerScratch {
    #[inline]
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        a < self.dom_in.len()
            && b < self.dom_in.len()
            && self.dom_in[a] != 0
            && self.dom_in[a] <= self.dom_in[b]
            && self.dom_out[b] <= self.dom_out[a]
    }
}

/// Computes Cooper-Harvey-Kennedy immediate dominators and dominator tree links
/// (without Euler timestamps) into reusable `DomEulerScratch` buffers.
pub fn compute_dom_tree(func: &IrFunc, sc: &mut DomEulerScratch) {
    let nblocks = func.blocks.len();
    sc.rpo.clear();
    sc.has_backedge = false;
    if nblocks == 0 {
        return;
    }
    if nblocks == 2 {
        let mut p0 = 0u32;
        let mut p1 = 0u32;
        let mut reach1 = false;
        let check = |term: Term, src: u32, p0: &mut u32, p1: &mut u32, r1: &mut bool, back: &mut bool| {
            let mut visit = |t: BlockId| {
                if t.0 == 0 {
                    *p0 += 1;
                    *back = true;
                } else if t.0 == 1 {
                    *p1 += 1;
                    *r1 = true;
                    if src == 1 {
                        *back = true;
                    }
                }
            };
            match term {
                Term::Br { target, .. } => visit(target),
                Term::BrIf { then_bb, else_bb, .. } => {
                    visit(then_bb);
                    if else_bb != then_bb {
                        visit(else_bb);
                    }
                }
                _ => {}
            }
        };
        check(func.blocks[0].term, 0, &mut p0, &mut p1, &mut reach1, &mut sc.has_backedge);
        if reach1 {
            check(func.blocks[1].term, 1, &mut p0, &mut p1, &mut reach1, &mut sc.has_backedge);
        }
        sc.rpo.push(0);
        sc.rpo_idx.clear();
        sc.pred_counts.clear();
        sc.idom.clear();
        sc.dom_first_child.clear();
        sc.dom_next_sib.clear();
        if reach1 {
            sc.rpo.push(1);
            sc.rpo_idx.extend_from_slice(&[0, 1]);
            sc.pred_counts.extend_from_slice(&[p0, p1]);
            sc.idom.extend_from_slice(&[0, 0]);
            sc.dom_first_child.extend_from_slice(&[1, u32::MAX]);
            sc.dom_next_sib.extend_from_slice(&[u32::MAX, u32::MAX]);
        } else {
            sc.rpo_idx.extend_from_slice(&[0, u32::MAX]);
            sc.pred_counts.extend_from_slice(&[p0, 0]);
            sc.idom.extend_from_slice(&[0, u32::MAX]);
            sc.dom_first_child.extend_from_slice(&[u32::MAX, u32::MAX]);
            sc.dom_next_sib.extend_from_slice(&[u32::MAX, u32::MAX]);
        }
        return;
    }

    sc.rpo_idx.clear();
    sc.rpo_idx.resize(nblocks, u32::MAX);
    sc.dfs_stack.clear();
    sc.dfs_stack.push((0, 0));
    sc.rpo_idx[0] = 0;
    while let Some((bi, state)) = sc.dfs_stack.pop() {
        if state == 1 {
            sc.rpo.push(bi);
            continue;
        }
        sc.dfs_stack.push((bi, 1));
        match func.blocks[bi as usize].term {
            Term::Br { target, .. } => {
                let t = target.0 as usize;
                if t < nblocks && sc.rpo_idx[t] == u32::MAX {
                    sc.rpo_idx[t] = 0;
                    sc.dfs_stack.push((target.0, 0));
                }
            }
            Term::BrIf {
                then_bb, else_bb, ..
            } => {
                for target in [else_bb, then_bb] {
                    let t = target.0 as usize;
                    if t < nblocks && sc.rpo_idx[t] == u32::MAX {
                        sc.rpo_idx[t] = 0;
                        sc.dfs_stack.push((target.0, 0));
                    }
                }
            }
            _ => {}
        }
    }
    sc.rpo.reverse();
    for (i, &bi) in sc.rpo.iter().enumerate() {
        sc.rpo_idx[bi as usize] = i as u32;
    }

    sc.pred_counts.clear();
    sc.pred_counts.resize(nblocks, 0);
    sc.idom.clear();
    sc.idom.resize(nblocks, u32::MAX);
    sc.idom[0] = 0;
    sc.has_backedge = false;

    let intersect = |mut a: u32, mut b: u32, idom: &[u32], rpo_idx: &[u32]| -> u32 {
        while a != b {
            while rpo_idx[a as usize] > rpo_idx[b as usize] {
                a = idom[a as usize];
            }
            while rpo_idx[b as usize] > rpo_idx[a as usize] {
                b = idom[b as usize];
            }
        }
        a
    };

    // Pass 1 (RPO forward-edge push): computes pred_counts, has_backedge, and exact idom for all DAGs!
    for (r_i, &bi) in sc.rpo.iter().enumerate() {
        let bi_rpo = r_i as u32;
        let (t1, t2) = match func.blocks[bi as usize].term {
            Term::Br { target, .. } => (target.0 as usize, usize::MAX),
            Term::BrIf { then_bb, else_bb, .. } => {
                let a = then_bb.0 as usize;
                let b = else_bb.0 as usize;
                (a, if b != a { b } else { usize::MAX })
            }
            _ => continue,
        };
        for t in [t1, t2] {
            if t >= nblocks || sc.rpo_idx[t] == u32::MAX {
                continue;
            }
            sc.pred_counts[t] += 1;
            if sc.rpo_idx[t] <= bi_rpo {
                sc.has_backedge = true;
            }
            if t != 0 {
                let cur = sc.idom[t];
                sc.idom[t] = if cur == u32::MAX {
                    bi
                } else {
                    intersect(bi, cur, &sc.idom, &sc.rpo_idx)
                };
            }
        }
    }

    // Cyclic CFGs only: iterate forward-edge push until fixpoint (usually 1 extra pass).
    if sc.has_backedge {
        let mut changed = true;
        while changed {
            changed = false;
            for &bi in &sc.rpo {
                let (t1, t2) = match func.blocks[bi as usize].term {
                    Term::Br { target, .. } => (target.0 as usize, usize::MAX),
                    Term::BrIf { then_bb, else_bb, .. } => {
                        let a = then_bb.0 as usize;
                        let b = else_bb.0 as usize;
                        (a, if b != a { b } else { usize::MAX })
                    }
                    _ => continue,
                };
                for t in [t1, t2] {
                    if t == 0 || t >= nblocks || sc.rpo_idx[t] == u32::MAX {
                        continue;
                    }
                    let cur = sc.idom[t];
                    let ni = intersect(bi, cur, &sc.idom, &sc.rpo_idx);
                    if ni != cur {
                        sc.idom[t] = ni;
                        changed = true;
                    }
                }
            }
        }
    }

    sc.dom_first_child.clear();
    sc.dom_first_child.resize(nblocks, u32::MAX);
    sc.dom_next_sib.clear();
    sc.dom_next_sib.resize(nblocks, u32::MAX);
    for i in 1..sc.rpo.len() {
        let bi = sc.rpo[i];
        let p = sc.idom[bi as usize];
        if p != u32::MAX {
            sc.dom_next_sib[bi as usize] = sc.dom_first_child[p as usize];
            sc.dom_first_child[p as usize] = bi;
        }
    }
}

/// Computes Cooper-Harvey-Kennedy immediate dominators and Euler timestamps `(dom_in, dom_out)`
/// into reusable `DomEulerScratch` buffers (zero per-call heap allocations once warmed).
pub fn compute_dom_euler(func: &IrFunc, sc: &mut DomEulerScratch) {
    let nblocks = func.blocks.len();
    sc.dom_in.clear();
    sc.dom_in.resize(nblocks, 0);
    sc.dom_out.clear();
    sc.dom_out.resize(nblocks, 0);
    if nblocks == 0 {
        return;
    }
    compute_dom_tree(func, sc);
    let mut timer = 0u32;
    sc.dfs_stack.clear();
    sc.dfs_stack.push((0, 0));
    while let Some((bi, state)) = sc.dfs_stack.pop() {
        if state == 1 {
            sc.dom_out[bi as usize] = timer;
            continue;
        }
        timer += 1;
        sc.dom_in[bi as usize] = timer;
        sc.dfs_stack.push((bi, 1));
        let mut child = sc.dom_first_child[bi as usize];
        while child != u32::MAX {
            sc.dfs_stack.push((child, 0));
            child = sc.dom_next_sib[child as usize];
        }
    }
}

fn verify_inst_types(func: &IrFunc, bi: usize, inst: Inst) -> Result<(), String> {
    let check_bin = |a: ValueId, b: ValueId, expect_float: bool| -> Result<(), String> {
        let ta = func.val_ty(a);
        let tb = func.val_ty(b);
        let ptr_add = matches!(inst.op, Op::Add(..))
            && ta == IrType::Ptr
            && matches!(tb, IrType::I64 | IrType::Ptr)
            && inst.ty == IrType::Ptr;
        if !ptr_add && (ta != tb || ta != inst.ty) {
            return Err(format!(
                "bb{bi}: binary op {:?} type mismatch ({ta:?}, {tb:?} -> {:?})",
                inst.op, inst.ty
            ));
        }
        if expect_float && !ta.is_float() {
            return Err(format!("bb{bi}: float op on non-float {ta:?}"));
        }
        if !expect_float && !ta.is_int() {
            return Err(format!("bb{bi}: int op on non-int {ta:?}"));
        }
        Ok(())
    };

    match inst.op {
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::SAddTrap(a, b)
        | Op::UAddTrap(a, b)
        | Op::SSubTrap(a, b)
        | Op::USubTrap(a, b)
        | Op::SMulTrap(a, b)
        | Op::UMulTrap(a, b)
        | Op::SDiv(a, b)
        | Op::UDiv(a, b)
        | Op::SRem(a, b)
        | Op::URem(a, b)
        | Op::And(a, b)
        | Op::Or(a, b)
        | Op::Xor(a, b)
        | Op::Shl(a, b)
        | Op::LShr(a, b)
        | Op::AShr(a, b) => check_bin(a, b, false)?,
        Op::FAdd(a, b) | Op::FSub(a, b) | Op::FMul(a, b) | Op::FDiv(a, b) => {
            check_bin(a, b, true)?;
        }
        Op::FFma(a, b, c) => {
            check_bin(a, b, true)?;
            if func.val_ty(c) != inst.ty {
                return Err(format!("bb{bi}: ffma operand type mismatch"));
            }
        }
        Op::ICmp(_, a, b) => {
            if func.val_ty(a) != func.val_ty(b) || !func.val_ty(a).is_int() {
                return Err(format!("bb{bi}: icmp operand type mismatch"));
            }
            if inst.ty != IrType::I8 {
                return Err(format!("bb{bi}: icmp must produce I8"));
            }
        }
        Op::FCmp(_, a, b) => {
            if func.val_ty(a) != func.val_ty(b) || !func.val_ty(a).is_float() {
                return Err(format!("bb{bi}: fcmp operand type mismatch"));
            }
            if inst.ty != IrType::I8 {
                return Err(format!("bb{bi}: fcmp must produce I8"));
            }
        }
        Op::Copy(a) => {
            if func.val_ty(a) != inst.ty {
                return Err(format!("bb{bi}: copy type mismatch"));
            }
        }
        Op::BitCast(a) => {
            let src = func.val_ty(a);
            if src.byte_size() != inst.ty.byte_size()
                || src == IrType::Void
                || inst.ty == IrType::Void
            {
                return Err(format!("bb{bi}: bitcast size mismatch"));
            }
        }
        Op::SlotAddr(slot) => {
            if (slot.0 as usize) >= func.slots.len() {
                return Err(format!("bb{bi}: invalid stack slot {}", slot.0));
            }
            if inst.ty != IrType::Ptr {
                return Err(format!("bb{bi}: slot_addr must produce Ptr"));
            }
        }
        Op::SlotDead(slot) => {
            if (slot.0 as usize) >= func.slots.len() {
                return Err(format!("bb{bi}: invalid stack slot {}", slot.0));
            }
        }
        Op::Load { ptr, .. }
        | Op::LoadMeta { ptr, .. }
        | Op::LoadRelaxed64 { ptr, .. }
        | Op::AtomicLoad { ptr, .. }
        | Op::VolatileLoad { ptr, .. } => {
            if inst.ty == IrType::Void {
                return Err(format!("bb{bi}: Op::Load cannot have IrType::Void"));
            }
            if func.val_ty(ptr) != IrType::Ptr {
                return Err(format!("bb{bi}: load ptr must have type Ptr"));
            }
        }
        Op::Store { ptr, .. }
        | Op::StoreRelaxed64 { ptr, .. }
        | Op::StoreRelease64 { ptr, .. }
        | Op::VolatileStore { ptr, .. }
        | Op::AtomicOrRelaxed64 { ptr, .. }
        | Op::AtomicStore { ptr, .. }
        | Op::AtomicRmw { ptr, .. }
        | Op::AtomicCas { ptr, .. } => {
            if func.val_ty(ptr) != IrType::Ptr {
                return Err(format!("bb{bi}: store ptr must have type Ptr"));
            }
        }
        Op::Memcpy { dst, src, .. } => {
            if func.val_ty(dst) != IrType::Ptr || func.val_ty(src) != IrType::Ptr {
                return Err(format!("bb{bi}: memcpy operands must have type Ptr"));
            }
        }
        Op::MemZero { dst, .. } => {
            if func.val_ty(dst) != IrType::Ptr {
                return Err(format!("bb{bi}: memzero dst must have type Ptr"));
            }
        }
        Op::DataAddr(_) | Op::ObjcSelRef(_) | Op::ObjcClassRef(_) | Op::ExternDataAddr(_) | Op::FnAddr(_) => {
            if inst.ty != IrType::Ptr {
                return Err(format!("bb{bi}: data_addr/objc_ref/fn_addr must produce Ptr"));
            }
        }
        _ => {}
    }
    Ok(())
}

fn verify_edge(
    func: &IrFunc,
    from_bb: usize,
    target: BlockId,
    args: ArgRange,
) -> Result<(), String> {
    let tb = func
        .blocks
        .get(target.0 as usize)
        .ok_or_else(|| format!("bb{from_bb}: invalid branch target bb{}", target.0))?;
    if tb.params_len != args.len {
        return Err(format!(
            "bb{from_bb} -> bb{}: passed {} args, target expects {}",
            target.0, args.len, tb.params_len
        ));
    }
    let arg_slice = func
        .args
        .get(args.as_usize())
        .ok_or_else(|| format!("bb{from_bb} -> bb{}: arg range out of bounds", target.0))?;
    let param_slice = func
        .block_params
        .get(tb.params_range())
        .ok_or_else(|| format!("bb{from_bb} -> bb{}: param range out of bounds", target.0))?;
    for (i, (&arg, &param)) in arg_slice.iter().zip(param_slice).enumerate() {
        if arg == ValueId::NONE || (arg.0 as usize) >= func.value_types.len() {
            return Err(format!(
                "bb{from_bb} -> bb{} arg {i}: invalid ValueId({:?})",
                target.0, arg
            ));
        }
        if func.val_ty(arg) != func.val_ty(param) {
            return Err(format!(
                "bb{from_bb} -> bb{} arg {i}: type {:?} != param type {:?}",
                target.0,
                func.val_ty(arg),
                func.val_ty(param)
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Firewall #3: Whole-Program IR Interpreter (Ground-Truth Differential Oracle)
// ---------------------------------------------------------------------------

/// Executes `funcs[entry]` with `entry_args` directly on the verified IR.
/// Used by differential tests to verify `IR Interpreter == x86-64 == AArch64`.
pub fn interp_program(funcs: &[IrFunc], entry: usize, entry_args: &[i64]) -> Result<i64, String> {
    interp_program_with_rodata(funcs, &[], entry, entry_args)
}

pub fn interp_program_with_rodata(
    funcs: &[IrFunc],
    rodata: &[Vec<u8>],
    entry: usize,
    entry_args: &[i64],
) -> Result<i64, String> {
    let mut mem = Vec::<u8>::with_capacity(64 * 1024);
    // Reserve address 0..16 so null pointer is distinct from valid addresses.
    mem.resize(16, 0);
    let mut data_addrs = Vec::with_capacity(rodata.len());
    for blob in rodata {
        let aligned = (mem.len() + 7) & !7;
        mem.resize(aligned, 0);
        data_addrs.push(aligned as i64);
        mem.extend_from_slice(blob);
    }
    let (rets, _) = interp_call(funcs, &data_addrs, entry, entry_args, &[], &mut mem, 0)?;
    Ok(rets.first().copied().unwrap_or(0))
}

fn interp_call(
    funcs: &[IrFunc],
    data_addrs: &[i64],
    fn_idx: usize,
    call_args: &[i64],
    call_vecs: &[[u32; 8]],
    mem: &mut Vec<u8>,
    depth: u32,
) -> Result<(Vec<i64>, Vec<[u32; 8]>), String> {
    if depth > 4096 {
        return Err("IR interpreter stack overflow".into());
    }
    let mut cur_fn_idx = fn_idx;
    let mut cur_args: Vec<i64> = call_args.to_vec();
    let mut cur_vecs: Vec<[u32; 8]> = call_vecs.to_vec();

    'tail: loop {
        let func = &funcs[cur_fn_idx];
        let mem_base = mem.len();
        let mut slot_addrs = Vec::with_capacity(func.slots.len());
        for s in &func.slots {
            let aligned = (mem.len() + (s.align as usize - 1)) & !(s.align as usize - 1);
            mem.resize(aligned + s.size as usize, 0);
            slot_addrs.push(aligned as i64);
        }

        let mut vals = vec![0i64; func.value_types.len()];
        let mut vecs = vec![[0u32; 8]; func.value_types.len()];
        let mut next_vals: Vec<i64> = Vec::new();
        let mut next_vecs: Vec<[u32; 8]> = Vec::new();
        let mut last_rets: Vec<i64> = Vec::new();
        let mut last_ret_vecs: Vec<[u32; 8]> = Vec::new();
        let entry = &func.blocks[0];
        for (i, &p) in func.block_params[entry.params_range()].iter().enumerate() {
            vals[p.0 as usize] = cur_args[i];
            if let Some(&v) = cur_vecs.get(i) {
                vecs[p.0 as usize] = v;
            }
        }

        let mut bb = BlockId(0);
        let mut step_guard = 0u64;
        loop {
            step_guard += 1;
            if step_guard > 20_000_000 {
                return Err("IR interpreter step limit exceeded".into());
            }
            let block = &func.blocks[bb.0 as usize];
            for &inst in &func.insts[block.insts_range()] {
                let res = match inst.op {
                    Op::Nop => 0,
                    Op::ConstInt(v) => mask_int(v, inst.ty),
                    Op::ConstFloat(bits) => bits as i64,
                    Op::Copy(a) | Op::BitCast(a) => {
                        vecs[inst.dst.0 as usize] = vecs[a.0 as usize];
                        vals[a.0 as usize]
                    }
                    Op::Add(a, b) => {
                        mask_int(vals[a.0 as usize].wrapping_add(vals[b.0 as usize]), inst.ty)
                    }
                    Op::Sub(a, b) => {
                        mask_int(vals[a.0 as usize].wrapping_sub(vals[b.0 as usize]), inst.ty)
                    }
                    Op::Mul(a, b) => {
                        mask_int(vals[a.0 as usize].wrapping_mul(vals[b.0 as usize]), inst.ty)
                    }
                    Op::SAddTrap(a, b) => {
                        let x = sext_int(vals[a.0 as usize], inst.ty);
                        let y = sext_int(vals[b.0 as usize], inst.ty);
                        let res = match inst.ty {
                            IrType::I8 => (x as i8).checked_add(y as i8).map(|v| v as i64),
                            IrType::I16 => (x as i16).checked_add(y as i16).map(|v| v as i64),
                            IrType::I32 => (x as i32).checked_add(y as i32).map(|v| v as i64),
                            _ => x.checked_add(y),
                        };
                        match res {
                            Some(v) => mask_int(v, inst.ty),
                            None => return Err("trap: integer overflow".into()),
                        }
                    }
                    Op::UAddTrap(a, b) => {
                        let x = zext_int(vals[a.0 as usize], inst.ty);
                        let y = zext_int(vals[b.0 as usize], inst.ty);
                        let res = match inst.ty {
                            IrType::I8 => (x as u8).checked_add(y as u8).map(|v| v as i64),
                            IrType::I16 => (x as u16).checked_add(y as u16).map(|v| v as i64),
                            IrType::I32 => (x as u32).checked_add(y as u32).map(|v| v as i64),
                            _ => x.checked_add(y).map(|v| v as i64),
                        };
                        match res {
                            Some(v) => mask_int(v, inst.ty),
                            None => return Err("trap: integer overflow".into()),
                        }
                    }
                    Op::SSubTrap(a, b) => {
                        let x = sext_int(vals[a.0 as usize], inst.ty);
                        let y = sext_int(vals[b.0 as usize], inst.ty);
                        let res = match inst.ty {
                            IrType::I8 => (x as i8).checked_sub(y as i8).map(|v| v as i64),
                            IrType::I16 => (x as i16).checked_sub(y as i16).map(|v| v as i64),
                            IrType::I32 => (x as i32).checked_sub(y as i32).map(|v| v as i64),
                            _ => x.checked_sub(y),
                        };
                        match res {
                            Some(v) => mask_int(v, inst.ty),
                            None => return Err("trap: integer overflow".into()),
                        }
                    }
                    Op::USubTrap(a, b) => {
                        let x = zext_int(vals[a.0 as usize], inst.ty);
                        let y = zext_int(vals[b.0 as usize], inst.ty);
                        let res = match inst.ty {
                            IrType::I8 => (x as u8).checked_sub(y as u8).map(|v| v as i64),
                            IrType::I16 => (x as u16).checked_sub(y as u16).map(|v| v as i64),
                            IrType::I32 => (x as u32).checked_sub(y as u32).map(|v| v as i64),
                            _ => x.checked_sub(y).map(|v| v as i64),
                        };
                        match res {
                            Some(v) => mask_int(v, inst.ty),
                            None => return Err("trap: integer overflow".into()),
                        }
                    }
                    Op::SMulTrap(a, b) => {
                        let x = sext_int(vals[a.0 as usize], inst.ty);
                        let y = sext_int(vals[b.0 as usize], inst.ty);
                        let res = match inst.ty {
                            IrType::I8 => (x as i8).checked_mul(y as i8).map(|v| v as i64),
                            IrType::I16 => (x as i16).checked_mul(y as i16).map(|v| v as i64),
                            IrType::I32 => (x as i32).checked_mul(y as i32).map(|v| v as i64),
                            _ => x.checked_mul(y),
                        };
                        match res {
                            Some(v) => mask_int(v, inst.ty),
                            None => return Err("trap: integer overflow".into()),
                        }
                    }
                    Op::UMulTrap(a, b) => {
                        let x = zext_int(vals[a.0 as usize], inst.ty);
                        let y = zext_int(vals[b.0 as usize], inst.ty);
                        let res = match inst.ty {
                            IrType::I8 => (x as u8).checked_mul(y as u8).map(|v| v as i64),
                            IrType::I16 => (x as u16).checked_mul(y as u16).map(|v| v as i64),
                            IrType::I32 => (x as u32).checked_mul(y as u32).map(|v| v as i64),
                            _ => x.checked_mul(y).map(|v| v as i64),
                        };
                        match res {
                            Some(v) => mask_int(v, inst.ty),
                            None => return Err("trap: integer overflow".into()),
                        }
                    }
                    Op::SDiv(a, b) => {
                        let r = sext_int(vals[b.0 as usize], inst.ty);
                        if r == 0 {
                            return Err("trap: division by zero".into());
                        }
                        mask_int(
                            sext_int(vals[a.0 as usize], inst.ty).wrapping_div(r),
                            inst.ty,
                        )
                    }
                    Op::UDiv(a, b) => {
                        let r = zext_int(vals[b.0 as usize], inst.ty);
                        if r == 0 {
                            return Err("trap: division by zero".into());
                        }
                        mask_int((zext_int(vals[a.0 as usize], inst.ty) / r) as i64, inst.ty)
                    }
                    Op::SRem(a, b) => {
                        let r = sext_int(vals[b.0 as usize], inst.ty);
                        if r == 0 {
                            return Err("trap: modulo by zero".into());
                        }
                        mask_int(
                            sext_int(vals[a.0 as usize], inst.ty).wrapping_rem(r),
                            inst.ty,
                        )
                    }
                    Op::URem(a, b) => {
                        let r = zext_int(vals[b.0 as usize], inst.ty);
                        if r == 0 {
                            return Err("trap: modulo by zero".into());
                        }
                        mask_int((zext_int(vals[a.0 as usize], inst.ty) % r) as i64, inst.ty)
                    }
                    Op::And(a, b) => mask_int(vals[a.0 as usize] & vals[b.0 as usize], inst.ty),
                    Op::Or(a, b) => mask_int(vals[a.0 as usize] | vals[b.0 as usize], inst.ty),
                    Op::Xor(a, b) => mask_int(vals[a.0 as usize] ^ vals[b.0 as usize], inst.ty),
                    Op::Shl(a, b) => {
                        let sh =
                            (vals[b.0 as usize] as u32) & if inst.ty.is_64() { 63 } else { 31 };
                        mask_int(vals[a.0 as usize].wrapping_shl(sh), inst.ty)
                    }
                    Op::LShr(a, b) => {
                        let sh =
                            (vals[b.0 as usize] as u32) & if inst.ty.is_64() { 63 } else { 31 };
                        mask_int(
                            (zext_int(vals[a.0 as usize], inst.ty).wrapping_shr(sh)) as i64,
                            inst.ty,
                        )
                    }
                    Op::AShr(a, b) => {
                        let sh =
                            (vals[b.0 as usize] as u32) & if inst.ty.is_64() { 63 } else { 31 };
                        mask_int(
                            sext_int(vals[a.0 as usize], inst.ty).wrapping_shr(sh),
                            inst.ty,
                        )
                    }
                    Op::Neg(a) => mask_int(
                        sext_int(vals[a.0 as usize], inst.ty).wrapping_neg(),
                        inst.ty,
                    ),
                    Op::Not(a) => mask_int(!vals[a.0 as usize], inst.ty),
                    Op::Ctz(a) => {
                        let is_64 = func.val_ty(a).is_64();
                        let v = vals[a.0 as usize] as u64;
                        let r = if is_64 {
                            v.trailing_zeros()
                        } else {
                            (v as u32).trailing_zeros()
                        };
                        r as i64
                    }
                    Op::Clz(a) => {
                        let is_64 = func.val_ty(a).is_64();
                        let v = vals[a.0 as usize] as u64;
                        let r = if is_64 {
                            v.leading_zeros()
                        } else {
                            (v as u32).leading_zeros()
                        };
                        r as i64
                    }
                    Op::Popcnt(a) => {
                        let is_64 = func.val_ty(a).is_64();
                        let v = vals[a.0 as usize] as u64;
                        let r = if is_64 {
                            v.count_ones()
                        } else {
                            (v as u32).count_ones()
                        };
                        r as i64
                    }
                    Op::FAdd(a, b) => {
                        eval_fbin(vals[a.0 as usize], vals[b.0 as usize], inst.ty, |x, y| {
                            x + y
                        })
                    }
                    Op::FSub(a, b) => {
                        eval_fbin(vals[a.0 as usize], vals[b.0 as usize], inst.ty, |x, y| {
                            x - y
                        })
                    }
                    Op::FMul(a, b) => {
                        eval_fbin(vals[a.0 as usize], vals[b.0 as usize], inst.ty, |x, y| {
                            x * y
                        })
                    }
                    Op::FDiv(a, b) => {
                        eval_fbin(vals[a.0 as usize], vals[b.0 as usize], inst.ty, |x, y| {
                            x / y
                        })
                    }
                    Op::FNeg(a) => {
                        if inst.ty == IrType::F64 {
                            (-f64::from_bits(vals[a.0 as usize] as u64)).to_bits() as i64
                        } else {
                            (-f32::from_bits(vals[a.0 as usize] as u32)).to_bits() as u64 as i64
                        }
                    }
                    Op::FAbs(a) => {
                        if inst.ty == IrType::F64 {
                            f64::from_bits(vals[a.0 as usize] as u64).abs().to_bits() as i64
                        } else {
                            f32::from_bits(vals[a.0 as usize] as u32).abs().to_bits() as u64 as i64
                        }
                    }
                    Op::FMin(a, b) => {
                        eval_fbin(vals[a.0 as usize], vals[b.0 as usize], inst.ty, |x, y| {
                            x.min(y)
                        })
                    }
                    Op::FMax(a, b) => {
                        eval_fbin(vals[a.0 as usize], vals[b.0 as usize], inst.ty, |x, y| {
                            x.max(y)
                        })
                    }
                    Op::FSqrt(a) => {
                        if inst.ty == IrType::F64 {
                            f64::from_bits(vals[a.0 as usize] as u64).sqrt().to_bits() as i64
                        } else {
                            f32::from_bits(vals[a.0 as usize] as u32).sqrt().to_bits() as u64 as i64
                        }
                    }
                    Op::FFloor(a) => {
                        if inst.ty == IrType::F64 {
                            f64::from_bits(vals[a.0 as usize] as u64).floor().to_bits() as i64
                        } else {
                            f32::from_bits(vals[a.0 as usize] as u32).floor().to_bits() as u64 as i64
                        }
                    }
                    Op::FCeil(a) => {
                        if inst.ty == IrType::F64 {
                            f64::from_bits(vals[a.0 as usize] as u64).ceil().to_bits() as i64
                        } else {
                            f32::from_bits(vals[a.0 as usize] as u32).ceil().to_bits() as u64 as i64
                        }
                    }
                    Op::FRound(a) => {
                        if inst.ty == IrType::F64 {
                            f64::from_bits(vals[a.0 as usize] as u64).round().to_bits() as i64
                        } else {
                            f32::from_bits(vals[a.0 as usize] as u32).round().to_bits() as u64 as i64
                        }
                    }
                    Op::FTrunc(a) => {
                        if inst.ty == IrType::F64 {
                            f64::from_bits(vals[a.0 as usize] as u64).trunc().to_bits() as i64
                        } else {
                            f32::from_bits(vals[a.0 as usize] as u32).trunc().to_bits() as u64 as i64
                        }
                    }
                    Op::FFma(a, b, c) => {
                        if inst.ty == IrType::F64 {
                            let fa = f64::from_bits(vals[a.0 as usize] as u64);
                            let fb = f64::from_bits(vals[b.0 as usize] as u64);
                            let fc = f64::from_bits(vals[c.0 as usize] as u64);
                            fa.mul_add(fb, fc).to_bits() as i64
                        } else {
                            let fa = f32::from_bits(vals[a.0 as usize] as u32);
                            let fb = f32::from_bits(vals[b.0 as usize] as u32);
                            let fc = f32::from_bits(vals[c.0 as usize] as u32);
                            fa.mul_add(fb, fc).to_bits() as u64 as i64
                        }
                    }
                    Op::ICmp(cond, a, b) => {
                        let ty = func.val_ty(a);
                        let sa = sext_int(vals[a.0 as usize], ty);
                        let sb = sext_int(vals[b.0 as usize], ty);
                        let ua = zext_int(vals[a.0 as usize], ty);
                        let ub = zext_int(vals[b.0 as usize], ty);
                        let ok = match cond {
                            ICmpCond::Eq => ua == ub,
                            ICmpCond::Ne => ua != ub,
                            ICmpCond::Slt => sa < sb,
                            ICmpCond::Sle => sa <= sb,
                            ICmpCond::Sgt => sa > sb,
                            ICmpCond::Sge => sa >= sb,
                            ICmpCond::Ult => ua < ub,
                            ICmpCond::Ule => ua <= ub,
                            ICmpCond::Ugt => ua > ub,
                            ICmpCond::Uge => ua >= ub,
                        };
                        ok as i64
                    }
                    Op::FCmp(cond, a, b) => {
                        let ty = func.val_ty(a);
                        let (fa, fb) = if ty == IrType::F64 {
                            (
                                f64::from_bits(vals[a.0 as usize] as u64),
                                f64::from_bits(vals[b.0 as usize] as u64),
                            )
                        } else {
                            (
                                f32::from_bits(vals[a.0 as usize] as u32) as f64,
                                f32::from_bits(vals[b.0 as usize] as u32) as f64,
                            )
                        };
                        let ok = match cond {
                            FCmpCond::Eq => fa == fb,
                            FCmpCond::Ne => fa != fb,
                            FCmpCond::Lt => fa < fb,
                            FCmpCond::Le => fa <= fb,
                            FCmpCond::Gt => fa > fb,
                            FCmpCond::Ge => fa >= fb,
                        };
                        ok as i64
                    }
                    Op::SExt(a) => mask_int(sext_int(vals[a.0 as usize], func.val_ty(a)), inst.ty),
                    Op::ZExt(a) => {
                        mask_int(zext_int(vals[a.0 as usize], func.val_ty(a)) as i64, inst.ty)
                    }
                    Op::Trunc(a) => mask_int(vals[a.0 as usize], inst.ty),
                    Op::IntToFloat { src, signed } => {
                        let v = if signed {
                            sext_int(vals[src.0 as usize], func.val_ty(src)) as f64
                        } else {
                            zext_int(vals[src.0 as usize], func.val_ty(src)) as f64
                        };
                        if inst.ty == IrType::F64 {
                            v.to_bits() as i64
                        } else {
                            (v as f32).to_bits() as u64 as i64
                        }
                    }
                    Op::FloatToInt { src, signed } => {
                        let fv = if func.val_ty(src) == IrType::F64 {
                            f64::from_bits(vals[src.0 as usize] as u64)
                        } else {
                            f32::from_bits(vals[src.0 as usize] as u32) as f64
                        };
                        let iv = if signed {
                            fv as i64
                        } else {
                            (fv as u64) as i64
                        };
                        mask_int(iv, inst.ty)
                    }
                    Op::FloatCast(a) => {
                        if inst.ty == IrType::F64 {
                            (f32::from_bits(vals[a.0 as usize] as u32) as f64).to_bits() as i64
                        } else {
                            (f64::from_bits(vals[a.0 as usize] as u64) as f32).to_bits() as u64
                                as i64
                        }
                    }
                    Op::SlotAddr(slot) => slot_addrs[slot.0 as usize],
                    Op::DataAddr(did) | Op::ObjcSelRef(did) | Op::ObjcClassRef(did) | Op::ExternDataAddr(did) => {
                        data_addrs[did.0 as usize]
                    }
                    Op::FnAddr(fid) => fid as i64,
                    Op::Load { ptr, offset }
                    | Op::LoadMeta { ptr, offset }
                    | Op::LoadRelaxed64 { ptr, offset }
                    | Op::VolatileLoad { ptr, offset } => {
                        let addr = (vals[ptr.0 as usize] + offset as i64) as usize;
                        if matches!(inst.ty, IrType::V128(_) | IrType::V256(_)) {
                            let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                            let mut lanes = [0u32; 8];
                            if addr + n * 4 <= mem.len() {
                                for k in 0..n {
                                    let off = addr + k * 4;
                                    lanes[k] = u32::from_le_bytes(mem[off..off + 4].try_into().unwrap());
                                }
                            }
                            vecs[inst.dst.0 as usize] = lanes;
                            0
                        } else {
                            let sz = inst.ty.byte_size() as usize;
                            if addr + sz <= mem.len() {
                                let mut buf = [0u8; 8];
                                buf[..sz].copy_from_slice(&mem[addr..addr + sz]);
                                i64::from_le_bytes(buf)
                            } else {
                                0
                            }
                        }
                    }
                    Op::AtomicLoad { ptr, .. } => {
                        let addr = vals[ptr.0 as usize] as usize;
                        let sz = inst.ty.byte_size() as usize;
                        if addr + sz <= mem.len() {
                            let mut buf = [0u8; 8];
                            buf[..sz].copy_from_slice(&mem[addr..addr + sz]);
                            i64::from_le_bytes(buf)
                        } else {
                            0
                        }
                    }
                    Op::AtomicStore { ptr, val, width, .. } => {
                        let addr = vals[ptr.0 as usize] as usize;
                        let sz = width as usize;
                        let bytes = vals[val.0 as usize].to_le_bytes();
                        if addr + sz <= mem.len() {
                            mem[addr..addr + sz].copy_from_slice(&bytes[..sz]);
                        }
                        0
                    }
                    Op::AtomicCas { ptr, expected, desired, width, .. } => {
                        let addr = vals[ptr.0 as usize] as usize;
                        let sz = width as usize;
                        if addr + sz <= mem.len() {
                            let mut buf = [0u8; 8];
                            buf[..sz].copy_from_slice(&mem[addr..addr + sz]);
                            let mask = if sz == 8 { u64::MAX } else { (1u64 << (sz * 8)) - 1 };
                            let cur = u64::from_le_bytes(buf) & mask;
                            let exp = (vals[expected.0 as usize] as u64) & mask;
                            if cur == exp {
                                let des = vals[desired.0 as usize].to_le_bytes();
                                mem[addr..addr + sz].copy_from_slice(&des[..sz]);
                                1
                            } else {
                                0
                            }
                        } else {
                            0
                        }
                    }
                    Op::AtomicRmw { kind, ptr, val, .. } => {
                        let addr = vals[ptr.0 as usize] as usize;
                        let sz = inst.ty.byte_size() as usize;
                        if addr + sz <= mem.len() {
                            let mut buf = [0u8; 8];
                            buf[..sz].copy_from_slice(&mem[addr..addr + sz]);
                            let old = u64::from_le_bytes(buf);
                            let rhs = vals[val.0 as usize] as u64;
                            let next = match kind {
                                AtomicRmwKind::Swap => rhs,
                                AtomicRmwKind::Add => old.wrapping_add(rhs),
                                AtomicRmwKind::Sub => old.wrapping_sub(rhs),
                                AtomicRmwKind::Or => old | rhs,
                                AtomicRmwKind::And => old & rhs,
                                AtomicRmwKind::Xor => old ^ rhs,
                            };
                            mem[addr..addr + sz].copy_from_slice(&next.to_le_bytes()[..sz]);
                            old as i64
                        } else {
                            0
                        }
                    }
                    Op::Store { ptr, offset, val }
                    | Op::StoreRelaxed64 { ptr, offset, val }
                    | Op::StoreRelease64 { ptr, offset, val }
                    | Op::VolatileStore { ptr, offset, val } => {
                        let addr = (vals[ptr.0 as usize] + offset as i64) as usize;
                        let vty = func.val_ty(val);
                        if matches!(vty, IrType::V128(_) | IrType::V256(_)) {
                            let n = if matches!(vty, IrType::V256(_)) { 8 } else { 4 };
                            let lanes = vecs[val.0 as usize];
                            if addr + n * 4 <= mem.len() {
                                for k in 0..n {
                                    let off = addr + k * 4;
                                    mem[off..off + 4].copy_from_slice(&lanes[k].to_le_bytes());
                                }
                            }
                        } else {
                            let sz = vty.byte_size() as usize;
                            let bytes = vals[val.0 as usize].to_le_bytes();
                            if addr + sz <= mem.len() {
                                mem[addr..addr + sz].copy_from_slice(&bytes[..sz]);
                            }
                        }
                        0
                    }
                    Op::AtomicOrRelaxed64 { ptr, offset, val } => {
                        let addr = (vals[ptr.0 as usize] + offset as i64) as usize;
                        let bits = vals[val.0 as usize] as u64;
                        if addr + 8 <= mem.len() {
                            let mut buf = [0u8; 8];
                            buf.copy_from_slice(&mem[addr..addr + 8]);
                            let cur = u64::from_le_bytes(buf) | bits;
                            mem[addr..addr + 8].copy_from_slice(&cur.to_le_bytes());
                        }
                        0
                    }
                    Op::Memcpy { dst, src, size } => {
                        let d = vals[dst.0 as usize] as usize;
                        let s = vals[src.0 as usize] as usize;
                        let n = size as usize;
                        let tmp = mem[s..s + n].to_vec();
                        mem[d..d + n].copy_from_slice(&tmp);
                        0
                    }
                    Op::MemZero { dst, size } => {
                        let d = vals[dst.0 as usize] as usize;
                        let n = size as usize;
                        mem[d..d + n].fill(0);
                        0
                    }
                    Op::VLoad { ptr, offset } => {
                        let addr = (vals[ptr.0 as usize] + offset as i64) as usize;
                        let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                        let mut lanes = [0u32; 8];
                        for k in 0..n {
                            let off = addr + k * 4;
                            lanes[k] = u32::from_le_bytes(mem[off..off + 4].try_into().unwrap());
                        }
                        vecs[inst.dst.0 as usize] = lanes;
                        0
                    }
                    Op::VStore { ptr, offset, val }
                    | Op::VStreamStore {
                        ptr, offset, val, ..
                    } => {
                        let addr = (vals[ptr.0 as usize] + offset as i64) as usize;
                        let n = if matches!(func.val_ty(val), IrType::V256(_)) { 8 } else { 4 };
                        let lanes = vecs[val.0 as usize];
                        for k in 0..n {
                            let off = addr + k * 4;
                            mem[off..off + 4].copy_from_slice(&lanes[k].to_le_bytes());
                        }
                        0
                    }
                    Op::StoreFence | Op::CpuRelax | Op::AtomicFence(_) => 0,
                    Op::VExtractLane { vec, lane } => {
                        let l = lane as usize;
                        match func.val_ty(vec) {
                            IrType::V128(V128Lane::I8x16) => {
                                let b = crate::asm_interp::v128_to_bytes(vecs[vec.0 as usize]);
                                b[l] as i64
                            }
                            IrType::V128(V128Lane::I16x8) => {
                                let b = crate::asm_interp::v128_to_bytes(vecs[vec.0 as usize]);
                                u16::from_le_bytes([b[l * 2], b[l * 2 + 1]]) as i64
                            }
                            IrType::V128(V128Lane::I32x4 | V128Lane::F32x4) => {
                                let b = crate::asm_interp::v128_to_bytes(vecs[vec.0 as usize]);
                                u32::from_le_bytes([b[l * 4], b[l * 4 + 1], b[l * 4 + 2], b[l * 4 + 3]]) as i64
                            }
                            IrType::V128(V128Lane::I64x2 | V128Lane::F64x2) => {
                                let b = crate::asm_interp::v128_to_bytes(vecs[vec.0 as usize]);
                                let o = l * 8;
                                u64::from_le_bytes([
                                    b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7],
                                ]) as i64
                            }
                            IrType::V256(V256Lane::I8x32) => {
                                let b = crate::asm_interp::v256_to_bytes(vecs[vec.0 as usize]);
                                b[l] as i64
                            }
                            IrType::V256(V256Lane::I16x16) => {
                                let b = crate::asm_interp::v256_to_bytes(vecs[vec.0 as usize]);
                                u16::from_le_bytes([b[l * 2], b[l * 2 + 1]]) as i64
                            }
                            IrType::V256(V256Lane::I32x8 | V256Lane::F32x8) => {
                                vecs[vec.0 as usize][l] as i64
                            }
                            IrType::V256(V256Lane::I64x4 | V256Lane::F64x4) => {
                                let v = vecs[vec.0 as usize];
                                ((v[l * 2] as u64) | ((v[l * 2 + 1] as u64) << 32)) as i64
                            }
                            _ => 0,
                        }
                    }
                    Op::VInsertLane { vec, val, lane } => {
                        let raw = vals[val.0 as usize] as u64;
                        let l = lane as usize;
                        if matches!(inst.ty, IrType::V256(_)) {
                            let mut b = crate::asm_interp::v256_to_bytes(vecs[vec.0 as usize]);
                            match inst.ty {
                                IrType::V256(V256Lane::I8x32) => b[l] = raw as u8,
                                IrType::V256(V256Lane::I16x16) => {
                                    b[l * 2..l * 2 + 2].copy_from_slice(&(raw as u16).to_le_bytes());
                                }
                                IrType::V256(V256Lane::I32x8 | V256Lane::F32x8) => {
                                    b[l * 4..l * 4 + 4].copy_from_slice(&(raw as u32).to_le_bytes());
                                }
                                IrType::V256(V256Lane::I64x4 | V256Lane::F64x4) => {
                                    b[l * 8..l * 8 + 8].copy_from_slice(&raw.to_le_bytes());
                                }
                                _ => {}
                            }
                            vecs[inst.dst.0 as usize] = crate::asm_interp::bytes_to_v256(b);
                        } else {
                            let mut b = crate::asm_interp::v128_to_bytes(vecs[vec.0 as usize]);
                            match inst.ty {
                                IrType::V128(V128Lane::I8x16) => b[l] = raw as u8,
                                IrType::V128(V128Lane::I16x8) => {
                                    b[l * 2..l * 2 + 2].copy_from_slice(&(raw as u16).to_le_bytes());
                                }
                                IrType::V128(V128Lane::I32x4 | V128Lane::F32x4) => {
                                    b[l * 4..l * 4 + 4].copy_from_slice(&(raw as u32).to_le_bytes());
                                }
                                IrType::V128(V128Lane::I64x2 | V128Lane::F64x2) => {
                                    b[l * 8..l * 8 + 8].copy_from_slice(&raw.to_le_bytes());
                                }
                                _ => {}
                            }
                            vecs[inst.dst.0 as usize] = crate::asm_interp::bytes_to_v128(b);
                        }
                        0
                    }
                    Op::AsmOp { op, args_start, argc, imm } => {
                        let s = args_start as usize;
                        let arg_ids = &func.args[s..s + (argc as usize)];
                        crate::asm_interp::eval_asm_op(op, arg_ids, imm, inst.dst, &vals, &mut vecs)?
                    }
                    Op::Arm64LdN {
                        ptr,
                        offset,
                        count,
                        non_temporal,
                    } => {
                        let src = (vals[ptr.0 as usize] + offset as i64) as usize;
                        let mut ch0 = [0u8; 16];
                        if non_temporal {
                            ch0.copy_from_slice(&mem[src..src + 16]);
                        } else {
                            let elem_bytes = match inst.ty {
                                IrType::V128(l) => l.elem_bytes(),
                                _ => 1,
                            };
                            let lanes = 16 / elem_bytes;
                            let c = count as usize;
                            for i in 0..lanes {
                                let off = src + i * c * elem_bytes;
                                ch0[i * elem_bytes..(i + 1) * elem_bytes]
                                    .copy_from_slice(&mem[off..off + elem_bytes]);
                            }
                        }
                        vecs[inst.dst.0 as usize] = crate::asm_interp::bytes_to_v128(ch0);
                        ((non_temporal as i64) << 56) | ((count as i64) << 48) | (src as i64)
                    }
                    Op::Arm64LdNLane { ld, lane } => {
                        let packed = vals[ld.0 as usize];
                        let non_temporal = ((packed >> 56) & 1) != 0;
                        let c = ((packed >> 48) & 0xFF) as usize;
                        let src = (packed & 0xFFFF_FFFF_FFFF) as usize;
                        let mut ch = [0u8; 16];
                        if non_temporal {
                            let off = src + (lane as usize) * 16;
                            ch.copy_from_slice(&mem[off..off + 16]);
                        } else {
                            let elem_bytes = match inst.ty {
                                IrType::V128(l) => l.elem_bytes(),
                                _ => 1,
                            };
                            let lanes = 16 / elem_bytes;
                            for i in 0..lanes {
                                let off = src + (i * c + (lane as usize)) * elem_bytes;
                                ch[i * elem_bytes..(i + 1) * elem_bytes]
                                    .copy_from_slice(&mem[off..off + elem_bytes]);
                            }
                        }
                        vecs[inst.dst.0 as usize] = crate::asm_interp::bytes_to_v128(ch);
                        0
                    }
                    Op::Arm64StN { ptr, offset, vals_start, count } => {
                        let dst = (vals[ptr.0 as usize] + offset as i64) as usize;
                        let s = vals_start as usize;
                        let c = count as usize;
                        let vs = &func.args[s..s + c];
                        let elem_bytes = match func.val_ty(vs[0]) {
                            IrType::V128(l) => l.elem_bytes(),
                            _ => 1,
                        };
                        let lanes = 16 / elem_bytes;
                        let mut chs = [[0u8; 16]; 4];
                        for ch in 0..c {
                            chs[ch] = crate::asm_interp::v128_to_bytes(vecs[vs[ch].0 as usize]);
                        }
                        for i in 0..lanes {
                            for ch in 0..c {
                                let off = dst + (i * c + ch) * elem_bytes;
                                mem[off..off + elem_bytes]
                                    .copy_from_slice(&chs[ch][i * elem_bytes..(i + 1) * elem_bytes]);
                            }
                        }
                        0
                    }
                    Op::VPermuteU8 { lut, idx, .. } => {
                        let la = vecs[lut.0 as usize];
                        let ia = vecs[idx.0 as usize];
                        let mut lb = [0u8; 16];
                        let mut ib = [0u8; 16];
                        for k in 0..4 {
                            lb[k * 4..k * 4 + 4].copy_from_slice(&la[k].to_le_bytes());
                            ib[k * 4..k * 4 + 4].copy_from_slice(&ia[k].to_le_bytes());
                        }
                        let mut out = [0u8; 16];
                        for i in 0..16 {
                            let k = ib[i] as usize;
                            out[i] = if k < 16 { lb[k] } else { 0 };
                        }
                        let mut ov = [0u32; 8];
                        for k in 0..4 {
                            ov[k] = u32::from_le_bytes([
                                out[k * 4],
                                out[k * 4 + 1],
                                out[k * 4 + 2],
                                out[k * 4 + 3],
                            ]);
                        }
                        vecs[inst.dst.0 as usize] = ov;
                        0
                    }
                    Op::VMoveMask(a) => {
                        let la = vecs[a.0 as usize];
                        let mut mask: u32 = 0;
                        match func.val_ty(a) {
                            IrType::V128(V128Lane::I8x16) => {
                                for k in 0..4 {
                                    let b = la[k].to_le_bytes();
                                    for j in 0..4 {
                                        if (b[j] & 0x80) != 0 {
                                            mask |= 1u32 << (k * 4 + j);
                                        }
                                    }
                                }
                            }
                            IrType::V128(V128Lane::I16x8) => {
                                for k in 0..4 {
                                    let b = la[k].to_le_bytes();
                                    if (b[1] & 0x80) != 0 {
                                        mask |= 1u32 << (k * 2);
                                    }
                                    if (b[3] & 0x80) != 0 {
                                        mask |= 1u32 << (k * 2 + 1);
                                    }
                                }
                            }
                            IrType::V128(V128Lane::I64x2 | V128Lane::F64x2) => {
                                if (la[1] & 0x8000_0000) != 0 {
                                    mask |= 1;
                                }
                                if (la[3] & 0x8000_0000) != 0 {
                                    mask |= 2;
                                }
                            }
                            IrType::V256(V256Lane::I8x32) => {
                                for k in 0..8 {
                                    let b = la[k].to_le_bytes();
                                    for j in 0..4 {
                                        if (b[j] & 0x80) != 0 {
                                            mask |= 1u32 << (k * 4 + j);
                                        }
                                    }
                                }
                            }
                            IrType::V256(V256Lane::I64x4 | V256Lane::F64x4) => {
                                for k in 0..4 {
                                    if (la[k * 2 + 1] & 0x8000_0000) != 0 {
                                        mask |= 1u32 << k;
                                    }
                                }
                            }
                            IrType::V256(_) => {
                                for k in 0..8 {
                                    if (la[k] & 0x8000_0000) != 0 {
                                        mask |= 1u32 << k;
                                    }
                                }
                            }
                            _ => {
                                for k in 0..4 {
                                    if (la[k] & 0x8000_0000) != 0 {
                                        mask |= 1u32 << k;
                                    }
                                }
                            }
                        }
                        mask as i64
                    }
                    Op::VSplat(a) => {
                        let raw = vals[a.0 as usize] as u64;
                        let out = match inst.ty {
                            IrType::V128(V128Lane::I8x16) => {
                                let b = raw as u8;
                                let w = u32::from_le_bytes([b, b, b, b]);
                                [w, w, w, w, 0, 0, 0, 0]
                            }
                            IrType::V128(V128Lane::I16x8) => {
                                let h = (raw as u16).to_le_bytes();
                                let w = u32::from_le_bytes([h[0], h[1], h[0], h[1]]);
                                [w, w, w, w, 0, 0, 0, 0]
                            }
                            IrType::V128(V128Lane::I64x2 | V128Lane::F64x2) => {
                                let lo = raw as u32;
                                let hi = (raw >> 32) as u32;
                                [lo, hi, lo, hi, 0, 0, 0, 0]
                            }
                            IrType::V256(V256Lane::I8x32) => {
                                let b = raw as u8;
                                let w = u32::from_le_bytes([b, b, b, b]);
                                [w; 8]
                            }
                            IrType::V256(V256Lane::I16x16) => {
                                let h = (raw as u16).to_le_bytes();
                                let w = u32::from_le_bytes([h[0], h[1], h[0], h[1]]);
                                [w; 8]
                            }
                            IrType::V256(V256Lane::I64x4 | V256Lane::F64x4) => {
                                let lo = raw as u32;
                                let hi = (raw >> 32) as u32;
                                [lo, hi, lo, hi, lo, hi, lo, hi]
                            }
                            IrType::V256(_) => [raw as u32; 8],
                            _ => {
                                let w = raw as u32;
                                [w, w, w, w, 0, 0, 0, 0]
                            }
                        };
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VAdd(a, b)
                    | Op::VSub(a, b)
                    | Op::VMul(a, b)
                    | Op::VDiv(a, b)
                    | Op::VUAddSat(a, b)
                    | Op::VSAddSat(a, b)
                    | Op::VUSubSat(a, b)
                    | Op::VSSubSat(a, b) => {
                        let la = vecs[a.0 as usize];
                        let lb = vecs[b.0 as usize];
                        let mut out = [0u32; 8];
                        match inst.ty {
                            IrType::V128(V128Lane::F32x4) | IrType::V256(V256Lane::F32x8) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    let x = f32::from_bits(la[k]);
                                    let y = f32::from_bits(lb[k]);
                                    let r = match inst.op {
                                        Op::VAdd(..) => x + y,
                                        Op::VSub(..) => x - y,
                                        Op::VMul(..) => x * y,
                                        Op::VDiv(..) => x / y,
                                        _ => 0.0,
                                    };
                                    out[k] = r.to_bits();
                                }
                            }
                            IrType::V128(V128Lane::F64x2) | IrType::V256(V256Lane::F64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = f64::from_bits(
                                        (la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32),
                                    );
                                    let y = f64::from_bits(
                                        (lb[k * 2] as u64) | ((lb[k * 2 + 1] as u64) << 32),
                                    );
                                    let r = match inst.op {
                                        Op::VAdd(..) => x + y,
                                        Op::VSub(..) => x - y,
                                        Op::VMul(..) => x * y,
                                        Op::VDiv(..) => x / y,
                                        _ => 0.0,
                                    };
                                    let rb = r.to_bits();
                                    out[k * 2] = rb as u32;
                                    out[k * 2 + 1] = (rb >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I64x2) | IrType::V256(V256Lane::I64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = (la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32);
                                    let y = (lb[k * 2] as u64) | ((lb[k * 2 + 1] as u64) << 32);
                                    let r = match inst.op {
                                        Op::VAdd(..) => x.wrapping_add(y),
                                        Op::VSub(..) => x.wrapping_sub(y),
                                        Op::VMul(..) => x.wrapping_mul(y),
                                        Op::VUAddSat(..) => x.saturating_add(y),
                                        Op::VUSubSat(..) => x.saturating_sub(y),
                                        Op::VSAddSat(..) => (x as i64).saturating_add(y as i64) as u64,
                                        Op::VSSubSat(..) => (x as i64).saturating_sub(y as i64) as u64,
                                        _ => 0,
                                    };
                                    out[k * 2] = r as u32;
                                    out[k * 2 + 1] = (r >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I8x16) | IrType::V256(V256Lane::I8x32) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let ba = la[k].to_le_bytes();
                                    let bb = lb[k].to_le_bytes();
                                    let mut bo = [0u8; 4];
                                    for j in 0..4 {
                                        bo[j] = match inst.op {
                                            Op::VAdd(..) => ba[j].wrapping_add(bb[j]),
                                            Op::VSub(..) => ba[j].wrapping_sub(bb[j]),
                                            Op::VMul(..) => ba[j].wrapping_mul(bb[j]),
                                            Op::VUAddSat(..) => ba[j].saturating_add(bb[j]),
                                            Op::VUSubSat(..) => ba[j].saturating_sub(bb[j]),
                                            Op::VSAddSat(..) => {
                                                (ba[j] as i8).saturating_add(bb[j] as i8) as u8
                                            }
                                            Op::VSSubSat(..) => {
                                                (ba[j] as i8).saturating_sub(bb[j] as i8) as u8
                                            }
                                            _ => 0,
                                        };
                                    }
                                    out[k] = u32::from_le_bytes(bo);
                                }
                            }
                            IrType::V128(V128Lane::I16x8) | IrType::V256(V256Lane::I16x16) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let ba = la[k].to_le_bytes();
                                    let bb = lb[k].to_le_bytes();
                                    let mut bo = [0u8; 4];
                                    for j in 0..2 {
                                        let x = u16::from_le_bytes([ba[j * 2], ba[j * 2 + 1]]);
                                        let y = u16::from_le_bytes([bb[j * 2], bb[j * 2 + 1]]);
                                        let r = match inst.op {
                                            Op::VAdd(..) => x.wrapping_add(y),
                                            Op::VSub(..) => x.wrapping_sub(y),
                                            Op::VMul(..) => x.wrapping_mul(y),
                                            Op::VUAddSat(..) => x.saturating_add(y),
                                            Op::VUSubSat(..) => x.saturating_sub(y),
                                            Op::VSAddSat(..) => {
                                                (x as i16).saturating_add(y as i16) as u16
                                            }
                                            Op::VSSubSat(..) => {
                                                (x as i16).saturating_sub(y as i16) as u16
                                            }
                                            _ => 0,
                                        };
                                        let rb = r.to_le_bytes();
                                        bo[j * 2] = rb[0];
                                        bo[j * 2 + 1] = rb[1];
                                    }
                                    out[k] = u32::from_le_bytes(bo);
                                }
                            }
                            _ => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    let x = la[k] as i32;
                                    let y = lb[k] as i32;
                                    let r = match inst.op {
                                        Op::VAdd(..) => x.wrapping_add(y) as u32,
                                        Op::VSub(..) => x.wrapping_sub(y) as u32,
                                        Op::VMul(..) => x.wrapping_mul(y) as u32,
                                        Op::VDiv(..) => x.wrapping_div(y) as u32,
                                        Op::VUAddSat(..) => la[k].saturating_add(lb[k]),
                                        Op::VUSubSat(..) => la[k].saturating_sub(lb[k]),
                                        Op::VSAddSat(..) => x.saturating_add(y) as u32,
                                        Op::VSSubSat(..) => x.saturating_sub(y) as u32,
                                        _ => 0,
                                    };
                                    out[k] = r;
                                }
                            }
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VCmp(cc, a, b) => {
                        let la = vecs[a.0 as usize];
                        let lb = vecs[b.0 as usize];
                        let mut out = [0u32; 8];
                        match func.val_ty(a) {
                            IrType::V128(V128Lane::F32x4) | IrType::V256(V256Lane::F32x8) => {
                                let n = if matches!(func.val_ty(a), IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    let x = f32::from_bits(la[k]);
                                    let y = f32::from_bits(lb[k]);
                                    let ok = match cc {
                                        ICmpCond::Eq => x == y,
                                        ICmpCond::Ne => x != y,
                                        ICmpCond::Slt | ICmpCond::Ult => x < y,
                                        ICmpCond::Sle | ICmpCond::Ule => x <= y,
                                        ICmpCond::Sgt | ICmpCond::Ugt => x > y,
                                        ICmpCond::Sge | ICmpCond::Uge => x >= y,
                                    };
                                    out[k] = if ok { u32::MAX } else { 0 };
                                }
                            }
                            IrType::V128(V128Lane::F64x2) | IrType::V256(V256Lane::F64x4) => {
                                let n = if matches!(func.val_ty(a), IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = f64::from_bits(
                                        (la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32),
                                    );
                                    let y = f64::from_bits(
                                        (lb[k * 2] as u64) | ((lb[k * 2 + 1] as u64) << 32),
                                    );
                                    let ok = match cc {
                                        ICmpCond::Eq => x == y,
                                        ICmpCond::Ne => x != y,
                                        ICmpCond::Slt | ICmpCond::Ult => x < y,
                                        ICmpCond::Sle | ICmpCond::Ule => x <= y,
                                        ICmpCond::Sgt | ICmpCond::Ugt => x > y,
                                        ICmpCond::Sge | ICmpCond::Uge => x >= y,
                                    };
                                    let m = if ok { u32::MAX } else { 0 };
                                    out[k * 2] = m;
                                    out[k * 2 + 1] = m;
                                }
                            }
                            IrType::V128(V128Lane::I64x2) | IrType::V256(V256Lane::I64x4) => {
                                let n = if matches!(func.val_ty(a), IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = (la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32);
                                    let y = (lb[k * 2] as u64) | ((lb[k * 2 + 1] as u64) << 32);
                                    let ok = match cc {
                                        ICmpCond::Eq => x == y,
                                        ICmpCond::Ne => x != y,
                                        ICmpCond::Slt => (x as i64) < (y as i64),
                                        ICmpCond::Sle => (x as i64) <= (y as i64),
                                        ICmpCond::Sgt => (x as i64) > (y as i64),
                                        ICmpCond::Sge => (x as i64) >= (y as i64),
                                        ICmpCond::Ult => x < y,
                                        ICmpCond::Ule => x <= y,
                                        ICmpCond::Ugt => x > y,
                                        ICmpCond::Uge => x >= y,
                                    };
                                    let m = if ok { u32::MAX } else { 0 };
                                    out[k * 2] = m;
                                    out[k * 2 + 1] = m;
                                }
                            }
                            IrType::V128(V128Lane::I16x8) | IrType::V256(V256Lane::I16x16) => {
                                let words = if matches!(func.val_ty(a), IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let ba = la[k].to_le_bytes();
                                    let bb = lb[k].to_le_bytes();
                                    let mut bo = [0u8; 4];
                                    for j in 0..2 {
                                        let x = u16::from_le_bytes([ba[j * 2], ba[j * 2 + 1]]);
                                        let y = u16::from_le_bytes([bb[j * 2], bb[j * 2 + 1]]);
                                        let ok = match cc {
                                            ICmpCond::Eq => x == y,
                                            ICmpCond::Ne => x != y,
                                            ICmpCond::Slt => (x as i16) < (y as i16),
                                            ICmpCond::Sle => (x as i16) <= (y as i16),
                                            ICmpCond::Sgt => (x as i16) > (y as i16),
                                            ICmpCond::Sge => (x as i16) >= (y as i16),
                                            ICmpCond::Ult => x < y,
                                            ICmpCond::Ule => x <= y,
                                            ICmpCond::Ugt => x > y,
                                            ICmpCond::Uge => x >= y,
                                        };
                                        let m = if ok { 0xFF } else { 0 };
                                        bo[j * 2] = m;
                                        bo[j * 2 + 1] = m;
                                    }
                                    out[k] = u32::from_le_bytes(bo);
                                }
                            }
                            IrType::V128(V128Lane::I8x16) | IrType::V256(V256Lane::I8x32) => {
                                let words = if matches!(func.val_ty(a), IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let ba = la[k].to_le_bytes();
                                    let bb = lb[k].to_le_bytes();
                                    let mut bo = [0u8; 4];
                                    for j in 0..4 {
                                        let x = ba[j];
                                        let y = bb[j];
                                        let ok = match cc {
                                            ICmpCond::Eq => x == y,
                                            ICmpCond::Ne => x != y,
                                            ICmpCond::Slt => (x as i8) < (y as i8),
                                            ICmpCond::Sle => (x as i8) <= (y as i8),
                                            ICmpCond::Sgt => (x as i8) > (y as i8),
                                            ICmpCond::Sge => (x as i8) >= (y as i8),
                                            ICmpCond::Ult => x < y,
                                            ICmpCond::Ule => x <= y,
                                            ICmpCond::Ugt => x > y,
                                            ICmpCond::Uge => x >= y,
                                        };
                                        bo[j] = if ok { 0xFF } else { 0 };
                                    }
                                    out[k] = u32::from_le_bytes(bo);
                                }
                            }
                            _ => {
                                let n = if matches!(func.val_ty(a), IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    let x = la[k];
                                    let y = lb[k];
                                    let ok = match cc {
                                        ICmpCond::Eq => x == y,
                                        ICmpCond::Ne => x != y,
                                        ICmpCond::Slt => (x as i32) < (y as i32),
                                        ICmpCond::Sle => (x as i32) <= (y as i32),
                                        ICmpCond::Sgt => (x as i32) > (y as i32),
                                        ICmpCond::Sge => (x as i32) >= (y as i32),
                                        ICmpCond::Ult => x < y,
                                        ICmpCond::Ule => x <= y,
                                        ICmpCond::Ugt => x > y,
                                        ICmpCond::Uge => x >= y,
                                    };
                                    out[k] = if ok { u32::MAX } else { 0 };
                                }
                            }
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::Select { cond, a, b } => {
                        if vals[cond.0 as usize] != 0 {
                            vals[a.0 as usize]
                        } else {
                            vals[b.0 as usize]
                        }
                    }
                    Op::VSelect { mask, a, b } => {
                        let lm = vecs[mask.0 as usize];
                        let la = vecs[a.0 as usize];
                        let lb = vecs[b.0 as usize];
                        let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                        let mut out = [0u32; 8];
                        for k in 0..n {
                            out[k] = (la[k] & lm[k]) | (lb[k] & !lm[k]);
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VNeg(a) => {
                        let la = vecs[a.0 as usize];
                        let mut out = [0u32; 8];
                        match inst.ty {
                            IrType::V128(V128Lane::F32x4) | IrType::V256(V256Lane::F32x8) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    out[k] = (-f32::from_bits(la[k])).to_bits();
                                }
                            }
                            IrType::V128(V128Lane::F64x2) | IrType::V256(V256Lane::F64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = f64::from_bits(
                                        (la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32),
                                    );
                                    let rb = (-x).to_bits();
                                    out[k * 2] = rb as u32;
                                    out[k * 2 + 1] = (rb >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I64x2) | IrType::V256(V256Lane::I64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = (la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32);
                                    let r = (x as i64).wrapping_neg() as u64;
                                    out[k * 2] = r as u32;
                                    out[k * 2 + 1] = (r >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I16x8) | IrType::V256(V256Lane::I16x16) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let ba = la[k].to_le_bytes();
                                    let mut bo = [0u8; 4];
                                    for j in 0..2 {
                                        let x = u16::from_le_bytes([ba[j * 2], ba[j * 2 + 1]]);
                                        let rb = (x as i16).wrapping_neg().to_le_bytes();
                                        bo[j * 2] = rb[0];
                                        bo[j * 2 + 1] = rb[1];
                                    }
                                    out[k] = u32::from_le_bytes(bo);
                                }
                            }
                            IrType::V128(V128Lane::I8x16) | IrType::V256(V256Lane::I8x32) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let ba = la[k].to_le_bytes();
                                    let mut bo = [0u8; 4];
                                    for j in 0..4 {
                                        bo[j] = (ba[j] as i8).wrapping_neg() as u8;
                                    }
                                    out[k] = u32::from_le_bytes(bo);
                                }
                            }
                            _ => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    out[k] = (la[k] as i32).wrapping_neg() as u32;
                                }
                            }
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VAnd(a, b) => {
                        let (la, lb) = (vecs[a.0 as usize], vecs[b.0 as usize]);
                        let mut out = [0u32; 8];
                        for k in 0..8 {
                            out[k] = la[k] & lb[k];
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VOr(a, b) => {
                        let (la, lb) = (vecs[a.0 as usize], vecs[b.0 as usize]);
                        let mut out = [0u32; 8];
                        for k in 0..8 {
                            out[k] = la[k] | lb[k];
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VXor(a, b) => {
                        let (la, lb) = (vecs[a.0 as usize], vecs[b.0 as usize]);
                        let mut out = [0u32; 8];
                        for k in 0..8 {
                            out[k] = la[k] ^ lb[k];
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VNot(a) => {
                        let la = vecs[a.0 as usize];
                        let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                        let mut out = [0u32; 8];
                        for k in 0..n {
                            out[k] = !la[k];
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VShlImm(a, imm) | Op::VLShrImm(a, imm) | Op::VAShrImm(a, imm) => {
                        let la = vecs[a.0 as usize];
                        let s = imm as u32;
                        let mut out = [0u32; 8];
                        match inst.ty {
                            IrType::V128(V128Lane::I64x2) | IrType::V256(V256Lane::I64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = (la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32);
                                    let r = match inst.op {
                                        Op::VShlImm(..) => x.wrapping_shl(s),
                                        Op::VLShrImm(..) => x.wrapping_shr(s),
                                        _ => (x as i64).wrapping_shr(s) as u64,
                                    };
                                    out[k * 2] = r as u32;
                                    out[k * 2 + 1] = (r >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I32x4) | IrType::V256(V256Lane::I32x8) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    out[k] = match inst.op {
                                        Op::VShlImm(..) => la[k].wrapping_shl(s),
                                        Op::VLShrImm(..) => la[k].wrapping_shr(s),
                                        _ => (la[k] as i32).wrapping_shr(s) as u32,
                                    };
                                }
                            }
                            IrType::V128(V128Lane::I16x8) | IrType::V256(V256Lane::I16x16) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let mut word = 0u32;
                                    for h in 0..2 {
                                        let x = ((la[k] >> (h * 16)) & 0xFFFF) as u16;
                                        let r = match inst.op {
                                            Op::VShlImm(..) => x.wrapping_shl(s),
                                            Op::VLShrImm(..) => x.wrapping_shr(s),
                                            _ => (x as i16).wrapping_shr(s) as u16,
                                        };
                                        word |= (r as u32) << (h * 16);
                                    }
                                    out[k] = word;
                                }
                            }
                            IrType::V128(V128Lane::I8x16) | IrType::V256(V256Lane::I8x32) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let mut word = 0u32;
                                    for b in 0..4 {
                                        let x = ((la[k] >> (b * 8)) & 0xFF) as u8;
                                        let r = match inst.op {
                                            Op::VShlImm(..) => x.wrapping_shl(s),
                                            Op::VLShrImm(..) => x.wrapping_shr(s),
                                            _ => (x as i8).wrapping_shr(s) as u8,
                                        };
                                        word |= (r as u32) << (b * 8);
                                    }
                                    out[k] = word;
                                }
                            }
                            _ => {}
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VShl(a, b) | Op::VLShr(a, b) | Op::VAShr(a, b) => {
                        let (la, lb) = (vecs[a.0 as usize], vecs[b.0 as usize]);
                        let mut out = [0u32; 8];
                        match inst.ty {
                            IrType::V128(V128Lane::I64x2) | IrType::V256(V256Lane::I64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = (la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32);
                                    let s = ((lb[k * 2] as u64) & 63) as u32;
                                    let r = match inst.op {
                                        Op::VShl(..) => x.wrapping_shl(s),
                                        Op::VLShr(..) => x.wrapping_shr(s),
                                        _ => (x as i64).wrapping_shr(s) as u64,
                                    };
                                    out[k * 2] = r as u32;
                                    out[k * 2 + 1] = (r >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I32x4) | IrType::V256(V256Lane::I32x8) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    let s = lb[k] & 31;
                                    out[k] = match inst.op {
                                        Op::VShl(..) => la[k].wrapping_shl(s),
                                        Op::VLShr(..) => la[k].wrapping_shr(s),
                                        _ => (la[k] as i32).wrapping_shr(s) as u32,
                                    };
                                }
                            }
                            IrType::V128(V128Lane::I16x8) | IrType::V256(V256Lane::I16x16) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let mut word = 0u32;
                                    for h in 0..2 {
                                        let x = ((la[k] >> (h * 16)) & 0xFFFF) as u16;
                                        let s = ((lb[k] >> (h * 16)) & 15) as u32;
                                        let r = match inst.op {
                                            Op::VShl(..) => x.wrapping_shl(s),
                                            Op::VLShr(..) => x.wrapping_shr(s),
                                            _ => (x as i16).wrapping_shr(s) as u16,
                                        };
                                        word |= (r as u32) << (h * 16);
                                    }
                                    out[k] = word;
                                }
                            }
                            IrType::V128(V128Lane::I8x16) | IrType::V256(V256Lane::I8x32) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let mut word = 0u32;
                                    for c in 0..4 {
                                        let x = ((la[k] >> (c * 8)) & 0xFF) as u8;
                                        let s = ((lb[k] >> (c * 8)) & 7) as u32;
                                        let r = match inst.op {
                                            Op::VShl(..) => x.wrapping_shl(s),
                                            Op::VLShr(..) => x.wrapping_shr(s),
                                            _ => (x as i8).wrapping_shr(s) as u8,
                                        };
                                        word |= (r as u32) << (c * 8);
                                    }
                                    out[k] = word;
                                }
                            }
                            _ => {}
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VFma(a, b, c) => {
                        let (la, lb, lc) = (vecs[a.0 as usize], vecs[b.0 as usize], vecs[c.0 as usize]);
                        let mut out = [0u32; 8];
                        match inst.ty {
                            IrType::V128(V128Lane::F32x4) | IrType::V256(V256Lane::F32x8) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    out[k] = f32::from_bits(la[k])
                                        .mul_add(f32::from_bits(lb[k]), f32::from_bits(lc[k]))
                                        .to_bits();
                                }
                            }
                            IrType::V128(V128Lane::F64x2) | IrType::V256(V256Lane::F64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let fa = f64::from_bits((la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32));
                                    let fb = f64::from_bits((lb[k * 2] as u64) | ((lb[k * 2 + 1] as u64) << 32));
                                    let fc = f64::from_bits((lc[k * 2] as u64) | ((lc[k * 2 + 1] as u64) << 32));
                                    let rb = fa.mul_add(fb, fc).to_bits();
                                    out[k * 2] = rb as u32;
                                    out[k * 2 + 1] = (rb >> 32) as u32;
                                }
                            }
                            _ => {}
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VSqrt(a) => {
                        let la = vecs[a.0 as usize];
                        let mut out = [0u32; 8];
                        match inst.ty {
                            IrType::V128(V128Lane::F32x4) | IrType::V256(V256Lane::F32x8) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    out[k] = f32::from_bits(la[k]).sqrt().to_bits();
                                }
                            }
                            IrType::V128(V128Lane::F64x2) | IrType::V256(V256Lane::F64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let fa = f64::from_bits((la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32));
                                    let rb = fa.sqrt().to_bits();
                                    out[k * 2] = rb as u32;
                                    out[k * 2 + 1] = (rb >> 32) as u32;
                                }
                            }
                            _ => {}
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VAbs(a) => {
                        let la = vecs[a.0 as usize];
                        let mut out = [0u32; 8];
                        match inst.ty {
                            IrType::V128(V128Lane::F32x4) | IrType::V256(V256Lane::F32x8) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    out[k] = f32::from_bits(la[k]).abs().to_bits();
                                }
                            }
                            IrType::V128(V128Lane::F64x2) | IrType::V256(V256Lane::F64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let fa = f64::from_bits((la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32));
                                    let rb = fa.abs().to_bits();
                                    out[k * 2] = rb as u32;
                                    out[k * 2 + 1] = (rb >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I64x2) | IrType::V256(V256Lane::I64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = ((la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32)) as i64;
                                    let r = x.wrapping_abs() as u64;
                                    out[k * 2] = r as u32;
                                    out[k * 2 + 1] = (r >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I32x4) | IrType::V256(V256Lane::I32x8) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    out[k] = (la[k] as i32).wrapping_abs() as u32;
                                }
                            }
                            IrType::V128(V128Lane::I16x8) | IrType::V256(V256Lane::I16x16) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let lo = ((la[k] & 0xFFFF) as i16).wrapping_abs() as u16 as u32;
                                    let hi = (((la[k] >> 16) & 0xFFFF) as i16).wrapping_abs() as u16 as u32;
                                    out[k] = lo | (hi << 16);
                                }
                            }
                            IrType::V128(V128Lane::I8x16) | IrType::V256(V256Lane::I8x32) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let mut word = 0u32;
                                    for c in 0..4 {
                                        let x = (((la[k] >> (c * 8)) & 0xFF) as i8).wrapping_abs() as u8;
                                        word |= (x as u32) << (c * 8);
                                    }
                                    out[k] = word;
                                }
                            }
                            _ => {}
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VMin(a, b, unsigned) | Op::VMax(a, b, unsigned) => {
                        let is_min = matches!(inst.op, Op::VMin(..));
                        let (la, lb) = (vecs[a.0 as usize], vecs[b.0 as usize]);
                        let mut out = [0u32; 8];
                        match inst.ty {
                            IrType::V128(V128Lane::F32x4) | IrType::V256(V256Lane::F32x8) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    let (x, y) = (f32::from_bits(la[k]), f32::from_bits(lb[k]));
                                    out[k] = (if is_min { x.min(y) } else { x.max(y) }).to_bits();
                                }
                            }
                            IrType::V128(V128Lane::F64x2) | IrType::V256(V256Lane::F64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = f64::from_bits(
                                        (la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32),
                                    );
                                    let y = f64::from_bits(
                                        (lb[k * 2] as u64) | ((lb[k * 2 + 1] as u64) << 32),
                                    );
                                    let rb = (if is_min { x.min(y) } else { x.max(y) }).to_bits();
                                    out[k * 2] = rb as u32;
                                    out[k * 2 + 1] = (rb >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I64x2) | IrType::V256(V256Lane::I64x4) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 4 } else { 2 };
                                for k in 0..n {
                                    let x = (la[k * 2] as u64) | ((la[k * 2 + 1] as u64) << 32);
                                    let y = (lb[k * 2] as u64) | ((lb[k * 2 + 1] as u64) << 32);
                                    let r = match (is_min, unsigned) {
                                        (true, true) => x.min(y),
                                        (false, true) => x.max(y),
                                        (true, false) => (x as i64).min(y as i64) as u64,
                                        (false, false) => (x as i64).max(y as i64) as u64,
                                    };
                                    out[k * 2] = r as u32;
                                    out[k * 2 + 1] = (r >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I16x8) | IrType::V256(V256Lane::I16x16) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let (ba, bb) = (la[k].to_le_bytes(), lb[k].to_le_bytes());
                                    let mut bo = [0u8; 4];
                                    for j in 0..2 {
                                        let x = u16::from_le_bytes([ba[j * 2], ba[j * 2 + 1]]);
                                        let y = u16::from_le_bytes([bb[j * 2], bb[j * 2 + 1]]);
                                        let r = match (is_min, unsigned) {
                                            (true, true) => x.min(y),
                                            (false, true) => x.max(y),
                                            (true, false) => (x as i16).min(y as i16) as u16,
                                            (false, false) => (x as i16).max(y as i16) as u16,
                                        };
                                        let rb = r.to_le_bytes();
                                        bo[j * 2] = rb[0];
                                        bo[j * 2 + 1] = rb[1];
                                    }
                                    out[k] = u32::from_le_bytes(bo);
                                }
                            }
                            IrType::V128(V128Lane::I8x16) | IrType::V256(V256Lane::I8x32) => {
                                let words = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..words {
                                    let (ba, bb) = (la[k].to_le_bytes(), lb[k].to_le_bytes());
                                    let mut bo = [0u8; 4];
                                    for j in 0..4 {
                                        let (x, y) = (ba[j], bb[j]);
                                        bo[j] = match (is_min, unsigned) {
                                            (true, true) => x.min(y),
                                            (false, true) => x.max(y),
                                            (true, false) => (x as i8).min(y as i8) as u8,
                                            (false, false) => (x as i8).max(y as i8) as u8,
                                        };
                                    }
                                    out[k] = u32::from_le_bytes(bo);
                                }
                            }
                            _ => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    let (x, y) = (la[k], lb[k]);
                                    out[k] = match (is_min, unsigned) {
                                        (true, true) => x.min(y),
                                        (false, true) => x.max(y),
                                        (true, false) => (x as i32).min(y as i32) as u32,
                                        (false, false) => (x as i32).max(y as i32) as u32,
                                    };
                                }
                            }
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VStep(base) => {
                        let b = vals[base.0 as usize] as u64;
                        let mut out = [0u32; 8];
                        match inst.ty {
                            IrType::V128(V128Lane::I64x2) => {
                                for k in 0..2 {
                                    let v = b.wrapping_add(k as u64);
                                    out[k * 2] = v as u32;
                                    out[k * 2 + 1] = (v >> 32) as u32;
                                }
                            }
                            IrType::V128(V128Lane::I16x8) => {
                                let mut bytes = [0u8; 16];
                                for k in 0..8 {
                                    let v = (b as u16).wrapping_add(k as u16).to_le_bytes();
                                    bytes[k * 2] = v[0];
                                    bytes[k * 2 + 1] = v[1];
                                }
                                for k in 0..4 {
                                    out[k] = u32::from_le_bytes(
                                        bytes[k * 4..k * 4 + 4].try_into().unwrap(),
                                    );
                                }
                            }
                            IrType::V128(V128Lane::I8x16) => {
                                let mut bytes = [0u8; 16];
                                for k in 0..16 {
                                    bytes[k] = (b as u8).wrapping_add(k as u8);
                                }
                                for k in 0..4 {
                                    out[k] = u32::from_le_bytes(
                                        bytes[k * 4..k * 4 + 4].try_into().unwrap(),
                                    );
                                }
                            }
                            _ => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    out[k] = (b as u32).wrapping_add(k as u32);
                                }
                            }
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VLoadExtend {
                        ptr,
                        offset,
                        src_bytes,
                        signed,
                    } => {
                        let addr = (vals[ptr.0 as usize] + offset as i64) as usize;
                        let (n, db, words) = match inst.ty {
                            IrType::V128(lane) => (lane.lanes(), lane.elem_bytes(), 4),
                            IrType::V256(_) => (8, 4, 8),
                            _ => return Err("VLoadExtend requires vector result".into()),
                        };
                        let sb = src_bytes as usize;
                        let mut bytes = [0u8; 32];
                        for k in 0..n {
                            let off = addr + k * sb;
                            let v64: u64 = match (sb, signed) {
                                (1, false) => mem[off] as u64,
                                (1, true) => (mem[off] as i8) as i64 as u64,
                                (2, false) => u16::from_le_bytes([mem[off], mem[off + 1]]) as u64,
                                (2, true) => {
                                    i16::from_le_bytes([mem[off], mem[off + 1]]) as i64 as u64
                                }
                                (4, false) => {
                                    u32::from_le_bytes(mem[off..off + 4].try_into().unwrap()) as u64
                                }
                                (4, true) => {
                                    i32::from_le_bytes(mem[off..off + 4].try_into().unwrap())
                                        as i64 as u64
                                }
                                _ => 0,
                            };
                            bytes[k * db..k * db + db].copy_from_slice(&v64.to_le_bytes()[..db]);
                        }
                        let mut out = [0u32; 8];
                        for k in 0..words {
                            out[k] = u32::from_le_bytes(bytes[k * 4..k * 4 + 4].try_into().unwrap());
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VTruncStore {
                        ptr,
                        offset,
                        val,
                        dst_bytes,
                    } => {
                        let addr = (vals[ptr.0 as usize] + offset as i64) as usize;
                        let (n, sb, words) = match func.val_ty(val) {
                            IrType::V128(lane) => (lane.lanes(), lane.elem_bytes(), 4),
                            IrType::V256(_) => (8, 4, 8),
                            _ => return Err("VTruncStore requires vector value".into()),
                        };
                        let db = dst_bytes as usize;
                        let lv = vecs[val.0 as usize];
                        let mut src = [0u8; 32];
                        for k in 0..words {
                            src[k * 4..k * 4 + 4].copy_from_slice(&lv[k].to_le_bytes());
                        }
                        for k in 0..n {
                            let off = addr + k * db;
                            mem[off..off + db].copy_from_slice(&src[k * sb..k * sb + db]);
                        }
                        0
                    }
                    Op::VCast { val, signed } => {
                        let lv = vecs[val.0 as usize];
                        let mut out = [0u32; 8];
                        match (func.val_ty(val), inst.ty) {
                            (IrType::V128(V128Lane::I32x4), IrType::V128(V128Lane::F32x4))
                            | (IrType::V256(V256Lane::I32x8), IrType::V256(V256Lane::F32x8)) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    let f = if signed {
                                        (lv[k] as i32) as f32
                                    } else {
                                        lv[k] as f32
                                    };
                                    out[k] = f.to_bits();
                                }
                            }
                            (IrType::V128(V128Lane::F32x4), IrType::V128(V128Lane::I32x4))
                            | (IrType::V256(V256Lane::F32x8), IrType::V256(V256Lane::I32x8)) => {
                                let n = if matches!(inst.ty, IrType::V256(_)) { 8 } else { 4 };
                                for k in 0..n {
                                    let f = f32::from_bits(lv[k]);
                                    out[k] = if signed {
                                        (f as i32) as u32
                                    } else {
                                        f as u32
                                    };
                                }
                            }
                            (IrType::V128(V128Lane::I64x2), IrType::V128(V128Lane::F64x2)) => {
                                for k in 0..2 {
                                    let u = (lv[k * 2] as u64) | ((lv[k * 2 + 1] as u64) << 32);
                                    let f = if signed {
                                        (u as i64) as f64
                                    } else {
                                        u as f64
                                    };
                                    let rb = f.to_bits();
                                    out[k * 2] = rb as u32;
                                    out[k * 2 + 1] = (rb >> 32) as u32;
                                }
                            }
                            (IrType::V128(V128Lane::F64x2), IrType::V128(V128Lane::I64x2)) => {
                                for k in 0..2 {
                                    let f = f64::from_bits(
                                        (lv[k * 2] as u64) | ((lv[k * 2 + 1] as u64) << 32),
                                    );
                                    let u = if signed {
                                        (f as i64) as u64
                                    } else {
                                        f as u64
                                    };
                                    out[k * 2] = u as u32;
                                    out[k * 2 + 1] = (u >> 32) as u32;
                                }
                            }
                            _ => out = lv,
                        }
                        vecs[inst.dst.0 as usize] = out;
                        0
                    }
                    Op::VReduce { op, val, unsigned } => {
                        let la = vecs[val.0 as usize];
                        match func.val_ty(val) {
                            IrType::V128(V128Lane::F32x4) | IrType::V256(V256Lane::F32x8) => {
                                let combine = |x: f32, y: f32| match op {
                                    VReduceOp::Sum => x + y,
                                    VReduceOp::Prod => x * y,
                                    VReduceOp::Min => x.min(y),
                                    VReduceOp::Max => x.max(y),
                                    _ => x,
                                };
                                let is_v256 = matches!(func.val_ty(val), IrType::V256(_));
                                let mut w = [
                                    f32::from_bits(la[0]),
                                    f32::from_bits(la[1]),
                                    f32::from_bits(la[2]),
                                    f32::from_bits(la[3]),
                                ];
                                if is_v256 {
                                    for k in 0..4 {
                                        w[k] = combine(w[k], f32::from_bits(la[k + 4]));
                                    }
                                }
                                let res = if is_v256 {
                                    combine(combine(w[0], w[2]), combine(w[1], w[3]))
                                } else {
                                    combine(combine(w[0], w[1]), combine(w[2], w[3]))
                                };
                                res.to_bits() as u64 as i64
                            }
                            IrType::V128(V128Lane::F64x2) => {
                                let x = f64::from_bits((la[0] as u64) | ((la[1] as u64) << 32));
                                let y = f64::from_bits((la[2] as u64) | ((la[3] as u64) << 32));
                                let r = match op {
                                    VReduceOp::Sum => x + y,
                                    VReduceOp::Prod => x * y,
                                    VReduceOp::Min => x.min(y),
                                    VReduceOp::Max => x.max(y),
                                    _ => x,
                                };
                                r.to_bits() as i64
                            }
                            IrType::V128(V128Lane::I64x2) => {
                                let x = (la[0] as u64) | ((la[1] as u64) << 32);
                                let y = (la[2] as u64) | ((la[3] as u64) << 32);
                                let r = match op {
                                    VReduceOp::Sum => x.wrapping_add(y),
                                    VReduceOp::Prod => x.wrapping_mul(y),
                                    VReduceOp::Min => {
                                        if unsigned {
                                            x.min(y)
                                        } else {
                                            (x as i64).min(y as i64) as u64
                                        }
                                    }
                                    VReduceOp::Max => {
                                        if unsigned {
                                            x.max(y)
                                        } else {
                                            (x as i64).max(y as i64) as u64
                                        }
                                    }
                                    VReduceOp::BitOr => x | y,
                                    VReduceOp::BitAnd => x & y,
                                };
                                r as i64
                            }
                            IrType::V128(V128Lane::I16x8) => {
                                let mut lanes = [0u16; 8];
                                for k in 0..4 {
                                    let b = la[k].to_le_bytes();
                                    lanes[k * 2] = u16::from_le_bytes([b[0], b[1]]);
                                    lanes[k * 2 + 1] = u16::from_le_bytes([b[2], b[3]]);
                                }
                                let combine = |x: u16, y: u16| match op {
                                    VReduceOp::Sum => x.wrapping_add(y),
                                    VReduceOp::Prod => x.wrapping_mul(y),
                                    VReduceOp::Min => {
                                        if unsigned {
                                            x.min(y)
                                        } else {
                                            (x as i16).min(y as i16) as u16
                                        }
                                    }
                                    VReduceOp::Max => {
                                        if unsigned {
                                            x.max(y)
                                        } else {
                                            (x as i16).max(y as i16) as u16
                                        }
                                    }
                                    VReduceOp::BitOr => x | y,
                                    VReduceOp::BitAnd => x & y,
                                };
                                let mut n = 8usize;
                                while n > 1 {
                                    n >>= 1;
                                    for k in 0..n {
                                        lanes[k] = combine(lanes[k * 2], lanes[k * 2 + 1]);
                                    }
                                }
                                lanes[0] as i64
                            }
                            IrType::V128(V128Lane::I8x16) => {
                                let mut lanes = [0u8; 16];
                                for k in 0..4 {
                                    let b = la[k].to_le_bytes();
                                    lanes[k * 4..k * 4 + 4].copy_from_slice(&b);
                                }
                                let combine = |x: u8, y: u8| match op {
                                    VReduceOp::Sum => x.wrapping_add(y),
                                    VReduceOp::Prod => x.wrapping_mul(y),
                                    VReduceOp::Min => {
                                        if unsigned {
                                            x.min(y)
                                        } else {
                                            (x as i8).min(y as i8) as u8
                                        }
                                    }
                                    VReduceOp::Max => {
                                        if unsigned {
                                            x.max(y)
                                        } else {
                                            (x as i8).max(y as i8) as u8
                                        }
                                    }
                                    VReduceOp::BitOr => x | y,
                                    VReduceOp::BitAnd => x & y,
                                };
                                let mut n = 16usize;
                                while n > 1 {
                                    n >>= 1;
                                    for k in 0..n {
                                        lanes[k] = combine(lanes[k * 2], lanes[k * 2 + 1]);
                                    }
                                }
                                lanes[0] as i64
                            }
                            _ => {
                                let combine = |x: u32, y: u32| match op {
                                    VReduceOp::Sum => x.wrapping_add(y),
                                    VReduceOp::Prod => x.wrapping_mul(y),
                                    VReduceOp::Min => {
                                        if unsigned {
                                            x.min(y)
                                        } else {
                                            (x as i32).min(y as i32) as u32
                                        }
                                    }
                                    VReduceOp::Max => {
                                        if unsigned {
                                            x.max(y)
                                        } else {
                                            (x as i32).max(y as i32) as u32
                                        }
                                    }
                                    VReduceOp::BitOr => x | y,
                                    VReduceOp::BitAnd => x & y,
                                };
                                let a01 = combine(la[0], la[1]);
                                let a23 = combine(la[2], la[3]);
                                let lo = combine(a01, a23);
                                let res = if matches!(func.val_ty(val), IrType::V256(_)) {
                                    let a45 = combine(la[4], la[5]);
                                    let a67 = combine(la[6], la[7]);
                                    combine(lo, combine(a45, a67))
                                } else {
                                    lo
                                };
                                res as i64
                            }
                        }
                    }
                    Op::Call { target_fn, args, .. } => {
                        let cargs: Vec<i64> = func.args[args.as_usize()]
                            .iter()
                            .map(|a| vals[a.0 as usize])
                            .collect();
                        let cvecs: Vec<[u32; 8]> = func.args[args.as_usize()]
                            .iter()
                            .map(|a| vecs[a.0 as usize])
                            .collect();
                        let (r, rv) = interp_call(
                            funcs,
                            data_addrs,
                            target_fn as usize,
                            &cargs,
                            &cvecs,
                            mem,
                            depth + 1,
                        )?;
                        last_rets = r;
                        last_ret_vecs = rv;
                        if inst.dst != ValueId::NONE {
                            if let Some(&v0) = last_ret_vecs.first() {
                                vecs[inst.dst.0 as usize] = v0;
                            }
                        }
                        last_rets.first().copied().unwrap_or(0)
                    }
                    Op::CallIndirect { callee, args, .. } => {
                        let target_fn = vals[callee.0 as usize] as usize;
                        let cargs: Vec<i64> = func.args[args.as_usize()]
                            .iter()
                            .map(|a| vals[a.0 as usize])
                            .collect();
                        let cvecs: Vec<[u32; 8]> = func.args[args.as_usize()]
                            .iter()
                            .map(|a| vecs[a.0 as usize])
                            .collect();
                        let (r, rv) = interp_call(
                            funcs,
                            data_addrs,
                            target_fn,
                            &cargs,
                            &cvecs,
                            mem,
                            depth + 1,
                        )?;
                        last_rets = r;
                        last_ret_vecs = rv;
                        if inst.dst != ValueId::NONE {
                            if let Some(&v0) = last_ret_vecs.first() {
                                vecs[inst.dst.0 as usize] = v0;
                            }
                        }
                        last_rets.first().copied().unwrap_or(0)
                    }
                    Op::CallRuntime { func: rt, args } => {
                        let cargs: Vec<i64> = func.args[args.as_usize()]
                            .iter()
                            .map(|a| vals[a.0 as usize])
                            .collect();
                        match rt {
                            crate::runtime::RuntimeFn::ParFor => {
                                let count = cargs[0];
                                let env_ptr = cargs[3];
                                let thunk_fn = cargs[4] as usize;
                                if count > 0 {
                                    interp_call(
                                        funcs,
                                        data_addrs,
                                        thunk_fn,
                                        &[0, 0, count, env_ptr],
                                        &[],
                                        mem,
                                        depth + 1,
                                    )?;
                                    1
                                } else {
                                    0
                                }
                            }
                            crate::runtime::RuntimeFn::ParallelRun => {
                                let n = cargs[0] as usize;
                                let env_ptr = cargs[1];
                                let thunks_addr = cargs[2] as usize;
                                for k in 0..n {
                                    let off = thunks_addr + k * 8;
                                    let fid = u64::from_le_bytes(
                                        mem[off..off + 8].try_into().unwrap(),
                                    ) as usize;
                                    interp_call(
                                        funcs,
                                        data_addrs,
                                        fid,
                                        &[env_ptr],
                                        &[],
                                        mem,
                                        depth + 1,
                                    )?;
                                }
                                0
                            }
                            crate::runtime::RuntimeFn::TaskSpawn => {
                                let thunk_fn = cargs[0] as usize;
                                let env_ptr = cargs[1];
                                let ret_size = (cargs[3] as usize).max(8);
                                let out_addr = mem.len();
                                mem.resize(out_addr + ret_size, 0);
                                interp_call(
                                    funcs,
                                    data_addrs,
                                    thunk_fn,
                                    &[env_ptr, out_addr as i64],
                                    &[],
                                    mem,
                                    depth + 1,
                                )?;
                                out_addr as i64
                            }
                            crate::runtime::RuntimeFn::TaskJoin => {
                                let task_addr = cargs[0] as usize;
                                let out_addr = cargs[1] as usize;
                                let ret_size = cargs[2] as usize;
                                if ret_size > 0 && task_addr + ret_size <= mem.len() {
                                    let tmp = mem[task_addr..task_addr + ret_size].to_vec();
                                    mem[out_addr..out_addr + ret_size].copy_from_slice(&tmp);
                                }
                                0
                            }
                            crate::runtime::RuntimeFn::TaskTryTake => {
                                let task_addr = cargs[0] as usize;
                                let out_addr = cargs[1] as usize;
                                let ret_size = cargs[2] as usize;
                                if ret_size > 0 && task_addr + ret_size <= mem.len() {
                                    let tmp = mem[task_addr..task_addr + ret_size].to_vec();
                                    mem[out_addr..out_addr + ret_size].copy_from_slice(&tmp);
                                }
                                1
                            }
                            crate::runtime::RuntimeFn::TaskCancel
                            | crate::runtime::RuntimeFn::TaskIsCancelled
                            | crate::runtime::RuntimeFn::TaskDrop => 0,
                            _ => interp_runtime(rt, &cargs)?,
                        }
                    }
                    Op::CallRet(idx) => {
                        if let Some(&v) = last_ret_vecs.get(idx as usize) {
                            vecs[inst.dst.0 as usize] = v;
                        }
                        last_rets.get(idx as usize).copied().unwrap_or(0)
                    }
                    Op::TrapBounds { idx, len, loc_id } => {
                        let iv = vals[idx.0 as usize] as u64;
                        let lv = vals[len.0 as usize] as u64;
                        let oob = if (loc_id & TRAP_BOUNDS_ULE) != 0 {
                            iv > lv
                        } else {
                            iv >= lv
                        };
                        if oob {
                            let tl = func.trap_locs[(loc_id & !TRAP_BOUNDS_ULE) as usize];
                            if tl.contract_did != DataId(u32::MAX) {
                                let msg = data_addrs
                                    .get(tl.contract_did.0 as usize)
                                    .and_then(|&off| mem.get(off as usize..))
                                    .and_then(|b| {
                                        let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
                                        std::str::from_utf8(&b[..end]).ok()
                                    })
                                    .unwrap_or("contract violation");
                                return Err(format!("trap: {msg}"));
                            }
                            return Err("trap: index out of bounds".into());
                        }
                        0
                    }
                    Op::Assume { .. } | Op::SlotDead(_) => 0,
                    Op::Trap => return Err("trap executed".into()),
                };
                if inst.dst != ValueId::NONE {
                    vals[inst.dst.0 as usize] = res;
                }
            }

            match block.term {
                Term::Br { target, args } => {
                    next_vals.clear();
                    next_vecs.clear();
                    for &a in &func.args[args.as_usize()] {
                        next_vals.push(vals[a.0 as usize]);
                        next_vecs.push(vecs[a.0 as usize]);
                    }
                    let tb = &func.blocks[target.0 as usize];
                    for (i, &p) in func.block_params[tb.params_range()].iter().enumerate() {
                        vals[p.0 as usize] = next_vals[i];
                        vecs[p.0 as usize] = next_vecs[i];
                    }
                    bb = target;
                }
                Term::BrIf {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    let (target, args) = if vals[cond.0 as usize] != 0 {
                        (then_bb, then_args)
                    } else {
                        (else_bb, else_args)
                    };
                    next_vals.clear();
                    next_vecs.clear();
                    for &a in &func.args[args.as_usize()] {
                        next_vals.push(vals[a.0 as usize]);
                        next_vecs.push(vecs[a.0 as usize]);
                    }
                    let tb = &func.blocks[target.0 as usize];
                    for (i, &p) in func.block_params[tb.params_range()].iter().enumerate() {
                        vals[p.0 as usize] = next_vals[i];
                        vecs[p.0 as usize] = next_vecs[i];
                    }
                    bb = target;
                }
                Term::Ret(args) => {
                    let out: Vec<i64> = func.args[args.as_usize()]
                        .iter()
                        .map(|v| vals[v.0 as usize])
                        .collect();
                    let out_v: Vec<[u32; 8]> = func.args[args.as_usize()]
                        .iter()
                        .map(|v| vecs[v.0 as usize])
                        .collect();
                    mem.truncate(mem_base);
                    return Ok((out, out_v));
                }
                Term::TailCall { target_fn, args, .. } => {
                    cur_args = func.args[args.as_usize()]
                        .iter()
                        .map(|a| vals[a.0 as usize])
                        .collect();
                    cur_vecs = func.args[args.as_usize()]
                        .iter()
                        .map(|a| vecs[a.0 as usize])
                        .collect();
                    mem.truncate(mem_base);
                    cur_fn_idx = target_fn as usize;
                    continue 'tail;
                }
                Term::Unreachable | Term::None => {
                    return Err("reached unreachable terminator".into());
                }
            }
        }
    }
}

#[inline]
fn mask_int(v: i64, ty: IrType) -> i64 {
    match ty {
        IrType::I8 => (v as u8) as i64,
        IrType::I16 => (v as u16) as i64,
        IrType::I32 => (v as u32) as i64,
        _ => v,
    }
}

#[inline]
fn sext_int(v: i64, ty: IrType) -> i64 {
    match ty {
        IrType::I8 => (v as i8) as i64,
        IrType::I16 => (v as i16) as i64,
        IrType::I32 => (v as i32) as i64,
        _ => v,
    }
}

#[inline]
fn zext_int(v: i64, ty: IrType) -> u64 {
    match ty {
        IrType::I8 => (v as u8) as u64,
        IrType::I16 => (v as u16) as u64,
        IrType::I32 => (v as u32) as u64,
        _ => v as u64,
    }
}

#[inline]
fn eval_fbin(a: i64, b: i64, ty: IrType, f: impl FnOnce(f64, f64) -> f64) -> i64 {
    if ty == IrType::F64 {
        f(f64::from_bits(a as u64), f64::from_bits(b as u64)).to_bits() as i64
    } else {
        let r = f(
            f32::from_bits(a as u32) as f64,
            f32::from_bits(b as u32) as f64,
        ) as f32;
        r.to_bits() as u64 as i64
    }
}

fn interp_runtime(rt: crate::runtime::RuntimeFn, args: &[i64]) -> Result<i64, String> {
    use crate::runtime::RuntimeFn;
    let f = |i: usize| f64::from_bits(args[i] as u64);
    Ok(match rt {
        RuntimeFn::MathSin => f(0).sin().to_bits() as i64,
        RuntimeFn::MathCos => f(0).cos().to_bits() as i64,
        RuntimeFn::MathTan => f(0).tan().to_bits() as i64,
        RuntimeFn::MathAsin => f(0).asin().to_bits() as i64,
        RuntimeFn::MathAcos => f(0).acos().to_bits() as i64,
        RuntimeFn::MathAtan => f(0).atan().to_bits() as i64,
        RuntimeFn::MathAtan2 => f(0).atan2(f(1)).to_bits() as i64,
        RuntimeFn::MathSqrt => f(0).sqrt().to_bits() as i64,
        RuntimeFn::MathPow => f(0).powf(f(1)).to_bits() as i64,
        RuntimeFn::MathFloor => f(0).floor().to_bits() as i64,
        RuntimeFn::MathCeil => f(0).ceil().to_bits() as i64,
        RuntimeFn::MathRound => f(0).round().to_bits() as i64,
        RuntimeFn::MathTrunc => f(0).trunc().to_bits() as i64,
        RuntimeFn::MathExp => f(0).exp().to_bits() as i64,
        RuntimeFn::MathLog => f(0).ln().to_bits() as i64,
        RuntimeFn::MathLog10 => f(0).log10().to_bits() as i64,
        RuntimeFn::MathSinf => f32::from_bits(args[0] as u32).sin().to_bits() as i64,
        RuntimeFn::MathCosf => f32::from_bits(args[0] as u32).cos().to_bits() as i64,
        RuntimeFn::MathTanf => f32::from_bits(args[0] as u32).tan().to_bits() as i64,
        RuntimeFn::MathAsinf => f32::from_bits(args[0] as u32).asin().to_bits() as i64,
        RuntimeFn::MathAcosf => f32::from_bits(args[0] as u32).acos().to_bits() as i64,
        RuntimeFn::MathAtanf => f32::from_bits(args[0] as u32).atan().to_bits() as i64,
        RuntimeFn::MathAtan2f => f32::from_bits(args[0] as u32).atan2(f32::from_bits(args[1] as u32)).to_bits() as i64,
        RuntimeFn::MathPowf => f32::from_bits(args[0] as u32).powf(f32::from_bits(args[1] as u32)).to_bits() as i64,
        RuntimeFn::MathExpf => f32::from_bits(args[0] as u32).exp().to_bits() as i64,
        RuntimeFn::MathLogf => f32::from_bits(args[0] as u32).ln().to_bits() as i64,
        RuntimeFn::MathLog10f => f32::from_bits(args[0] as u32).log10().to_bits() as i64,
        RuntimeFn::ClockCycles => crate::runtime::rt_clock_cycles() as i64,
        RuntimeFn::ClockNanos => crate::runtime::rt_clock_nanos() as i64,
        RuntimeFn::ClockSeconds => crate::runtime::rt_clock_seconds().to_bits() as i64,
        RuntimeFn::ClockUnixSeconds => crate::runtime::rt_clock_unix_seconds(),
        RuntimeFn::ClockUtcOffset => crate::runtime::rt_clock_utc_offset(),
        RuntimeFn::ClockFrequency => crate::runtime::rt_clock_frequency() as i64,
        RuntimeFn::TimerOverhead => crate::runtime::rt_timer_overhead() as i64,
        RuntimeFn::ProfileEnter | RuntimeFn::ProfileExit => 0,
        RuntimeFn::PrintI64
        | RuntimeFn::PrintU64
        | RuntimeFn::PrintF64
        | RuntimeFn::PrintBool
        | RuntimeFn::PrintChar
        | RuntimeFn::PrintStr
        | RuntimeFn::PrintDebugVal
        | RuntimeFn::PrintNewline
        | RuntimeFn::PrintSpace => 0,
        RuntimeFn::TrapBounds | RuntimeFn::TrapBoundsAt | RuntimeFn::TrapBoundsLoc => {
            return Err("trap: index out of bounds".into())
        }
        RuntimeFn::TrapContractLoc => {
            return Err("trap: contract violation".into())
        }
        RuntimeFn::TrapDivZero => return Err("trap: division by zero".into()),
        RuntimeFn::TrapOverflow => return Err("trap: integer overflow".into()),
        RuntimeFn::TrapUtf8 | RuntimeFn::TrapUtf8Loc => {
            return Err("trap: invalid UTF-8 char boundary".into())
        }
        _ => return Err(format!("runtime fn {rt:?} requires native execution")),
    })
}

// ---------------------------------------------------------------------------
// Wei et al. Loop Detection + Loop-Grouped RPO Layout (Zero-Allocation Scratch)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoopInfo {
    /// BlockId of the loop header (`0` for the virtual root loop `loops[0]`).
    pub header: u32,
    /// Parent loop index in `LoopForest::loops` (`0` for root and top-level loops).
    pub parent: u32,
    /// Inclusive start index in `LoopForest::layout`.
    pub begin: u32,
    /// Exclusive end index in `LoopForest::layout`.
    pub end: u32,
    /// Nesting depth (`0` for root, `1` for outermost loops, etc.).
    pub depth: u8,
    /// True when Wei et al. detected a non-header re-entry into this loop.
    pub irreducible: bool,
}

impl LoopInfo {
    #[inline]
    pub const fn contains_lpos(self, lpos: u32) -> bool {
        lpos >= self.begin && lpos < self.end
    }
}

/// Reusable linear-time loop forest and loop-grouped RPO layout.
/// Shared by IR loop passes (`pass_loop_bce`, `pass_licm`) and register allocation liveness.
#[derive(Debug, Default)]
pub struct LoopForest {
    /// Block indices in loop-grouped RPO order (reachable blocks `0..num_reachable`,
    /// followed by any unreachable blocks so every block has a layout slot).
    pub layout: Vec<u32>,
    pub num_reachable: usize,
    /// Inverse map: `block_lpos[bi]` = index in `layout`.
    pub block_lpos: Vec<u32>,
    /// `layout_loop[li]` = innermost loop index in `loops` for `layout[li]` (`0` = root).
    pub layout_loop: Vec<u32>,
    /// `block_depth[bi]` = loop nesting depth of block `bi` (`0` outside loops).
    pub block_depth: Vec<u8>,
    /// Pre-order loop tree (`parent < child`); `loops[0]` is the virtual root `[0..num_reachable)`.
    pub loops: Vec<LoopInfo>,

    // Internal reusable scratch buffers.
    dfsp_pos: Vec<u32>,
    iloop_header: Vec<u32>,
    flags: Vec<u8>,
    postorder: Vec<u32>,
    dfs_stack: Vec<(u32, u8)>,
    header_loop_id: Vec<u32>,
    child_head: Vec<u32>,
    child_tail: Vec<u32>,
    child_next: Vec<u32>,
    emit_stack: Vec<(u32, u32)>,
}

impl LoopForest {
    pub fn clear(&mut self) {
        self.layout.clear();
        self.num_reachable = 0;
        self.block_lpos.clear();
        self.layout_loop.clear();
        self.block_depth.clear();
        self.loops.clear();
    }

    /// Populates `LoopForest` directly from a precomputed acyclic RPO order (O(B), zero DFS/Tarjan).
    pub fn set_acyclic_rpo(&mut self, rpo: &[u32], nblocks: usize) {
        self.layout.clear();
        self.layout.extend_from_slice(rpo);
        self.num_reachable = rpo.len();
        self.block_lpos.clear();
        self.block_lpos.resize(nblocks, u32::MAX);
        for (li, &bi) in rpo.iter().enumerate() {
            self.block_lpos[bi as usize] = li as u32;
        }
        if rpo.len() < nblocks {
            for bi in 0..nblocks {
                if self.block_lpos[bi] == u32::MAX {
                    self.block_lpos[bi] = self.layout.len() as u32;
                    self.layout.push(bi as u32);
                }
            }
        }
        self.layout_loop.clear();
        self.layout_loop.resize(self.layout.len(), 0);
        self.block_depth.clear();
        self.block_depth.resize(nblocks, 0);
        self.loops.clear();
        self.loops.push(LoopInfo {
            header: 0,
            parent: 0,
            begin: 0,
            end: self.num_reachable as u32,
            depth: 0,
            irreducible: false,
        });
    }

    /// Runs iterative Wei et al. loop detection and builds a loop-grouped RPO layout
    /// where every loop `L` occupies a contiguous slice `layout[L.begin..L.end]`.
    pub fn analyze(&mut self, func: &IrFunc) {
        const NONE: u32 = u32::MAX;
        const FLAG_VISITED: u8 = 1;
        const FLAG_HEADER: u8 = 2;
        const FLAG_IRREDUCIBLE: u8 = 4;

        let nblocks = func.blocks.len();
        self.layout.clear();
        self.block_lpos.clear();
        self.layout_loop.clear();
        self.block_depth.clear();
        self.loops.clear();
        self.num_reachable = 0;

        if nblocks == 0 {
            return;
        }
        if nblocks == 1 {
            let self_loop = match func.blocks[0].term {
                Term::Br { target, .. } => target.0 == 0,
                Term::BrIf {
                    then_bb, else_bb, ..
                } => then_bb.0 == 0 || else_bb.0 == 0,
                _ => false,
            };
            self.layout.push(0);
            self.block_lpos.push(0);
            self.num_reachable = 1;
            self.loops.push(LoopInfo {
                header: 0,
                parent: 0,
                begin: 0,
                end: 1,
                depth: 0,
                irreducible: false,
            });
            if self_loop {
                self.loops.push(LoopInfo {
                    header: 0,
                    parent: 0,
                    begin: 0,
                    end: 1,
                    depth: 1,
                    irreducible: false,
                });
                self.layout_loop.push(1);
                self.block_depth.push(1);
            } else {
                self.layout_loop.push(0);
                self.block_depth.push(0);
            }
            return;
        }

        // Step 1: Iterative Wei et al. DFS from entry block 0.
        self.dfsp_pos.clear();
        self.dfsp_pos.resize(nblocks, 0);
        self.iloop_header.clear();
        self.iloop_header.resize(nblocks, NONE);
        self.flags.clear();
        self.flags.resize(nblocks, 0);
        self.postorder.clear();
        self.dfs_stack.clear();

        self.flags[0] = FLAG_VISITED;
        self.dfsp_pos[0] = 1;
        self.dfs_stack.push((0, 0));
        let mut has_loops = false;

        while let Some(&mut (b, ref mut si)) = self.dfs_stack.last_mut() {
            // Visit `else_bb` before `then_bb` so `then_bb` lands earlier in RPO.
            let next_succ = match func.blocks[b as usize].term {
                Term::Br { target, .. } => {
                    if *si == 0 {
                        *si = 1;
                        Some(target.0)
                    } else {
                        None
                    }
                }
                Term::BrIf {
                    then_bb, else_bb, ..
                } => {
                    if *si == 0 {
                        *si = 1;
                        Some(else_bb.0)
                    } else if *si == 1 {
                        *si = 2;
                        if then_bb != else_bb {
                            Some(then_bb.0)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };

            if let Some(s) = next_succ {
                let su = s as usize;
                if su >= nblocks {
                    continue;
                }
                if (self.flags[su] & FLAG_VISITED) == 0 {
                    self.flags[su] |= FLAG_VISITED;
                    self.dfsp_pos[su] = (self.dfs_stack.len() as u32) + 1;
                    self.dfs_stack.push((s, 0));
                } else if self.dfsp_pos[su] > 0 {
                    // Backedge to an ancestor on the DFS stack.
                    self.flags[su] |= FLAG_HEADER;
                    has_loops = true;
                    tag_lhead(b, s, &mut self.iloop_header, &self.dfsp_pos);
                } else {
                    // Cross or forward edge to an already-finished node.
                    let mut h = self.iloop_header[su];
                    if h != NONE {
                        if self.dfsp_pos[h as usize] > 0 {
                            tag_lhead(b, h, &mut self.iloop_header, &self.dfsp_pos);
                        } else {
                            // Re-entry into an already-finished loop: irreducible.
                            self.flags[h as usize] |= FLAG_IRREDUCIBLE;
                            while h != NONE {
                                h = self.iloop_header[h as usize];
                                if h != NONE && self.dfsp_pos[h as usize] > 0 {
                                    tag_lhead(b, h, &mut self.iloop_header, &self.dfsp_pos);
                                    break;
                                }
                            }
                        }
                    }
                }
            } else {
                self.dfs_stack.pop();
                self.dfsp_pos[b as usize] = 0;
                self.postorder.push(b);
                let h = self.iloop_header[b as usize];
                if let Some(&(parent, _)) = self.dfs_stack.last() {
                    tag_lhead(parent, h, &mut self.iloop_header, &self.dfsp_pos);
                }
            }
        }

        self.num_reachable = self.postorder.len();
        self.block_lpos.resize(nblocks, NONE);
        self.block_depth.resize(nblocks, 0);
        self.layout.reserve(nblocks);
        self.layout_loop.reserve(nblocks);

        if !has_loops {
            // Fast path for acyclic CFGs: direct RPO, zero loop-grouping work.
            self.loops.push(LoopInfo {
                header: 0,
                parent: 0,
                begin: 0,
                end: self.num_reachable as u32,
                depth: 0,
                irreducible: false,
            });
            for (li, &b) in self.postorder.iter().rev().enumerate() {
                self.layout.push(b);
                self.layout_loop.push(0);
                self.block_lpos[b as usize] = li as u32;
            }
        } else {
            // Step 2: Group blocks into per-loop RPO linked lists (O(B), zero per-loop allocs).
            self.header_loop_id.clear();
            self.header_loop_id.resize(nblocks, 0);
            let mut num_loops = 1u32;
            for &b in self.postorder.iter().rev() {
                if (self.flags[b as usize] & FLAG_HEADER) != 0 {
                    self.header_loop_id[b as usize] = num_loops;
                    num_loops += 1;
                }
            }

            self.child_head.clear();
            self.child_head.resize(num_loops as usize, NONE);
            self.child_tail.clear();
            self.child_tail.resize(num_loops as usize, NONE);
            self.child_next.clear();
            self.child_next.resize(nblocks, NONE);

            for &b in self.postorder.iter().rev() {
                let ih = self.iloop_header[b as usize];
                let owner = if ih == NONE {
                    0
                } else {
                    self.header_loop_id[ih as usize] as usize
                };
                if self.child_head[owner] == NONE {
                    self.child_head[owner] = b;
                } else {
                    self.child_next[self.child_tail[owner] as usize] = b;
                }
                self.child_tail[owner] = b;
            }

            // Step 3: Iterative pre-order walk of the loop tree to emit contiguous loop-grouped RPO.
            self.loops.push(LoopInfo {
                header: 0,
                parent: 0,
                begin: 0,
                end: 0,
                depth: 0,
                irreducible: false,
            });
            self.emit_stack.clear();
            self.emit_stack.push((0, self.child_head[0]));

            while let Some(&mut (cur_lp, ref mut cur_b)) = self.emit_stack.last_mut() {
                let b = *cur_b;
                if b == NONE {
                    self.loops[cur_lp as usize].end = self.layout.len() as u32;
                    self.emit_stack.pop();
                    continue;
                }
                *cur_b = self.child_next[b as usize];

                let sub_old_lp = self.header_loop_id[b as usize];
                if sub_old_lp != 0 {
                    let parent_depth = self.loops[cur_lp as usize].depth;
                    let new_lp_id = self.loops.len() as u32;
                    let begin = self.layout.len() as u32;
                    let depth = parent_depth.saturating_add(1);
                    self.loops.push(LoopInfo {
                        header: b,
                        parent: cur_lp,
                        begin,
                        end: 0,
                        depth,
                        irreducible: (self.flags[b as usize] & FLAG_IRREDUCIBLE) != 0,
                    });
                    self.block_lpos[b as usize] = begin;
                    self.block_depth[b as usize] = depth;
                    self.layout.push(b);
                    self.layout_loop.push(new_lp_id);
                    self.emit_stack
                        .push((new_lp_id, self.child_head[sub_old_lp as usize]));
                } else {
                    let lpos = self.layout.len() as u32;
                    let depth = self.loops[cur_lp as usize].depth;
                    self.block_lpos[b as usize] = lpos;
                    self.block_depth[b as usize] = depth;
                    self.layout.push(b);
                    self.layout_loop.push(cur_lp);
                }
            }
        }

        // Append any unreachable blocks (possible when DCE is disabled) in loop 0.
        if self.layout.len() < nblocks {
            for bi in 0..nblocks {
                if (self.flags[bi] & FLAG_VISITED) == 0 {
                    let lpos = self.layout.len() as u32;
                    self.block_lpos[bi] = lpos;
                    self.layout.push(bi as u32);
                    self.layout_loop.push(0);
                }
            }
        }
    }
}

#[inline]
fn tag_lhead(b: u32, h: u32, iloop_header: &mut [u32], dfsp_pos: &[u32]) {
    if b == h || h == u32::MAX {
        return;
    }
    let mut cur1 = b;
    let mut cur2 = h;
    while cur1 != cur2 {
        let ih = iloop_header[cur1 as usize];
        if ih == u32::MAX {
            iloop_header[cur1 as usize] = cur2;
            break;
        }
        if dfsp_pos[ih as usize] < dfsp_pos[cur2 as usize] {
            iloop_header[cur1 as usize] = cur2;
            cur1 = cur2;
            cur2 = ih;
        } else {
            cur1 = ih;
        }
    }
}
