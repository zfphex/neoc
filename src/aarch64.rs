//! Pure AArch64 instruction encoder (+ Firewall #4 byte-level & edge-case tests).
//! Direct emission from `(IrFunc, RegAllocation, FramePlan)` will live here in Phase 1.

use crate::link::{CodeBuf, FixupKind, Label, RelocKind};

/// 64-bit / 32-bit general-purpose register (`0..=31`).
/// Register 31 acts as `SP` in add/sub/load/store base contexts and `XZR` otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Gpr(pub u8);

impl Gpr {
    pub const X0: Self = Self(0);
    pub const X1: Self = Self(1);
    pub const X2: Self = Self(2);
    pub const X3: Self = Self(3);
    pub const X4: Self = Self(4);
    pub const X5: Self = Self(5);
    pub const X6: Self = Self(6);
    pub const X7: Self = Self(7);
    pub const X8: Self = Self(8);
    pub const X9: Self = Self(9);
    pub const X10: Self = Self(10);
    pub const X11: Self = Self(11);
    pub const X12: Self = Self(12);
    pub const X13: Self = Self(13);
    pub const X14: Self = Self(14);
    pub const X15: Self = Self(15);
    pub const X16: Self = Self(16);
    pub const X17: Self = Self(17);
    pub const X19: Self = Self(19);
    pub const X20: Self = Self(20);
    pub const X21: Self = Self(21);
    pub const X22: Self = Self(22);
    pub const X23: Self = Self(23);
    pub const X24: Self = Self(24);
    pub const X25: Self = Self(25);
    pub const X26: Self = Self(26);
    pub const X27: Self = Self(27);
    pub const X28: Self = Self(28);
    pub const FP: Self = Self(29);
    pub const LR: Self = Self(30);
    pub const SP: Self = Self(31);
    pub const XZR: Self = Self(31);

    #[inline]
    pub const fn enc(self) -> u32 {
        debug_assert!(self.0 < 32);
        self.0 as u32
    }

    #[inline]
    pub const fn name(self, is_64: bool) -> &'static str {
        const X: [&str; 32] = [
            "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7",
            "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15",
            "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23",
            "x24", "x25", "x26", "x27", "x28", "fp", "lr", "xzr",
        ];
        const W: [&str; 32] = [
            "w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7",
            "w8", "w9", "w10", "w11", "w12", "w13", "w14", "w15",
            "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23",
            "w24", "w25", "w26", "w27", "w28", "w29", "w30", "wzr",
        ];
        if is_64 { X[self.0 as usize] } else { W[self.0 as usize] }
    }

    #[inline]
    pub const fn sp_name(self, is_64: bool) -> &'static str {
        if self.0 == 31 {
            if is_64 { "sp" } else { "wsp" }
        } else {
            self.name(is_64)
        }
    }

    #[inline]
    pub const fn x(self) -> &'static str {
        self.name(true)
    }

    #[inline]
    pub const fn sp(self) -> &'static str {
        self.sp_name(true)
    }

    #[inline]
    pub const fn w(self) -> &'static str {
        self.name(false)
    }
}

/// Scalar / vector floating-point register `V0..=V31` (`S`/`D`/`Q`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fpr(pub u8);

impl Fpr {
    pub const V0: Self = Self(0);
    pub const V1: Self = Self(1);
    pub const V2: Self = Self(2);
    pub const V3: Self = Self(3);
    pub const V4: Self = Self(4);
    pub const V5: Self = Self(5);
    pub const V6: Self = Self(6);
    pub const V7: Self = Self(7);

    #[inline]
    pub const fn enc(self) -> u32 {
        debug_assert!(self.0 < 32);
        self.0 as u32
    }

    #[inline]
    pub const fn sd(self, is_f64: bool) -> &'static str {
        const S: [&str; 32] = [
            "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
            "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15",
            "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23",
            "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31",
        ];
        const D: [&str; 32] = [
            "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7",
            "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15",
            "d16", "d17", "d18", "d19", "d20", "d21", "d22", "d23",
            "d24", "d25", "d26", "d27", "d28", "d29", "d30", "d31",
        ];
        if is_f64 { D[self.0 as usize] } else { S[self.0 as usize] }
    }

    #[inline]
    pub const fn q(self) -> &'static str {
        const Q: [&str; 32] = [
            "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7",
            "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15",
            "q16", "q17", "q18", "q19", "q20", "q21", "q22", "q23",
            "q24", "q25", "q26", "q27", "q28", "q29", "q30", "q31",
        ];
        Q[self.0 as usize]
    }

    #[inline]
    pub const fn v(self) -> &'static str {
        const V: [&str; 32] = [
            "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
            "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
            "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
            "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
        ];
        V[self.0 as usize]
    }
}

/// AArch64 condition codes (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Cond {
    Eq = 0x0,
    Ne = 0x1,
    Hs = 0x2, // unsigned >=
    Lo = 0x3, // unsigned <
    Hi = 0x8, // unsigned >
    Ls = 0x9, // unsigned <=
    Ge = 0xA, // signed >=
    Lt = 0xB, // signed <
    Gt = 0xC, // signed >
    Le = 0xD, // signed <=
}

impl Cond {
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Cond::Eq => Cond::Ne,
            Cond::Ne => Cond::Eq,
            Cond::Hs => Cond::Lo,
            Cond::Lo => Cond::Hs,
            Cond::Hi => Cond::Ls,
            Cond::Ls => Cond::Hi,
            Cond::Ge => Cond::Lt,
            Cond::Lt => Cond::Ge,
            Cond::Gt => Cond::Le,
            Cond::Le => Cond::Gt,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        arm64_cond_bits_name(self as u32)
    }
}

#[inline]
const fn arm64_cond_bits_name(bits: u32) -> &'static str {
    const NAMES: [&str; 16] = [
        "eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc",
        "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
    ];
    NAMES[(bits & 0xF) as usize]
}

macro_rules! asm {
    ($enc:expr, $($arg:tt)*) => {
        if $enc.buf.asm_enabled() {
            $enc.buf.push_asm(format_args!($($arg)*));
        }
    };
}

/// Pure AArch64 instruction emitter writing 32-bit LE words into a `CodeBuf`.
pub struct Arm64Enc<'a> {
    pub buf: &'a mut CodeBuf,
}

impl<'a> Arm64Enc<'a> {
    #[inline]
    pub fn new(buf: &'a mut CodeBuf) -> Self {
        Self { buf }
    }

    #[inline]
    fn emit(&mut self, inst: u32) {
        self.buf.emit_u32(inst);
    }

    #[inline]
    fn sf(is_64: bool) -> u32 {
        if is_64 { 1 << 31 } else { 0 }
    }

    // --- Integer ALU (register) ---

    pub fn add(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x0B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "add {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
    }

    /// `add xd, sp, xm, uxtx` (64-bit extended-register add with `SP` base).
    pub fn add_sp_reg(&mut self, rd: Gpr, rm: Gpr) {
        self.emit(0x8B20_63E0 | (rm.enc() << 16) | rd.enc());
        asm!(self, "add {}, sp, {}, uxtx", rd.sp(), rm.x());
    }

    pub fn adds(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x2B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "adds {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
    }

    pub fn sub(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x4B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        if rn == Gpr::XZR {
            asm!(self, "neg {}, {}", rd.name(is_64), rm.name(is_64));
        } else {
            asm!(self, "sub {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
        }
    }

    pub fn subs(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x6B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "subs {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
    }

    pub fn smull(&mut self, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(0x9B20_7C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "smull {}, {}, {}", rd.x(), rn.w(), rm.w());
    }

    pub fn umull(&mut self, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(0x9BA0_7C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "umull {}, {}, {}", rd.x(), rn.w(), rm.w());
    }

    pub fn umaddl(&mut self, rd: Gpr, rn: Gpr, rm: Gpr, ra: Gpr) {
        self.emit(0x9BA0_0000 | (rm.enc() << 16) | (ra.enc() << 10) | (rn.enc() << 5) | rd.enc());
        asm!(self, "umaddl {}, {}, {}, {}", rd.x(), rn.w(), rm.w(), ra.x());
    }

    /// `add xd, xn, xm, lsl #shift` (64-bit shifted register add).
    pub fn add_lsl(&mut self, rd: Gpr, rn: Gpr, rm: Gpr, shift: u8) {
        debug_assert!(shift < 64);
        self.emit(0x8B00_0000 | (rm.enc() << 16) | ((shift as u32) << 10) | (rn.enc() << 5) | rd.enc());
        if shift == 0 {
            asm!(self, "add {}, {}, {}", rd.x(), rn.x(), rm.x());
        } else {
            asm!(self, "add {}, {}, {}, lsl #{}", rd.x(), rn.x(), rm.x(), shift);
        }
    }

    pub fn smulh(&mut self, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(0x9B40_7C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "smulh {}, {}, {}", rd.x(), rn.x(), rm.x());
    }

    pub fn umulh(&mut self, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(0x9BC0_7C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "umulh {}, {}, {}", rd.x(), rn.x(), rm.x());
    }

    /// `B.<cond> +imm_words*4` (raw 4-bit ARM64 condition code, e.g., `0x7` = VC, `0x3` = CC, `0x2` = CS, `0x0` = EQ).
    pub fn b_cond_raw_imm(&mut self, cond_bits: u32, imm_words: i32) {
        self.emit(0x5400_0000 | (((imm_words as u32) & 0x7_FFFF) << 5) | (cond_bits & 0xF));
        asm!(self, "b.{} #{:+}", arm64_cond_bits_name(cond_bits), imm_words * 4);
    }

    /// `CBZ <reg>, +imm_words*4`
    pub fn cbz_imm(&mut self, is_64: bool, rt: Gpr, imm_words: i32) {
        self.emit(
            Self::sf(is_64) | 0x3400_0000 | (((imm_words as u32) & 0x7_FFFF) << 5) | rt.enc(),
        );
        asm!(self, "cbz {}, #{:+}", rt.name(is_64), imm_words * 4);
    }

    /// `CMP Xn, Xm, ASR #63`
    pub fn cmp_asr63(&mut self, rn: Gpr, rm: Gpr) {
        self.emit(0xEB80_FC1F | (rm.enc() << 16) | (rn.enc() << 5));
        asm!(self, "cmp {}, {}, asr #63", rn.x(), rm.x());
    }

    pub fn neg(&mut self, is_64: bool, rd: Gpr, rm: Gpr) {
        self.sub(is_64, rd, Gpr::XZR, rm);
    }

    pub fn cmp(&mut self, is_64: bool, rn: Gpr, rm: Gpr) {
        self.emit(
            Self::sf(is_64) | 0x6B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | Gpr::XZR.enc(),
        );
        asm!(self, "cmp {}, {}", rn.name(is_64), rm.name(is_64));
    }

    pub fn madd(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr, ra: Gpr) {
        self.emit(
            Self::sf(is_64)
                | 0x1B00_0000
                | (rm.enc() << 16)
                | (ra.enc() << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
        if ra == Gpr::XZR {
            asm!(self, "mul {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
        } else {
            asm!(self, "madd {}, {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64), ra.name(is_64));
        }
    }

    pub fn msub(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr, ra: Gpr) {
        self.emit(
            Self::sf(is_64)
                | 0x1B00_8000
                | (rm.enc() << 16)
                | (ra.enc() << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
        asm!(self, "msub {}, {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64), ra.name(is_64));
    }

    pub fn mul(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.madd(is_64, rd, rn, rm, Gpr::XZR);
    }

    pub fn sdiv(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x1AC0_0C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "sdiv {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
    }

    pub fn udiv(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x1AC0_0800 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "udiv {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
    }

    pub fn and(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x0A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "and {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
    }

    pub fn orr(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x2A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        if rn == Gpr::XZR {
            asm!(self, "mov {}, {}", rd.name(is_64), rm.name(is_64));
        } else {
            asm!(self, "orr {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
        }
    }

    pub fn eor(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x4A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "eor {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
    }

    pub fn mvn(&mut self, is_64: bool, rd: Gpr, rm: Gpr) {
        // ORN rd, xzr, rm
        self.emit(
            Self::sf(is_64) | 0x2A20_0000 | (rm.enc() << 16) | (Gpr::XZR.enc() << 5) | rd.enc(),
        );
        asm!(self, "mvn {}, {}", rd.name(is_64), rm.name(is_64));
    }

    pub fn lslv(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x1AC0_2000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "lsl {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
    }

    pub fn lsrv(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x1AC0_2400 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "lsr {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
    }

    pub fn asrv(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(Self::sf(is_64) | 0x1AC0_2800 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "asr {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64));
    }

    /// `mov rd, rm` (handles `SP` safely via `add rd, rm, #0` when either is `SP`).
    pub fn mov(&mut self, is_64: bool, rd: Gpr, rm: Gpr) {
        if rd == Gpr::SP || rm == Gpr::SP {
            self.add_imm(is_64, rd, rm, 0, false);
        } else {
            self.orr(is_64, rd, Gpr::XZR, rm);
        }
    }

    // --- Integer ALU (immediate) ---

    pub fn add_imm(&mut self, is_64: bool, rd: Gpr, rn: Gpr, imm12: u16, shift12: bool) {
        assert!(imm12 < 4096, "add_imm out of 12-bit range: {imm12}");
        let sh = if shift12 { 1 << 22 } else { 0 };
        self.emit(
            Self::sf(is_64)
                | 0x1100_0000
                | sh
                | ((imm12 as u32) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
        if shift12 {
            asm!(self, "add {}, {}, #{}, lsl #12", rd.sp_name(is_64), rn.sp_name(is_64), imm12);
        } else if imm12 == 0 && (rd == Gpr::SP || rn == Gpr::SP) {
            asm!(self, "mov {}, {}", rd.sp_name(is_64), rn.sp_name(is_64));
        } else {
            asm!(self, "add {}, {}, #{}", rd.sp_name(is_64), rn.sp_name(is_64), imm12);
        }
    }

    pub fn sub_imm(&mut self, is_64: bool, rd: Gpr, rn: Gpr, imm12: u16, shift12: bool) {
        assert!(imm12 < 4096, "sub_imm out of 12-bit range: {imm12}");
        let sh = if shift12 { 1 << 22 } else { 0 };
        self.emit(
            Self::sf(is_64)
                | 0x5100_0000
                | sh
                | ((imm12 as u32) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
        if shift12 {
            asm!(self, "sub {}, {}, #{}, lsl #12", rd.sp_name(is_64), rn.sp_name(is_64), imm12);
        } else {
            asm!(self, "sub {}, {}, #{}", rd.sp_name(is_64), rn.sp_name(is_64), imm12);
        }
    }

    pub fn adds_imm(&mut self, is_64: bool, rd: Gpr, rn: Gpr, imm12: u16, shift12: bool) {
        assert!(imm12 < 4096, "adds_imm out of 12-bit range: {imm12}");
        let sh = if shift12 { 1 << 22 } else { 0 };
        self.emit(
            Self::sf(is_64)
                | 0x3100_0000
                | sh
                | ((imm12 as u32) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
        if shift12 {
            asm!(self, "adds {}, {}, #{}, lsl #12", rd.name(is_64), rn.sp_name(is_64), imm12);
        } else {
            asm!(self, "adds {}, {}, #{}", rd.name(is_64), rn.sp_name(is_64), imm12);
        }
    }

    pub fn subs_imm(&mut self, is_64: bool, rd: Gpr, rn: Gpr, imm12: u16, shift12: bool) {
        assert!(imm12 < 4096, "subs_imm out of 12-bit range: {imm12}");
        let sh = if shift12 { 1 << 22 } else { 0 };
        self.emit(
            Self::sf(is_64)
                | 0x7100_0000
                | sh
                | ((imm12 as u32) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
        if shift12 {
            asm!(self, "subs {}, {}, #{}, lsl #12", rd.name(is_64), rn.sp_name(is_64), imm12);
        } else {
            asm!(self, "subs {}, {}, #{}", rd.name(is_64), rn.sp_name(is_64), imm12);
        }
    }

    pub fn cmp_imm(&mut self, is_64: bool, rn: Gpr, imm12: u16) {
        assert!(imm12 < 4096, "cmp_imm out of 12-bit range: {imm12}");
        self.emit(
            Self::sf(is_64)
                | 0x7100_0000
                | ((imm12 as u32) << 10)
                | (rn.enc() << 5)
                | Gpr::XZR.enc(),
        );
        asm!(self, "cmp {}, #{}", rn.sp_name(is_64), imm12);
    }

    pub fn movz(&mut self, is_64: bool, rd: Gpr, imm16: u16, hw: u8) {
        assert!(hw < if is_64 { 4 } else { 2 });
        self.emit(
            Self::sf(is_64) | 0x5280_0000 | ((hw as u32) << 21) | ((imm16 as u32) << 5) | rd.enc(),
        );
        if hw == 0 {
            asm!(self, "movz {}, #0x{:x}", rd.name(is_64), imm16);
        } else {
            asm!(self, "movz {}, #0x{:x}, lsl #{}", rd.name(is_64), imm16, hw as u32 * 16);
        }
    }

    pub fn movn(&mut self, is_64: bool, rd: Gpr, imm16: u16, hw: u8) {
        assert!(hw < if is_64 { 4 } else { 2 });
        self.emit(
            Self::sf(is_64) | 0x1280_0000 | ((hw as u32) << 21) | ((imm16 as u32) << 5) | rd.enc(),
        );
        if hw == 0 {
            asm!(self, "movn {}, #0x{:x}", rd.name(is_64), imm16);
        } else {
            asm!(self, "movn {}, #0x{:x}, lsl #{}", rd.name(is_64), imm16, hw as u32 * 16);
        }
    }

    pub fn movk(&mut self, is_64: bool, rd: Gpr, imm16: u16, hw: u8) {
        assert!(hw < if is_64 { 4 } else { 2 });
        self.emit(
            Self::sf(is_64) | 0x7280_0000 | ((hw as u32) << 21) | ((imm16 as u32) << 5) | rd.enc(),
        );
        if hw == 0 {
            asm!(self, "movk {}, #0x{:x}", rd.name(is_64), imm16);
        } else {
            asm!(self, "movk {}, #0x{:x}, lsl #{}", rd.name(is_64), imm16, hw as u32 * 16);
        }
    }

    /// Materializes an arbitrary 64-bit constant in the minimum number of
    /// `movz`/`movn` + `movk` instructions (1–4 words).
    pub fn mov_imm64(&mut self, rd: Gpr, val: u64) {
        let chunks = [
            (val & 0xFFFF) as u16,
            ((val >> 16) & 0xFFFF) as u16,
            ((val >> 32) & 0xFFFF) as u16,
            ((val >> 48) & 0xFFFF) as u16,
        ];
        let zero_count = chunks.iter().filter(|&&c| c == 0).count();
        let ffff_count = chunks.iter().filter(|&&c| c == 0xFFFF).count();

        if zero_count == 4 {
            self.movz(true, rd, 0, 0);
            return;
        }
        if ffff_count > zero_count {
            let mut first = true;
            for (i, &c) in chunks.iter().enumerate() {
                if c != 0xFFFF {
                    if first {
                        self.movn(true, rd, !c, i as u8);
                        first = false;
                    } else {
                        self.movk(true, rd, c, i as u8);
                    }
                }
            }
            if first {
                self.movn(true, rd, 0, 0);
            }
        } else {
            let mut first = true;
            for (i, &c) in chunks.iter().enumerate() {
                if c != 0 {
                    if first {
                        self.movz(true, rd, c, i as u8);
                        first = false;
                    } else {
                        self.movk(true, rd, c, i as u8);
                    }
                }
            }
        }
    }

    // --- Conditional select / set ---

    pub fn cset(&mut self, is_64: bool, rd: Gpr, cond: Cond) {
        let inv = cond.invert() as u32;
        self.emit(
            Self::sf(is_64)
                | 0x1A80_0400
                | (Gpr::XZR.enc() << 16)
                | (inv << 12)
                | (Gpr::XZR.enc() << 5)
                | rd.enc(),
        );
        asm!(self, "cset {}, {}", rd.name(is_64), cond.name());
    }

    pub fn csel(&mut self, is_64: bool, rd: Gpr, rn: Gpr, rm: Gpr, cond: Cond) {
        self.emit(
            Self::sf(is_64)
                | 0x1A80_0000
                | (rm.enc() << 16)
                | ((cond as u32) << 12)
                | (rn.enc() << 5)
                | rd.enc(),
        );
        asm!(self, "csel {}, {}, {}, {}", rd.name(is_64), rn.name(is_64), rm.name(is_64), cond.name());
    }

    // --- Memory (loads, stores, pairs) ---

    /// Unsigned-offset load: `ldr{b,h,w,x} rt, [rn, #offset_bytes]`.
    /// `size_log2`: 0=1B, 1=2B, 2=4B, 3=8B.
    pub fn ldr_uoff(&mut self, size_log2: u8, rt: Gpr, rn: Gpr, offset_bytes: u32) {
        assert!(size_log2 <= 3);
        let align = 1u32 << size_log2;
        assert!(
            offset_bytes % align == 0,
            "unaligned ldr offset: {offset_bytes}"
        );
        let imm12 = offset_bytes >> size_log2;
        assert!(imm12 < 4096, "ldr_uoff out of range: {offset_bytes}");
        self.emit(
            ((size_log2 as u32) << 30) | 0x3940_0000 | (imm12 << 10) | (rn.enc() << 5) | rt.enc(),
        );
        let mn = match size_log2 {
            0 => "ldrb",
            1 => "ldrh",
            _ => "ldr",
        };
        if offset_bytes == 0 {
            asm!(self, "{mn} {}, [{}]", rt.name(size_log2 == 3), rn.sp());
        } else {
            asm!(self, "{mn} {}, [{}, #{}]", rt.name(size_log2 == 3), rn.sp(), offset_bytes);
        }
    }

    /// Unsigned-offset store: `str{b,h,w,x} rt, [rn, #offset_bytes]`.
    pub fn str_uoff(&mut self, size_log2: u8, rt: Gpr, rn: Gpr, offset_bytes: u32) {
        assert!(size_log2 <= 3);
        let align = 1u32 << size_log2;
        assert!(
            offset_bytes % align == 0,
            "unaligned str offset: {offset_bytes}"
        );
        let imm12 = offset_bytes >> size_log2;
        assert!(imm12 < 4096, "str_uoff out of range: {offset_bytes}");
        self.emit(
            ((size_log2 as u32) << 30) | 0x3900_0000 | (imm12 << 10) | (rn.enc() << 5) | rt.enc(),
        );
        let mn = match size_log2 {
            0 => "strb",
            1 => "strh",
            _ => "str",
        };
        if offset_bytes == 0 {
            asm!(self, "{mn} {}, [{}]", rt.name(size_log2 == 3), rn.sp());
        } else {
            asm!(self, "{mn} {}, [{}, #{}]", rt.name(size_log2 == 3), rn.sp(), offset_bytes);
        }
    }

    /// Unscaled signed-offset load: `ldur{b,h,,} rt, [rn, #simm9]`.
    pub fn ldur(&mut self, size_log2: u8, rt: Gpr, rn: Gpr, offset_bytes: i16) {
        assert!(size_log2 <= 3 && (-256..=255).contains(&offset_bytes));
        self.emit(
            ((size_log2 as u32) << 30)
                | 0x3840_0000
                | (((offset_bytes as u32) & 0x1FF) << 12)
                | (rn.enc() << 5)
                | rt.enc(),
        );
        let mn = match size_log2 {
            0 => "ldurb",
            1 => "ldurh",
            _ => "ldur",
        };
        asm!(self, "{mn} {}, [{}, #{}]", rt.name(size_log2 == 3), rn.sp(), offset_bytes);
    }

    /// Unscaled signed-offset store: `stur{b,h,,} rt, [rn, #simm9]`.
    pub fn stur(&mut self, size_log2: u8, rt: Gpr, rn: Gpr, offset_bytes: i16) {
        assert!(size_log2 <= 3 && (-256..=255).contains(&offset_bytes));
        self.emit(
            ((size_log2 as u32) << 30)
                | 0x3800_0000
                | (((offset_bytes as u32) & 0x1FF) << 12)
                | (rn.enc() << 5)
                | rt.enc(),
        );
        let mn = match size_log2 {
            0 => "sturb",
            1 => "sturh",
            _ => "stur",
        };
        asm!(self, "{mn} {}, [{}, #{}]", rt.name(size_log2 == 3), rn.sp(), offset_bytes);
    }

    /// Unscaled signed-offset FP load: `ldur {s,d}t, [rn, #simm9]`.
    pub fn ldur_fp(&mut self, is_f64: bool, rt: Fpr, rn: Gpr, offset_bytes: i16) {
        assert!((-256..=255).contains(&offset_bytes));
        let sz = if is_f64 { 3u32 } else { 2u32 };
        self.emit(
            (sz << 30)
                | 0x3C40_0000
                | (((offset_bytes as u32) & 0x1FF) << 12)
                | (rn.enc() << 5)
                | rt.enc(),
        );
        asm!(self, "ldur {}, [{}, #{}]", rt.sd(is_f64), rn.sp(), offset_bytes);
    }

    /// Unscaled signed-offset FP store: `stur {s,d}t, [rn, #simm9]`.
    pub fn stur_fp(&mut self, is_f64: bool, rt: Fpr, rn: Gpr, offset_bytes: i16) {
        assert!((-256..=255).contains(&offset_bytes));
        let sz = if is_f64 { 3u32 } else { 2u32 };
        self.emit(
            (sz << 30)
                | 0x3C00_0000
                | (((offset_bytes as u32) & 0x1FF) << 12)
                | (rn.enc() << 5)
                | rt.enc(),
        );
        asm!(self, "stur {}, [{}, #{}]", rt.sd(is_f64), rn.sp(), offset_bytes);
    }

    /// Register-indexed load: `ldr{b,h,w,x} rt, [rn, rm, lsl #size_log2]`.
    pub fn ldr_reg(&mut self, size_log2: u8, rt: Gpr, rn: Gpr, rm: Gpr) {
        assert!(size_log2 <= 3);
        let s_bit = if size_log2 > 0 { 1u32 << 12 } else { 0 };
        self.emit(
            ((size_log2 as u32) << 30)
                | 0x3860_6800
                | (rm.enc() << 16)
                | s_bit
                | (rn.enc() << 5)
                | rt.enc(),
        );
        let mn = match size_log2 {
            0 => "ldrb",
            1 => "ldrh",
            _ => "ldr",
        };
        if size_log2 == 0 {
            asm!(self, "{mn} {}, [{}, {}]", rt.name(false), rn.sp(), rm.x());
        } else {
            asm!(self, "{mn} {}, [{}, {}, lsl #{}]", rt.name(size_log2 == 3), rn.sp(), rm.x(), size_log2);
        }
    }

    /// Register-indexed store: `str{b,h,w,x} rt, [rn, rm, lsl #size_log2]`.
    pub fn str_reg(&mut self, size_log2: u8, rt: Gpr, rn: Gpr, rm: Gpr) {
        assert!(size_log2 <= 3);
        let s_bit = if size_log2 > 0 { 1u32 << 12 } else { 0 };
        self.emit(
            ((size_log2 as u32) << 30)
                | 0x3820_6800
                | (rm.enc() << 16)
                | s_bit
                | (rn.enc() << 5)
                | rt.enc(),
        );
        let mn = match size_log2 {
            0 => "strb",
            1 => "strh",
            _ => "str",
        };
        if size_log2 == 0 {
            asm!(self, "{mn} {}, [{}, {}]", rt.name(false), rn.sp(), rm.x());
        } else {
            asm!(self, "{mn} {}, [{}, {}, lsl #{}]", rt.name(size_log2 == 3), rn.sp(), rm.x(), size_log2);
        }
    }

    /// `stp rt, rt2, [rn, #imm_bytes]!` (64-bit pre-indexed).
    pub fn stp_pre(&mut self, rt: Gpr, rt2: Gpr, rn: Gpr, imm_bytes: i16) {
        let imm7 = encode_pair_imm7(imm_bytes);
        self.emit(0xA980_0000 | (imm7 << 15) | (rt2.enc() << 10) | (rn.enc() << 5) | rt.enc());
        asm!(self, "stp {}, {}, [{}, #{}]!", rt.x(), rt2.x(), rn.sp(), imm_bytes);
    }

    /// `stp rt, rt2, [rn], #imm_bytes` (64-bit post-indexed).
    pub fn stp_post(&mut self, rt: Gpr, rt2: Gpr, rn: Gpr, imm_bytes: i16) {
        let imm7 = encode_pair_imm7(imm_bytes);
        self.emit(0xA880_0000 | (imm7 << 15) | (rt2.enc() << 10) | (rn.enc() << 5) | rt.enc());
        asm!(self, "stp {}, {}, [{}], #{}", rt.x(), rt2.x(), rn.sp(), imm_bytes);
    }

    /// `ldp rt, rt2, [rn], #imm_bytes` (64-bit post-indexed).
    pub fn ldp_post(&mut self, rt: Gpr, rt2: Gpr, rn: Gpr, imm_bytes: i16) {
        let imm7 = encode_pair_imm7(imm_bytes);
        self.emit(0xA8C0_0000 | (imm7 << 15) | (rt2.enc() << 10) | (rn.enc() << 5) | rt.enc());
        asm!(self, "ldp {}, {}, [{}], #{}", rt.x(), rt2.x(), rn.sp(), imm_bytes);
    }

    /// `stp rt, rt2, [rn, #imm_bytes]` (64-bit signed offset).
    pub fn stp_off(&mut self, rt: Gpr, rt2: Gpr, rn: Gpr, imm_bytes: i16) {
        let imm7 = encode_pair_imm7(imm_bytes);
        self.emit(0xA900_0000 | (imm7 << 15) | (rt2.enc() << 10) | (rn.enc() << 5) | rt.enc());
        if imm_bytes == 0 {
            asm!(self, "stp {}, {}, [{}]", rt.x(), rt2.x(), rn.sp());
        } else {
            asm!(self, "stp {}, {}, [{}, #{}]", rt.x(), rt2.x(), rn.sp(), imm_bytes);
        }
    }

    /// `ldp rt, rt2, [rn, #imm_bytes]` (64-bit signed offset).
    pub fn ldp_off(&mut self, rt: Gpr, rt2: Gpr, rn: Gpr, imm_bytes: i16) {
        let imm7 = encode_pair_imm7(imm_bytes);
        self.emit(0xA940_0000 | (imm7 << 15) | (rt2.enc() << 10) | (rn.enc() << 5) | rt.enc());
        if imm_bytes == 0 {
            asm!(self, "ldp {}, {}, [{}]", rt.x(), rt2.x(), rn.sp());
        } else {
            asm!(self, "ldp {}, {}, [{}, #{}]", rt.x(), rt2.x(), rn.sp(), imm_bytes);
        }
    }

    /// `ldp qt1, qt2, [rn, #imm_bytes]` (128-bit SIMD signed offset, multiple of 16 in -1024..=1008).
    pub fn ldp_q_off(&mut self, qt1: Fpr, qt2: Fpr, rn: Gpr, imm_bytes: i16) {
        debug_assert!(imm_bytes % 16 == 0 && (-1024..=1008).contains(&imm_bytes));
        let imm7 = ((imm_bytes / 16) as u32) & 0x7F;
        self.emit(0xAD40_0000 | (imm7 << 15) | (qt2.enc() << 10) | (rn.enc() << 5) | qt1.enc());
        if imm_bytes == 0 {
            asm!(self, "ldp q{}, q{}, [{}]", qt1.0, qt2.0, rn.sp());
        } else {
            asm!(self, "ldp q{}, q{}, [{}, #{}]", qt1.0, qt2.0, rn.sp(), imm_bytes);
        }
    }

    /// `stp qt1, qt2, [rn, #imm_bytes]` (128-bit SIMD signed offset, multiple of 16 in -1024..=1008).
    pub fn stp_q_off(&mut self, qt1: Fpr, qt2: Fpr, rn: Gpr, imm_bytes: i16) {
        debug_assert!(imm_bytes % 16 == 0 && (-1024..=1008).contains(&imm_bytes));
        let imm7 = ((imm_bytes / 16) as u32) & 0x7F;
        self.emit(0xAD00_0000 | (imm7 << 15) | (qt2.enc() << 10) | (rn.enc() << 5) | qt1.enc());
        if imm_bytes == 0 {
            asm!(self, "stp q{}, q{}, [{}]", qt1.0, qt2.0, rn.sp());
        } else {
            asm!(self, "stp q{}, q{}, [{}, #{}]", qt1.0, qt2.0, rn.sp(), imm_bytes);
        }
    }

    /// `stnp qt1, qt2, [rn, #imm_bytes]` (128-bit SIMD non-temporal store pair, multiple of 16 in -1024..=1008).
    pub fn stnp_q_off(&mut self, qt1: Fpr, qt2: Fpr, rn: Gpr, imm_bytes: i16) {
        debug_assert!(imm_bytes % 16 == 0 && (-1024..=1008).contains(&imm_bytes));
        let imm7 = ((imm_bytes / 16) as u32) & 0x7F;
        self.emit(0xAC00_0000 | (imm7 << 15) | (qt2.enc() << 10) | (rn.enc() << 5) | qt1.enc());
        if imm_bytes == 0 {
            asm!(self, "stnp q{}, q{}, [{}]", qt1.0, qt2.0, rn.sp());
        } else {
            asm!(self, "stnp q{}, q{}, [{}, #{}]", qt1.0, qt2.0, rn.sp(), imm_bytes);
        }
    }

    // --- Control Flow ---

    pub fn b(&mut self, label: Label) {
        let off = self.buf.len() as u32;
        self.emit(0x1400_0000);
        self.buf.add_fixup(off, label, FixupKind::Arm64B26);
        asm!(self, "b .L{}", label.0);
    }

    pub fn b_cond(&mut self, cond: Cond, label: Label) {
        let off = self.buf.len() as u32;
        self.emit(0x5400_0000 | (cond as u32));
        self.buf.add_fixup(off, label, FixupKind::Arm64B19);
        asm!(self, "b.{} .L{}", cond.name(), label.0);
    }

    #[inline]
    pub fn b_cond_raw_label(&mut self, cond_bits: u32, label: Label) {
        let off = self.buf.len() as u32;
        self.emit(0x5400_0000 | (cond_bits & 0xF));
        self.buf.add_fixup(off, label, FixupKind::Arm64B19);
        asm!(self, "b.{} .L{}", arm64_cond_bits_name(cond_bits), label.0);
    }

    pub fn cbz(&mut self, is_64: bool, rt: Gpr, label: Label) {
        let off = self.buf.len() as u32;
        self.emit(Self::sf(is_64) | 0x3400_0000 | rt.enc());
        self.buf.add_fixup(off, label, FixupKind::Arm64B19);
        asm!(self, "cbz {}, .L{}", rt.name(is_64), label.0);
    }

    pub fn cbnz(&mut self, is_64: bool, rt: Gpr, label: Label) {
        let off = self.buf.len() as u32;
        self.emit(Self::sf(is_64) | 0x3500_0000 | rt.enc());
        self.buf.add_fixup(off, label, FixupKind::Arm64B19);
        asm!(self, "cbnz {}, .L{}", rt.name(is_64), label.0);
    }

    pub fn bl_reloc(&mut self, target_fn: u32) {
        let off = self.buf.len() as u32;
        self.emit(0x9400_0000);
        self.buf.add_reloc(off, target_fn, RelocKind::Arm64Branch26);
        asm!(self, "bl @fn#{}", target_fn);
    }

    pub fn bl_runtime_reloc(&mut self, rt_id: u32) {
        let off = self.buf.len() as u32;
        self.emit(0x9400_0000);
        self.buf
            .add_reloc(off, rt_id, RelocKind::Arm64RuntimeBranch26);
        if self.buf.asm_enabled() {
            let sym = crate::runtime::RuntimeFn::from_u16(rt_id as u16)
                .map(|r| r.symbol_name())
                .unwrap_or("rt_unknown");
            self.buf.push_asm(format_args!("bl {sym}"));
        }
    }

    pub fn b_reloc(&mut self, target_fn: u32) {
        let off = self.buf.len() as u32;
        self.emit(0x1400_0000);
        self.buf.add_reloc(off, target_fn, RelocKind::Arm64Branch26);
        asm!(self, "b @fn#{}", target_fn);
    }

    pub fn blr(&mut self, rn: Gpr) {
        self.emit(0xD63F_0000 | (rn.enc() << 5));
        asm!(self, "blr {}", rn.x());
    }

    pub fn br(&mut self, rn: Gpr) {
        self.emit(0xD61F_0000 | (rn.enc() << 5));
        asm!(self, "br {}", rn.x());
    }

    pub fn ret(&mut self) {
        self.emit(0xD65F_03C0);
        asm!(self, "ret");
    }

    pub fn brk(&mut self, imm16: u16) {
        self.emit(0xD420_0000 | ((imm16 as u32) << 5));
        asm!(self, "brk #0x{:x}", imm16);
    }

    // --- Scalar Floating-Point (`is_f64`: false = S/f32, true = D/f64) ---

    #[inline]
    fn ftype(is_f64: bool) -> u32 {
        if is_f64 { 1 << 22 } else { 0 }
    }

    pub fn fadd(&mut self, is_f64: bool, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(
            0x1E20_2800 | Self::ftype(is_f64) | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc(),
        );
        asm!(self, "fadd {}, {}, {}", rd.sd(is_f64), rn.sd(is_f64), rm.sd(is_f64));
    }

    pub fn fsub(&mut self, is_f64: bool, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(
            0x1E20_3800 | Self::ftype(is_f64) | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc(),
        );
        asm!(self, "fsub {}, {}, {}", rd.sd(is_f64), rn.sd(is_f64), rm.sd(is_f64));
    }

    pub fn fmul(&mut self, is_f64: bool, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(
            0x1E20_0800 | Self::ftype(is_f64) | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc(),
        );
        asm!(self, "fmul {}, {}, {}", rd.sd(is_f64), rn.sd(is_f64), rm.sd(is_f64));
    }

    pub fn fdiv(&mut self, is_f64: bool, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(
            0x1E20_1800 | Self::ftype(is_f64) | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc(),
        );
        asm!(self, "fdiv {}, {}, {}", rd.sd(is_f64), rn.sd(is_f64), rm.sd(is_f64));
    }

    pub fn fneg(&mut self, is_f64: bool, rd: Fpr, rn: Fpr) {
        self.emit(0x1E21_4000 | Self::ftype(is_f64) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fneg {}, {}", rd.sd(is_f64), rn.sd(is_f64));
    }

    pub fn fmov(&mut self, is_f64: bool, rd: Fpr, rn: Fpr) {
        self.emit(0x1E20_4000 | Self::ftype(is_f64) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fmov {}, {}", rd.sd(is_f64), rn.sd(is_f64));
    }

    pub fn fcmp(&mut self, is_f64: bool, rn: Fpr, rm: Fpr) {
        self.emit(0x1E20_2000 | Self::ftype(is_f64) | (rm.enc() << 16) | (rn.enc() << 5));
        asm!(self, "fcmp {}, {}", rn.sd(is_f64), rm.sd(is_f64));
    }

    pub fn scvtf(&mut self, src_64: bool, dst_f64: bool, rd: Fpr, rn: Gpr) {
        self.emit(
            Self::sf(src_64) | 0x1E22_0000 | Self::ftype(dst_f64) | (rn.enc() << 5) | rd.enc(),
        );
        asm!(self, "scvtf {}, {}", rd.sd(dst_f64), rn.name(src_64));
    }

    pub fn ucvtf(&mut self, src_64: bool, dst_f64: bool, rd: Fpr, rn: Gpr) {
        self.emit(
            Self::sf(src_64) | 0x1E23_0000 | Self::ftype(dst_f64) | (rn.enc() << 5) | rd.enc(),
        );
        asm!(self, "ucvtf {}, {}", rd.sd(dst_f64), rn.name(src_64));
    }

    pub fn fcvtzs(&mut self, dst_64: bool, src_f64: bool, rd: Gpr, rn: Fpr) {
        self.emit(
            Self::sf(dst_64) | 0x1E38_0000 | Self::ftype(src_f64) | (rn.enc() << 5) | rd.enc(),
        );
        asm!(self, "fcvtzs {}, {}", rd.name(dst_64), rn.sd(src_f64));
    }

    pub fn fcvtzu(&mut self, dst_64: bool, src_f64: bool, rd: Gpr, rn: Fpr) {
        self.emit(
            Self::sf(dst_64) | 0x1E39_0000 | Self::ftype(src_f64) | (rn.enc() << 5) | rd.enc(),
        );
        asm!(self, "fcvtzu {}, {}", rd.name(dst_64), rn.sd(src_f64));
    }

    pub fn fmov_gp_to_fp(&mut self, is_64: bool, rd: Fpr, rn: Gpr) {
        self.emit(Self::sf(is_64) | 0x1E27_0000 | Self::ftype(is_64) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fmov {}, {}", rd.sd(is_64), rn.name(is_64));
    }

    pub fn fmov_fp_to_gp(&mut self, is_64: bool, rd: Gpr, rn: Fpr) {
        self.emit(Self::sf(is_64) | 0x1E26_0000 | Self::ftype(is_64) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fmov {}, {}", rd.name(is_64), rn.sd(is_64));
    }

    pub fn ldr_fp_uoff(&mut self, is_f64: bool, rt: Fpr, rn: Gpr, offset_bytes: u32) {
        let shift = if is_f64 { 3 } else { 2 };
        let align = 1u32 << shift;
        assert!(offset_bytes % align == 0);
        let imm12 = offset_bytes >> shift;
        assert!(imm12 < 4096);
        let base = if is_f64 { 0xFD40_0000 } else { 0xBD40_0000 };
        self.emit(base | (imm12 << 10) | (rn.enc() << 5) | rt.enc());
        if offset_bytes == 0 {
            asm!(self, "ldr {}, [{}]", rt.sd(is_f64), rn.sp());
        } else {
            asm!(self, "ldr {}, [{}, #{}]", rt.sd(is_f64), rn.sp(), offset_bytes);
        }
    }

    pub fn str_fp_uoff(&mut self, is_f64: bool, rt: Fpr, rn: Gpr, offset_bytes: u32) {
        let shift = if is_f64 { 3 } else { 2 };
        let align = 1u32 << shift;
        assert!(offset_bytes % align == 0);
        let imm12 = offset_bytes >> shift;
        assert!(imm12 < 4096);
        let base = if is_f64 { 0xFD00_0000 } else { 0xBD00_0000 };
        self.emit(base | (imm12 << 10) | (rn.enc() << 5) | rt.enc());
        if offset_bytes == 0 {
            asm!(self, "str {}, [{}]", rt.sd(is_f64), rn.sp());
        } else {
            asm!(self, "str {}, [{}, #{}]", rt.sd(is_f64), rn.sp(), offset_bytes);
        }
    }

    /// Register-indexed FP load: `ldr st/dt, [rn, rm, lsl #2/#3]`.
    pub fn ldr_fp_reg(&mut self, is_f64: bool, rt: Fpr, rn: Gpr, rm: Gpr) {
        let base = if is_f64 { 0xFC60_7800 } else { 0xBC60_7800 };
        let shift = if is_f64 { 3 } else { 2 };
        self.emit(base | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc());
        asm!(self, "ldr {}, [{}, {}, lsl #{}]", rt.sd(is_f64), rn.sp(), rm.x(), shift);
    }

    /// Register-indexed FP store: `str st/dt, [rn, rm, lsl #2/#3]`.
    pub fn str_fp_reg(&mut self, is_f64: bool, rt: Fpr, rn: Gpr, rm: Gpr) {
        let base = if is_f64 { 0xFC20_7800 } else { 0xBC20_7800 };
        let shift = if is_f64 { 3 } else { 2 };
        self.emit(base | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc());
        asm!(self, "str {}, [{}, {}, lsl #{}]", rt.sd(is_f64), rn.sp(), rm.x(), shift);
    }

    /// `sxtw xd, wn` (sign-extend 32-bit to 64-bit: `sbfm xd, xn, #0, #31`).
    pub fn sxtw(&mut self, rd: Gpr, rn: Gpr) {
        self.emit(0x9340_7C00 | (rn.enc() << 5) | rd.enc());
        asm!(self, "sxtw {}, {}", rd.x(), rn.w());
    }

    /// `sxtb rd, rn` (`sbfm rd, rn, #0, #7`).
    pub fn sxtb(&mut self, is_64: bool, rd: Gpr, rn: Gpr) {
        let base = if is_64 { 0x9340_1C00 } else { 0x1300_1C00 };
        self.emit(base | (rn.enc() << 5) | rd.enc());
        asm!(self, "sxtb {}, {}", rd.name(is_64), rn.w());
    }

    /// `sxth rd, rn` (`sbfm rd, rn, #0, #15`).
    pub fn sxth(&mut self, is_64: bool, rd: Gpr, rn: Gpr) {
        let base = if is_64 { 0x9340_3C00 } else { 0x1300_3C00 };
        self.emit(base | (rn.enc() << 5) | rd.enc());
        asm!(self, "sxth {}, {}", rd.name(is_64), rn.w());
    }

    /// `fcvt` between f32 and f64.
    pub fn fcvt_s_to_d(&mut self, rd: Fpr, rn: Fpr) {
        self.emit(0x1E22_C000 | (rn.enc() << 5) | rd.enc());
        asm!(self, "fcvt {}, {}", rd.sd(true), rn.sd(false));
    }

    pub fn fcvt_d_to_s(&mut self, rd: Fpr, rn: Fpr) {
        self.emit(0x1E62_4000 | (rn.enc() << 5) | rd.enc());
        asm!(self, "fcvt {}, {}", rd.sd(false), rn.sd(true));
    }

    /// `lsr rd, rn, #shift` (unsigned right shift by immediate `1..63` / `1..31`).
    pub fn lsr_imm(&mut self, is_64: bool, rd: Gpr, rn: Gpr, shift: u8) {
        if is_64 {
            assert!(shift < 64);
            self.emit(0xD340_FC00 | ((shift as u32) << 16) | (rn.enc() << 5) | rd.enc());
        } else {
            assert!(shift < 32);
            self.emit(0x5300_7C00 | ((shift as u32) << 16) | (rn.enc() << 5) | rd.enc());
        }
        asm!(self, "lsr {}, {}, #{}", rd.name(is_64), rn.name(is_64), shift);
    }

    /// `asr rd, rn, #shift` (arithmetic right shift by immediate).
    pub fn asr_imm(&mut self, is_64: bool, rd: Gpr, rn: Gpr, shift: u8) {
        if is_64 {
            assert!(shift < 64);
            self.emit(0x9340_FC00 | ((shift as u32) << 16) | (rn.enc() << 5) | rd.enc());
        } else {
            assert!(shift < 32);
            self.emit(0x1300_7C00 | ((shift as u32) << 16) | (rn.enc() << 5) | rd.enc());
        }
        asm!(self, "asr {}, {}, #{}", rd.name(is_64), rn.name(is_64), shift);
    }

    /// `lsl rd, rn, #shift` (logical left shift by immediate `1..63` / `1..31`).
    pub fn lsl_imm(&mut self, is_64: bool, rd: Gpr, rn: Gpr, shift: u8) {
        if shift == 0 {
            self.mov(is_64, rd, rn);
            return;
        }
        if is_64 {
            assert!(shift < 64);
            let immr = (64 - shift) as u32;
            let imms = (63 - shift) as u32;
            self.emit(0xD340_0000 | (immr << 16) | (imms << 10) | (rn.enc() << 5) | rd.enc());
        } else {
            assert!(shift < 32);
            let immr = (32 - shift) as u32;
            let imms = (31 - shift) as u32;
            self.emit(0x5300_0000 | (immr << 16) | (imms << 10) | (rn.enc() << 5) | rd.enc());
        }
        asm!(self, "lsl {}, {}, #{}", rd.name(is_64), rn.name(is_64), shift);
    }

    pub fn adr_data_reloc(&mut self, rd: Gpr, data_id: u32) {
        let off = self.buf.len() as u32;
        // `adrp rd, @rodata#id@PAGE` + `add rd, rd, @rodata#id@PAGEOFF` (±4 GiB range).
        self.emit(0x9000_0000 | rd.enc());
        self.emit(0x9100_0000 | (rd.enc() << 5) | rd.enc());
        self.buf.add_reloc(off, data_id, RelocKind::Arm64DataAdr);
        asm!(self, "adrp {}, @rodata#{}@PAGE", rd.x(), data_id);
        asm!(self, "add {}, {}, @rodata#{}@PAGEOFF", rd.x(), rd.x(), data_id);
    }

    pub fn ldr_objc_ref_reloc(&mut self, rd: Gpr, data_id: u32, is_class: bool) {
        let off = self.buf.len() as u32;
        // `adrp rd, @objc#id@PAGE` + `ldr rd, [rd, @objc#id@PAGEOFF]` (single 8B load from selrefs/classrefs).
        self.emit(0x9000_0000 | rd.enc());
        self.emit(0xF940_0000 | (rd.enc() << 5) | rd.enc());
        self.buf.add_reloc(
            off,
            data_id,
            if is_class {
                RelocKind::Arm64ObjcClassRef
            } else {
                RelocKind::Arm64ObjcSelRef
            },
        );
        let tag = if is_class { "objc_classref" } else { "objc_selref" };
        asm!(self, "adrp {}, @{}#{}@PAGE", rd.x(), tag, data_id);
        asm!(self, "ldr {}, [{}, @{}#{}@PAGEOFF]", rd.x(), rd.x(), tag, data_id);
    }

    pub fn ldr_extern_data_reloc(&mut self, rd: Gpr, data_id: u32) {
        let off = self.buf.len() as u32;
        self.emit(0x9000_0000 | rd.enc());
        self.emit(0xF940_0000 | (rd.enc() << 5) | rd.enc());
        self.buf.add_reloc(off, data_id, RelocKind::Arm64ExternDataGot);
        asm!(self, "adrp {}, @ext_data#{}@PAGE", rd.x(), data_id);
        asm!(self, "ldr {}, [{}, @ext_data#{}@PAGEOFF]", rd.x(), rd.x(), data_id);
    }

    pub fn adr_fn_reloc(&mut self, rd: Gpr, fn_id: u32) {
        let off = self.buf.len() as u32;
        // `adrp rd, @fn#id@PAGE` + `add rd, rd, @fn#id@PAGEOFF` (±4 GiB range).
        self.emit(0x9000_0000 | rd.enc());
        self.emit(0x9100_0000 | (rd.enc() << 5) | rd.enc());
        self.buf.add_reloc(off, fn_id, RelocKind::Arm64FnAdr);
        asm!(self, "adrp {}, @fn#{}@PAGE", rd.x(), fn_id);
        asm!(self, "add {}, {}, @fn#{}@PAGEOFF", rd.x(), rd.x(), fn_id);
    }

    /// `and rd, rn, #((1 << bits) - 1)` for common low-bit masks (1..=31 or 1..=63).
    pub fn and_low_mask(&mut self, is_64: bool, rd: Gpr, rn: Gpr, bits: u8) {
        assert!(bits >= 1 && bits < if is_64 { 64 } else { 32 });
        let n = if is_64 { 1u32 << 22 } else { 0 };
        let imms = (bits - 1) as u32;
        self.emit(Self::sf(is_64) | 0x1200_0000 | n | (imms << 10) | (rn.enc() << 5) | rd.enc());
        asm!(self, "and {}, {}, #0x{:x}", rd.name(is_64), rn.name(is_64), (1u64 << bits) - 1);
    }

    // --- 128-bit NEON SIMD (`@simd` & `sys` kernels) ---

    /// Register-indexed 128-bit SIMD load: `ldr qt, [rn, rm, lsl #4]`.
    pub fn ldr_q_reg(&mut self, rt: Fpr, rn: Gpr, rm: Gpr) {
        self.emit(0x3CE0_7800 | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc());
        asm!(self, "ldr {}, [{}, {}, lsl #4]", rt.q(), rn.sp(), rm.x());
    }

    /// Register-indexed 128-bit SIMD store: `str qt, [rn, rm, lsl #4]`.
    pub fn str_q_reg(&mut self, rt: Fpr, rn: Gpr, rm: Gpr) {
        self.emit(0x3CA0_7800 | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc());
        asm!(self, "str {}, [{}, {}, lsl #4]", rt.q(), rn.sp(), rm.x());
    }

    /// `ldr qt, [rn, #offset_bytes]` (16-byte aligned unsigned offset).
    pub fn ldr_q_uoff(&mut self, rt: Fpr, rn: Gpr, offset_bytes: u32) {
        assert!(offset_bytes % 16 == 0);
        let imm12 = offset_bytes >> 4;
        assert!(imm12 < 4096);
        self.emit(0x3DC0_0000 | (imm12 << 10) | (rn.enc() << 5) | rt.enc());
        if offset_bytes == 0 {
            asm!(self, "ldr {}, [{}]", rt.q(), rn.sp());
        } else {
            asm!(self, "ldr {}, [{}, #{}]", rt.q(), rn.sp(), offset_bytes);
        }
    }

    /// `str qt, [rn, #offset_bytes]` (16-byte aligned unsigned offset).
    pub fn str_q_uoff(&mut self, rt: Fpr, rn: Gpr, offset_bytes: u32) {
        assert!(offset_bytes % 16 == 0);
        let imm12 = offset_bytes >> 4;
        assert!(imm12 < 4096);
        self.emit(0x3D80_0000 | (imm12 << 10) | (rn.enc() << 5) | rt.enc());
        if offset_bytes == 0 {
            asm!(self, "str {}, [{}]", rt.q(), rn.sp());
        } else {
            asm!(self, "str {}, [{}, #{}]", rt.q(), rn.sp(), offset_bytes);
        }
    }

    /// `ldur qt, [rn, #simm9]` (unaligned 9-bit signed byte offset).
    pub fn ldur_q(&mut self, rt: Fpr, rn: Gpr, offset_bytes: i16) {
        assert!((-256..=255).contains(&offset_bytes));
        let imm9 = (offset_bytes as u32) & 0x1FF;
        self.emit(0x3CC0_0000 | (imm9 << 12) | (rn.enc() << 5) | rt.enc());
        asm!(self, "ldur {}, [{}, #{}]", rt.q(), rn.sp(), offset_bytes);
    }

    /// `stur qt, [rn, #simm9]` (unaligned 9-bit signed byte offset).
    pub fn stur_q(&mut self, rt: Fpr, rn: Gpr, offset_bytes: i16) {
        assert!((-256..=255).contains(&offset_bytes));
        let imm9 = (offset_bytes as u32) & 0x1FF;
        self.emit(0x3C80_0000 | (imm9 << 12) | (rn.enc() << 5) | rt.enc());
        asm!(self, "stur {}, [{}, #{}]", rt.q(), rn.sp(), offset_bytes);
    }

    /// `orr vd.16b, vn.16b, vn.16b` (128-bit vector move).
    pub fn mov_v128(&mut self, rd: Fpr, rn: Fpr) {
        self.emit(0x4EA0_1C00 | (rn.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "mov {}.16b, {}.16b", rd.v(), rn.v());
    }

    pub fn fadd_4s(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x4E20_D400 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fadd {}.4s, {}.4s, {}.4s", rd.v(), rn.v(), rm.v());
    }
    pub fn fsub_4s(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x4EA0_D400 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fsub {}.4s, {}.4s, {}.4s", rd.v(), rn.v(), rm.v());
    }
    pub fn fmul_4s(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x6E20_DC00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fmul {}.4s, {}.4s, {}.4s", rd.v(), rn.v(), rm.v());
    }
    pub fn fdiv_4s(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x6E20_FC00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fdiv {}.4s, {}.4s, {}.4s", rd.v(), rn.v(), rm.v());
    }
    /// `bsl vd.16b, vn.16b, vm.16b` (bitwise select: `vd = (vd & vn) | (~vd & vm)`).
    pub fn bsl_16b(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x6E60_1C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "bsl {}.16b, {}.16b, {}.16b", rd.v(), rn.v(), rm.v());
    }
    pub fn fadd_2d(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x4E60_D400 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fadd {}.2d, {}.2d, {}.2d", rd.v(), rn.v(), rm.v());
    }
    pub fn fsub_2d(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x4EE0_D400 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fsub {}.2d, {}.2d, {}.2d", rd.v(), rn.v(), rm.v());
    }
    pub fn fmul_2d(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x6E60_DC00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fmul {}.2d, {}.2d, {}.2d", rd.v(), rn.v(), rm.v());
    }
    pub fn fdiv_2d(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x6E60_FC00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "fdiv {}.2d, {}.2d, {}.2d", rd.v(), rn.v(), rm.v());
    }
    pub fn and_16b(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x4E20_1C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "and {}.16b, {}.16b, {}.16b", rd.v(), rn.v(), rm.v());
    }
    pub fn bic_16b(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x4E60_1C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "bic {}.16b, {}.16b, {}.16b", rd.v(), rn.v(), rm.v());
    }
    pub fn orr_16b(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x4EA0_1C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "orr {}.16b, {}.16b, {}.16b", rd.v(), rn.v(), rm.v());
    }
    pub fn eor_16b(&mut self, rd: Fpr, rn: Fpr, rm: Fpr) {
        self.emit(0x6E20_1C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
        asm!(self, "eor {}.16b, {}.16b, {}.16b", rd.v(), rn.v(), rm.v());
    }
    pub fn not_16b(&mut self, rd: Fpr, rn: Fpr) {
        self.emit(0x6E20_5800 | (rn.enc() << 5) | rd.enc());
        asm!(self, "not {}.16b, {}.16b", rd.v(), rn.v());
    }
    pub fn dup_vec_gp(&mut self, imm5: u32, rd: Fpr, rn: Gpr) {
        self.emit(0x4E00_0C00 | (imm5 << 16) | (rn.enc() << 5) | rd.enc());
        let (arr, is_64) = match imm5 {
            1 => ("16b", false),
            2 => ("8h", false),
            4 => ("4s", false),
            _ => ("2d", true),
        };
        asm!(self, "dup {}.{}, {}", rd.v(), arr, rn.name(is_64));
    }
    pub fn dup_vec_elem0(&mut self, imm5: u32, rd: Fpr, rn: Fpr) {
        self.emit(0x4E00_0400 | (imm5 << 16) | (rn.enc() << 5) | rd.enc());
        let (arr, elem) = match imm5 {
            1 => ("16b", "b"),
            2 => ("8h", "h"),
            4 => ("4s", "s"),
            _ => ("2d", "d"),
        };
        asm!(self, "dup {}.{}, {}.{}[0]", rd.v(), arr, rn.v(), elem);
    }
    pub fn ins_gp(&mut self, imm5: u32, rd: Fpr, rn: Gpr) {
        self.emit(0x4E00_1C00 | (imm5 << 16) | (rn.enc() << 5) | rd.enc());
        let (elem, idx, is_64) = if imm5 & 1 != 0 {
            ("b", imm5 >> 1, false)
        } else if imm5 & 2 != 0 {
            ("h", imm5 >> 2, false)
        } else if imm5 & 4 != 0 {
            ("s", imm5 >> 3, false)
        } else {
            ("d", imm5 >> 4, true)
        };
        asm!(self, "ins {}.{}[{}], {}", rd.v(), elem, idx, rn.name(is_64));
    }
    pub fn umov_gp(&mut self, q: bool, imm5: u32, rd: Gpr, rn: Fpr) {
        let base = if q { 0x4E00_3C00 } else { 0x0E00_3C00 };
        self.emit(base | (imm5 << 16) | (rn.enc() << 5) | rd.enc());
        let (elem, idx) = if imm5 & 1 != 0 {
            ("b", imm5 >> 1)
        } else if imm5 & 2 != 0 {
            ("h", imm5 >> 2)
        } else if imm5 & 4 != 0 {
            ("s", imm5 >> 3)
        } else {
            ("d", imm5 >> 4)
        };
        asm!(self, "umov {}, {}.{}[{}]", rd.name(q), rn.v(), elem, idx);
    }
    pub fn ext_16b(&mut self, rd: Fpr, rn: Fpr, rm: Fpr, imm4: u32) {
        self.emit(0x6E00_0000 | (rm.enc() << 16) | ((imm4 & 0xF) << 11) | (rn.enc() << 5) | rd.enc());
        asm!(self, "ext {}.16b, {}.16b, {}.16b, #{}", rd.v(), rn.v(), rm.v(), imm4 & 0xF);
    }
    pub fn rbit(&mut self, is_64: bool, rd: Gpr, rn: Gpr) {
        self.emit(Self::sf(is_64) | 0x5AC0_0000 | (rn.enc() << 5) | rd.enc());
        asm!(self, "rbit {}, {}", rd.name(is_64), rn.name(is_64));
    }
    pub fn clz(&mut self, is_64: bool, rd: Gpr, rn: Gpr) {
        self.emit(Self::sf(is_64) | 0x5AC0_1000 | (rn.enc() << 5) | rd.enc());
        asm!(self, "clz {}, {}", rd.name(is_64), rn.name(is_64));
    }
    pub fn cnt_8b(&mut self, rd: Fpr, rn: Fpr) {
        self.emit(0x0E20_5800 | (rn.enc() << 5) | rd.enc());
        asm!(self, "cnt {}.8b, {}.8b", rd.v(), rn.v());
    }
    pub fn addv_8b(&mut self, rd: Fpr, rn: Fpr) {
        self.emit(0x0E31_B800 | (rn.enc() << 5) | rd.enc());
        asm!(self, "addv b{}, {}.8b", rd.0, rn.v());
    }
}

// ---------------------------------------------------------------------------
// Direct IR → AArch64 Machine Code Emitter
// ---------------------------------------------------------------------------

use crate::config::{OptConfig, TargetOs};
use crate::ir::*;
use crate::regalloc::{
    CopyMove, FramePlan, Loc, PReg, RegAllocation, RegClass, RematOp, TargetDesc,
    resolve_parallel_copies,
};

const S0: Gpr = Gpr::X16;
const S1: Gpr = Gpr::X17;
const FS0: Fpr = Fpr(16);
const FS1: Fpr = Fpr(17);

#[derive(Clone, Copy, Debug)]
struct ColdBoundsTrap {
    label: Label,
    idx_loc: Loc,
    len_loc: Loc,
    idx_const: Option<i64>,
    len_const: Option<i64>,
    file_did: DataId,
    packed_line_col: u32,
    contract_did: DataId,
}

/// Reusable scratch buffers for zero-allocation AArch64 code emission.
#[derive(Debug, Default)]
pub struct Arm64EmitScratch {
    labels: Vec<Label>,
    const_ints: Vec<Option<i64>>,
    use_counts: Vec<u32>,
    mul_defs: Vec<Option<(ValueId, ValueId)>>,
    zext32_defs: Vec<Option<ValueId>>,
    idx_addrs: Vec<Option<(ValueId, ValueId, u8)>>,
    def_inst: Vec<u32>,
    def_block: Vec<u32>,
    fused_skip: Vec<bool>,
    select_flags: Vec<Option<Cond>>,
    order: Vec<usize>,
    tmp_copies: Vec<(Loc, Loc, IrType)>,
    resolved: Vec<CopyMove>,
    pre_locs: Vec<Loc>,
    stack_params: Vec<(Loc, u32, IrType)>,
    cold_traps: Vec<ColdBoundsTrap>,
    trap_files: Vec<(DataId, bool, Label)>,
}

impl Arm64EmitScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn emit_arm64_with_mode(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    frame: &FramePlan,
    cfg: &OptConfig,
    aot: bool,
    opt_use_counts: Option<&[u32]>,
    scratch: &mut Arm64EmitScratch,
    buf: &mut CodeBuf,
) -> Result<(), String> {
    buf.clear();
    let nblocks = func.blocks.len();
    scratch.labels.clear();
    for _ in 0..nblocks {
        scratch.labels.push(buf.new_label());
    }
    scratch.cold_traps.clear();
    scratch.trap_files.clear();

    let nvals = func.value_types.len();
    scratch.const_ints.clear();
    scratch.const_ints.resize(nvals, None);
    let have_opt_uc = opt_use_counts.is_some_and(|u| u.len() >= nvals);
    if !have_opt_uc {
        scratch.use_counts.clear();
        scratch.use_counts.resize(nvals, 0);
    }
    scratch.select_flags.clear();
    scratch.select_flags.resize(nvals, None);
    scratch.mul_defs.clear();
    let mut has_mul = false;
    scratch.zext32_defs.clear();
    let mut has_zext32 = false;
    let mut has_mem_op = false;
    scratch.idx_addrs.clear();
    scratch.def_inst.clear();
    scratch.def_block.clear();
    scratch.fused_skip.clear();

    let use_counts: &[u32] = if cfg.addr_folding {
        scratch.def_inst.resize(nvals, u32::MAX);
        scratch.def_block.resize(nvals, u32::MAX);
        scratch.fused_skip.resize(func.insts.len(), false);
        // O(N) pass: record def instruction, def block, constants, muls (and use counts if not handed off).
        for (bi, b) in func.blocks.iter().enumerate() {
            for ii in b.insts_range() {
                let inst = func.insts[ii];
                if inst.is_nop() {
                    continue;
                }
                if inst.dst != ValueId::NONE {
                    let di = inst.dst.0 as usize;
                    scratch.def_inst[di] = ii as u32;
                    scratch.def_block[di] = bi as u32;
                    match inst.op {
                        Op::ConstInt(c) => scratch.const_ints[di] = Some(c),
                        Op::Mul(a, b) => {
                            if !has_mul {
                                scratch.mul_defs.resize(nvals, None);
                                has_mul = true;
                            }
                            scratch.mul_defs[di] = Some((a, b));
                        }
                        Op::ZExt(a) if inst.ty == IrType::I64 && func.val_ty(a) == IrType::I32 => {
                            if !has_zext32 {
                                scratch.zext32_defs.resize(nvals, None);
                                has_zext32 = true;
                            }
                            scratch.zext32_defs[di] = Some(a);
                        }
                        Op::Load { offset: 0, .. } | Op::Store { offset: 0, .. } => {
                            has_mem_op = true;
                        }
                        _ => {}
                    }
                } else if matches!(inst.op, Op::Store { offset: 0, .. }) {
                    has_mem_op = true;
                }
                if !have_opt_uc {
                    func.for_each_inst_use(inst, |u| scratch.use_counts[u.0 as usize] += 1);
                }
            }
            if !have_opt_uc {
                func.for_each_term_use(b.term, |u| scratch.use_counts[u.0 as usize] += 1);
            }
        }
        let uc: &[u32] = if let Some(opt_uc) = opt_use_counts.filter(|u| u.len() >= nvals) {
            opt_uc
        } else {
            scratch.use_counts.as_slice()
        };

        // O(N) pass: mark single-use constants, muls, and cmps folded into consumers in same block.
        for (bi, b) in func.blocks.iter().enumerate() {
            let bi_u32 = bi as u32;
            for ii in b.insts_range() {
                let inst = func.insts[ii];
                match inst.op {
                    Op::Nop => continue,
                    Op::Add(lhs, rhs) => {
                        let ri = rhs.0 as usize;
                        let li = lhs.0 as usize;
                        if let Some(c) = scratch.const_ints[ri] {
                            if (0..4096).contains(&c)
                                && uc[ri] == 1
                                && scratch.def_block[ri] == bi_u32
                            {
                                scratch.fused_skip[scratch.def_inst[ri] as usize] = true;
                            }
                        } else if has_mul && let Some((mx, my)) = scratch.mul_defs[ri] {
                            let di = scratch.def_inst[ri] as usize;
                            if uc[ri] == 1
                                && scratch.def_block[ri] == bi_u32
                                && di + 1 == ii
                                && matches!(alloc.loc(mx), Loc::Reg(_))
                                && matches!(alloc.loc(my), Loc::Reg(_))
                                && matches!(alloc.loc(lhs), Loc::Reg(_))
                            {
                                scratch.fused_skip[di] = true;
                            }
                        } else if has_mul && let Some((mx, my)) = scratch.mul_defs[li] {
                            let di = scratch.def_inst[li] as usize;
                            let adj = di + 1 == ii
                                || (di + 2 == ii
                                    && matches!(func.insts[di + 1].op, Op::ZExt(_))
                                    && func.insts[di + 1].dst == rhs
                                    && alloc.loc(rhs) != alloc.loc(mx)
                                    && alloc.loc(rhs) != alloc.loc(my));
                            if uc[li] == 1
                                && scratch.def_block[li] == bi_u32
                                && adj
                                && matches!(alloc.loc(mx), Loc::Reg(_))
                                && matches!(alloc.loc(my), Loc::Reg(_))
                                && matches!(alloc.loc(rhs), Loc::Reg(_))
                            {
                                scratch.fused_skip[di] = true;
                            }
                        }
                    }
                    Op::Sub(lhs, rhs) => {
                        let ri = rhs.0 as usize;
                        if let Some(c) = scratch.const_ints[ri] {
                            if (0..4096).contains(&c)
                                && uc[ri] == 1
                                && scratch.def_block[ri] == bi_u32
                            {
                                scratch.fused_skip[scratch.def_inst[ri] as usize] = true;
                            }
                        } else if has_mul && let Some((mx, _)) = scratch.mul_defs[ri] {
                            let di = scratch.def_inst[ri] as usize;
                            if uc[ri] == 1
                                && scratch.def_block[ri] == bi_u32
                                && di + 1 == ii
                                && matches!(alloc.loc(mx), Loc::Reg(_))
                                && matches!(alloc.loc(lhs), Loc::Reg(_))
                            {
                                scratch.fused_skip[di] = true;
                            }
                        }
                    }
                    Op::SAddTrap(_, rhs)
                    | Op::UAddTrap(_, rhs)
                    | Op::SSubTrap(_, rhs)
                    | Op::USubTrap(_, rhs) => {
                        if !matches!(inst.ty, IrType::I8 | IrType::I16) {
                            let ri = rhs.0 as usize;
                            if let Some(c) = scratch.const_ints[ri] {
                                if (0..4096).contains(&c)
                                    && uc[ri] == 1
                                    && scratch.def_block[ri] == bi_u32
                                {
                                    scratch.fused_skip[scratch.def_inst[ri] as usize] = true;
                                }
                            }
                        }
                    }
                    Op::ICmp(cc, _, rhs) => {
                        let id = inst.dst.0 as usize;
                        if uc[id] > 1 {
                            let mut remaining = uc[id];
                            for &next in &func.insts[ii + 1..b.insts_range().end] {
                                match next.op {
                                    Op::Select { cond, .. } if cond == inst.dst => {
                                        remaining -= 1;
                                        if remaining == 0 {
                                            scratch.select_flags[id] = Some(icmp_to_arm64(cc));
                                            break;
                                        }
                                    }
                                    Op::Nop | Op::ConstInt(_) | Op::Add(..) | Op::Sub(..) => {}
                                    _ => break,
                                }
                            }
                        }
                        let ri = rhs.0 as usize;
                        if let Some(c) = scratch.const_ints[ri] {
                            if (0..4096).contains(&c)
                                && uc[ri] == 1
                                && scratch.def_block[ri] == bi_u32
                            {
                                scratch.fused_skip[scratch.def_inst[ri] as usize] = true;
                            }
                        }
                    }
                    Op::And(_, rhs) => {
                        let ri = rhs.0 as usize;
                        if let Some(c) = scratch.const_ints[ri] {
                            if is_low_bit_mask(c, inst.ty.is_64())
                                && uc[ri] == 1
                                && scratch.def_block[ri] == bi_u32
                            {
                                scratch.fused_skip[scratch.def_inst[ri] as usize] = true;
                            }
                        }
                    }
                    Op::Shl(_, rhs) | Op::LShr(_, rhs) | Op::AShr(_, rhs) => {
                        let ri = rhs.0 as usize;
                        if let Some(c) = scratch.const_ints[ri] {
                            let max = if inst.ty.is_64() { 64 } else { 32 };
                            let min = if matches!(inst.op, Op::Shl(..)) { 0 } else { 1 };
                            if (min..max).contains(&c) && uc[ri] == 1 {
                                scratch.fused_skip[scratch.def_inst[ri] as usize] = true;
                            }
                        }
                    }
                    Op::Select { cond, .. } => {
                        let ci = cond.0 as usize;
                        if uc[ci] == 1 && scratch.def_block[ci] == bi_u32 {
                            let di = scratch.def_inst[ci] as usize;
                            if di + 1 == ii && matches!(func.insts[di].op, Op::ICmp(..)) {
                                scratch.fused_skip[di] = true;
                            }
                        }
                    }
                    Op::TrapBounds { len, .. } => {
                        let ri = len.0 as usize;
                        if let Some(c) = scratch.const_ints[ri] {
                            if (0..4096).contains(&c)
                                && uc[ri] == 1
                                && scratch.def_block[ri] == bi_u32
                            {
                                scratch.fused_skip[scratch.def_inst[ri] as usize] = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Term::BrIf { cond, .. } = b.term {
                let ci_v = cond.0 as usize;
                if uc[ci_v] == 1 && scratch.def_block[ci_v] == bi_u32 {
                    let di = scratch.def_inst[ci_v] as usize;
                    let is_last = func.insts[di + 1..b.insts_range().end]
                        .iter()
                        .all(|ins| ins.is_nop());
                    if is_last && matches!(func.insts[di].op, Op::ICmp(..)) {
                        scratch.fused_skip[di] = true;
                    }
                }
            }

            // O(N) pass: fuse adjacent scaled-index addressing `Shl/Mul + Add + Load/Store`
            // (and 1-byte `Add + Load/Store`) into `ldr/str [base, idx, lsl #s]`.
            if !has_mem_op {
                continue;
            }
            let br = b.insts_range();
            let mut ii = br.start;
            while ii < br.end {
                if scratch.fused_skip[ii] {
                    ii += 1;
                    continue;
                }
                if ii + 2 < br.end {
                    let i0 = func.insts[ii];
                    let i1 = func.insts[ii + 1];
                    let i2 = func.insts[ii + 2];
                    let shl_info = match i0.op {
                        Op::Shl(a, b)
                            if i0.dst != ValueId::NONE && uc[i0.dst.0 as usize] == 1 =>
                        {
                            match scratch.const_ints[b.0 as usize] {
                                Some(1) => Some((a, 1u8)),
                                Some(2) => Some((a, 2u8)),
                                Some(3) => Some((a, 3u8)),
                                _ => None,
                            }
                        }
                        Op::Mul(a, b)
                            if i0.dst != ValueId::NONE && uc[i0.dst.0 as usize] == 1 =>
                        {
                            match (
                                scratch.const_ints[a.0 as usize],
                                scratch.const_ints[b.0 as usize],
                            ) {
                                (_, Some(2)) => Some((a, 1u8)),
                                (_, Some(4)) => Some((a, 2u8)),
                                (_, Some(8)) => Some((a, 3u8)),
                                (Some(2), _) => Some((b, 1u8)),
                                (Some(4), _) => Some((b, 2u8)),
                                (Some(8), _) => Some((b, 3u8)),
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    if let Some((idx, sz_log2)) = shl_info {
                        let base_opt = if let Op::Add(a1, b1) = i1.op
                            && i1.dst != ValueId::NONE
                            && uc[i1.dst.0 as usize] == 1
                        {
                            if b1 == i0.dst {
                                Some(a1)
                            } else if a1 == i0.dst {
                                Some(b1)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(base) = base_opt {
                            let scale_bytes = 1u32 << sz_log2;
                            let mem_ok = match i2.op {
                                Op::Load { ptr, offset: 0 } => {
                                    ptr == i1.dst && i2.ty.byte_size() == scale_bytes
                                }
                                Op::Store { ptr, offset: 0, val } => {
                                    ptr == i1.dst && func.val_ty(val).byte_size() == scale_bytes
                                }
                                _ => false,
                            };
                            if mem_ok
                                && func.val_ty(idx).is_64()
                                && scratch.const_ints[idx.0 as usize].is_none()
                                && matches!(alloc.loc(base), Loc::Reg(_))
                                && matches!(alloc.loc(idx), Loc::Reg(_))
                            {
                                if scratch.idx_addrs.is_empty() {
                                    scratch.idx_addrs.resize(nvals, None);
                                }
                                scratch.idx_addrs[i1.dst.0 as usize] =
                                    Some((base, idx, sz_log2));
                                scratch.fused_skip[ii] = true;
                                scratch.fused_skip[ii + 1] = true;
                                ii += 3;
                                continue;
                            }
                        }
                    }
                }
                if ii + 1 < br.end {
                    let i0 = func.insts[ii];
                    let i1 = func.insts[ii + 1];
                    if let Op::Add(base, idx) = i0.op
                        && i0.dst != ValueId::NONE
                        && uc[i0.dst.0 as usize] == 1
                        && func.val_ty(base) == IrType::Ptr
                        && func.val_ty(idx).is_64()
                    {
                        let mem_ok = match i1.op {
                            Op::Load { ptr, offset: 0 } => ptr == i0.dst && i1.ty.byte_size() == 1,
                            Op::Store { ptr, offset: 0, val } => {
                                ptr == i0.dst && func.val_ty(val).byte_size() == 1
                            }
                            _ => false,
                        };
                        if mem_ok
                            && scratch.const_ints[idx.0 as usize].is_none()
                            && matches!(alloc.loc(base), Loc::Reg(_))
                            && matches!(alloc.loc(idx), Loc::Reg(_))
                        {
                            if scratch.idx_addrs.is_empty() {
                                scratch.idx_addrs.resize(nvals, None);
                            }
                            scratch.idx_addrs[i0.dst.0 as usize] =
                                Some((base, idx, 0));
                            scratch.fused_skip[ii] = true;
                            ii += 2;
                            continue;
                        }
                    }
                }
                ii += 1;
            }
        }
        uc
    } else if let Some(opt_uc) = opt_use_counts.filter(|u| u.len() >= nvals) {
        opt_uc
    } else {
        scratch.use_counts.as_slice()
    };

    // Build block emission order without heap allocation.
    scratch.order.clear();
    if let Some(sw) = frame.shrink_wrap {
        scratch.order.push(0usize);
        scratch.order.push(sw.fast_exit_bb.0 as usize);
        scratch.order.push(sw.slow_entry_bb.0 as usize);
        for bi in 1..nblocks {
            if bi != sw.fast_exit_bb.0 as usize && bi != sw.slow_entry_bb.0 as usize {
                scratch.order.push(bi);
            }
        }
    } else if cfg.peephole && nblocks > 2 && !alloc.block_order.is_empty() {
        for &b in &alloc.block_order {
            let bi = b as usize;
            if !matches!(func.blocks[bi].term, Term::Unreachable | Term::None) {
                scratch.order.push(bi);
            }
        }
        for &b in &alloc.block_order {
            let bi = b as usize;
            if matches!(func.blocks[bi].term, Term::Unreachable | Term::None) {
                scratch.order.push(bi);
            }
        }
    } else {
        for bi in 0..nblocks {
            scratch.order.push(bi);
        }
    }

    let is_naked = func.call_conv == CallConv::Naked;
    let is_interrupt = matches!(
        func.call_conv,
        CallConv::Interrupt | CallConv::InterruptErrorCode
    );
    let over_align = !is_naked && frame.stack_align > 16;
    let save_fp = !is_naked && (alloc.has_calls || target.frame_pointers || over_align || is_interrupt);
    let sp_adjust = compute_arm64_sp_adjust(save_fp, frame);
    scratch.pre_locs.clear();
    if frame.shrink_wrap.is_some() {
        scratch.pre_locs.extend_from_slice(&alloc.locs);
        let entry = &func.blocks[0];
        let mut gp_i = 0usize;
        let mut fp_i = 0usize;
        for (pi, &pv) in func.block_params[entry.params_range()].iter().enumerate() {
            let ty = func.val_ty(pv);
            if pi == 0 && func.call_conv == CallConv::ExternCSretX8 {
                scratch.pre_locs[pv.0 as usize] = Loc::Reg(PReg(Gpr::X8.0));
                continue;
            }
            match TargetDesc::reg_class(ty) {
                Some(RegClass::Gp) => {
                    scratch.pre_locs[pv.0 as usize] = Loc::Reg(PReg(target.gp_args[gp_i]));
                    gp_i += 1;
                }
                Some(RegClass::Fp) => {
                    scratch.pre_locs[pv.0 as usize] = Loc::Reg(PReg(target.fp_args[fp_i]));
                    fp_i += 1;
                }
                None => {}
            }
        }
    }

    let emit_entry_param_moves = |tmp_copies: &mut Vec<(Loc, Loc, IrType)>,
                                  resolved: &mut Vec<CopyMove>,
                                  stack_params: &mut Vec<(Loc, u32, IrType)>,
                                  buf: &mut CodeBuf| {
        let entry = &func.blocks[0];
        tmp_copies.clear();
        stack_params.clear();
        let mut gp_i = 0usize;
        let mut fp_i = 0usize;
        let mut stack_off = 0u32;
        let darwin_pack = target.target_os == TargetOs::MacOs
            && matches!(func.call_conv, CallConv::ExternC | CallConv::ExternCSretX8);
        for (pi, &pv) in func.block_params[entry.params_range()].iter().enumerate() {
            let dst = alloc.loc(pv);
            let ty = func.val_ty(pv);
            if pi == 0 && func.call_conv == CallConv::ExternCSretX8 {
                tmp_copies.push((dst, Loc::Reg(PReg(Gpr::X8.0)), ty));
                continue;
            }
            let (align, slot_sz) = if matches!(ty, IrType::V128(_)) {
                (16u32, 16u32)
            } else if darwin_pack {
                let sz = ty.byte_size().max(1);
                (sz, sz)
            } else {
                (8u32, 8u32)
            };
            let src = match TargetDesc::reg_class(ty) {
                Some(RegClass::Gp) => {
                    if gp_i < target.gp_args.len() {
                        let r = PReg(target.gp_args[gp_i]);
                        gp_i += 1;
                        Loc::Reg(r)
                    } else {
                        stack_off = (stack_off + align - 1) & !(align - 1);
                        let base_off = if over_align { 16 } else { sp_adjust };
                        stack_params.push((dst, base_off + stack_off, ty));
                        stack_off += slot_sz;
                        continue;
                    }
                }
                Some(RegClass::Fp) => {
                    if fp_i < target.fp_args.len() {
                        let r = PReg(target.fp_args[fp_i]);
                        fp_i += 1;
                        Loc::Reg(r)
                    } else {
                        stack_off = (stack_off + align - 1) & !(align - 1);
                        let base_off = if over_align { 16 } else { sp_adjust };
                        stack_params.push((dst, base_off + stack_off, ty));
                        stack_off += slot_sz;
                        continue;
                    }
                }
                None => continue,
            };
            tmp_copies.push((dst, src, ty));
        }
        resolve_parallel_copies(tmp_copies, PReg(S0.0), PReg(FS0.0), resolved);
        for &mv in resolved.iter() {
            emit_arm64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
        }
        for &(dst, off, ty) in stack_params.iter() {
            if dst == Loc::None {
                continue;
            }
            match TargetDesc::reg_class(ty) {
                Some(RegClass::Fp) if matches!(ty, IrType::V128(_)) => {
                    let fd = dst_fp_reg(dst, FS0);
                    if over_align {
                        let mut e = Arm64Enc::new(buf);
                        if (off % 16) == 0 && (off / 16) < 4096 {
                            e.ldr_q_uoff(fd, Gpr::FP, off);
                        } else {
                            e.mov_imm64(S1, off as u64);
                            e.add(true, S1, Gpr::FP, S1);
                            e.ldr_q_uoff(fd, S1, 0);
                        }
                    } else {
                        emit_arm64_ldr_q_sp(&mut Arm64Enc::new(buf), fd, off, S1);
                    }
                    store_if_spilled_v128(dst, fd, frame, buf);
                }
                Some(RegClass::Fp) => {
                    let is_f64 = ty == IrType::F64;
                    let fd = dst_fp_reg(dst, FS0);
                    if over_align {
                        let mut e = Arm64Enc::new(buf);
                        let shift = if is_f64 { 3 } else { 2 };
                        if (off >> shift) < 4096 {
                            e.ldr_fp_uoff(is_f64, fd, Gpr::FP, off);
                        } else {
                            e.mov_imm64(S1, off as u64);
                            e.add(true, S1, Gpr::FP, S1);
                            e.ldr_fp_uoff(is_f64, fd, S1, 0);
                        }
                    } else {
                        emit_arm64_ldr_fp_sp(&mut Arm64Enc::new(buf), is_f64, fd, off, S1);
                    }
                    store_if_spilled_fp(dst, fd, is_f64, frame, buf);
                }
                Some(RegClass::Gp) => {
                    let rd = dst_gp_reg(dst, S0);
                    let sz = if darwin_pack {
                        ty.byte_size().trailing_zeros() as u8
                    } else {
                        3u8
                    };
                    if over_align {
                        let mut e = Arm64Enc::new(buf);
                        if (off >> sz) < 4096 {
                            e.ldr_uoff(sz, rd, Gpr::FP, off);
                        } else {
                            e.mov_imm64(S1, off as u64);
                            e.add(true, S1, Gpr::FP, S1);
                            e.ldr_uoff(sz, rd, S1, 0);
                        }
                    } else {
                        let mut e = Arm64Enc::new(buf);
                        if (off >> sz) < 4096 {
                            e.ldr_uoff(sz, rd, Gpr::SP, off);
                        } else {
                            let lo = emit_arm64_sp_page(&mut e, rd, off);
                            e.ldr_uoff(sz, rd, rd, lo);
                        }
                    }
                    store_if_spilled_gp(dst, rd, frame, buf);
                }
                None => {}
            }
        }
    };

    if frame.shrink_wrap.is_none() && !is_naked {
        if !frame.omit_frame {
            emit_arm64_prologue(alloc, frame, sp_adjust, save_fp, is_interrupt, buf);
        }
        if is_interrupt && func.blocks[0].params_len >= 1 {
            // Pass `Ptr[InterruptFrame]` (`[elr_el1, spsr_el1]`) in X0 before entry param moves.
            let isr_off = arm64_callee_save_base(alloc, frame)
                + ((frame.saved_gp.len() + 1) / 2 * 16) as u32;
            let mut e = Arm64Enc::new(buf);
            if isr_off < 4096 {
                e.add_imm(true, Gpr::X0, Gpr::SP, isr_off as u16, false);
            } else {
                e.mov_imm64(S0, isr_off as u64);
                e.add_sp_reg(Gpr::X0, S0);
            }
            if func.call_conv == CallConv::InterruptErrorCode && func.blocks[0].params_len >= 2 {
                e.emit(0xD538_5201u32);
                asm!(e, "mrs x1, esr_el1");
            }
        }
        emit_entry_param_moves(
            &mut scratch.tmp_copies,
            &mut scratch.resolved,
            &mut scratch.stack_params,
            buf,
        );
    }

    let mut overflow_trap_label: Option<Label> = None;

    for ord_idx in 0..scratch.order.len() {
        let bi = scratch.order[ord_idx];
        let next_bb = scratch.order.get(ord_idx + 1).copied();
        buf.bind_label(scratch.labels[bi]);

        let is_fast_exit = frame
            .shrink_wrap
            .is_some_and(|sw| sw.fast_exit_bb.0 as usize == bi);
        let is_pre_prologue = frame.shrink_wrap.is_some() && (bi == 0 || is_fast_exit);
        if frame
            .shrink_wrap
            .is_some_and(|sw| sw.slow_entry_bb.0 as usize == bi)
        {
            emit_arm64_prologue(alloc, frame, sp_adjust, save_fp, is_interrupt, buf);
            emit_entry_param_moves(
            &mut scratch.tmp_copies,
            &mut scratch.resolved,
            &mut scratch.stack_params,
            buf,
        );
        }

        let cur_locs: &[Loc] = if is_pre_prologue {
            &scratch.pre_locs
        } else {
            &alloc.locs
        };

        let b = &func.blocks[bi];
        let range = b.insts_range();
        let mut ii = range.start;
        while ii < range.end {
            let cur_ii = ii;
            ii += 1;
            if cfg.addr_folding && scratch.fused_skip[cur_ii] {
                continue;
            }
            let inst = func.insts[cur_ii];
            if inst.is_nop() {
                continue;
            }
            if is_naked && !inst.has_side_effects() {
                continue;
            }
            if buf.inspect_enabled() {
                let (sp, orig) = func
                    .inst_meta
                    .get(cur_ii)
                    .copied()
                    .unwrap_or((crate::span::Span::DUMMY, crate::link::OriginTag::UserWork));
                buf.set_inspect_ctx(cur_ii as u32, sp, orig);
            }
            if let Op::TrapBounds { idx, len, loc_id } = inst.op {
                let is_ule = (loc_id & TRAP_BOUNDS_ULE) != 0;
                let tl = func.trap_locs[(loc_id & !TRAP_BOUNDS_ULE) as usize];
                let trap_lbl = buf.new_label();
                let idx_loc = cur_locs[idx.0 as usize];
                let len_loc = cur_locs[len.0 as usize];
                let idx_const = scratch.const_ints[idx.0 as usize];
                let len_const = scratch.const_ints[len.0 as usize];
                scratch.cold_traps.push(ColdBoundsTrap {
                    label: trap_lbl,
                    idx_loc,
                    len_loc,
                    idx_const,
                    len_const,
                    file_did: tl.file_did,
                    packed_line_col: tl.packed_line_col,
                    contract_did: tl.contract_did,
                });
                let r_idx = if let Some(c) = idx_const {
                    if !cfg.addr_folding
                        || !scratch
                            .fused_skip
                            .get(func.val_def[idx.0 as usize] as usize)
                            .copied()
                            .unwrap_or(false)
                    {
                        load_gp_reg(idx_loc, S0, true, frame, buf)
                    } else {
                        Arm64Enc::new(buf).mov_imm64(S0, c as u64);
                        S0
                    }
                } else {
                    load_gp_reg(idx_loc, S0, true, frame, buf)
                };
                if let Some(c) = len_const && (0..4096).contains(&c) {
                    Arm64Enc::new(buf).cmp_imm(true, r_idx, c as u16);
                } else {
                    let r_len = load_gp_reg(len_loc, S1, true, frame, buf);
                    Arm64Enc::new(buf).cmp(true, r_idx, r_len);
                }
                Arm64Enc::new(buf).b_cond(if is_ule { Cond::Hi } else { Cond::Hs }, trap_lbl);
                continue;
            }
            if matches!(inst.op, Op::Call { .. } | Op::CallIndirect { .. }) {
                let mut scan = ii;
                while scan < range.end && func.insts[scan].is_nop() {
                    scan += 1;
                }
                if scan < range.end && matches!(func.insts[scan].op, Op::CallRet(_)) {
                    let mut call_no_dst = inst;
                    call_no_dst.dst = ValueId::NONE;
                    emit_arm64_inst(
                        func,
                        target,
                        cur_locs,
                        frame,
                        cfg,
                        aot,
                        call_no_dst,
                        bi as u32,
                        &scratch.const_ints,
                        use_counts,
                        &scratch.mul_defs,
                        &scratch.zext32_defs,
                        &scratch.idx_addrs,
                        &scratch.def_inst,
                        &scratch.def_block,
                        &scratch.fused_skip,
                        &scratch.select_flags,
                        &mut overflow_trap_label,
                        &mut scratch.tmp_copies,
                        &mut scratch.resolved,
                        buf,
                    );
                    scratch.tmp_copies.clear();
                    let mut gp_i = 0usize;
                    let mut fp_i = 0usize;
                    let inst_ty = inst.ty;
                    let ret0_loc = match TargetDesc::reg_class(inst_ty) {
                        Some(RegClass::Gp) => {
                            let r = Loc::Reg(PReg(target.gp_rets[gp_i]));
                            gp_i += 1;
                            r
                        }
                        Some(RegClass::Fp) => {
                            let r = Loc::Reg(PReg(target.fp_rets[fp_i]));
                            fp_i += 1;
                            r
                        }
                        None => Loc::None,
                    };
                    if inst.dst != ValueId::NONE && ret0_loc != Loc::None {
                        let dloc = cur_locs[inst.dst.0 as usize];
                        if dloc != Loc::None {
                            scratch.tmp_copies.push((dloc, ret0_loc, inst_ty));
                        }
                    }
                    ii = scan;
                    while ii < range.end {
                        let rinst = func.insts[ii];
                        if rinst.is_nop() {
                            ii += 1;
                            continue;
                        }
                        if !matches!(rinst.op, Op::CallRet(_)) {
                            break;
                        }
                        let rty = rinst.ty;
                        let rloc = match TargetDesc::reg_class(rty) {
                            Some(RegClass::Gp) => {
                                let r = Loc::Reg(PReg(target.gp_rets[gp_i]));
                                gp_i += 1;
                                r
                            }
                            Some(RegClass::Fp) => {
                                let r = Loc::Reg(PReg(target.fp_rets[fp_i]));
                                fp_i += 1;
                                r
                            }
                            None => Loc::None,
                        };
                        if (!cfg.addr_folding || !scratch.fused_skip[ii])
                            && rinst.dst != ValueId::NONE
                            && rloc != Loc::None
                        {
                            let dloc = cur_locs[rinst.dst.0 as usize];
                            if dloc != Loc::None {
                                scratch.tmp_copies.push((dloc, rloc, rty));
                            }
                        }
                        ii += 1;
                    }
                    resolve_parallel_copies(
                        &scratch.tmp_copies,
                        PReg(S0.0),
                        PReg(FS0.0),
                        &mut scratch.resolved,
                    );
                    for &mv in &scratch.resolved {
                        emit_arm64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
                    }
                    continue;
                }
            }
            if cfg.addr_folding
                && matches!(
                    inst.op,
                    Op::UDiv(..)
                        | Op::SDiv(..)
                        | Op::VLoad { .. }
                        | Op::VStore { .. }
                        | Op::VStreamStore { .. }
                )
            {
                let mut scan = ii;
                while scan < range.end
                    && (scratch.fused_skip[scan] || func.insts[scan].is_nop())
                {
                    scan += 1;
                }
                if scan < range.end {
                    let next = func.insts[scan];
                    match (inst.op, next.op) {
                        (Op::UDiv(a1, b1), Op::URem(a2, b2))
                        | (Op::SDiv(a1, b1), Op::SRem(a2, b2))
                            if a1 == a2 && b1 == b2 && inst.ty == next.ty =>
                        {
                            let is_64 = inst.ty.is_64();
                            let is_signed = matches!(inst.op, Op::SDiv(..));
                            let is_narrow = matches!(inst.ty, IrType::I8 | IrType::I16);
                            let q_loc = cur_locs[inst.dst.0 as usize];
                            let r_loc = cur_locs[next.dst.0 as usize];
                            if let (Loc::Reg(ra_p), Loc::Reg(rb_p)) =
                                (cur_locs[a1.0 as usize], cur_locs[b1.0 as usize])
                            {
                                let ra = Gpr(ra_p.0);
                                let rb = Gpr(rb_p.0);
                                if is_narrow {
                                    if let Loc::Reg(rq_p) = q_loc
                                        && r_loc != q_loc
                                    {
                                        let rq = Gpr(rq_p.0);
                                        let rr = dst_gp_reg(r_loc, S1);
                                        let mut e = Arm64Enc::new(buf);
                                        match (inst.ty, is_signed) {
                                            (IrType::I8, true) => {
                                                e.sxtb(false, S0, ra);
                                                e.sxtb(false, S1, rb);
                                            }
                                            (IrType::I8, false) => {
                                                e.and_low_mask(false, S0, ra, 8);
                                                e.and_low_mask(false, S1, rb, 8);
                                            }
                                            (IrType::I16, true) => {
                                                e.sxth(false, S0, ra);
                                                e.sxth(false, S1, rb);
                                            }
                                            _ => {
                                                e.and_low_mask(false, S0, ra, 16);
                                                e.and_low_mask(false, S1, rb, 16);
                                            }
                                        }
                                        if is_signed {
                                            e.sdiv(false, rq, S0, S1);
                                        } else {
                                            e.udiv(false, rq, S0, S1);
                                        }
                                        e.msub(false, rr, rq, S1, S0);
                                        store_if_spilled_gp(r_loc, rr, frame, buf);
                                        ii = scan + 1;
                                        continue;
                                    }
                                } else {
                                    let rq = dst_gp_reg(q_loc, S0);
                                    if rq != ra && rq != rb {
                                        let rr = dst_gp_reg(r_loc, S1);
                                        {
                                            let mut e = Arm64Enc::new(buf);
                                            if is_signed {
                                                e.sdiv(is_64, rq, ra, rb);
                                            } else {
                                                e.udiv(is_64, rq, ra, rb);
                                            }
                                        }
                                        store_if_spilled_gp(q_loc, rq, frame, buf);
                                        Arm64Enc::new(buf).msub(is_64, rr, rq, rb, ra);
                                        store_if_spilled_gp(r_loc, rr, frame, buf);
                                        ii = scan + 1;
                                        continue;
                                    }
                                }
                            }
                        }
                        (
                            Op::VLoad { ptr: p0, offset: o0 },
                            Op::VLoad { ptr: p1, offset: o1 },
                        ) if p0 == p1
                            && o1 == o0 + 16
                            && o0 % 16 == 0
                            && (-1024..=1008).contains(&o0) =>
                        {
                            let l0 = cur_locs[inst.dst.0 as usize];
                            let l1 = cur_locs[next.dst.0 as usize];
                            if let (Loc::Reg(f0), Loc::Reg(f1)) = (l0, l1)
                                && f0 != f1
                            {
                                let rp = load_gp_reg(cur_locs[p0.0 as usize], S0, true, frame, buf);
                                Arm64Enc::new(buf).ldp_q_off(Fpr(f0.0), Fpr(f1.0), rp, o0 as i16);
                                ii = scan + 1;
                                continue;
                            }
                        }
                        (
                            Op::VStore { ptr: p0, offset: o0, val: v0 },
                            Op::VStore { ptr: p1, offset: o1, val: v1 },
                        ) if p0 == p1
                            && o1 == o0 + 16
                            && o0 % 16 == 0
                            && (-1024..=1008).contains(&o0) =>
                        {
                            let rp = load_gp_reg(cur_locs[p0.0 as usize], S0, true, frame, buf);
                            let f0 = load_v128_reg(cur_locs[v0.0 as usize], FS0, frame, buf);
                            let f1 = load_v128_reg(cur_locs[v1.0 as usize], FS1, frame, buf);
                            Arm64Enc::new(buf).stp_q_off(f0, f1, rp, o0 as i16);
                            ii = scan + 1;
                            continue;
                        }
                        (
                            Op::VStreamStore { ptr: p0, offset: o0, val: v0, .. },
                            Op::VStreamStore { ptr: p1, offset: o1, val: v1, .. },
                        ) if p0 == p1
                            && o1 == o0 + 16
                            && o0 % 16 == 0
                            && (-1024..=1008).contains(&o0) =>
                        {
                            let rp = load_gp_reg(cur_locs[p0.0 as usize], S0, true, frame, buf);
                            let f0 = load_v128_reg(cur_locs[v0.0 as usize], FS0, frame, buf);
                            let f1 = load_v128_reg(cur_locs[v1.0 as usize], FS1, frame, buf);
                            Arm64Enc::new(buf).stnp_q_off(f0, f1, rp, o0 as i16);
                            ii = scan + 1;
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            emit_arm64_inst(
                func,
                target,
                cur_locs,
                frame,
                cfg,
                aot,
                inst,
                bi as u32,
                &scratch.const_ints,
                use_counts,
                &scratch.mul_defs,
                &scratch.zext32_defs,
                &scratch.idx_addrs,
                &scratch.def_inst,
                &scratch.def_block,
                &scratch.fused_skip,
                &scratch.select_flags,
                &mut overflow_trap_label,
                &mut scratch.tmp_copies,
                &mut scratch.resolved,
                buf,
            );
        }

        if buf.inspect_enabled() {
            buf.set_inspect_ctx(
                u32::MAX,
                crate::span::Span::DUMMY,
                crate::link::OriginTag::UserWork,
            );
        }

        match b.term {
            Term::None | Term::Unreachable => {
                Arm64Enc::new(buf).brk(1);
            }
            Term::Ret(ret_args) => {
                if ret_args.len > 0 {
                    scratch.tmp_copies.clear();
                    let mut gp_i = 0;
                    let mut fp_i = 0;
                    for &v in &func.args[ret_args.as_usize()] {
                        let ty = func.val_ty(v);
                        let ret_loc = match TargetDesc::reg_class(ty) {
                            Some(RegClass::Gp) => {
                                let r = Loc::Reg(PReg(target.gp_rets[gp_i]));
                                gp_i += 1;
                                r
                            }
                            Some(RegClass::Fp) => {
                                let r = Loc::Reg(PReg(target.fp_rets[fp_i]));
                                fp_i += 1;
                                r
                            }
                            None => continue,
                        };
                        scratch
                            .tmp_copies
                            .push((ret_loc, cur_locs[v.0 as usize], ty));
                    }
                    resolve_parallel_copies(
                        &scratch.tmp_copies,
                        PReg(S0.0),
                        PReg(FS0.0),
                        &mut scratch.resolved,
                    );
                    for &mv in &scratch.resolved {
                        emit_arm64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
                    }
                }
                if !frame.omit_frame && !is_fast_exit {
                    emit_arm64_epilogue(alloc, frame, sp_adjust, save_fp, is_interrupt, buf);
                }
                if is_naked {
                    // `@naked` functions emit no epilogue or `ret`.
                } else if matches!(func.call_conv, CallConv::Interrupt | CallConv::InterruptErrorCode) {
                    let mut e = Arm64Enc::new(buf);
                    e.emit(0xD69F_03E0u32);
                    asm!(e, "eret");
                } else {
                    Arm64Enc::new(buf).ret();
                }
            }
            Term::TailCall {
                target_fn,
                args,
                call_conv,
            } => {
                emit_arm64_call_args(
                    func,
                    target,
                    cur_locs,
                    frame,
                    cfg,
                    args,
                    None,
                    call_conv,
                    &mut scratch.tmp_copies,
                    &mut scratch.resolved,
                    buf,
                );
                if !frame.omit_frame && !is_fast_exit {
                    emit_arm64_epilogue(alloc, frame, sp_adjust, save_fp, is_interrupt, buf);
                }
                Arm64Enc::new(buf).b_reloc(target_fn);
            }
            Term::Br { target: tb, args } => {
                emit_arm64_edge_copies(
                    func,
                    cur_locs,
                    frame,
                    cfg,
                    tb,
                    args,
                    &mut scratch.tmp_copies,
                    &mut scratch.resolved,
                    buf,
                );
                if !(cfg.peephole && next_bb == Some(tb.0 as usize)) {
                    Arm64Enc::new(buf).b(scratch.labels[tb.0 as usize]);
                }
            }
            Term::BrIf {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let ci_v = cond.0 as usize;
                if buf.inspect_enabled() && cfg.addr_folding && scratch.def_block[ci_v] == bi as u32 {
                    let di = scratch.def_inst[ci_v] as usize;
                    if let Some(&(sp, orig)) = func.inst_meta.get(di) {
                        buf.set_inspect_ctx(di as u32, sp, orig);
                    }
                }
                let fused_cmp = if cfg.addr_folding
                    && use_counts[ci_v] == 1
                    && scratch.def_block[ci_v] == bi as u32
                {
                    let di = scratch.def_inst[ci_v] as usize;
                    if scratch.fused_skip[di] {
                        if let Op::ICmp(cc, a, b) = func.insts[di].op {
                            Some((cc, a, b))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                let then_has_args = then_args.len > 0;
                let else_has_args = else_args.len > 0;
                let then_fallthrough =
                    cfg.peephole && next_bb == Some(then_bb.0 as usize) && !then_has_args;
                let else_fallthrough =
                    cfg.peephole && next_bb == Some(else_bb.0 as usize) && !else_has_args;

                if !then_has_args && !else_has_args {
                    if let Some((cc, a, b)) = fused_cmp {
                        emit_arm64_cmp_operands(
                            func,
                            cur_locs,
                            frame,
                            cfg,
                            cc,
                            a,
                            b,
                            &scratch.const_ints,
                            buf,
                        );
                        let arm_cc = icmp_to_arm64(cc);
                        if then_fallthrough {
                            Arm64Enc::new(buf)
                                .b_cond(arm_cc.invert(), scratch.labels[else_bb.0 as usize]);
                        } else if else_fallthrough {
                            Arm64Enc::new(buf).b_cond(arm_cc, scratch.labels[then_bb.0 as usize]);
                        } else {
                            Arm64Enc::new(buf).b_cond(arm_cc, scratch.labels[then_bb.0 as usize]);
                            Arm64Enc::new(buf).b(scratch.labels[else_bb.0 as usize]);
                        }
                    } else {
                        let cr = load_gp_reg(cur_locs[cond.0 as usize], S0, false, frame, buf);
                        if then_fallthrough {
                            Arm64Enc::new(buf).cbz(false, cr, scratch.labels[else_bb.0 as usize]);
                        } else if else_fallthrough {
                            Arm64Enc::new(buf).cbnz(false, cr, scratch.labels[then_bb.0 as usize]);
                        } else {
                            Arm64Enc::new(buf).cbnz(false, cr, scratch.labels[then_bb.0 as usize]);
                            Arm64Enc::new(buf).b(scratch.labels[else_bb.0 as usize]);
                        }
                    }
                } else {
                    // A coalesced countdown backedge needs no edge block or separate compare.
                    if let Some((ICmpCond::Ne, count, zero)) = fused_cmp
                        && then_bb.0 as usize == bi
                        && scratch.const_ints[zero.0 as usize] == Some(0)
                        && !matches!(func.val_ty(count), IrType::I8 | IrType::I16)
                        && func.args[then_args.as_usize()].iter().zip(func.block_params(then_bb))
                            .all(|(a, p)| cur_locs[a.0 as usize] == cur_locs[p.0 as usize])
                    {
                        let reg = load_gp_reg(cur_locs[count.0 as usize], S0, func.val_ty(count).is_64(), frame, buf);
                        Arm64Enc::new(buf).cbnz(func.val_ty(count).is_64(), reg, scratch.labels[bi]);
                        emit_arm64_edge_copies(func, cur_locs, frame, cfg, else_bb, else_args,
                            &mut scratch.tmp_copies, &mut scratch.resolved, buf);
                        if next_bb != Some(else_bb.0 as usize) {
                            Arm64Enc::new(buf).b(scratch.labels[else_bb.0 as usize]);
                        }
                        continue;
                    }
                    let l_else_edge = buf.new_label();
                    if let Some((cc, a, b)) = fused_cmp {
                        emit_arm64_cmp_operands(
                            func,
                            cur_locs,
                            frame,
                            cfg,
                            cc,
                            a,
                            b,
                            &scratch.const_ints,
                            buf,
                        );
                        Arm64Enc::new(buf).b_cond(icmp_to_arm64(cc).invert(), l_else_edge);
                    } else {
                        let cr = load_gp_reg(cur_locs[cond.0 as usize], S0, false, frame, buf);
                        Arm64Enc::new(buf).cbz(false, cr, l_else_edge);
                    }
                    emit_arm64_edge_copies(
                        func,
                        cur_locs,
                        frame,
                        cfg,
                        then_bb,
                        then_args,
                        &mut scratch.tmp_copies,
                        &mut scratch.resolved,
                        buf,
                    );
                    Arm64Enc::new(buf).b(scratch.labels[then_bb.0 as usize]);
                    buf.bind_label(l_else_edge);
                    emit_arm64_edge_copies(
                        func,
                        cur_locs,
                        frame,
                        cfg,
                        else_bb,
                        else_args,
                        &mut scratch.tmp_copies,
                        &mut scratch.resolved,
                        buf,
                    );
                    if !(cfg.peephole && next_bb == Some(else_bb.0 as usize)) {
                        Arm64Enc::new(buf).b(scratch.labels[else_bb.0 as usize]);
                    }
                }
            }
        }
    }

    if let Some(trap_lbl) = overflow_trap_label {
        if buf.inspect_enabled() {
            buf.set_inspect_ctx(
                u32::MAX,
                crate::span::Span::DUMMY,
                crate::link::OriginTag::OverflowTrap,
            );
        }
        buf.bind_label(trap_lbl);
        Arm64Enc::new(buf).brk(0xFFF0);
    }

    if !scratch.cold_traps.is_empty() {
        if target.freestanding {
            for ct in &scratch.cold_traps {
                buf.bind_label(ct.label);
            }
            if buf.inspect_enabled() {
                buf.set_inspect_ctx(
                    u32::MAX,
                    crate::span::Span::DUMMY,
                    crate::link::OriginTag::BoundsCheck,
                );
            }
            Arm64Enc::new(buf).brk(0xFFF0);
        } else {
            let a0 = Gpr(target.gp_args[0]);
            let a1 = Gpr(target.gp_args[1]);
            let a2 = Gpr(target.gp_args[2]);
            let a3 = Gpr(target.gp_args[3]);
            for i in 0..scratch.cold_traps.len() {
                let ct = scratch.cold_traps[i];
                let is_contract = ct.contract_did != DataId(u32::MAX);
                let common_lbl = if let Some(&(_, _, lbl)) = scratch
                    .trap_files
                    .iter()
                    .find(|&&(d, ic, _)| d == ct.file_did && ic == is_contract)
                {
                    lbl
                } else {
                    let lbl = buf.new_label();
                    scratch.trap_files.push((ct.file_did, is_contract, lbl));
                    lbl
                };
                if buf.inspect_enabled() {
                    buf.set_inspect_ctx(
                        u32::MAX,
                        crate::span::Span::DUMMY,
                        crate::link::OriginTag::BoundsCheck,
                    );
                }
                buf.bind_label(ct.label);
                if is_contract {
                    let mut e = Arm64Enc::new(buf);
                    e.adr_data_reloc(a2, ct.contract_did.0);
                    e.mov_imm64(a1, ct.packed_line_col as u64);
                    e.b(common_lbl);
                } else {
                    scratch.tmp_copies.clear();
                    if ct.idx_const.is_none() {
                        scratch.tmp_copies.push((Loc::Reg(PReg(a2.0)), ct.idx_loc, IrType::I64));
                    }
                    if ct.len_const.is_none() {
                        scratch.tmp_copies.push((Loc::Reg(PReg(a3.0)), ct.len_loc, IrType::I64));
                    }
                    if !scratch.tmp_copies.is_empty() {
                        resolve_parallel_copies(
                            &scratch.tmp_copies,
                            PReg(S0.0),
                            PReg(FS0.0),
                            &mut scratch.resolved,
                        );
                        for &mv in &scratch.resolved {
                            emit_arm64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
                        }
                    }
                    let mut e = Arm64Enc::new(buf);
                    if let Some(c) = ct.idx_const {
                        e.mov_imm64(a2, c as u64);
                    }
                    if let Some(c) = ct.len_const {
                        e.mov_imm64(a3, c as u64);
                    }
                    e.mov_imm64(a1, ct.packed_line_col as u64);
                    e.b(common_lbl);
                }
            }
            for &(file_did, is_contract, common_lbl) in &scratch.trap_files {
                buf.bind_label(common_lbl);
                let mut e = Arm64Enc::new(buf);
                e.adr_data_reloc(a0, file_did.0);
                let rt = if is_contract {
                    crate::runtime::RuntimeFn::TrapContractLoc
                } else {
                    crate::runtime::RuntimeFn::TrapBoundsLoc
                };
                if aot {
                    e.bl_runtime_reloc(rt as u32);
                } else {
                    e.mov_imm64(S0, rt.addr() as u64);
                    e.blr(S0);
                }
                e.brk(0xFFF0);
            }
        }
    }

    buf.finish_labels()
}

fn compute_arm64_sp_adjust(save_fp: bool, frame: &FramePlan) -> u32 {
    let lr_bytes = if save_fp { 16 } else { 0 };
    (frame.stack_size + lr_bytes + 15) & !15
}

fn arm64_callee_save_base(alloc: &RegAllocation, frame: &FramePlan) -> u32 {
    ((frame.spill_base + (alloc.num_spills as u32) * frame.spill_stride) + 15) & !15
}

fn emit_arm64_sp_sub(e: &mut Arm64Enc<'_>, sp_adjust: u32) {
    let hi = (sp_adjust >> 12) as u16;
    let lo = (sp_adjust & 0xFFF) as u16;
    if hi > 1 {
        // Inline 4 KB stack probing so large frames touch every intermediate
        // page and never skip the OS stack guard page.
        e.movz(true, S0, hi, 0);
        let probe_lbl = e.buf.new_label();
        e.buf.bind_label(probe_lbl);
        e.sub_imm(true, Gpr::SP, Gpr::SP, 1, true);
        e.str_uoff(3, Gpr::XZR, Gpr::SP, 0);
        e.sub_imm(true, S0, S0, 1, false);
        e.cbnz(true, S0, probe_lbl);
    } else if hi == 1 {
        e.sub_imm(true, Gpr::SP, Gpr::SP, 1, true);
        e.str_uoff(3, Gpr::XZR, Gpr::SP, 0);
    }
    if lo > 0 {
        e.sub_imm(true, Gpr::SP, Gpr::SP, lo, false);
    }
}

fn emit_arm64_sp_add(e: &mut Arm64Enc<'_>, sp_adjust: u32) {
    let hi = (sp_adjust >> 12) as u16;
    let lo = (sp_adjust & 0xFFF) as u16;
    if lo > 0 {
        e.add_imm(true, Gpr::SP, Gpr::SP, lo, false);
    }
    if hi > 0 {
        e.add_imm(true, Gpr::SP, Gpr::SP, hi, true);
    }
}

/// Emit `dst = SP + (off & !0xFFF)` and return `off & 0xFFF`.
#[inline]
fn emit_arm64_sp_page(e: &mut Arm64Enc<'_>, dst: Gpr, off: u32) -> u32 {
    let hi = off >> 12;
    let lo = off & 0xFFF;
    if hi < 4096 {
        e.add_imm(true, dst, Gpr::SP, hi as u16, true);
    } else {
        e.mov_imm64(dst, (off & !0xFFF) as u64);
        e.add_sp_reg(dst, dst);
    }
    lo
}

/// Emit `rd = SP + off` for any 32-bit unsigned offset without clobbering any other GP register.
#[inline]
fn emit_arm64_sp_off(e: &mut Arm64Enc<'_>, rd: Gpr, off: u32) {
    if off < 4096 {
        e.add_imm(true, rd, Gpr::SP, off as u16, false);
    } else if off < (1 << 24) {
        let hi = (off >> 12) as u16;
        let lo = (off & 0xFFF) as u16;
        e.add_imm(true, rd, Gpr::SP, hi, true);
        if lo != 0 {
            e.add_imm(true, rd, rd, lo, false);
        }
    } else {
        e.mov_imm64(rd, off as u64);
        e.add_sp_reg(rd, rd);
    }
}

#[inline]
fn emit_arm64_ldr_sp(e: &mut Arm64Enc<'_>, rt: Gpr, off: u32) {
    if (off >> 3) < 4096 {
        e.ldr_uoff(3, rt, Gpr::SP, off);
    } else {
        let lo = emit_arm64_sp_page(e, rt, off);
        e.ldr_uoff(3, rt, rt, lo);
    }
}

#[inline]
fn emit_arm64_str_sp(e: &mut Arm64Enc<'_>, rt: Gpr, off: u32, scratch: Gpr) {
    debug_assert_ne!(rt, scratch);
    if (off >> 3) < 4096 {
        e.str_uoff(3, rt, Gpr::SP, off);
    } else {
        let lo = emit_arm64_sp_page(e, scratch, off);
        e.str_uoff(3, rt, scratch, lo);
    }
}

#[inline]
fn emit_arm64_ldr_fp_sp(e: &mut Arm64Enc<'_>, is_f64: bool, rt: Fpr, off: u32, scratch: Gpr) {
    let shift = if is_f64 { 3 } else { 2 };
    if (off >> shift) < 4096 {
        e.ldr_fp_uoff(is_f64, rt, Gpr::SP, off);
    } else {
        let lo = emit_arm64_sp_page(e, scratch, off);
        e.ldr_fp_uoff(is_f64, rt, scratch, lo);
    }
}

#[inline]
fn emit_arm64_str_fp_sp(e: &mut Arm64Enc<'_>, is_f64: bool, rt: Fpr, off: u32, scratch: Gpr) {
    let shift = if is_f64 { 3 } else { 2 };
    if (off >> shift) < 4096 {
        e.str_fp_uoff(is_f64, rt, Gpr::SP, off);
    } else {
        let lo = emit_arm64_sp_page(e, scratch, off);
        e.str_fp_uoff(is_f64, rt, scratch, lo);
    }
}

#[inline]
fn emit_arm64_ldr_q_sp(e: &mut Arm64Enc<'_>, rt: Fpr, off: u32, scratch: Gpr) {
    if off % 16 == 0 && (off >> 4) < 4096 {
        e.ldr_q_uoff(rt, Gpr::SP, off);
    } else if off <= 255 {
        e.ldur_q(rt, Gpr::SP, off as i16);
    } else {
        let lo = emit_arm64_sp_page(e, scratch, off);
        if lo % 16 == 0 {
            e.ldr_q_uoff(rt, scratch, lo);
        } else {
            e.add_imm(true, scratch, scratch, lo as u16, false);
            e.ldr_q_uoff(rt, scratch, 0);
        }
    }
}

#[inline]
fn emit_arm64_str_q_sp(e: &mut Arm64Enc<'_>, rt: Fpr, off: u32, scratch: Gpr) {
    if off % 16 == 0 && (off >> 4) < 4096 {
        e.str_q_uoff(rt, Gpr::SP, off);
    } else if off <= 255 {
        e.stur_q(rt, Gpr::SP, off as i16);
    } else {
        let lo = emit_arm64_sp_page(e, scratch, off);
        if lo % 16 == 0 {
            e.str_q_uoff(rt, scratch, lo);
        } else {
            e.add_imm(true, scratch, scratch, lo as u16, false);
            e.str_q_uoff(rt, scratch, 0);
        }
    }
}

fn emit_arm64_store_pair(e: &mut Arm64Enc<'_>, r1: Gpr, r2: Gpr, off: u32) {
    if off <= 504 {
        e.stp_off(r1, r2, Gpr::SP, off as i16);
    } else if ((off + 8) >> 3) < 4096 {
        e.str_uoff(3, r1, Gpr::SP, off);
        e.str_uoff(3, r2, Gpr::SP, off + 8);
    } else {
        let lo = emit_arm64_sp_page(e, S0, off);
        if lo <= 504 {
            e.stp_off(r1, r2, S0, lo as i16);
        } else {
            e.str_uoff(3, r1, S0, lo);
            e.str_uoff(3, r2, S0, lo + 8);
        }
    }
}

fn emit_arm64_load_pair(e: &mut Arm64Enc<'_>, r1: Gpr, r2: Gpr, off: u32) {
    if off <= 504 {
        e.ldp_off(r1, r2, Gpr::SP, off as i16);
    } else if ((off + 8) >> 3) < 4096 {
        e.ldr_uoff(3, r1, Gpr::SP, off);
        e.ldr_uoff(3, r2, Gpr::SP, off + 8);
    } else {
        let lo = emit_arm64_sp_page(e, S0, off);
        if lo <= 504 {
            e.ldp_off(r1, r2, S0, lo as i16);
        } else {
            e.ldr_uoff(3, r1, S0, lo);
            e.ldr_uoff(3, r2, S0, lo + 8);
        }
    }
}

fn emit_arm64_prologue(
    alloc: &RegAllocation,
    frame: &FramePlan,
    sp_adjust: u32,
    save_fp: bool,
    is_interrupt: bool,
    buf: &mut CodeBuf,
) {
    let prev = buf.push_origin(crate::link::OriginTag::PrologueEpilogue, u16::MAX);
    let mut e = Arm64Enc::new(buf);
    if is_interrupt {
        // Save X16/X17 (S0/S1) first so large-frame probing, over-alignment, and page-addressing can use them freely.
        e.stp_pre(S0, S1, Gpr::SP, -16);
    }
    if save_fp {
        if sp_adjust <= 504 && frame.stack_align <= 16 {
            emit_arm64_sp_sub(&mut e, sp_adjust);
            e.stp_off(Gpr::FP, Gpr::LR, Gpr::SP, (sp_adjust - 16) as i16);
            e.add_imm(true, Gpr::FP, Gpr::SP, (sp_adjust - 16) as u16, false);
        } else {
            e.stp_pre(Gpr::FP, Gpr::LR, Gpr::SP, -16);
            e.mov(true, Gpr::FP, Gpr::SP);
            emit_arm64_sp_sub(&mut e, sp_adjust - 16);
            if frame.stack_align > 16 {
                e.add_imm(true, S0, Gpr::SP, 0, false);
                e.mov_imm64(S1, !(frame.stack_align as u64 - 1));
                e.and(true, S0, S0, S1);
                e.add_imm(true, Gpr::SP, S0, 0, false);
            }
        }
    } else if sp_adjust > 0 {
        emit_arm64_sp_sub(&mut e, sp_adjust);
    }
    let mut off = arm64_callee_save_base(alloc, frame);
    let mut i = 0;
    while i + 1 < frame.saved_gp.len() {
        let r1 = Gpr(frame.saved_gp[i].0);
        let r2 = Gpr(frame.saved_gp[i + 1].0);
        if !(is_interrupt && r1 == S0 && r2 == S1) {
            emit_arm64_store_pair(&mut e, r1, r2, off);
        }
        off += 16;
        i += 2;
    }
    if i < frame.saved_gp.len() {
        emit_arm64_str_sp(&mut e, Gpr(frame.saved_gp[i].0), off, S0);
        off += 16;
    }
    if is_interrupt {
        if off <= 504 {
            e.emit(0xD538_4020u32 | S0.enc());
            asm!(e, "mrs {}, elr_el1", S0.name(true));
            e.emit(0xD538_4000u32 | S1.enc());
            asm!(e, "mrs {}, spsr_el1", S1.name(true));
            e.stp_off(S0, S1, Gpr::SP, off as i16);
        } else if ((off + 8) >> 3) < 4096 {
            e.emit(0xD538_4020u32 | S0.enc());
            asm!(e, "mrs {}, elr_el1", S0.name(true));
            e.emit(0xD538_4000u32 | S1.enc());
            asm!(e, "mrs {}, spsr_el1", S1.name(true));
            e.str_uoff(3, S0, Gpr::SP, off);
            e.str_uoff(3, S1, Gpr::SP, off + 8);
        } else {
            let lo = emit_arm64_sp_page(&mut e, S0, off);
            e.emit(0xD538_4020u32 | S1.enc());
            asm!(e, "mrs {}, elr_el1", S1.name(true));
            e.str_uoff(3, S1, S0, lo);
            e.emit(0xD538_4000u32 | S1.enc());
            asm!(e, "mrs {}, spsr_el1", S1.name(true));
            e.str_uoff(3, S1, S0, lo + 8);
        }
        off += 16;
    }
    for &fr in &frame.saved_fp {
        emit_arm64_str_fp_sp(&mut e, true, Fpr(fr.0), off, S0);
        off += 8;
    }
    buf.pop_origin(prev);
}

fn emit_arm64_epilogue(
    alloc: &RegAllocation,
    frame: &FramePlan,
    sp_adjust: u32,
    save_fp: bool,
    is_interrupt: bool,
    buf: &mut CodeBuf,
) {
    let prev = buf.push_origin(crate::link::OriginTag::PrologueEpilogue, u16::MAX);
    let mut e = Arm64Enc::new(buf);
    let gp_base = arm64_callee_save_base(alloc, frame);
    let gp_bytes = ((frame.saved_gp.len() + 1) / 2 * 16) as u32;
    if is_interrupt {
        // Restore ELR_EL1/SPSR_EL1 BEFORE saved_gp and X16/X17 so S0/S1 stay free scratch regs.
        let isr_off = gp_base + gp_bytes;
        if isr_off <= 504 {
            e.ldp_off(S0, S1, Gpr::SP, isr_off as i16);
            e.emit(0xD518_4020u32 | S0.enc());
            asm!(e, "msr elr_el1, {}", S0.name(true));
            e.emit(0xD518_4000u32 | S1.enc());
            asm!(e, "msr spsr_el1, {}", S1.name(true));
        } else if ((isr_off + 8) >> 3) < 4096 {
            e.ldr_uoff(3, S0, Gpr::SP, isr_off);
            e.ldr_uoff(3, S1, Gpr::SP, isr_off + 8);
            e.emit(0xD518_4020u32 | S0.enc());
            asm!(e, "msr elr_el1, {}", S0.name(true));
            e.emit(0xD518_4000u32 | S1.enc());
            asm!(e, "msr spsr_el1, {}", S1.name(true));
        } else {
            let lo = emit_arm64_sp_page(&mut e, S0, isr_off);
            e.ldr_uoff(3, S1, S0, lo);
            e.emit(0xD518_4020u32 | S1.enc());
            asm!(e, "msr elr_el1, {}", S1.name(true));
            e.ldr_uoff(3, S1, S0, lo + 8);
            e.emit(0xD518_4000u32 | S1.enc());
            asm!(e, "msr spsr_el1, {}", S1.name(true));
        }
    }
    let mut off = gp_base;
    let mut i = 0;
    while i + 1 < frame.saved_gp.len() {
        let r1 = Gpr(frame.saved_gp[i].0);
        let r2 = Gpr(frame.saved_gp[i + 1].0);
        if !(is_interrupt && r1 == S0 && r2 == S1) {
            emit_arm64_load_pair(&mut e, r1, r2, off);
        }
        off += 16;
        i += 2;
    }
    if i < frame.saved_gp.len() {
        emit_arm64_ldr_sp(&mut e, Gpr(frame.saved_gp[i].0), off);
        off += 16;
    }
    if is_interrupt {
        off += 16;
    }
    for &fr in &frame.saved_fp {
        emit_arm64_ldr_fp_sp(&mut e, true, Fpr(fr.0), off, S0);
        off += 8;
    }
    if save_fp {
        if frame.stack_align > 16 {
            e.add_imm(true, Gpr::SP, Gpr::FP, 0, false);
            e.ldp_post(Gpr::FP, Gpr::LR, Gpr::SP, 16);
        } else if sp_adjust <= 504 {
            e.ldp_off(Gpr::FP, Gpr::LR, Gpr::SP, (sp_adjust - 16) as i16);
            emit_arm64_sp_add(&mut e, sp_adjust);
        } else {
            emit_arm64_sp_add(&mut e, sp_adjust - 16);
            e.ldp_post(Gpr::FP, Gpr::LR, Gpr::SP, 16);
        }
    } else if sp_adjust > 0 {
        emit_arm64_sp_add(&mut e, sp_adjust);
    }
    if is_interrupt {
        e.ldp_post(S0, S1, Gpr::SP, 16);
    }
    buf.pop_origin(prev);
}

#[allow(clippy::too_many_arguments)]
fn emit_arm64_inst(
    func: &IrFunc,
    target: &TargetDesc,
    locs: &[Loc],
    frame: &FramePlan,
    cfg: &OptConfig,
    aot: bool,
    inst: Inst,
    cur_bi: u32,
    const_ints: &[Option<i64>],
    use_counts: &[u32],
    mul_defs: &[Option<(ValueId, ValueId)>],
    zext32_defs: &[Option<ValueId>],
    idx_addrs: &[Option<(ValueId, ValueId, u8)>],
    def_inst: &[u32],
    def_block: &[u32],
    fused_skip: &[bool],
    select_flags: &[Option<Cond>],
    overflow_trap_label: &mut Option<Label>,
    tmp_copies: &mut Vec<(Loc, Loc, IrType)>,
    resolved: &mut Vec<CopyMove>,
    buf: &mut CodeBuf,
) {
    if inst.is_nop() {
        return;
    }
    let loc_of = |v: ValueId| locs[v.0 as usize];
    let is_64 = inst.ty.is_64();
    let dst_loc = if inst.dst == ValueId::NONE {
        Loc::None
    } else {
        loc_of(inst.dst)
    };
    if inst.dst != ValueId::NONE
        && matches!(dst_loc, Loc::None | Loc::Remat(_))
        && !matches!(
            inst.op,
            Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. }
        )
    {
        return; // Dead or rematerialized value
    }

    match inst.op {
        Op::Nop => {}
        Op::ConstInt(c) => {
            let rd = dst_gp_reg(dst_loc, S0);
            Arm64Enc::new(buf).mov_imm64(rd, c as u64);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::ConstFloat(bits) => {
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            e.mov_imm64(S0, bits);
            e.fmov_gp_to_fp(inst.ty == IrType::F64, fd, S0);
            store_if_spilled_fp(dst_loc, fd, inst.ty == IrType::F64, frame, buf);
        }
        Op::Copy(a) => {
            emit_arm64_move(dst_loc, loc_of(a), inst.ty, frame, cfg, buf);
        }
        Op::Add(a, b) => {
            let rd = dst_gp_reg(dst_loc, S0);
            if cfg.addr_folding {
                let bi = b.0 as usize;
                let ai = a.0 as usize;
                if let Some(c) = const_ints[bi] {
                    if (0..4096).contains(&c) && use_counts[bi] == 1 && def_block[bi] == cur_bi {
                        let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
                        Arm64Enc::new(buf).add_imm(is_64, rd, ra, c as u16, false);
                        store_if_spilled_gp(dst_loc, rd, frame, buf);
                        return;
                    }
                }
                if !mul_defs.is_empty() {
                    if let Some((mx, my)) = mul_defs[bi] {
                        if def_block[bi] == cur_bi && fused_skip[def_inst[bi] as usize] {
                            let rx = load_gp_reg(loc_of(mx), S0, is_64, frame, buf);
                            let ry = load_gp_reg(loc_of(my), S1, is_64, frame, buf);
                            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
                            if is_64
                                && !zext32_defs.is_empty()
                                && zext32_defs[mx.0 as usize].is_some()
                                && zext32_defs[my.0 as usize].is_some()
                            {
                                Arm64Enc::new(buf).umaddl(rd, rx, ry, ra);
                            } else {
                                Arm64Enc::new(buf).madd(is_64, rd, rx, ry, ra);
                            }
                            store_if_spilled_gp(dst_loc, rd, frame, buf);
                            return;
                        }
                    }
                    if let Some((mx, my)) = mul_defs[ai] {
                        if def_block[ai] == cur_bi && fused_skip[def_inst[ai] as usize] {
                            let rx = load_gp_reg(loc_of(mx), S0, is_64, frame, buf);
                            let ry = load_gp_reg(loc_of(my), S1, is_64, frame, buf);
                            let rb = load_gp_reg(loc_of(b), S0, is_64, frame, buf);
                            if is_64
                                && !zext32_defs.is_empty()
                                && zext32_defs[mx.0 as usize].is_some()
                                && zext32_defs[my.0 as usize].is_some()
                            {
                                Arm64Enc::new(buf).umaddl(rd, rx, ry, rb);
                            } else {
                                Arm64Enc::new(buf).madd(is_64, rd, rx, ry, rb);
                            }
                            store_if_spilled_gp(dst_loc, rd, frame, buf);
                            return;
                        }
                    }
                }
            }
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            Arm64Enc::new(buf).add(is_64, rd, ra, rb);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Sub(a, b) => {
            let rd = dst_gp_reg(dst_loc, S0);
            if cfg.addr_folding {
                let bi = b.0 as usize;
                if let Some(c) = const_ints[bi] {
                    if (0..4096).contains(&c) {
                        let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
                        Arm64Enc::new(buf).sub_imm(is_64, rd, ra, c as u16, false);
                        store_if_spilled_gp(dst_loc, rd, frame, buf);
                        return;
                    }
                }
                if !mul_defs.is_empty()
                    && let Some((mx, my)) = mul_defs[bi]
                {
                    if def_block[bi] == cur_bi && fused_skip[def_inst[bi] as usize] {
                        let rx = load_gp_reg(loc_of(mx), S0, is_64, frame, buf);
                        let ry = load_gp_reg(loc_of(my), S1, is_64, frame, buf);
                        let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
                        Arm64Enc::new(buf).msub(is_64, rd, rx, ry, ra);
                        store_if_spilled_gp(dst_loc, rd, frame, buf);
                        return;
                    }
                }
            }
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            Arm64Enc::new(buf).sub(is_64, rd, ra, rb);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Mul(a, b) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            if is_64
                && !zext32_defs.is_empty()
                && zext32_defs[a.0 as usize].is_some()
                && zext32_defs[b.0 as usize].is_some()
            {
                Arm64Enc::new(buf).umull(rd, ra, rb);
            } else {
                Arm64Enc::new(buf).mul(is_64, rd, ra, rb);
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::SAddTrap(a, b)
        | Op::UAddTrap(a, b)
        | Op::SSubTrap(a, b)
        | Op::USubTrap(a, b)
        | Op::SMulTrap(a, b)
        | Op::UMulTrap(a, b) => {
            let emit_cond_trap =
                |e: &mut Arm64Enc<'_>, ok_cond: u32, trap_cond: u32, trap_lbl: &mut Option<Label>| {
                    if e.buf.len() < 512 * 1024 {
                        let lbl = *trap_lbl.get_or_insert_with(|| e.buf.new_label());
                        e.b_cond_raw_label(trap_cond, lbl);
                    } else {
                        e.b_cond_raw_imm(ok_cond, 2);
                        e.brk(0xFFF0);
                    }
                };
            let rd = dst_gp_reg(dst_loc, S0);
            if cfg.addr_folding
                && !matches!(inst.ty, IrType::I8 | IrType::I16)
                && matches!(
                    inst.op,
                    Op::SAddTrap(..) | Op::UAddTrap(..) | Op::SSubTrap(..) | Op::USubTrap(..)
                )
            {
                let bi = b.0 as usize;
                if let Some(c) = const_ints[bi] {
                    if (0..4096).contains(&c) && use_counts[bi] == 1 && def_block[bi] == cur_bi {
                        let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
                        let mut e = Arm64Enc::new(buf);
                        match inst.op {
                            Op::SAddTrap(..) => {
                                e.adds_imm(is_64, rd, ra, c as u16, false);
                                emit_cond_trap(&mut e, 0x7, 0x6, overflow_trap_label);
                            }
                            Op::UAddTrap(..) => {
                                e.adds_imm(is_64, rd, ra, c as u16, false);
                                emit_cond_trap(&mut e, 0x3, 0x2, overflow_trap_label);
                            }
                            Op::SSubTrap(..) => {
                                e.subs_imm(is_64, rd, ra, c as u16, false);
                                emit_cond_trap(&mut e, 0x7, 0x6, overflow_trap_label);
                            }
                            Op::USubTrap(..) => {
                                e.subs_imm(is_64, rd, ra, c as u16, false);
                                emit_cond_trap(&mut e, 0x2, 0x3, overflow_trap_label);
                            }
                            _ => unreachable!(),
                        }
                        store_if_spilled_gp(dst_loc, rd, frame, buf);
                        return;
                    }
                }
            }
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            let mut e = Arm64Enc::new(buf);
            let signed = matches!(
                inst.op,
                Op::SAddTrap(..) | Op::SSubTrap(..) | Op::SMulTrap(..)
            );
            match inst.ty {
                IrType::I8 | IrType::I16 => {
                    let is_8 = inst.ty == IrType::I8;
                    if signed {
                        if is_8 {
                            e.sxtb(false, S0, ra);
                            e.sxtb(false, S1, rb);
                        } else {
                            e.sxth(false, S0, ra);
                            e.sxth(false, S1, rb);
                        }
                    } else if is_8 {
                        e.and_low_mask(false, S0, ra, 8);
                        e.and_low_mask(false, S1, rb, 8);
                    } else {
                        e.and_low_mask(false, S0, ra, 16);
                        e.and_low_mask(false, S1, rb, 16);
                    }
                    match inst.op {
                        Op::SAddTrap(..) | Op::UAddTrap(..) => e.add(false, S0, S0, S1),
                        Op::SSubTrap(..) | Op::USubTrap(..) => e.sub(false, S0, S0, S1),
                        Op::SMulTrap(..) | Op::UMulTrap(..) => e.mul(false, S0, S0, S1),
                        _ => unreachable!(),
                    }
                    if signed {
                        if is_8 {
                            e.sxtb(false, S1, S0);
                        } else {
                            e.sxth(false, S1, S0);
                        }
                    } else if is_8 {
                        e.and_low_mask(false, S1, S0, 8);
                    } else {
                        e.and_low_mask(false, S1, S0, 16);
                    }
                    e.cmp(false, S0, S1);
                    emit_cond_trap(&mut e, 0x0, 0x1, overflow_trap_label);
                    if is_8 {
                        e.and_low_mask(false, rd, S0, 8);
                    } else {
                        e.and_low_mask(false, rd, S0, 16);
                    }
                }
                _ => match inst.op {
                    Op::SAddTrap(..) => {
                        e.adds(is_64, rd, ra, rb);
                        emit_cond_trap(&mut e, 0x7, 0x6, overflow_trap_label);
                    }
                    Op::UAddTrap(..) => {
                        e.adds(is_64, rd, ra, rb);
                        emit_cond_trap(&mut e, 0x3, 0x2, overflow_trap_label);
                    }
                    Op::SSubTrap(..) => {
                        e.subs(is_64, rd, ra, rb);
                        emit_cond_trap(&mut e, 0x7, 0x6, overflow_trap_label);
                    }
                    Op::USubTrap(..) => {
                        e.subs(is_64, rd, ra, rb);
                        emit_cond_trap(&mut e, 0x2, 0x3, overflow_trap_label);
                    }
                    Op::SMulTrap(..) | Op::UMulTrap(..) => {
                        if !is_64 {
                            if signed {
                                e.smull(S0, ra, rb);
                                e.sxtw(S1, S0);
                            } else {
                                e.umull(S0, ra, rb);
                                e.lsr_imm(true, S1, S0, 32);
                            }
                        } else {
                            // MUL and MULH both need the original operands. If the RHS
                            // was reloaded into S1, compute the low half before replacing it.
                            let lo = if rd != ra { rd } else { S0 };
                            let no_fp = func.no_simd
                                || matches!(
                                    func.call_conv,
                                    CallConv::Interrupt | CallConv::InterruptErrorCode
                                );
                            if rb == S1 {
                                e.mul(true, lo, ra, rb);
                                if lo == ra {
                                    // Both inputs and the result use scratch registers.
                                    if no_fp {
                                        e.emit(0xF81F_0FE0u32 | lo.enc());
                                        asm!(e, "str {}, [sp, #-16]!", lo.x());
                                        match loc_of(a) {
                                            Loc::Spill(slot) => emit_arm64_ldr_sp(
                                                &mut e,
                                                S0,
                                                arm64_spill_off(frame, slot) + 16,
                                            ),
                                            Loc::Remat(ri) => match frame.remats[ri as usize] {
                                                RematOp::SlotAddr(s, disp) => {
                                                    let off = frame.slot_offsets[s.0 as usize]
                                                        .wrapping_add_signed(disp)
                                                        .wrapping_add(16);
                                                    emit_arm64_sp_off(&mut e, S0, off);
                                                }
                                                other => {
                                                    emit_arm64_remat_gp(&mut e, S0, other, frame)
                                                }
                                            },
                                            _ => {}
                                        }
                                    } else {
                                        e.fmov_gp_to_fp(true, FS0, lo);
                                        load_gp_reg(loc_of(a), S0, true, frame, e.buf);
                                    }
                                }
                            }
                            if signed {
                                e.smulh(S1, ra, rb);
                            } else {
                                e.umulh(S1, ra, rb);
                            }
                            if rb != S1 {
                                e.mul(true, rd, ra, rb);
                            } else if lo == ra {
                                if no_fp {
                                    e.emit(0xF841_07E0u32 | rd.enc());
                                    asm!(e, "ldr {}, [sp], #16", rd.x());
                                } else {
                                    e.fmov_fp_to_gp(true, rd, FS0);
                                }
                            } else if lo != rd {
                                e.mov(true, rd, lo);
                            }
                        }
                        if signed {
                            if is_64 {
                                e.cmp_asr63(S1, rd);
                            } else {
                                e.cmp(true, S0, S1);
                            }
                            emit_cond_trap(&mut e, 0x0, 0x1, overflow_trap_label);
                        } else if e.buf.len() < 512 * 1024 {
                            let lbl = *overflow_trap_label.get_or_insert_with(|| e.buf.new_label());
                            e.cbnz(true, S1, lbl);
                        } else {
                            e.cbz_imm(true, S1, 2);
                            e.brk(0xFFF0);
                        }
                        if !is_64 {
                            e.mov(false, rd, S0);
                        }
                    }
                    _ => unreachable!(),
                },
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::SDiv(a, b) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let mut ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let mut rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            let mut e = Arm64Enc::new(buf);
            match inst.ty {
                IrType::I8 => {
                    e.sxtb(false, S0, ra);
                    e.sxtb(false, S1, rb);
                    ra = S0;
                    rb = S1;
                }
                IrType::I16 => {
                    e.sxth(false, S0, ra);
                    e.sxth(false, S1, rb);
                    ra = S0;
                    rb = S1;
                }
                _ => {}
            }
            e.sdiv(is_64, rd, ra, rb);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::UDiv(a, b) => {
            if matches!(inst.ty, IrType::I32 | IrType::I64)
                && let Some(c) = const_ints[b.0 as usize]
            {
                let d64 = if is_64 { c as u64 } else { (c as u32) as u64 };
                if d64 > 1 && d64.is_power_of_two() {
                    let rd = dst_gp_reg(dst_loc, S0);
                    let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
                    Arm64Enc::new(buf).lsr_imm(is_64, rd, ra, d64.trailing_zeros() as u8);
                    store_if_spilled_gp(dst_loc, rd, frame, buf);
                    return;
                }
                if !is_64 && (d64 as u32) >= 3 && !(d64 as u32).is_power_of_two() {
                    let (mult, shift, needs_add) = crate::x86_64::magic_udiv32(d64 as u32);
                    let rd = dst_gp_reg(dst_loc, S0);
                    let ra = load_gp_reg(loc_of(a), S0, false, frame, buf);
                    let mut e = Arm64Enc::new(buf);
                    // Zero-extend 32-bit numerator into 64-bit S0.
                    e.mov(false, S0, ra);
                    e.mov_imm64(S1, mult as u64);
                    e.mul(true, S1, S0, S1);
                    if needs_add {
                        e.lsr_imm(true, S1, S1, 32);
                        e.add(true, S1, S1, S0);
                        e.lsr_imm(true, rd, S1, shift);
                    } else {
                        e.lsr_imm(true, rd, S1, shift);
                    }
                    store_if_spilled_gp(dst_loc, rd, frame, buf);
                    return;
                }
            }
            let rd = dst_gp_reg(dst_loc, S0);
            let mut ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let mut rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            let mut e = Arm64Enc::new(buf);
            match inst.ty {
                IrType::I8 => {
                    e.and_low_mask(false, S0, ra, 8);
                    e.and_low_mask(false, S1, rb, 8);
                    ra = S0;
                    rb = S1;
                }
                IrType::I16 => {
                    e.and_low_mask(false, S0, ra, 16);
                    e.and_low_mask(false, S1, rb, 16);
                    ra = S0;
                    rb = S1;
                }
                _ => {}
            }
            e.udiv(is_64, rd, ra, rb);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::SRem(a, b) | Op::URem(a, b) => {
            let is_signed = matches!(inst.op, Op::SRem(..));
            if !is_signed
                && matches!(inst.ty, IrType::I32 | IrType::I64)
                && let Some(c) = const_ints[b.0 as usize]
            {
                let d64 = if is_64 { c as u64 } else { (c as u32) as u64 };
                if d64 > 1 && d64.is_power_of_two() {
                    let rd = dst_gp_reg(dst_loc, S0);
                    let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
                    Arm64Enc::new(buf).and_low_mask(is_64, rd, ra, d64.trailing_zeros() as u8);
                    store_if_spilled_gp(dst_loc, rd, frame, buf);
                    return;
                }
            }
            let rd = dst_gp_reg(dst_loc, S0);
            let mut ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let mut rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            if matches!(inst.ty, IrType::I8 | IrType::I16) {
                let mut e = Arm64Enc::new(buf);
                match (inst.ty, is_signed) {
                    (IrType::I8, true) => {
                        e.sxtb(false, S0, ra);
                        e.sxtb(false, S1, rb);
                    }
                    (IrType::I8, false) => {
                        e.and_low_mask(false, S0, ra, 8);
                        e.and_low_mask(false, S1, rb, 8);
                    }
                    (IrType::I16, true) => {
                        e.sxth(false, S0, ra);
                        e.sxth(false, S1, rb);
                    }
                    _ => {
                        e.and_low_mask(false, S0, ra, 16);
                        e.and_low_mask(false, S1, rb, 16);
                    }
                }
                ra = S0;
                rb = S1;
            }
            let q_reg = if ra != S0 && rb != S0 {
                Some(S0)
            } else if ra != S1 && rb != S1 {
                Some(S1)
            } else if rd != ra && rd != rb {
                Some(rd)
            } else {
                None
            };
            if let Some(q) = q_reg {
                let mut e = Arm64Enc::new(buf);
                if is_signed {
                    e.sdiv(is_64, q, ra, rb);
                } else {
                    e.udiv(is_64, q, ra, rb);
                }
                e.msub(is_64, rd, q, rb, ra);
            } else {
                // Both `a` (in S0) and `b` (in S1) occupy scratch regs, and `rd` aliases one of them.
                {
                    let mut e = Arm64Enc::new(buf);
                    if is_signed {
                        e.sdiv(is_64, S0, ra, rb);
                    } else {
                        e.udiv(is_64, S0, ra, rb);
                    }
                    e.mul(is_64, S0, S0, rb);
                }
                let ra2 = load_gp_reg(loc_of(a), S1, is_64, frame, buf);
                let mut e = Arm64Enc::new(buf);
                match (inst.ty, is_signed) {
                    (IrType::I8, true) => {
                        e.sxtb(false, S1, ra2);
                        e.sub(false, rd, S1, S0);
                    }
                    (IrType::I8, false) => {
                        e.and_low_mask(false, S1, ra2, 8);
                        e.sub(false, rd, S1, S0);
                    }
                    (IrType::I16, true) => {
                        e.sxth(false, S1, ra2);
                        e.sub(false, rd, S1, S0);
                    }
                    (IrType::I16, false) => {
                        e.and_low_mask(false, S1, ra2, 16);
                        e.sub(false, rd, S1, S0);
                    }
                    _ => e.sub(is_64, rd, ra2, S0),
                }
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::And(a, b) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            if cfg.addr_folding {
                let bi = b.0 as usize;
                if let Some(c) = const_ints[bi] {
                    if is_low_bit_mask(c, is_64) && use_counts[bi] == 1 && def_block[bi] == cur_bi {
                        let bits = (c as u64 + 1).trailing_zeros() as u8;
                        Arm64Enc::new(buf).and_low_mask(is_64, rd, ra, bits);
                        store_if_spilled_gp(dst_loc, rd, frame, buf);
                        return;
                    }
                }
            }
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            Arm64Enc::new(buf).and(is_64, rd, ra, rb);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Or(a, b) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            Arm64Enc::new(buf).orr(is_64, rd, ra, rb);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Xor(a, b) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            Arm64Enc::new(buf).eor(is_64, rd, ra, rb);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Shl(a, b) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            if cfg.addr_folding {
                let bi = b.0 as usize;
                if let Some(c) = const_ints[bi] {
                    let max = if is_64 { 64 } else { 32 };
                    if (0..max).contains(&c) {
                        Arm64Enc::new(buf).lsl_imm(is_64, rd, ra, c as u8);
                        store_if_spilled_gp(dst_loc, rd, frame, buf);
                        return;
                    }
                }
            }
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            Arm64Enc::new(buf).lslv(is_64, rd, ra, rb);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::LShr(a, b) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let mut ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            match inst.ty {
                IrType::I8 => {
                    Arm64Enc::new(buf).and_low_mask(false, S0, ra, 8);
                    ra = S0;
                }
                IrType::I16 => {
                    Arm64Enc::new(buf).and_low_mask(false, S0, ra, 16);
                    ra = S0;
                }
                _ => {}
            }
            if cfg.addr_folding {
                let bi = b.0 as usize;
                if let Some(c) = const_ints[bi] {
                    let max = if is_64 { 64 } else { 32 };
                    if (1..max).contains(&c) {
                        Arm64Enc::new(buf).lsr_imm(is_64, rd, ra, c as u8);
                        store_if_spilled_gp(dst_loc, rd, frame, buf);
                        return;
                    }
                }
            }
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            Arm64Enc::new(buf).lsrv(is_64, rd, ra, rb);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::AShr(a, b) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let mut ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            match inst.ty {
                IrType::I8 => {
                    Arm64Enc::new(buf).sxtb(false, S0, ra);
                    ra = S0;
                }
                IrType::I16 => {
                    Arm64Enc::new(buf).sxth(false, S0, ra);
                    ra = S0;
                }
                _ => {}
            }
            if cfg.addr_folding {
                let bi = b.0 as usize;
                if let Some(c) = const_ints[bi] {
                    let max = if is_64 { 64 } else { 32 };
                    if (1..max).contains(&c) {
                        Arm64Enc::new(buf).asr_imm(is_64, rd, ra, c as u8);
                        store_if_spilled_gp(dst_loc, rd, frame, buf);
                        return;
                    }
                }
            }
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            Arm64Enc::new(buf).asrv(is_64, rd, ra, rb);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Neg(a) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            Arm64Enc::new(buf).neg(is_64, rd, ra);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Not(a) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            Arm64Enc::new(buf).mvn(is_64, rd, ra);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Ctz(a) => {
            let src_64 = func.val_ty(a).is_64();
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, src_64, frame, buf);
            let mut e = Arm64Enc::new(buf);
            e.rbit(src_64, rd, ra);
            e.clz(src_64, rd, rd);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Clz(a) => {
            let src_64 = func.val_ty(a).is_64();
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, src_64, frame, buf);
            Arm64Enc::new(buf).clz(src_64, rd, ra);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Popcnt(a) => {
            let src_64 = func.val_ty(a).is_64();
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, src_64, frame, buf);
            let mut e = Arm64Enc::new(buf);
            if func.no_simd
                || matches!(
                    func.call_conv,
                    CallConv::Interrupt | CallConv::InterruptErrorCode
                )
            {
                // GP-only SWAR popcnt (zero FP/NEON registers).
                let sf = Arm64Enc::sf(src_64);
                e.lsr_imm(src_64, S1, ra, 1);
                e.emit(sf | 0x1200_F000 | (S1.enc() << 5) | S1.enc());
                asm!(e, "and {}, {}, #0x{}", S1.name(src_64), S1.name(src_64), if src_64 { "5555555555555555" } else { "55555555" });
                e.sub(src_64, S0, ra, S1);
                e.lsr_imm(src_64, S1, S0, 2);
                e.emit(sf | 0x1200_E400 | (S0.enc() << 5) | S0.enc());
                asm!(e, "and {}, {}, #0x{}", S0.name(src_64), S0.name(src_64), if src_64 { "3333333333333333" } else { "33333333" });
                e.emit(sf | 0x1200_E400 | (S1.enc() << 5) | S1.enc());
                asm!(e, "and {}, {}, #0x{}", S1.name(src_64), S1.name(src_64), if src_64 { "3333333333333333" } else { "33333333" });
                e.add(src_64, S0, S0, S1);
                e.lsr_imm(src_64, S1, S0, 4);
                e.add(src_64, S0, S0, S1);
                e.emit(sf | 0x1200_CC00 | (S0.enc() << 5) | S0.enc());
                asm!(e, "and {}, {}, #0x{}", S0.name(src_64), S0.name(src_64), if src_64 { "0f0f0f0f0f0f0f0f" } else { "0f0f0f0f" });
                if src_64 {
                    e.mov_imm64(S1, 0x0101_0101_0101_0101);
                    e.mul(true, S0, S0, S1);
                    e.lsr_imm(true, rd, S0, 56);
                } else {
                    e.mov_imm64(S1, 0x0101_0101);
                    e.mul(false, S0, S0, S1);
                    e.lsr_imm(false, rd, S0, 24);
                }
            } else {
                e.fmov_gp_to_fp(src_64, FS0, ra);
                e.cnt_8b(FS0, FS0);
                e.addv_8b(FS0, FS0);
                e.umov_gp(false, 0b00001, rd, FS0);
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::FAdd(a, b) => {
            let f64 = inst.ty == IrType::F64;
            let rd = dst_fp_reg(dst_loc, FS0);
            let ra = load_fp_reg(loc_of(a), FS0, f64, frame, buf);
            let rb = load_fp_reg(loc_of(b), FS1, f64, frame, buf);
            Arm64Enc::new(buf).fadd(f64, rd, ra, rb);
            store_if_spilled_fp(dst_loc, rd, f64, frame, buf);
        }
        Op::FSub(a, b) => {
            let f64 = inst.ty == IrType::F64;
            let rd = dst_fp_reg(dst_loc, FS0);
            let ra = load_fp_reg(loc_of(a), FS0, f64, frame, buf);
            let rb = load_fp_reg(loc_of(b), FS1, f64, frame, buf);
            Arm64Enc::new(buf).fsub(f64, rd, ra, rb);
            store_if_spilled_fp(dst_loc, rd, f64, frame, buf);
        }
        Op::FMul(a, b) => {
            let f64 = inst.ty == IrType::F64;
            let rd = dst_fp_reg(dst_loc, FS0);
            let ra = load_fp_reg(loc_of(a), FS0, f64, frame, buf);
            let rb = load_fp_reg(loc_of(b), FS1, f64, frame, buf);
            Arm64Enc::new(buf).fmul(f64, rd, ra, rb);
            store_if_spilled_fp(dst_loc, rd, f64, frame, buf);
        }
        Op::FDiv(a, b) => {
            let f64 = inst.ty == IrType::F64;
            let rd = dst_fp_reg(dst_loc, FS0);
            let ra = load_fp_reg(loc_of(a), FS0, f64, frame, buf);
            let rb = load_fp_reg(loc_of(b), FS1, f64, frame, buf);
            Arm64Enc::new(buf).fdiv(f64, rd, ra, rb);
            store_if_spilled_fp(dst_loc, rd, f64, frame, buf);
        }
        Op::FNeg(a) => {
            let f64 = inst.ty == IrType::F64;
            let rd = dst_fp_reg(dst_loc, FS0);
            let ra = load_fp_reg(loc_of(a), FS0, f64, frame, buf);
            Arm64Enc::new(buf).fneg(f64, rd, ra);
            store_if_spilled_fp(dst_loc, rd, f64, frame, buf);
        }
        Op::FAbs(a) => {
            let f64 = inst.ty == IrType::F64;
            let rd = dst_fp_reg(dst_loc, FS0);
            let ra = load_fp_reg(loc_of(a), FS0, f64, frame, buf);
            let mut e = Arm64Enc::new(buf);
            let base = if f64 { 0x1E60_C000u32 } else { 0x1E20_C000u32 };
            e.emit(base | (ra.enc() << 5) | rd.enc());
            asm!(e, "fabs {}, {}", rd.sd(f64), ra.sd(f64));
            store_if_spilled_fp(dst_loc, rd, f64, frame, buf);
        }
        Op::FMin(a, b) | Op::FMax(a, b) => {
            let f64 = inst.ty == IrType::F64;
            let is_min = matches!(inst.op, Op::FMin(..));
            let rd = dst_fp_reg(dst_loc, FS0);
            let ra = load_fp_reg(loc_of(a), FS0, f64, frame, buf);
            let rb = load_fp_reg(loc_of(b), FS1, f64, frame, buf);
            let mut e = Arm64Enc::new(buf);
            let base = match (is_min, f64) {
                (true, false) => 0x1E20_7800u32,
                (true, true) => 0x1E60_7800u32,
                (false, false) => 0x1E20_6800u32,
                (false, true) => 0x1E60_6800u32,
            };
            e.emit(base | (rb.enc() << 16) | (ra.enc() << 5) | rd.enc());
            asm!(
                e,
                "{} {}, {}, {}",
                if is_min { "fminnm" } else { "fmaxnm" },
                rd.sd(f64),
                ra.sd(f64),
                rb.sd(f64)
            );
            store_if_spilled_fp(dst_loc, rd, f64, frame, buf);
        }
        Op::FSqrt(a) => {
            let f64 = inst.ty == IrType::F64;
            let rd = dst_fp_reg(dst_loc, FS0);
            let ra = load_fp_reg(loc_of(a), FS0, f64, frame, buf);
            let mut e = Arm64Enc::new(buf);
            let base = if f64 { 0x1E61_C000u32 } else { 0x1E21_C000u32 };
            e.emit(base | (ra.enc() << 5) | rd.enc());
            asm!(e, "fsqrt {}, {}", rd.sd(f64), ra.sd(f64));
            store_if_spilled_fp(dst_loc, rd, f64, frame, buf);
        }
        Op::FFloor(a) | Op::FCeil(a) | Op::FRound(a) | Op::FTrunc(a) => {
            let f64 = inst.ty == IrType::F64;
            let rd = dst_fp_reg(dst_loc, FS0);
            let ra = load_fp_reg(loc_of(a), FS0, f64, frame, buf);
            let mut e = Arm64Enc::new(buf);
            let (base_f32, base_f64, mnem) = match inst.op {
                Op::FCeil(_) => (0x1E24_C000u32, 0x1E64_C000u32, "frintp"),
                Op::FFloor(_) => (0x1E25_4000u32, 0x1E65_4000u32, "frintm"),
                Op::FTrunc(_) => (0x1E25_C000u32, 0x1E65_C000u32, "frintz"),
                Op::FRound(_) => (0x1E26_4000u32, 0x1E66_4000u32, "frinta"),
                _ => unreachable!(),
            };
            let base = if f64 { base_f64 } else { base_f32 };
            e.emit(base | (ra.enc() << 5) | rd.enc());
            asm!(e, "{} {}, {}", mnem, rd.sd(f64), ra.sd(f64));
            store_if_spilled_fp(dst_loc, rd, f64, frame, buf);
        }
        Op::FFma(a, b, c) => {
            let f64 = inst.ty == IrType::F64;
            let la = loc_of(a);
            let lb = loc_of(b);
            let lc = loc_of(c);
            let rd = dst_fp_reg(dst_loc, FS0);
            let all_spilled = !matches!(la, Loc::Reg(_))
                && !matches!(lb, Loc::Reg(_))
                && !matches!(lc, Loc::Reg(_));
            if all_spilled {
                let ra = load_fp_reg(la, FS0, f64, frame, buf);
                let rb = load_fp_reg(lb, FS1, f64, frame, buf);
                Arm64Enc::new(buf).fmul(f64, FS0, ra, rb);
                let rc = load_fp_reg(lc, FS1, f64, frame, buf);
                Arm64Enc::new(buf).fadd(f64, rd, FS0, rc);
            } else {
                let (ra, rb, rc) = match (la, lb, lc) {
                    (Loc::Reg(r), _, _) => (
                        Fpr(r.0),
                        load_fp_reg(lb, FS0, f64, frame, buf),
                        load_fp_reg(lc, FS1, f64, frame, buf),
                    ),
                    (_, Loc::Reg(r), _) => (
                        load_fp_reg(la, FS0, f64, frame, buf),
                        Fpr(r.0),
                        load_fp_reg(lc, FS1, f64, frame, buf),
                    ),
                    (_, _, Loc::Reg(r)) => (
                        load_fp_reg(la, FS0, f64, frame, buf),
                        load_fp_reg(lb, FS1, f64, frame, buf),
                        Fpr(r.0),
                    ),
                    _ => unreachable!(),
                };
                let mut e = Arm64Enc::new(buf);
                let base = if f64 { 0x1F40_0000u32 } else { 0x1F00_0000u32 };
                e.emit(base | (rb.enc() << 16) | (rc.enc() << 10) | (ra.enc() << 5) | rd.enc());
                asm!(e, "fmadd {}, {}, {}, {}", rd.sd(f64), ra.sd(f64), rb.sd(f64), rc.sd(f64));
            }
            store_if_spilled_fp(dst_loc, rd, f64, frame, buf);
        }
        Op::ICmp(cc, a, b) => {
            emit_arm64_cmp_operands(func, locs, frame, cfg, cc, a, b, const_ints, buf);
            if select_flags[inst.dst.0 as usize].is_some() {
                return;
            }
            let rd = dst_gp_reg(dst_loc, S0);
            Arm64Enc::new(buf).cset(false, rd, icmp_to_arm64(cc));
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::FCmp(cc, a, b) => {
            let f64 = func.val_ty(a) == IrType::F64;
            let ra = load_fp_reg(loc_of(a), FS0, f64, frame, buf);
            let rb = load_fp_reg(loc_of(b), FS1, f64, frame, buf);
            let rd = dst_gp_reg(dst_loc, S0);
            let mut e = Arm64Enc::new(buf);
            e.fcmp(f64, ra, rb);
            e.cset(false, rd, fcmp_to_arm64(cc));
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::SExt(a) => {
            let src_ty = func.val_ty(a);
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, src_ty.is_64(), frame, buf);
            let mut e = Arm64Enc::new(buf);
            match src_ty {
                IrType::I8 => e.sxtb(is_64, rd, ra),
                IrType::I16 => e.sxth(is_64, rd, ra),
                IrType::I32 if is_64 => e.sxtw(rd, ra),
                _ => e.mov(is_64, rd, ra),
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::ZExt(a) => {
            let src_ty = func.val_ty(a);
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, src_ty.is_64(), frame, buf);
            let mut e = Arm64Enc::new(buf);
            match src_ty {
                IrType::I8 => e.and_low_mask(false, rd, ra, 8),
                IrType::I16 => e.and_low_mask(false, rd, ra, 16),
                IrType::I32 => e.mov(false, rd, ra),
                _ => e.mov(true, rd, ra),
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Trunc(a) => {
            let rd = dst_gp_reg(dst_loc, S0);
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let mut e = Arm64Enc::new(buf);
            match inst.ty {
                IrType::I8 => e.and_low_mask(false, rd, ra, 8),
                IrType::I16 => e.and_low_mask(false, rd, ra, 16),
                IrType::I32 => e.mov(false, rd, ra),
                _ => e.mov(true, rd, ra),
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::IntToFloat { src, signed } => {
            let src_ty = func.val_ty(src);
            let src_64 = src_ty.is_64();
            let dst_f64 = inst.ty == IrType::F64;
            let ra = load_gp_reg(loc_of(src), S0, src_64, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            let cvt_reg = match src_ty {
                IrType::I8 => {
                    if signed {
                        e.sxtb(false, S0, ra);
                    } else {
                        e.emit(0x5300_1C00 | (ra.enc() << 5) | S0.enc()); // uxtb w16, w_ra
                    }
                    S0
                }
                IrType::I16 => {
                    if signed {
                        e.sxth(false, S0, ra);
                    } else {
                        e.emit(0x5300_3C00 | (ra.enc() << 5) | S0.enc()); // uxth w16, w_ra
                    }
                    S0
                }
                _ => ra,
            };
            if signed {
                e.scvtf(src_64, dst_f64, fd, cvt_reg);
            } else {
                e.ucvtf(src_64, dst_f64, fd, cvt_reg);
            }
            store_if_spilled_fp(dst_loc, fd, dst_f64, frame, buf);
        }
        Op::FloatToInt { src, signed } => {
            let src_f64 = func.val_ty(src) == IrType::F64;
            let fa = load_fp_reg(loc_of(src), FS0, src_f64, frame, buf);
            let rd = dst_gp_reg(dst_loc, S0);
            let mut e = Arm64Enc::new(buf);
            if signed {
                e.fcvtzs(is_64, src_f64, rd, fa);
            } else {
                e.fcvtzu(is_64, src_f64, rd, fa);
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::FloatCast(a) => {
            let src_f64 = func.val_ty(a) == IrType::F64;
            let dst_f64 = inst.ty == IrType::F64;
            let fa = load_fp_reg(loc_of(a), FS0, src_f64, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            if !src_f64 && dst_f64 {
                e.fcvt_s_to_d(fd, fa);
            } else if src_f64 && !dst_f64 {
                e.fcvt_d_to_s(fd, fa);
            } else {
                e.fmov(dst_f64, fd, fa);
            }
            store_if_spilled_fp(dst_loc, fd, dst_f64, frame, buf);
        }
        Op::BitCast(a) => {
            let src_ty = func.val_ty(a);
            match (src_ty, inst.ty) {
                (IrType::I32, IrType::F32) | (IrType::I64, IrType::F64) => {
                    let is_64 = inst.ty == IrType::F64;
                    let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
                    let fd = dst_fp_reg(dst_loc, FS0);
                    Arm64Enc::new(buf).fmov_gp_to_fp(is_64, fd, ra);
                    store_if_spilled_fp(dst_loc, fd, is_64, frame, buf);
                }
                (IrType::F32, IrType::I32) | (IrType::F64, IrType::I64) => {
                    let is_64 = src_ty == IrType::F64;
                    let fa = load_fp_reg(loc_of(a), FS0, is_64, frame, buf);
                    let rd = dst_gp_reg(dst_loc, S0);
                    Arm64Enc::new(buf).fmov_fp_to_gp(is_64, rd, fa);
                    store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                _ => emit_arm64_move(dst_loc, loc_of(a), inst.ty, frame, cfg, buf),
            }
        }
        Op::SlotAddr(slot) => {
            let off = frame.slot_offsets[slot.0 as usize];
            let rd = dst_gp_reg(dst_loc, S0);
            emit_arm64_sp_off(&mut Arm64Enc::new(buf), rd, off);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::DataAddr(did) => {
            let rd = dst_gp_reg(dst_loc, S0);
            Arm64Enc::new(buf).adr_data_reloc(rd, did.0);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::ObjcSelRef(did) => {
            let rd = dst_gp_reg(dst_loc, S0);
            Arm64Enc::new(buf).ldr_objc_ref_reloc(rd, did.0, false);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::ObjcClassRef(did) => {
            let rd = dst_gp_reg(dst_loc, S0);
            Arm64Enc::new(buf).ldr_objc_ref_reloc(rd, did.0, true);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::ExternDataAddr(did) => {
            let rd = dst_gp_reg(dst_loc, S0);
            Arm64Enc::new(buf).ldr_extern_data_reloc(rd, did.0);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::FnAddr(fid) => {
            let rd = dst_gp_reg(dst_loc, S0);
            Arm64Enc::new(buf).adr_fn_reloc(rd, fid);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Memcpy { dst, src, size } => {
            let rd = load_gp_reg(loc_of(dst), S0, true, frame, buf);
            let rs = load_gp_reg(loc_of(src), S1, true, frame, buf);
            let mut e = Arm64Enc::new(buf);
            if size > 64 {
                e.stp_pre(Gpr::X0, Gpr::X1, Gpr::SP, -16);
                e.stp_pre(Gpr::X2, Gpr::X3, Gpr::SP, -16);
                if rd == Gpr::X1 && rs == Gpr::X0 {
                    e.mov(true, S0, rd);
                    e.mov(true, Gpr::X1, rs);
                    e.mov(true, Gpr::X0, S0);
                } else if rs == Gpr::X0 {
                    e.mov(true, Gpr::X1, rs);
                    e.mov(true, Gpr::X0, rd);
                } else {
                    e.mov(true, Gpr::X0, rd);
                    e.mov(true, Gpr::X1, rs);
                }
                let chunks = size / 16;
                let rem = size % 16;
                e.mov_imm64(Gpr::X2, chunks as u64);
                let lp = e.buf.new_label();
                e.buf.bind_label(lp);
                e.ldp_post(Gpr::X3, S0, Gpr::X1, 16);
                e.stp_post(Gpr::X3, S0, Gpr::X0, 16);
                e.subs_imm(true, Gpr::X2, Gpr::X2, 1, false);
                e.b_cond(Cond::Ne, lp);
                let mut off = 0u32;
                if off + 8 <= rem {
                    e.ldr_uoff(3, Gpr::X3, Gpr::X1, off);
                    e.str_uoff(3, Gpr::X3, Gpr::X0, off);
                    off += 8;
                }
                if off + 4 <= rem {
                    e.ldr_uoff(2, Gpr::X3, Gpr::X1, off);
                    e.str_uoff(2, Gpr::X3, Gpr::X0, off);
                    off += 4;
                }
                if off + 2 <= rem {
                    e.ldr_uoff(1, Gpr::X3, Gpr::X1, off);
                    e.str_uoff(1, Gpr::X3, Gpr::X0, off);
                    off += 2;
                }
                if off < rem {
                    e.ldr_uoff(0, Gpr::X3, Gpr::X1, off);
                    e.str_uoff(0, Gpr::X3, Gpr::X0, off);
                }
                e.ldp_post(Gpr::X2, Gpr::X3, Gpr::SP, 16);
                e.ldp_post(Gpr::X0, Gpr::X1, Gpr::SP, 16);
            } else {
                let mut off = 0u32;
                let need_stash = rd == S0 || rd == S1 || rs == S0 || rs == S1;
                let (p_dst, p_src, tmp) = if !need_stash {
                    (rd, rs, S0)
                } else {
                    e.stp_pre(Gpr::X0, Gpr::X1, Gpr::SP, -16);
                    if rs == Gpr::X0 {
                        e.mov(true, Gpr::X1, rs);
                        e.mov(true, Gpr::X0, rd);
                    } else {
                        e.mov(true, Gpr::X0, rd);
                        e.mov(true, Gpr::X1, rs);
                    }
                    (Gpr::X0, Gpr::X1, S0)
                };
                while off + 8 <= size {
                    e.ldr_uoff(3, tmp, p_src, off);
                    e.str_uoff(3, tmp, p_dst, off);
                    off += 8;
                }
                if off + 4 <= size {
                    e.ldr_uoff(2, tmp, p_src, off);
                    e.str_uoff(2, tmp, p_dst, off);
                    off += 4;
                }
                if off + 2 <= size {
                    e.ldr_uoff(1, tmp, p_src, off);
                    e.str_uoff(1, tmp, p_dst, off);
                    off += 2;
                }
                if off < size {
                    e.ldr_uoff(0, tmp, p_src, off);
                    e.str_uoff(0, tmp, p_dst, off);
                }
                if need_stash {
                    e.ldp_post(Gpr::X0, Gpr::X1, Gpr::SP, 16);
                }
            }
        }
        Op::MemZero { dst, size } => {
            let rd = load_gp_reg(loc_of(dst), S0, true, frame, buf);
            let mut e = Arm64Enc::new(buf);
            if size > 64 {
                e.stp_pre(Gpr::X0, Gpr::X1, Gpr::SP, -16);
                e.mov(true, Gpr::X0, rd);
                let chunks = size / 16;
                let rem = size % 16;
                e.mov_imm64(Gpr::X1, chunks as u64);
                let lp = e.buf.new_label();
                e.buf.bind_label(lp);
                e.stp_post(Gpr::XZR, Gpr::XZR, Gpr::X0, 16);
                e.subs_imm(true, Gpr::X1, Gpr::X1, 1, false);
                e.b_cond(Cond::Ne, lp);
                let mut off = 0u32;
                if off + 8 <= rem {
                    e.str_uoff(3, Gpr::XZR, Gpr::X0, off);
                    off += 8;
                }
                if off + 4 <= rem {
                    e.str_uoff(2, Gpr::XZR, Gpr::X0, off);
                    off += 4;
                }
                if off + 2 <= rem {
                    e.str_uoff(1, Gpr::XZR, Gpr::X0, off);
                    off += 2;
                }
                if off < rem {
                    e.str_uoff(0, Gpr::XZR, Gpr::X0, off);
                }
                e.ldp_post(Gpr::X0, Gpr::X1, Gpr::SP, 16);
            } else {
                let mut off = 0u32;
                while off + 8 <= size {
                    e.str_uoff(3, Gpr::XZR, rd, off);
                    off += 8;
                }
                if off + 4 <= size {
                    e.str_uoff(2, Gpr::XZR, rd, off);
                    off += 4;
                }
                if off + 2 <= size {
                    e.str_uoff(1, Gpr::XZR, rd, off);
                    off += 2;
                }
                if off < size {
                    e.str_uoff(0, Gpr::XZR, rd, off);
                }
            }
        }
        Op::CallRet(idx) => {
            if inst.dst != ValueId::NONE && dst_loc != Loc::None {
                let ret_loc = match TargetDesc::reg_class(inst.ty) {
                    Some(RegClass::Gp) => Loc::Reg(PReg(target.gp_rets[idx as usize])),
                    Some(RegClass::Fp) => Loc::Reg(PReg(target.fp_rets[idx as usize])),
                    None => Loc::None,
                };
                emit_arm64_move(dst_loc, ret_loc, inst.ty, frame, cfg, buf);
            }
        }
        Op::Load { ptr, offset } | Op::LoadMeta { ptr, offset } | Op::VolatileLoad { ptr, offset } | Op::VLoad { ptr, offset } => {
            if offset == 0
                && !idx_addrs.is_empty()
                && let Some((base_v, idx_v, sz_log2)) = idx_addrs[ptr.0 as usize]
                && (!matches!(inst.ty, IrType::V128(_)) || sz_log2 == 4)
                && let (Loc::Reg(rb_p), Loc::Reg(ri_p)) = (loc_of(base_v), loc_of(idx_v))
            {
                let rb = Gpr(rb_p.0);
                let ri = Gpr(ri_p.0);
                if matches!(inst.ty, IrType::V128(_)) {
                    let rt = dst_fp_reg(dst_loc, FS0);
                    Arm64Enc::new(buf).ldr_q_reg(rt, rb, ri);
                    store_if_spilled_v128(dst_loc, rt, frame, buf);
                } else if inst.ty.is_float() {
                    let is_f64 = inst.ty == IrType::F64;
                    let rt = dst_fp_reg(dst_loc, FS0);
                    Arm64Enc::new(buf).ldr_fp_reg(is_f64, rt, rb, ri);
                    store_if_spilled_fp(dst_loc, rt, is_f64, frame, buf);
                } else {
                    let rt = dst_gp_reg(dst_loc, S0);
                    Arm64Enc::new(buf).ldr_reg(sz_log2, rt, rb, ri);
                    store_if_spilled_gp(dst_loc, rt, frame, buf);
                }
                return;
            }
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            if matches!(inst.ty, IrType::V128(_)) {
                let fd = dst_fp_reg(dst_loc, FS0);
                if offset >= 0 && (offset as u32) % 16 == 0 && ((offset as u32) / 16) < 4096 {
                    Arm64Enc::new(buf).ldr_q_uoff(fd, rp, offset as u32);
                } else if (-256..=255).contains(&offset) {
                    Arm64Enc::new(buf).ldur_q(fd, rp, offset as i16);
                } else {
                    let mut e = Arm64Enc::new(buf);
                    let abs = offset.unsigned_abs();
                    if abs < 4096 {
                        if offset > 0 {
                            e.add_imm(true, S0, rp, abs as u16, false);
                        } else {
                            e.sub_imm(true, S0, rp, abs as u16, false);
                        }
                    } else {
                        e.mov_imm64(S1, offset as i64 as u64);
                        e.add(true, S0, rp, S1);
                    }
                    e.ldr_q_uoff(fd, S0, 0);
                }
                store_if_spilled_v128(dst_loc, fd, frame, buf);
            } else if inst.ty.is_float() {
                let is_f64 = inst.ty == IrType::F64;
                let fd = dst_fp_reg(dst_loc, FS0);
                let align = if is_f64 { 8u32 } else { 4u32 };
                if offset >= 0 && (offset as u32) % align == 0 && ((offset as u32) / align) < 4096 {
                    Arm64Enc::new(buf).ldr_fp_uoff(is_f64, fd, rp, offset as u32);
                } else if (-256..=255).contains(&offset) {
                    Arm64Enc::new(buf).ldur_fp(is_f64, fd, rp, offset as i16);
                } else {
                    let mut e = Arm64Enc::new(buf);
                    let abs = offset.unsigned_abs();
                    if abs < 4096 {
                        if offset > 0 {
                            e.add_imm(true, S0, rp, abs as u16, false);
                        } else {
                            e.sub_imm(true, S0, rp, abs as u16, false);
                        }
                    } else {
                        e.mov_imm64(S1, offset as i64 as u64);
                        e.add(true, S0, rp, S1);
                    }
                    e.ldr_fp_uoff(is_f64, fd, S0, 0);
                }
                store_if_spilled_fp(dst_loc, fd, is_f64, frame, buf);
            } else {
                let rd = dst_gp_reg(dst_loc, S0);
                let sz = inst.ty.byte_size().trailing_zeros() as u8;
                let align = 1u32 << sz;
                if offset >= 0 && (offset as u32) % align == 0 && ((offset as u32) >> sz) < 4096 {
                    Arm64Enc::new(buf).ldr_uoff(sz, rd, rp, offset as u32);
                } else if (-256..=255).contains(&offset) {
                    Arm64Enc::new(buf).ldur(sz, rd, rp, offset as i16);
                } else {
                    let mut e = Arm64Enc::new(buf);
                    let abs = offset.unsigned_abs();
                    if abs < 4096 {
                        if offset > 0 {
                            e.add_imm(true, S0, rp, abs as u16, false);
                        } else {
                            e.sub_imm(true, S0, rp, abs as u16, false);
                        }
                    } else {
                        e.mov_imm64(S1, offset as i64 as u64);
                        e.add(true, S0, rp, S1);
                    }
                    e.ldr_uoff(sz, rd, S0, 0);
                }
                store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
        }
        Op::Store { ptr, offset, val } | Op::VolatileStore { ptr, offset, val } | Op::VStore { ptr, offset, val } => {
            if offset == 0
                && !idx_addrs.is_empty()
                && let Some((base_v, idx_v, sz_log2)) = idx_addrs[ptr.0 as usize]
                && (!matches!(func.val_ty(val), IrType::V128(_)) || sz_log2 == 4)
                && let (Loc::Reg(rb_p), Loc::Reg(ri_p)) = (loc_of(base_v), loc_of(idx_v))
            {
                let rb = Gpr(rb_p.0);
                let ri = Gpr(ri_p.0);
                let vty = func.val_ty(val);
                if matches!(vty, IrType::V128(_)) {
                    let rv = load_v128_reg(loc_of(val), FS0, frame, buf);
                    Arm64Enc::new(buf).str_q_reg(rv, rb, ri);
                } else if vty.is_float() {
                    let is_f64 = vty == IrType::F64;
                    let rv = load_fp_reg(loc_of(val), FS0, is_f64, frame, buf);
                    Arm64Enc::new(buf).str_fp_reg(is_f64, rv, rb, ri);
                } else if let Loc::Reg(rv_id) = loc_of(val) {
                    Arm64Enc::new(buf).str_reg(sz_log2, Gpr(rv_id.0), rb, ri);
                } else {
                    Arm64Enc::new(buf).add_lsl(S0, rb, ri, sz_log2);
                    let rv = load_gp_reg(loc_of(val), S1, sz_log2 == 3, frame, buf);
                    Arm64Enc::new(buf).str_uoff(sz_log2, rv, S0, 0);
                }
                return;
            }
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let vty = func.val_ty(val);
            if matches!(vty, IrType::V128(_)) {
                let fv = load_v128_reg(loc_of(val), FS0, frame, buf);
                if offset >= 0 && (offset as u32) % 16 == 0 && ((offset as u32) / 16) < 4096 {
                    Arm64Enc::new(buf).str_q_uoff(fv, rp, offset as u32);
                } else if (-256..=255).contains(&offset) {
                    Arm64Enc::new(buf).stur_q(fv, rp, offset as i16);
                } else {
                    let mut e = Arm64Enc::new(buf);
                    let abs = offset.unsigned_abs();
                    if abs < 4096 {
                        if offset > 0 {
                            e.add_imm(true, S0, rp, abs as u16, false);
                        } else {
                            e.sub_imm(true, S0, rp, abs as u16, false);
                        }
                    } else {
                        e.mov_imm64(S1, offset as i64 as u64);
                        e.add(true, S0, rp, S1);
                    }
                    e.str_q_uoff(fv, S0, 0);
                }
            } else if vty.is_float() {
                let is_f64 = vty == IrType::F64;
                let fv = load_fp_reg(loc_of(val), FS0, is_f64, frame, buf);
                let align = if is_f64 { 8u32 } else { 4u32 };
                if offset >= 0 && (offset as u32) % align == 0 && ((offset as u32) / align) < 4096 {
                    Arm64Enc::new(buf).str_fp_uoff(is_f64, fv, rp, offset as u32);
                } else if (-256..=255).contains(&offset) {
                    Arm64Enc::new(buf).stur_fp(is_f64, fv, rp, offset as i16);
                } else {
                    let mut e = Arm64Enc::new(buf);
                    let abs = offset.unsigned_abs();
                    if abs < 4096 {
                        if offset > 0 {
                            e.add_imm(true, S0, rp, abs as u16, false);
                        } else {
                            e.sub_imm(true, S0, rp, abs as u16, false);
                        }
                    } else {
                        e.mov_imm64(S1, offset as i64 as u64);
                        e.add(true, S0, rp, S1);
                    }
                    e.str_fp_uoff(is_f64, fv, S0, 0);
                }
            } else {
                let sz = vty.byte_size().trailing_zeros() as u8;
                let align = 1u32 << sz;
                if offset >= 0 && (offset as u32) % align == 0 && ((offset as u32) >> sz) < 4096 {
                    let rv = load_gp_reg(loc_of(val), S1, vty.is_64(), frame, buf);
                    Arm64Enc::new(buf).str_uoff(sz, rv, rp, offset as u32);
                } else if (-256..=255).contains(&offset) {
                    let rv = load_gp_reg(loc_of(val), S1, vty.is_64(), frame, buf);
                    Arm64Enc::new(buf).stur(sz, rv, rp, offset as i16);
                } else {
                    {
                        let mut e = Arm64Enc::new(buf);
                        let abs = offset.unsigned_abs();
                        if abs < (1 << 24) {
                            let hi = (abs >> 12) as u16;
                            let lo = (abs & 0xFFF) as u16;
                            let base = if hi != 0 {
                                if offset > 0 {
                                    e.add_imm(true, S0, rp, hi, true);
                                } else {
                                    e.sub_imm(true, S0, rp, hi, true);
                                }
                                S0
                            } else {
                                rp
                            };
                            if lo != 0 {
                                if offset > 0 {
                                    e.add_imm(true, S0, base, lo, false);
                                } else {
                                    e.sub_imm(true, S0, base, lo, false);
                                }
                            }
                        } else {
                            e.mov_imm64(S1, offset as i64 as u64);
                            e.add(true, S0, rp, S1);
                        }
                    }
                    let rv = load_gp_reg(loc_of(val), S1, vty.is_64(), frame, buf);
                    Arm64Enc::new(buf).str_uoff(sz, rv, S0, 0);
                }
            }
        }
        Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. } => {
            match inst.op {
                Op::Call {
                    target_fn,
                    args,
                    call_conv,
                } => {
                    emit_arm64_call_args(
                        func, target, locs, frame, cfg, args, None, call_conv, tmp_copies,
                        resolved, buf,
                    );
                    Arm64Enc::new(buf).bl_reloc(target_fn);
                }
                Op::CallIndirect { callee, args, call_conv } => {
                    emit_arm64_call_args(
                        func,
                        target,
                        locs,
                        frame,
                        cfg,
                        args,
                        Some((loc_of(callee), Gpr::X9)),
                        call_conv,
                        tmp_copies,
                        resolved,
                        buf,
                    );
                    Arm64Enc::new(buf).blr(Gpr::X9);
                }
                Op::CallRuntime { func: rt, args } => {
                    emit_arm64_call_args(
                        func,
                        target,
                        locs,
                        frame,
                        cfg,
                        args,
                        None,
                        CallConv::ExternC,
                        tmp_copies,
                        resolved,
                        buf,
                    );
                    let mut e = Arm64Enc::new(buf);
                    if aot {
                        e.bl_runtime_reloc(rt as u32);
                    } else {
                        e.mov_imm64(S0, rt.addr() as u64);
                        e.blr(S0);
                    }
                }
                _ => unreachable!(),
            }
            if inst.dst != ValueId::NONE && dst_loc != Loc::None {
                let ret_loc = match TargetDesc::reg_class(inst.ty) {
                    Some(RegClass::Gp) => {
                        // AAPCS64 narrow integer returns leave upper bits of W0 undefined;
                        // sanitize to 32-bit zero-extended before use.
                        let r = Gpr(target.gp_ret);
                        match inst.ty {
                            IrType::I8 => Arm64Enc::new(buf).and_low_mask(false, r, r, 8),
                            IrType::I16 => Arm64Enc::new(buf).and_low_mask(false, r, r, 16),
                            _ => {}
                        }
                        Loc::Reg(PReg(target.gp_ret))
                    }
                    Some(RegClass::Fp) => Loc::Reg(PReg(target.fp_ret)),
                    None => Loc::None,
                };
                emit_arm64_move(dst_loc, ret_loc, inst.ty, frame, cfg, buf);
            }
        }
        Op::TrapBounds { .. } | Op::Assume { .. } | Op::SlotDead(_) => {}
        Op::Trap => {
            Arm64Enc::new(buf).brk(0);
        }
        Op::VStreamStore {
            ptr, offset, val, ..
        } => {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let fv = load_v128_reg(loc_of(val), FS0, frame, buf);
            let mut e = Arm64Enc::new(buf);
            // Extract upper 64 bits of `fv` into `FS1`, then emit non-temporal `stnp d_lo, d_hi, [base, #off]`
            e.ext_16b(FS1, fv, fv, 8);
            let (base, imm7) = if offset % 8 == 0 && (-512..=504).contains(&offset) {
                (rp, ((offset / 8) as u32) & 0x7F)
            } else {
                e.mov_imm64(S1, offset as i64 as u64);
                e.add(true, S1, rp, S1);
                (S1, 0u32)
            };
            e.emit(0x6C00_0000 | (imm7 << 15) | (FS1.enc() << 10) | (base.enc() << 5) | fv.enc());
            asm!(e, "stnp d{}, d{}, [{}, #{}]", fv.0, FS1.0, base.name(true), if offset % 8 == 0 && (-512..=504).contains(&offset) { offset } else { 0 });
        }
        Op::StoreFence => {
            let mut e = Arm64Enc::new(buf);
            e.emit(0xD503_3A9Fu32); // dmb ishst
            asm!(e, "dmb ishst");
        }
        Op::CpuRelax => {
            let mut e = Arm64Enc::new(buf);
            e.emit(0xD503_203Fu32); // yield
            asm!(e, "yield");
        }
        Op::AtomicFence(ord) => {
            if ord != 0 {
                let mut e = Arm64Enc::new(buf);
                if ord == 1 {
                    e.emit(0xD503_39BFu32); // dmb ishld
                    asm!(e, "dmb ishld");
                } else {
                    e.emit(0xD503_3BBFu32); // dmb ish
                    asm!(e, "dmb ish");
                }
            }
        }
        Op::AtomicLoad { ptr, ord } => {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let rd = dst_gp_reg(dst_loc, S0);
            let sz: u8 = match inst.ty {
                IrType::I8 => 0,
                IrType::I16 => 1,
                IrType::I32 => 2,
                _ => 3,
            };
            let mut e = Arm64Enc::new(buf);
            if ord == 0 {
                e.ldr_uoff(sz, rd, rp, 0);
            } else {
                let insn = ((sz as u32) << 30) | 0x08DF_FC00u32 | (rp.enc() << 5) | rd.enc();
                e.emit(insn);
                let mn = match sz {
                    0 => "ldarb",
                    1 => "ldarh",
                    _ => "ldar",
                };
                asm!(e, "{mn} {}, [{}]", rd.name(sz == 3), rp.name(true));
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::AtomicStore { ptr, val, width, ord } => {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let rv = load_gp_reg(loc_of(val), S1, true, frame, buf);
            let sz: u8 = match width {
                1 => 0,
                2 => 1,
                4 => 2,
                _ => 3,
            };
            let mut e = Arm64Enc::new(buf);
            if ord == 0 {
                e.str_uoff(sz, rv, rp, 0);
            } else {
                let insn = ((sz as u32) << 30) | 0x089F_FC00u32 | (rp.enc() << 5) | rv.enc();
                e.emit(insn);
                let mn = match sz {
                    0 => "stlrb",
                    1 => "stlrh",
                    _ => "stlr",
                };
                asm!(e, "{mn} {}, [{}]", rv.name(sz == 3), rp.name(true));
            }
        }
        Op::AtomicRmw { kind, ptr, val, ord } => {
            use crate::ir::AtomicRmwKind;
            let sz: u8 = match inst.ty {
                IrType::I8 => 0,
                IrType::I16 => 1,
                IrType::I32 => 2,
                _ => 3,
            };
            let is_64 = sz == 3;
            let discard = inst.dst == ValueId::NONE;
            if !target.arm64_lse {
                // Baseline ARMv8.0 LL/SC (`ldxr`/`ldaxr` + `stxr`/`stlxr`) loop.
                // Operate directly on operand registers with `S0`/`S1` so the common case spills zero regs.
                let acq_bit: u32 = if matches!(ord, 1 | 3 | 4) { 1 << 15 } else { 0 };
                let rel_bit: u32 = if matches!(ord, 2 | 3 | 4) { 1 << 15 } else { 0 };
                let l_ptr = loc_of(ptr);
                let l_val = loc_of(val);
                let rd = if discard { S0 } else { dst_gp_reg(dst_loc, S0) };
                let val_imm12: Option<u16> = if matches!(kind, AtomicRmwKind::Add | AtomicRmwKind::Sub)
                    && let Loc::Remat(ri) = l_val
                    && let RematOp::ConstInt(c) = frame.remats[ri as usize]
                    && (0..4096).contains(&c)
                {
                    Some(c as u16)
                } else {
                    None
                };
                let val_zero = val_imm12.is_none()
                    && matches!(l_val, Loc::Remat(ri) if matches!(frame.remats[ri as usize], RematOp::ConstInt(0)));
                let mut used_mask: u32 = 0;
                if let Loc::Reg(r) = l_ptr {
                    used_mask |= 1u32 << r.0;
                }
                if let Loc::Reg(r) = l_val {
                    used_mask |= 1u32 << r.0;
                }
                if !discard && let Loc::Reg(r) = dst_loc {
                    used_mask |= 1u32 << r.0;
                }
                let mut saved = [Gpr::X0; 4];
                let mut n_saved = 0usize;
                let rp = if let Loc::Reg(r) = l_ptr {
                    Gpr(r.0)
                } else {
                    let r = (!used_mask).trailing_zeros() as u8;
                    used_mask |= 1u32 << r;
                    saved[n_saved] = Gpr(r);
                    n_saved += 1;
                    Gpr(r)
                };
                let rv = if val_imm12.is_some() || val_zero {
                    Gpr::XZR
                } else if let Loc::Reg(r) = l_val {
                    Gpr(r.0)
                } else {
                    let r = (!used_mask).trailing_zeros() as u8;
                    used_mask |= 1u32 << r;
                    saved[n_saved] = Gpr(r);
                    n_saved += 1;
                    Gpr(r)
                };
                let r_old = if discard {
                    S0
                } else if let Loc::Reg(dr) = dst_loc
                    && Gpr(dr.0) != rp
                    && (val_imm12.is_some() || val_zero || Gpr(dr.0) != rv)
                {
                    Gpr(dr.0)
                } else {
                    let r = (!used_mask).trailing_zeros() as u8;
                    used_mask |= 1u32 << r;
                    saved[n_saved] = Gpr(r);
                    n_saved += 1;
                    Gpr(r)
                };
                let sp_adj: u32 = if n_saved == 0 {
                    0
                } else if n_saved <= 2 {
                    if n_saved == 1 {
                        let r = (!used_mask).trailing_zeros() as u8;
                        saved[1] = Gpr(r);
                    }
                    Arm64Enc::new(buf).stp_pre(saved[0], saved[1], Gpr::SP, -16);
                    16
                } else {
                    let r = (!used_mask).trailing_zeros() as u8;
                    saved[3] = Gpr(r);
                    let mut e = Arm64Enc::new(buf);
                    e.stp_pre(saved[0], saved[1], Gpr::SP, -16);
                    e.stp_pre(saved[2], saved[3], Gpr::SP, -16);
                    32
                };
                if !matches!(l_ptr, Loc::Reg(_)) {
                    let mut e = Arm64Enc::new(buf);
                    match l_ptr {
                        Loc::Spill(slot) => emit_arm64_ldr_sp(&mut e, rp, arm64_spill_off(frame, slot) + sp_adj),
                        Loc::Remat(ri) => match frame.remats[ri as usize] {
                            RematOp::SlotAddr(s, disp) => {
                                let off = frame.slot_offsets[s.0 as usize]
                                    .wrapping_add_signed(disp)
                                    .wrapping_add(sp_adj);
                                emit_arm64_sp_off(&mut e, rp, off);
                            }
                            other => emit_arm64_remat_gp(&mut e, rp, other, frame),
                        },
                        _ => {}
                    }
                }
                if val_imm12.is_none() && !val_zero && !matches!(l_val, Loc::Reg(_)) {
                    let mut e = Arm64Enc::new(buf);
                    match l_val {
                        Loc::Spill(slot) => emit_arm64_ldr_sp(&mut e, rv, arm64_spill_off(frame, slot) + sp_adj),
                        Loc::Remat(ri) => match frame.remats[ri as usize] {
                            RematOp::SlotAddr(s, disp) => {
                                let off = frame.slot_offsets[s.0 as usize]
                                    .wrapping_add_signed(disp)
                                    .wrapping_add(sp_adj);
                                emit_arm64_sp_off(&mut e, rv, off);
                            }
                            other => emit_arm64_remat_gp(&mut e, rv, other, frame),
                        },
                        _ => {}
                    }
                }
                let mut e = Arm64Enc::new(buf);
                let l_loop = e.buf.new_label();
                e.buf.bind_label(l_loop);
                let ldxr = ((sz as u32) << 30) | 0x085F_7C00u32 | acq_bit | (rp.enc() << 5) | r_old.enc();
                e.emit(ldxr);
                asm!(e, "{} {}, [{}]", if acq_bit != 0 { "ldaxr" } else { "ldxr" }, r_old.name(is_64), rp.name(true));
                let r_new = if matches!(kind, AtomicRmwKind::Swap) {
                    rv
                } else {
                    if let Some(imm) = val_imm12 {
                        match kind {
                            AtomicRmwKind::Add => e.add_imm(is_64, S0, r_old, imm, false),
                            _ => e.sub_imm(is_64, S0, r_old, imm, false),
                        }
                    } else {
                        match kind {
                            AtomicRmwKind::Add => e.add(is_64, S0, r_old, rv),
                            AtomicRmwKind::Sub => e.sub(is_64, S0, r_old, rv),
                            AtomicRmwKind::Or => e.orr(is_64, S0, r_old, rv),
                            AtomicRmwKind::And => e.and(is_64, S0, r_old, rv),
                            AtomicRmwKind::Xor => e.eor(is_64, S0, r_old, rv),
                            AtomicRmwKind::Swap => {}
                        }
                    }
                    S0
                };
                let stxr = ((sz as u32) << 30)
                    | 0x0800_7C00u32
                    | rel_bit
                    | (S1.enc() << 16)
                    | (rp.enc() << 5)
                    | r_new.enc();
                e.emit(stxr);
                asm!(e, "{} {}, {}, [{}]", if rel_bit != 0 { "stlxr" } else { "stxr" }, S1.name(false), r_new.name(is_64), rp.name(true));
                e.cbnz(false, S1, l_loop);
                if !discard && r_old != rd {
                    e.mov(is_64, S0, r_old);
                }
                if sp_adj == 32 {
                    e.ldp_post(saved[2], saved[3], Gpr::SP, 16);
                }
                if sp_adj >= 16 {
                    e.ldp_post(saved[0], saved[1], Gpr::SP, 16);
                }
                if !discard {
                    if r_old != rd && rd != S0 {
                        Arm64Enc::new(buf).mov(is_64, rd, S0);
                    }
                    store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
            } else {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let rv = load_gp_reg(loc_of(val), S1, true, frame, buf);
            let a_bit: u32 = if matches!(ord, 1 | 3 | 4) { 1 << 23 } else { 0 };
            let r_bit: u32 = if matches!(ord, 2 | 3 | 4) { 1 << 22 } else { 0 };
            // ARMv8.1 LSE requires Rt != XZR when A = 1 for hardware to enforce acquire semantics.
            let rd = if discard {
                if a_bit == 0 { Gpr::XZR } else { S0 }
            } else {
                dst_gp_reg(dst_loc, S0)
            };
            let is_st_alias = discard && a_bit == 0 && !matches!(kind, AtomicRmwKind::Swap);
            let mut e = Arm64Enc::new(buf);
            let (rs, opc, base_mn) = match kind {
                AtomicRmwKind::Add => (rv, 0x0000u32, if is_st_alias { "stadd" } else { "ldadd" }),
                AtomicRmwKind::Sub => {
                    e.neg(is_64, S1, rv);
                    (S1, 0x0000u32, if is_st_alias { "stadd" } else { "ldadd" })
                }
                AtomicRmwKind::Or => (rv, 0x3000u32, if is_st_alias { "stset" } else { "ldset" }),
                AtomicRmwKind::Xor => (rv, 0x2000u32, if is_st_alias { "steor" } else { "ldeor" }),
                AtomicRmwKind::And => {
                    // `mvn S1, rv` (`orn S1, xzr, rv`) -> `ldclr`/`stclr` clears bits where `~rv == 1`.
                    let mvn = Arm64Enc::sf(is_64) | 0x2A20_03E0u32 | (rv.enc() << 16) | S1.enc();
                    e.emit(mvn);
                    asm!(e, "mvn {}, {}", S1.name(is_64), rv.name(is_64));
                    (S1, 0x1000u32, if is_st_alias { "stclr" } else { "ldclr" })
                }
                AtomicRmwKind::Swap => (rv, 0x8000u32, "swp"),
            };
            let insn = ((sz as u32) << 30)
                | 0x3820_0000u32
                | a_bit
                | r_bit
                | (rs.enc() << 16)
                | opc
                | (rp.enc() << 5)
                | rd.enc();
            e.emit(insn);
            let ord_sfx = match (a_bit != 0, r_bit != 0) {
                (true, true) => "al",
                (true, false) => "a",
                (false, true) => "l",
                (false, false) => "",
            };
            let sz_sfx = match sz {
                0 => "b",
                1 => "h",
                _ => "",
            };
            if is_st_alias {
                asm!(e, "{base_mn}{ord_sfx}{sz_sfx} {}, [{}]", rs.name(is_64), rp.name(true));
            } else {
                asm!(e, "{base_mn}{ord_sfx}{sz_sfx} {}, {}, [{}]", rs.name(is_64), rd.name(is_64), rp.name(true));
            }
            if !discard {
                store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            }
        }
        Op::AtomicCas { ptr, expected, desired, width, ord } => {
            let sz: u8 = match width {
                1 => 0,
                2 => 1,
                4 => 2,
                _ => 3,
            };
            let is_64 = sz == 3;
            if !target.arm64_lse {
                // Baseline ARMv8.0 LL/SC CAS loop (`ldxr`/`ldaxr` + `stxr`/`stlxr` + `clrex`).
                // `S0` holds `cur` and then `stxr` status (`Ws != Wt && Ws != Xn`); `S1` takes one non-reg operand or masked `expected`.
                let acq_bit: u32 = if matches!(ord, 1 | 3 | 4) { 1 << 15 } else { 0 };
                let rel_bit: u32 = if matches!(ord, 2 | 3 | 4) { 1 << 15 } else { 0 };
                let l_ptr = loc_of(ptr);
                let l_exp = loc_of(expected);
                let l_des = loc_of(desired);
                let rd = dst_gp_reg(dst_loc, S0);
                let exp_zero = matches!(l_exp, Loc::Remat(ri) if matches!(frame.remats[ri as usize], RematOp::ConstInt(0)));
                let des_zero = matches!(l_des, Loc::Remat(ri) if matches!(frame.remats[ri as usize], RematOp::ConstInt(0)));
                let mut used_mask: u32 = 0;
                if let Loc::Reg(r) = l_ptr {
                    used_mask |= 1u32 << r.0;
                }
                if let Loc::Reg(r) = l_exp {
                    used_mask |= 1u32 << r.0;
                }
                if let Loc::Reg(r) = l_des {
                    used_mask |= 1u32 << r.0;
                }
                if let Loc::Reg(r) = dst_loc {
                    used_mask |= 1u32 << r.0;
                }
                let mut saved = [Gpr::X0; 2];
                let mut n_saved = 0usize;
                let mut s1_used = false;
                let rexp = if exp_zero {
                    Gpr::XZR
                } else if sz < 2 {
                    s1_used = true;
                    S1
                } else if let Loc::Reg(r) = l_exp {
                    Gpr(r.0)
                } else {
                    s1_used = true;
                    S1
                };
                let rp = if let Loc::Reg(r) = l_ptr {
                    Gpr(r.0)
                } else if !s1_used {
                    s1_used = true;
                    S1
                } else {
                    let r = (!used_mask).trailing_zeros() as u8;
                    used_mask |= 1u32 << r;
                    saved[n_saved] = Gpr(r);
                    n_saved += 1;
                    Gpr(r)
                };
                let rdes = if des_zero {
                    Gpr::XZR
                } else if let Loc::Reg(r) = l_des {
                    Gpr(r.0)
                } else if !s1_used {
                    S1
                } else {
                    let r = (!used_mask).trailing_zeros() as u8;
                    used_mask |= 1u32 << r;
                    saved[n_saved] = Gpr(r);
                    n_saved += 1;
                    Gpr(r)
                };
                let sp_adj: u32 = if n_saved == 0 {
                    0
                } else {
                    if n_saved == 1 {
                        let r = (!used_mask).trailing_zeros() as u8;
                        saved[1] = Gpr(r);
                    }
                    Arm64Enc::new(buf).stp_pre(saved[0], saved[1], Gpr::SP, -16);
                    16
                };
                let mut e = Arm64Enc::new(buf);
                if !matches!(l_ptr, Loc::Reg(_)) {
                    match l_ptr {
                        Loc::Spill(slot) => emit_arm64_ldr_sp(&mut e, rp, arm64_spill_off(frame, slot) + sp_adj),
                        Loc::Remat(ri) => match frame.remats[ri as usize] {
                            RematOp::SlotAddr(s, disp) => {
                                let off = frame.slot_offsets[s.0 as usize]
                                    .wrapping_add_signed(disp)
                                    .wrapping_add(sp_adj);
                                emit_arm64_sp_off(&mut e, rp, off);
                            }
                            other => emit_arm64_remat_gp(&mut e, rp, other, frame),
                        },
                        _ => {}
                    }
                }
                if !exp_zero {
                    let mask_bits: u8 = if sz == 0 { 8 } else if sz == 1 { 16 } else { 0 };
                    match l_exp {
                        Loc::Reg(r) if mask_bits != 0 => e.and_low_mask(false, rexp, Gpr(r.0), mask_bits),
                        Loc::Reg(_) => {}
                        Loc::Spill(slot) => {
                            emit_arm64_ldr_sp(&mut e, rexp, arm64_spill_off(frame, slot) + sp_adj);
                            if mask_bits != 0 {
                                e.and_low_mask(false, rexp, rexp, mask_bits);
                            }
                        }
                        Loc::Remat(ri) => {
                            match frame.remats[ri as usize] {
                                RematOp::SlotAddr(s, disp) => {
                                    let off = frame.slot_offsets[s.0 as usize]
                                        .wrapping_add_signed(disp)
                                        .wrapping_add(sp_adj);
                                    emit_arm64_sp_off(&mut e, rexp, off);
                                }
                                other => emit_arm64_remat_gp(&mut e, rexp, other, frame),
                            }
                            if mask_bits != 0 {
                                e.and_low_mask(false, rexp, rexp, mask_bits);
                            }
                        }
                        Loc::None => {}
                    }
                }
                if !des_zero && !matches!(l_des, Loc::Reg(_)) {
                    match l_des {
                        Loc::Spill(slot) => emit_arm64_ldr_sp(&mut e, rdes, arm64_spill_off(frame, slot) + sp_adj),
                        Loc::Remat(ri) => match frame.remats[ri as usize] {
                            RematOp::SlotAddr(s, disp) => {
                                let off = frame.slot_offsets[s.0 as usize]
                                    .wrapping_add_signed(disp)
                                    .wrapping_add(sp_adj);
                                emit_arm64_sp_off(&mut e, rdes, off);
                            }
                            other => emit_arm64_remat_gp(&mut e, rdes, other, frame),
                        },
                        _ => {}
                    }
                }
                let l_loop = e.buf.new_label();
                let l_fail = e.buf.new_label();
                let l_done = e.buf.new_label();
                e.buf.bind_label(l_loop);
                let ldxr = ((sz as u32) << 30) | 0x085F_7C00u32 | acq_bit | (rp.enc() << 5) | S0.enc();
                e.emit(ldxr);
                asm!(e, "{} {}, [{}]", if acq_bit != 0 { "ldaxr" } else { "ldxr" }, S0.name(is_64), rp.name(true));
                e.cmp(is_64, S0, rexp);
                e.b_cond(Cond::Ne, l_fail);
                let stxr = ((sz as u32) << 30)
                    | 0x0800_7C00u32
                    | rel_bit
                    | (S0.enc() << 16)
                    | (rp.enc() << 5)
                    | rdes.enc();
                e.emit(stxr);
                asm!(e, "{} {}, {}, [{}]", if rel_bit != 0 { "stlxr" } else { "stxr" }, S0.name(false), rdes.name(is_64), rp.name(true));
                e.cbnz(false, S0, l_loop);
                e.mov_imm64(rd, 1);
                e.b(l_done);
                e.buf.bind_label(l_fail);
                e.emit(0xD503_3F5Fu32);
                asm!(e, "clrex");
                e.mov_imm64(rd, 0);
                e.buf.bind_label(l_done);
                if sp_adj == 16 {
                    e.ldp_post(saved[0], saved[1], Gpr::SP, 16);
                }
                store_if_spilled_gp(dst_loc, rd, frame, buf);
            } else {
            let l_bit: u32 = if matches!(ord, 1 | 3 | 4) { 1 << 22 } else { 0 };
            let r_bit: u32 = if matches!(ord, 2 | 3 | 4) { 1 << 15 } else { 0 };
            let ord_sfx = match (l_bit != 0, r_bit != 0) {
                (true, true) => "al",
                (true, false) => "a",
                (false, true) => "l",
                (false, false) => "",
            };
            let sz_sfx = match sz {
                0 => "b",
                1 => "h",
                _ => "",
            };
            let l_ptr = loc_of(ptr);
            let l_exp = loc_of(expected);
            let l_des = loc_of(desired);
            let rd = dst_gp_reg(dst_loc, S0);
            // Zero-spill fast path: `ptr` and `desired` in regs (or one in S1 when sz >= 2 & exp in reg).
            if let (Loc::Reg(rp), Loc::Reg(re), Loc::Reg(rdes)) = (l_ptr, l_exp, l_des) {
                let mut e = Arm64Enc::new(buf);
                let cmp_exp = if sz == 0 {
                    e.and_low_mask(false, S1, Gpr(re.0), 8);
                    e.mov(false, S0, S1);
                    S1
                } else if sz == 1 {
                    e.and_low_mask(false, S1, Gpr(re.0), 16);
                    e.mov(false, S0, S1);
                    S1
                } else {
                    e.mov(is_64, S0, Gpr(re.0));
                    Gpr(re.0)
                };
                let cas = ((sz as u32) << 30)
                    | 0x08A0_7C00u32
                    | l_bit
                    | r_bit
                    | (S0.enc() << 16)
                    | (Gpr(rp.0).enc() << 5)
                    | Gpr(rdes.0).enc();
                e.emit(cas);
                asm!(e, "cas{ord_sfx}{sz_sfx} {}, {}, [{}]", S0.name(is_64), Gpr(rdes.0).name(is_64), Gpr(rp.0).name(true));
                e.cmp(is_64, S0, cmp_exp);
                e.cset(false, rd, Cond::Eq);
                store_if_spilled_gp(dst_loc, rd, frame, buf);
            } else {
                // Slow path when one or more operands are spilled/remat: save only 1 pair (X0, X1).
                Arm64Enc::new(buf).stp_pre(Gpr::X0, Gpr::X1, Gpr::SP, -16);
                let load_adj = |loc: Loc, dst: Gpr, is64: bool, buf: &mut CodeBuf| match loc {
                    Loc::Reg(r) => {
                        let mut e = Arm64Enc::new(buf);
                        match r.0 {
                            0 => e.ldr_uoff(3, dst, Gpr::SP, 0),
                            1 => e.ldr_uoff(3, dst, Gpr::SP, 8),
                            _ => {
                                if dst.0 != r.0 {
                                    e.mov(is64, dst, Gpr(r.0));
                                }
                            }
                        }
                    }
                    Loc::Spill(slot) => {
                        let off = frame.spill_base + slot as u32 * frame.spill_stride + 16;
                        emit_arm64_ldr_sp(&mut Arm64Enc::new(buf), dst, off);
                    }
                    Loc::Remat(ri) => match frame.remats[ri as usize] {
                        RematOp::SlotAddr(s, disp) => {
                            let off = frame.slot_offsets[s.0 as usize]
                                .wrapping_add_signed(disp)
                                .wrapping_add(16) as u64;
                            let mut e = Arm64Enc::new(buf);
                            e.mov_imm64(S1, off);
                            e.add_sp_reg(dst, S1);
                        }
                        other => emit_arm64_remat_gp(&mut Arm64Enc::new(buf), dst, other, frame),
                    },
                    Loc::None => {}
                };
                load_adj(l_ptr, Gpr::X0, true, buf);
                load_adj(l_exp, Gpr::X1, is_64, buf);
                load_adj(l_des, S1, is_64, buf);
                let mut e = Arm64Enc::new(buf);
                if sz == 0 {
                    e.and_low_mask(false, Gpr::X1, Gpr::X1, 8);
                } else if sz == 1 {
                    e.and_low_mask(false, Gpr::X1, Gpr::X1, 16);
                }
                e.mov(is_64, S0, Gpr::X1);
                let cas = ((sz as u32) << 30)
                    | 0x08A0_7C00u32
                    | l_bit
                    | r_bit
                    | (S0.enc() << 16)
                    | (Gpr::X0.enc() << 5)
                    | S1.enc();
                e.emit(cas);
                asm!(e, "cas{ord_sfx}{sz_sfx} {}, {}, [x0]", S0.name(is_64), S1.name(is_64));
                e.cmp(is_64, S0, Gpr::X1);
                e.cset(false, S0, Cond::Eq);
                e.ldp_post(Gpr::X0, Gpr::X1, Gpr::SP, 16);
                if rd != S0 {
                    Arm64Enc::new(buf).mov(false, rd, S0);
                }
                store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            }
        }
        Op::LoadRelaxed64 { ptr, offset } => {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let rd = dst_gp_reg(dst_loc, S0);
            let mut e = Arm64Enc::new(buf);
            if offset >= 0 && (offset as u32) % 8 == 0 && ((offset as u32) / 8) < 4096 {
                e.ldr_uoff(3, rd, rp, offset as u32);
            } else {
                e.mov_imm64(S1, offset as i64 as u64);
                e.add(true, S0, rp, S1);
                e.ldr_uoff(3, rd, S0, 0);
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::StoreRelaxed64 { ptr, offset, val } => {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let rv = load_gp_reg(loc_of(val), S1, true, frame, buf);
            let mut e = Arm64Enc::new(buf);
            if offset >= 0 && (offset as u32) % 8 == 0 && ((offset as u32) / 8) < 4096 {
                e.str_uoff(3, rv, rp, offset as u32);
            } else if offset > 0 && offset < 4096 {
                e.add_imm(true, S0, rp, offset as u16, false);
                e.str_uoff(3, rv, S0, 0);
            } else {
                // Save rv if it aliases S1, or use S1 when rv != S1.
                if rv != S1 {
                    e.mov_imm64(S1, offset as i64 as u64);
                    e.add(true, S0, rp, S1);
                    e.str_uoff(3, rv, S0, 0);
                } else {
                    // Both ptr (S0) and val (S1) were spilled; reload val after computing base.
                    e.mov_imm64(S1, offset as i64 as u64);
                    e.add(true, S0, rp, S1);
                    let rv2 = load_gp_reg(loc_of(val), S1, true, frame, buf);
                    Arm64Enc::new(buf).str_uoff(3, rv2, S0, 0);
                }
            }
        }
        Op::StoreRelease64 { ptr, offset, val } => {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let mut rv = load_gp_reg(loc_of(val), S1, true, frame, buf);
            let base = if offset == 0 {
                rp
            } else if offset > 0 && offset < 4096 {
                Arm64Enc::new(buf).add_imm(true, S0, rp, offset as u16, false);
                S0
            } else {
                let mut e = Arm64Enc::new(buf);
                if rv != S1 {
                    e.mov_imm64(S1, offset as i64 as u64);
                    e.add(true, S0, rp, S1);
                } else {
                    e.mov_imm64(S1, offset as i64 as u64);
                    e.add(true, S0, rp, S1);
                    rv = load_gp_reg(loc_of(val), S1, true, frame, buf);
                }
                S0
            };
            // `stlr x_rv, [base]`
            let mut e = Arm64Enc::new(buf);
            let insn = 0xC89F_FC00u32 | ((base.enc() as u32) << 5) | (rv.enc() as u32);
            e.emit(insn);
            asm!(e, "stlr {}, [{}]", rv.name(true), base.name(true));
        }
        Op::AtomicOrRelaxed64 { ptr, offset, val } => {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let base = if offset == 0 {
                rp
            } else {
                let mut e = Arm64Enc::new(buf);
                if offset > 0 && offset < 4096 {
                    e.add_imm(true, S0, rp, offset as u16, false);
                } else if offset < 0 && offset > -4096 {
                    e.sub_imm(true, S0, rp, (-offset) as u16, false);
                } else {
                    e.mov_imm64(S1, offset as i64 as u64);
                    e.add(true, S0, rp, S1);
                }
                S0
            };
            let rv = load_gp_reg(loc_of(val), S1, true, frame, buf);
            let mut e = Arm64Enc::new(buf);
            if !target.arm64_lse {
                // Baseline ARMv8.0 LL/SC loop (`ldxr` + `orr` + `stxr` + `cbnz`).
                let (t0, t1, need_save) = if base != S0 && rv != S1 {
                    (S0, S1, false)
                } else {
                    let mut used_mask: u32 = (1u32 << base.0) | (1u32 << rv.0);
                    let r0 = Gpr((!used_mask).trailing_zeros() as u8);
                    used_mask |= 1u32 << r0.0;
                    let r1 = Gpr((!used_mask).trailing_zeros() as u8);
                    e.stp_pre(r0, r1, Gpr::SP, -16);
                    (r0, r1, true)
                };
                let l_loop = e.buf.new_label();
                e.buf.bind_label(l_loop);
                e.emit(0xC85F_7C00u32 | (base.enc() << 5) | t0.enc());
                asm!(e, "ldxr {}, [{}]", t0.x(), base.x());
                e.orr(true, t0, t0, rv);
                e.emit(0xC800_7C00u32 | (t1.enc() << 16) | (base.enc() << 5) | t0.enc());
                asm!(e, "stxr {}, {}, [{}]", t1.w(), t0.x(), base.x());
                e.cbnz(false, t1, l_loop);
                if need_save {
                    e.ldp_post(t0, t1, Gpr::SP, 16);
                }
            } else {
                // ARMv8.1 LSE `stset x_val, [base]` (ldset x_val, xzr, [base])
                let insn = 0xF820_301Fu32 | ((rv.enc() as u32) << 16) | ((base.enc() as u32) << 5);
                e.emit(insn);
                asm!(e, "stset {}, [{}]", rv.name(true), base.name(true));
            }
        }
        Op::VPermuteU8 { lut, idx, .. } => {
            let flut = load_v128_reg(loc_of(lut), FS0, frame, buf);
            let fidx = load_v128_reg(loc_of(idx), FS1, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let e = Arm64Enc::new(buf);
            // NEON `tbl vd.16b, {vn.16b}, vm.16b`: 0x4E00_0000 | (rm << 16) | (rn << 5) | rd
            let insn = 0x4E00_0000u32 | ((fidx.0 as u32) << 16) | ((flut.0 as u32) << 5) | (fd.0 as u32);
            e.buf.emit_u32(insn);
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VExtractLane { vec, lane } => {
            let fv = load_v128_reg(loc_of(vec), FS0, frame, buf);
            let mut e = Arm64Enc::new(buf);
            match func.val_ty(vec) {
                IrType::V128(V128Lane::F32x4) => {
                    let fd = dst_fp_reg(dst_loc, FS0);
                    let imm5 = ((lane as u32) << 3) | 4;
                    if lane != 0 || fd != fv {
                        e.emit(0x5E00_0400 | (imm5 << 16) | (fv.enc() << 5) | fd.enc());
                        asm!(e, "dup s{}, {}.s[{}]", fd.0, fv.v(), lane);
                    }
                    store_if_spilled_fp(dst_loc, fd, false, frame, buf);
                }
                IrType::V128(V128Lane::F64x2) => {
                    let fd = dst_fp_reg(dst_loc, FS0);
                    let imm5 = ((lane as u32) << 4) | 8;
                    if lane != 0 || fd != fv {
                        e.emit(0x5E00_0400 | (imm5 << 16) | (fv.enc() << 5) | fd.enc());
                        asm!(e, "dup d{}, {}.d[{}]", fd.0, fv.v(), lane);
                    }
                    store_if_spilled_fp(dst_loc, fd, true, frame, buf);
                }
                IrType::V128(v_lane) => {
                    let rd = dst_gp_reg(dst_loc, S0);
                    let (q, imm5) = match v_lane {
                        V128Lane::I8x16 => (false, ((lane as u32) << 1) | 1),
                        V128Lane::I16x8 => (false, ((lane as u32) << 2) | 2),
                        V128Lane::I32x4 => (false, ((lane as u32) << 3) | 4),
                        V128Lane::I64x2 => (true, ((lane as u32) << 4) | 8),
                        _ => (false, 4),
                    };
                    e.umov_gp(q, imm5, rd, fv);
                    store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                _ => {}
            }
        }
        Op::VInsertLane { vec, val, lane } => {
            let fv = load_v128_reg(loc_of(vec), FS0, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            match inst.ty {
                IrType::V128(V128Lane::F32x4 | V128Lane::F64x2) => {
                    let is_f64 = matches!(inst.ty, IrType::V128(V128Lane::F64x2));
                    let mut fval = load_fp_reg(loc_of(val), FS1, is_f64, frame, buf);
                    let mut e = Arm64Enc::new(buf);
                    if fd == fval && fval != FS1 {
                        e.mov_v128(FS1, fval);
                        fval = FS1;
                    }
                    if fd != fv {
                        e.mov_v128(fd, fv);
                    }
                    let (imm5, elem) = if is_f64 {
                        (((lane as u32) << 4) | 8, "d")
                    } else {
                        (((lane as u32) << 3) | 4, "s")
                    };
                    e.emit(0x6E00_0400 | (imm5 << 16) | (fval.enc() << 5) | fd.enc());
                    asm!(e, "ins {}.{}[{}], {}.{}[0]", fd.v(), elem, lane, fval.v(), elem);
                }
                IrType::V128(v_lane) => {
                    let is_64 = matches!(v_lane, V128Lane::I64x2);
                    let rval = load_gp_reg(loc_of(val), S0, is_64, frame, buf);
                    let mut e = Arm64Enc::new(buf);
                    if fd != fv {
                        e.mov_v128(fd, fv);
                    }
                    let imm5 = match v_lane {
                        V128Lane::I8x16 => ((lane as u32) << 1) | 1,
                        V128Lane::I16x8 => ((lane as u32) << 2) | 2,
                        V128Lane::I32x4 => ((lane as u32) << 3) | 4,
                        V128Lane::I64x2 => ((lane as u32) << 4) | 8,
                        _ => 4,
                    };
                    e.ins_gp(imm5, fd, rval);
                }
                _ => {}
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::AsmOp {
            op,
            args_start,
            argc,
            imm,
        } => {
            emit_arm64_asm_op(func, locs, frame, const_ints, op, args_start, argc, imm, dst_loc, buf);
        }
        Op::Arm64LdN {
            ptr,
            offset,
            count,
            non_temporal,
        } => {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            if non_temporal {
                // `ldnp qT, q(T+1), [base, #imm]` (`0xAC40_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt`)
                let (base, imm7) = if offset % 16 == 0 && (-1024..=1008).contains(&offset) {
                    (rp, ((offset / 16) as u32) & 0x7F)
                } else if offset > 0 && offset < 4096 {
                    e.add_imm(true, S0, rp, offset as u16, false);
                    (S0, 0)
                } else {
                    e.mov_imm64(S1, offset as i64 as u64);
                    e.add(true, S0, rp, S1);
                    (S0, 0)
                };
                let rt = fd.0 as u32;
                let rt2 = (rt + 1) & 31;
                e.buf.emit_u32(
                    0xAC40_0000 | (imm7 << 15) | (rt2 << 10) | ((base.enc() as u32) << 5) | rt,
                );
                asm!(e, "ldnp q{}, q{}, [{}, #{}]", rt, rt2, base.name(true), if imm7 == 0 { 0 } else { offset });
            } else {
                let base = if offset == 0 {
                    rp
                } else if offset > 0 && offset < 4096 {
                    e.add_imm(true, S0, rp, offset as u16, false);
                    S0
                } else {
                    e.mov_imm64(S1, offset as i64 as u64);
                    e.add(true, S0, rp, S1);
                    S0
                };
                let (sz_bits, arr) = match inst.ty {
                    IrType::V128(V128Lane::I8x16) => (0u32, "16b"),
                    IrType::V128(V128Lane::I16x8) => (1u32, "8h"),
                    IrType::V128(V128Lane::I32x4 | V128Lane::F32x4) => (2u32, "4s"),
                    IrType::V128(V128Lane::I64x2 | V128Lane::F64x2) => (3u32, "2d"),
                    _ => (0u32, "16b"),
                };
                let opc: u32 = match count {
                    2 => 0x8000,
                    3 => 0x4000,
                    _ => 0x0000,
                };
                let rt = fd.0 as u32;
                e.buf.emit_u32(0x4C40_0000 | opc | (sz_bits << 10) | ((base.enc() as u32) << 5) | rt);
                asm!(e, "ld{} {{v{}.{}..v{}.{}}}, [{}]", count, rt, arr, (rt + (count as u32) - 1) & 31, arr, base.name(true));
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::Arm64LdNLane { ld, lane } => {
            let fd = dst_fp_reg(dst_loc, FS0);
            if let Loc::Reg(PReg(base_r)) = loc_of(ld) {
                let src_r = Fpr((base_r + lane) & 31);
                if fd != src_r {
                    Arm64Enc::new(buf).mov_v128(fd, src_r);
                }
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::Arm64StN {
            ptr,
            offset,
            vals_start,
            count,
        } => {
            let c = count as usize;
            let vs = &func.args[vals_start as usize..vals_start as usize + c];
            let (sz_bits, arr) = match func.val_ty(vs[0]) {
                IrType::V128(V128Lane::I8x16) => (0u32, "16b"),
                IrType::V128(V128Lane::I16x8) => (1u32, "8h"),
                IrType::V128(V128Lane::I32x4 | V128Lane::F32x4) => (2u32, "4s"),
                IrType::V128(V128Lane::I64x2 | V128Lane::F64x2) => (3u32, "2d"),
                _ => (0u32, "16b"),
            };
            let opc: u32 = match count {
                2 => 0x8000,
                3 => 0x4000,
                _ => 0x0000,
            };
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let mut e = Arm64Enc::new(buf);
            let base = if offset == 0 {
                rp
            } else if offset > 0 && offset < 4096 {
                e.add_imm(true, S0, rp, offset as u16, false);
                S0
            } else {
                e.mov_imm64(S1, offset as i64 as u64);
                e.add(true, S0, rp, S1);
                S0
            };
            // Fast path: if v0..v(c-1) are already in consecutive registers, emit a single `stN` directly!
            let consec_base = if let Loc::Reg(PReg(r0)) = loc_of(vs[0]) {
                let mut ok = true;
                for (i, &vi) in vs.iter().enumerate().skip(1) {
                    if loc_of(vi) != Loc::Reg(PReg((r0 + i as u8) & 31)) {
                        ok = false;
                        break;
                    }
                }
                if ok { Some(r0) } else { None }
            } else {
                None
            };
            if let Some(r0) = consec_base {
                let rt = r0 as u32;
                e.buf.emit_u32(0x4C00_0000 | opc | (sz_bits << 10) | ((base.enc() as u32) << 5) | rt);
                asm!(e, "st{} {{v{}.{}..v{}.{}}}, [{}]", count, r0, arr, (r0 as u32 + count as u32 - 1) & 31, arr, base.name(true));
            } else {
                // Fallback: move into consecutive q16..q(16+c-1); save/restore q18, q19 if c > 2.
                let need_save = c > 2;
                if need_save {
                    e.buf.emit_u32(0xADBF_4FF2); // stp q18, q19, [sp, #-32]!
                }
                let sp_adj = if need_save { 32u32 } else { 0u32 };
                for (idx, &sv) in vs.iter().enumerate() {
                    let dst_r = Fpr(16 + idx as u8);
                    match loc_of(sv) {
                        Loc::Reg(p) => {
                            let pr = p.0;
                            if need_save && pr == 18 {
                                e.buf.emit_u32(0x3DC0_03E0 | (dst_r.0 as u32));
                            } else if need_save && pr == 19 {
                                e.buf.emit_u32(0x3DC0_07E0 | (dst_r.0 as u32));
                            } else if pr != dst_r.0 {
                                e.mov_v128(dst_r, Fpr(pr));
                            }
                        }
                        Loc::Spill(slot) => {
                            emit_arm64_ldr_q_sp(&mut e, dst_r, arm64_spill_off(frame, slot) + sp_adj, S1);
                        }
                        Loc::Remat(ri) => {
                            if let RematOp::VZero = frame.remats[ri as usize] {
                                e.eor_16b(dst_r, dst_r, dst_r);
                            }
                        }
                        Loc::None => {}
                    }
                }
                e.buf.emit_u32(0x4C00_0000 | opc | (sz_bits << 10) | ((base.enc() as u32) << 5) | 16);
                asm!(e, "st{} {{v16.{}..v{}.{}}}, [{}]", count, arr, 16 + c - 1, arr, base.name(true));
                if need_save {
                    e.buf.emit_u32(0xACC1_4FF2); // ldp q18, q19, [sp], #32
                }
            }
        }
        Op::VMoveMask(a) => {
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let rd = dst_gp_reg(dst_loc, S0);
            let mut e = Arm64Enc::new(buf);
            match func.val_ty(a) {
                IrType::V128(V128Lane::F64x2 | V128Lane::I64x2) => {
                    e.umov_gp(true, 8, S0, fa);
                    e.lsr_imm(true, S0, S0, 63);
                    e.umov_gp(true, 24, S1, fa);
                    e.lsr_imm(true, S1, S1, 63);
                    e.lsl_imm(true, S1, S1, 1);
                    e.orr(false, rd, S0, S1);
                }
                IrType::V128(V128Lane::I8x16) => {
                    // Extract 8 MSBs from each 64-bit half via SWAR bit-gather:
                    // ((half & 0x8080_8080_8080_8080) * 0x0002_0408_1020_4081) >> 56
                    e.umov_gp(true, 8, S0, fa);
                    e.mov_imm64(S1, 0x8080_8080_8080_8080);
                    e.and(true, S0, S0, S1);
                    e.mov_imm64(S1, 0x0002_0408_1020_4081);
                    e.mul(true, S0, S0, S1);
                    e.lsr_imm(true, S0, S0, 56);
                    // Save low byte in FS1 lane 0 while processing high 64 bits
                    e.ins_gp(8, FS1, S0);
                    e.umov_gp(true, 24, S0, fa);
                    e.mov_imm64(S1, 0x8080_8080_8080_8080);
                    e.and(true, S0, S0, S1);
                    e.mov_imm64(S1, 0x0002_0408_1020_4081);
                    e.mul(true, S0, S0, S1);
                    e.lsr_imm(true, S0, S0, 56);
                    e.lsl_imm(true, S0, S0, 8);
                    e.umov_gp(true, 8, S1, FS1);
                    e.orr(false, rd, S1, S0);
                }
                IrType::V128(V128Lane::I16x8) => {
                    // Extract 4 MSBs from each 64-bit half:
                    // ((half & 0x8000_8000_8000_8000) * 0x0000_2000_4000_8001) >> 60
                    e.umov_gp(true, 8, S0, fa);
                    e.mov_imm64(S1, 0x8000_8000_8000_8000);
                    e.and(true, S0, S0, S1);
                    e.mov_imm64(S1, 0x0000_2000_4000_8001);
                    e.mul(true, S0, S0, S1);
                    e.lsr_imm(true, S0, S0, 60);
                    e.ins_gp(8, FS1, S0);
                    e.umov_gp(true, 24, S0, fa);
                    e.mov_imm64(S1, 0x8000_8000_8000_8000);
                    e.and(true, S0, S0, S1);
                    e.mov_imm64(S1, 0x0000_2000_4000_8001);
                    e.mul(true, S0, S0, S1);
                    e.lsr_imm(true, S0, S0, 60);
                    e.lsl_imm(true, S0, S0, 4);
                    e.umov_gp(true, 8, S1, FS1);
                    e.orr(false, rd, S1, S0);
                }
                _ => {
                    // F32x4 / I32x4: 4 lanes -> bits 0..3
                    e.umov_gp(true, 8, S0, fa);
                    e.lsr_imm(true, S1, S0, 63);
                    e.lsl_imm(true, S1, S1, 1);
                    e.lsr_imm(true, S0, S0, 31);
                    e.and_low_mask(true, S0, S0, 1);
                    e.orr(true, S0, S0, S1);
                    e.ins_gp(8, FS1, S0);
                    e.umov_gp(true, 24, S0, fa);
                    e.lsr_imm(true, S1, S0, 63);
                    e.lsl_imm(true, S1, S1, 3);
                    e.lsr_imm(true, S0, S0, 31);
                    e.and_low_mask(true, S0, S0, 1);
                    e.lsl_imm(true, S0, S0, 2);
                    e.orr(true, S0, S0, S1);
                    e.umov_gp(true, 8, S1, FS1);
                    e.orr(false, rd, S1, S0);
                }
            }
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::VSplat(a) => {
            let fd = dst_fp_reg(dst_loc, FS0);
            let imm5 = match inst.ty {
                IrType::V128(V128Lane::I8x16) => 1u32,
                IrType::V128(V128Lane::I16x8) => 2u32,
                IrType::V128(V128Lane::I64x2 | V128Lane::F64x2) => 8u32,
                _ => 4u32,
            };
            if func.val_ty(a).is_float() {
                let fa = load_fp_reg(loc_of(a), FS0, func.val_ty(a) == IrType::F64, frame, buf);
                Arm64Enc::new(buf).dup_vec_elem0(imm5, fd, fa);
            } else {
                let ra = load_gp_reg(loc_of(a), S0, func.val_ty(a).is_64(), frame, buf);
                Arm64Enc::new(buf).dup_vec_gp(imm5, fd, ra);
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VAdd(a, b)
        | Op::VSub(a, b)
        | Op::VMul(a, b)
        | Op::VDiv(a, b)
        | Op::VUAddSat(a, b)
        | Op::VSAddSat(a, b)
        | Op::VUSubSat(a, b)
        | Op::VSSubSat(a, b) => {
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let fb = load_v128_reg(loc_of(b), FS1, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            let sz_bits: u32 = match inst.ty {
                IrType::V128(V128Lane::I8x16) => 0,
                IrType::V128(V128Lane::I16x8) => 1,
                IrType::V128(V128Lane::I32x4) => 2,
                IrType::V128(V128Lane::I64x2) => 3,
                _ => 2,
            };
            match (inst.op, inst.ty) {
                (Op::VAdd(..), IrType::V128(V128Lane::F32x4)) => e.fadd_4s(fd, fa, fb),
                (Op::VSub(..), IrType::V128(V128Lane::F32x4)) => e.fsub_4s(fd, fa, fb),
                (Op::VMul(..), IrType::V128(V128Lane::F32x4)) => e.fmul_4s(fd, fa, fb),
                (Op::VDiv(..), IrType::V128(V128Lane::F32x4)) => e.fdiv_4s(fd, fa, fb),
                (Op::VAdd(..), IrType::V128(V128Lane::F64x2)) => e.fadd_2d(fd, fa, fb),
                (Op::VSub(..), IrType::V128(V128Lane::F64x2)) => e.fsub_2d(fd, fa, fb),
                (Op::VMul(..), IrType::V128(V128Lane::F64x2)) => e.fmul_2d(fd, fa, fb),
                (Op::VDiv(..), IrType::V128(V128Lane::F64x2)) => e.fdiv_2d(fd, fa, fb),
                // ADD Vd.<T>, Vn.<T>, Vm.<T> (`0x4E20_8400 | (sz << 22)`)
                (Op::VAdd(..), _) => {
                    e.emit(
                        0x4E20_8400 | (sz_bits << 22) | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc(),
                    );
                    let arr = ["16b", "8h", "4s", "2d"][sz_bits as usize];
                    asm!(e, "add {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, fb.v(), arr);
                }
                // SUB Vd.<T>, Vn.<T>, Vm.<T> (`0x6E20_8400 | (sz << 22)`)
                (Op::VSub(..), _) => {
                    e.emit(
                        0x6E20_8400 | (sz_bits << 22) | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc(),
                    );
                    let arr = ["16b", "8h", "4s", "2d"][sz_bits as usize];
                    asm!(e, "sub {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, fb.v(), arr);
                }
                (Op::VMul(..), IrType::V128(V128Lane::I64x2)) => {
                    // 2x i64 lane multiply via GP registers
                    e.umov_gp(true, 8, S0, fa);
                    e.umov_gp(true, 8, S1, fb);
                    e.mul(true, S0, S0, S1);
                    let work = if fd == fa || fd == fb { FS0 } else { fd };
                    e.ins_gp(8, work, S0);
                    e.umov_gp(true, 24, S0, fa);
                    e.umov_gp(true, 24, S1, fb);
                    e.mul(true, S0, S0, S1);
                    e.ins_gp(24, work, S0);
                    if work != fd {
                        e.mov_v128(fd, work);
                    }
                }
                // MUL Vd.<T>, Vn.<T>, Vm.<T> (`0x4E20_9C00 | (sz << 22)` for 16b/8h/4s)
                (Op::VMul(..), _) => {
                    e.emit(
                        0x4E20_9C00 | (sz_bits << 22) | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc(),
                    );
                    let arr = ["16b", "8h", "4s", "2d"][sz_bits as usize];
                    asm!(e, "mul {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, fb.v(), arr);
                }
                // UQADD Vd.<T>, Vn.<T>, Vm.<T> (`0x6E20_0C00 | (sz << 22)`)
                (Op::VUAddSat(..), _) => {
                    e.emit(
                        0x6E20_0C00 | (sz_bits << 22) | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc(),
                    );
                    let arr = ["16b", "8h", "4s", "2d"][sz_bits as usize];
                    asm!(e, "uqadd {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, fb.v(), arr);
                }
                // SQADD Vd.<T>, Vn.<T>, Vm.<T> (`0x4E20_0C00 | (sz << 22)`)
                (Op::VSAddSat(..), _) => {
                    e.emit(
                        0x4E20_0C00 | (sz_bits << 22) | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc(),
                    );
                    let arr = ["16b", "8h", "4s", "2d"][sz_bits as usize];
                    asm!(e, "sqadd {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, fb.v(), arr);
                }
                // UQSUB Vd.<T>, Vn.<T>, Vm.<T> (`0x6E20_2C00 | (sz << 22)`)
                (Op::VUSubSat(..), _) => {
                    e.emit(
                        0x6E20_2C00 | (sz_bits << 22) | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc(),
                    );
                    let arr = ["16b", "8h", "4s", "2d"][sz_bits as usize];
                    asm!(e, "uqsub {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, fb.v(), arr);
                }
                // SQSUB Vd.<T>, Vn.<T>, Vm.<T> (`0x4E20_2C00 | (sz << 22)`)
                (Op::VSSubSat(..), _) => {
                    e.emit(
                        0x4E20_2C00 | (sz_bits << 22) | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc(),
                    );
                    let arr = ["16b", "8h", "4s", "2d"][sz_bits as usize];
                    asm!(e, "sqsub {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, fb.v(), arr);
                }
                _ => e.brk(2),
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VNeg(a) => {
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            match inst.ty {
                IrType::V128(V128Lane::F32x4) => {
                    e.emit(0x6EA0_F800 | (fa.enc() << 5) | fd.enc());
                    asm!(e, "fneg {}.4s, {}.4s", fd.v(), fa.v());
                }
                IrType::V128(V128Lane::F64x2) => {
                    e.emit(0x6EE0_F800 | (fa.enc() << 5) | fd.enc());
                    asm!(e, "fneg {}.2d, {}.2d", fd.v(), fa.v());
                }
                IrType::V128(lane) => {
                    let sz: u32 = match lane {
                        V128Lane::I8x16 => 0,
                        V128Lane::I16x8 => 1,
                        V128Lane::I32x4 => 2,
                        _ => 3,
                    };
                    e.emit(0x6E20_B800 | (sz << 22) | (fa.enc() << 5) | fd.enc());
                    let arr = ["16b", "8h", "4s", "2d"][sz as usize];
                    asm!(e, "neg {}.{}, {}.{}", fd.v(), arr, fa.v(), arr);
                }
                _ => {}
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VAnd(a, b) | Op::VOr(a, b) | Op::VXor(a, b) => {
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let fb = load_v128_reg(loc_of(b), FS1, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            match inst.op {
                Op::VAnd(..) => e.and_16b(fd, fa, fb),
                Op::VOr(..) => e.orr_16b(fd, fa, fb),
                Op::VXor(..) => e.eor_16b(fd, fa, fb),
                _ => unreachable!(),
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VNot(a) => {
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            Arm64Enc::new(buf).not_16b(fd, fa);
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VShlImm(a, imm) | Op::VLShrImm(a, imm) | Op::VAShrImm(a, imm) => {
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            if let IrType::V128(lane) = inst.ty {
                let sz: u32 = match lane {
                    V128Lane::I8x16 => 0,
                    V128Lane::I16x8 => 1,
                    V128Lane::I32x4 => 2,
                    V128Lane::I64x2 => 3,
                    _ => 2,
                };
                let arr = ["16b", "8h", "4s", "2d"][sz as usize];
                let bits = 8u32 << sz;
                let n = u32::from(imm);
                if n == 0 {
                    e.mov_v128(fd, fa);
                } else if n < bits {
                    // NEON encodes element width and shift together in immh:immb.
                    let (op, name, amount) = match inst.op {
                        Op::VShlImm(..) => (0x4F00_5400, "shl", bits + n),
                        Op::VLShrImm(..) => (0x6F00_0400, "ushr", 2 * bits - n),
                        _ => (0x4F00_0400, "sshr", 2 * bits - n),
                    };
                    e.emit(op | (amount << 16) | (fa.enc() << 5) | fd.enc());
                    asm!(e, "{} {}.{}, {}.{}, #{}", name, fd.v(), arr, fa.v(), arr, n);
                } else {
                    // Preserve the register-shift behavior for out-of-range counts.
                    let count = if matches!(inst.op, Op::VShlImm(..)) { imm } else { imm.wrapping_neg() };
                    e.mov_imm64(S0, count as u64);
                    e.dup_vec_gp(1 << sz, FS1, S0);
                    let signed = matches!(inst.op, Op::VAShrImm(..));
                    let op = if signed { 0x4E20_4400 } else { 0x6E20_4400 };
                    e.emit(op | (sz << 22) | (FS1.enc() << 16) | (fa.enc() << 5) | fd.enc());
                    asm!(e, "{} {}.{}, {}.{}, {}.{}", if signed { "sshl" } else { "ushl" }, fd.v(), arr, fa.v(), arr, FS1.v(), arr);
                }
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VShl(a, b) | Op::VLShr(a, b) | Op::VAShr(a, b) => {
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let fb = load_v128_reg(loc_of(b), FS1, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            if let IrType::V128(lane) = inst.ty {
                let sz: u32 = match lane {
                    V128Lane::I8x16 => 0,
                    V128Lane::I16x8 => 1,
                    V128Lane::I32x4 => 2,
                    V128Lane::I64x2 => 3,
                    _ => 2,
                };
                let arr = ["16b", "8h", "4s", "2d"][sz as usize];
                match inst.op {
                    Op::VShl(..) => {
                        e.emit(0x6E20_4400 | (sz << 22) | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc());
                        asm!(e, "ushl {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, fb.v(), arr);
                    }
                    Op::VLShr(..) => {
                        e.emit(0x6E20_B800 | (sz << 22) | (fb.enc() << 5) | FS1.enc());
                        asm!(e, "neg {}.{}, {}.{}", FS1.v(), arr, fb.v(), arr);
                        e.emit(0x6E20_4400 | (sz << 22) | (FS1.enc() << 16) | (fa.enc() << 5) | fd.enc());
                        asm!(e, "ushl {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, FS1.v(), arr);
                    }
                    Op::VAShr(..) => {
                        e.emit(0x6E20_B800 | (sz << 22) | (fb.enc() << 5) | FS1.enc());
                        asm!(e, "neg {}.{}, {}.{}", FS1.v(), arr, fb.v(), arr);
                        e.emit(0x4E20_4400 | (sz << 22) | (FS1.enc() << 16) | (fa.enc() << 5) | fd.enc());
                        asm!(e, "sshl {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, FS1.v(), arr);
                    }
                    _ => unreachable!(),
                }
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VFma(a, b, c) => {
            let la = loc_of(a);
            let lb = loc_of(b);
            let lc = loc_of(c);
            let fd = dst_fp_reg(dst_loc, FS0);
            let is_f64 = matches!(inst.ty, IrType::V128(V128Lane::F64x2));
            let fmla_base = if is_f64 { 0x4E60_CC00u32 } else { 0x4E20_CC00u32 };
            let arr = if is_f64 { "2d" } else { "4s" };
            let can_use_fd = !matches!(dst_loc, Loc::Spill(_))
                && la != dst_loc
                && lb != dst_loc;
            if can_use_fd {
                let fc = load_v128_reg(lc, fd, frame, buf);
                if fc != fd {
                    Arm64Enc::new(buf).mov_v128(fd, fc);
                }
                let fa = load_v128_reg(la, FS0, frame, buf);
                let fb = load_v128_reg(lb, FS1, frame, buf);
                let mut e = Arm64Enc::new(buf);
                e.emit(fmla_base | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc());
                asm!(e, "fmla {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, fb.v(), arr);
            } else if matches!(la, Loc::Reg(_)) && matches!(lb, Loc::Reg(_)) {
                let fa = load_v128_reg(la, FS0, frame, buf);
                let fb = load_v128_reg(lb, FS1, frame, buf);
                let fc = load_v128_reg(lc, FS0, frame, buf);
                let mut e = Arm64Enc::new(buf);
                if fc != FS0 {
                    e.mov_v128(FS0, fc);
                }
                e.emit(fmla_base | (fb.enc() << 16) | (fa.enc() << 5) | FS0.enc());
                asm!(e, "fmla {}.{}, {}.{}, {}.{}", FS0.v(), arr, fa.v(), arr, fb.v(), arr);
                if fd != FS0 {
                    e.mov_v128(fd, FS0);
                }
            } else {
                // Spill-safe fallback when operands alias dst and are spilled: fmul + fadd
                let fa = load_v128_reg(la, FS0, frame, buf);
                let fb = load_v128_reg(lb, FS1, frame, buf);
                {
                    let mut e = Arm64Enc::new(buf);
                    if is_f64 {
                        e.emit(0x6E60_DC00 | (fb.enc() << 16) | (fa.enc() << 5) | FS0.enc());
                        asm!(e, "fmul {}.2d, {}.2d, {}.2d", FS0.v(), fa.v(), fb.v());
                    } else {
                        e.fmul_4s(FS0, fa, fb);
                    }
                }
                let fc = load_v128_reg(lc, FS1, frame, buf);
                let mut e = Arm64Enc::new(buf);
                if is_f64 {
                    e.emit(0x4E60_D400 | (fc.enc() << 16) | (FS0.enc() << 5) | fd.enc());
                    asm!(e, "fadd {}.2d, {}.2d, {}.2d", fd.v(), FS0.v(), fc.v());
                } else {
                    e.fadd_4s(fd, FS0, fc);
                }
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VSqrt(a) => {
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            match inst.ty {
                IrType::V128(V128Lane::F32x4) => {
                    e.emit(0x6EA1_F800 | (fa.enc() << 5) | fd.enc());
                    asm!(e, "fsqrt {}.4s, {}.4s", fd.v(), fa.v());
                }
                IrType::V128(V128Lane::F64x2) => {
                    e.emit(0x6EE1_F800 | (fa.enc() << 5) | fd.enc());
                    asm!(e, "fsqrt {}.2d, {}.2d", fd.v(), fa.v());
                }
                _ => {}
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VAbs(a) => {
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            match inst.ty {
                IrType::V128(V128Lane::F32x4) => {
                    e.emit(0x4EA0_F800 | (fa.enc() << 5) | fd.enc());
                    asm!(e, "fabs {}.4s, {}.4s", fd.v(), fa.v());
                }
                IrType::V128(V128Lane::F64x2) => {
                    e.emit(0x4EE0_F800 | (fa.enc() << 5) | fd.enc());
                    asm!(e, "fabs {}.2d, {}.2d", fd.v(), fa.v());
                }
                IrType::V128(lane) => {
                    let sz: u32 = match lane {
                        V128Lane::I8x16 => 0,
                        V128Lane::I16x8 => 1,
                        V128Lane::I32x4 => 2,
                        V128Lane::I64x2 => 3,
                        _ => 2,
                    };
                    let arr = ["16b", "8h", "4s", "2d"][sz as usize];
                    e.emit(0x4E20_B800 | (sz << 22) | (fa.enc() << 5) | fd.enc());
                    asm!(e, "abs {}.{}, {}.{}", fd.v(), arr, fa.v(), arr);
                }
                _ => {}
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VMin(a, b, unsigned) | Op::VMax(a, b, unsigned) => {
            let is_min = matches!(inst.op, Op::VMin(..));
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let fb = load_v128_reg(loc_of(b), FS1, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            match inst.ty {
                IrType::V128(V128Lane::F32x4) => {
                    let op = if is_min { 0x4EA0_C400 } else { 0x4E20_C400 };
                    e.emit(op | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc());
                    asm!(e, "{} {}.4s, {}.4s, {}.4s", if is_min { "fminnm" } else { "fmaxnm" }, fd.v(), fa.v(), fb.v());
                }
                IrType::V128(V128Lane::F64x2) => {
                    let op = if is_min { 0x4EE0_C400 } else { 0x4E60_C400 };
                    e.emit(op | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc());
                    asm!(e, "{} {}.2d, {}.2d, {}.2d", if is_min { "fminnm" } else { "fmaxnm" }, fd.v(), fa.v(), fb.v());
                }
                IrType::V128(V128Lane::I64x2) => {
                    // cmgt/cmhi + bsl (pick a mask register distinct from both `fa` and `fb`).
                    let mask_opt = if fd != fa && fd != fb {
                        Some(fd)
                    } else if fa != FS0 {
                        Some(FS0)
                    } else if fb != FS1 {
                        Some(FS1)
                    } else {
                        None
                    };
                    if let Some(mask_reg) = mask_opt {
                        let cmp_op = if unsigned { 0x6EE0_3400 } else { 0x4EE0_3400 };
                        let (lhs, rhs) = if is_min { (fb, fa) } else { (fa, fb) };
                        e.emit(cmp_op | (rhs.enc() << 16) | (lhs.enc() << 5) | mask_reg.enc());
                        asm!(e, "{} {}.2d, {}.2d, {}.2d", if unsigned { "cmhi" } else { "cmgt" }, mask_reg.v(), lhs.v(), rhs.v());
                        e.bsl_16b(mask_reg, fa, fb);
                        if mask_reg != fd {
                            e.mov_v128(fd, mask_reg);
                        }
                    } else {
                        // Both `a` (FS0) and `b` (FS1) occupy scratch V-regs and `fd == FS0`.
                        let cond = match (is_min, unsigned) {
                            (true, false) => Cond::Lt,
                            (true, true) => Cond::Lo,
                            (false, false) => Cond::Gt,
                            (false, true) => Cond::Hi,
                        };
                        for imm5 in [8u32, 24u32] {
                            e.umov_gp(true, imm5, S0, fa);
                            e.umov_gp(true, imm5, S1, fb);
                            e.cmp(true, S0, S1);
                            e.csel(true, S0, S0, S1, cond);
                            e.ins_gp(imm5, fd, S0);
                        }
                    }
                }
                IrType::V128(lane) => {
                    let sz: u32 = match lane {
                        V128Lane::I8x16 => 0,
                        V128Lane::I16x8 => 1,
                        _ => 2,
                    };
                    let (base, mn) = match (is_min, unsigned) {
                        (true, false) => (0x4E20_6C00, "smin"),
                        (true, true) => (0x6E20_6C00, "umin"),
                        (false, false) => (0x4E20_6400, "smax"),
                        (false, true) => (0x6E20_6400, "umax"),
                    };
                    e.emit(base | (sz << 22) | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc());
                    let arr = ["16b", "8h", "4s"][sz as usize];
                    asm!(e, "{mn} {}.{}, {}.{}, {}.{}", fd.v(), arr, fa.v(), arr, fb.v(), arr);
                }
                _ => {}
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VStep(base) => {
            let rb = load_gp_reg(loc_of(base), S0, func.val_ty(base).is_64(), frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            match inst.ty {
                IrType::V128(V128Lane::I64x2) => {
                    e.ins_gp(8, fd, rb);
                    e.add_imm(true, S1, rb, 1, false);
                    e.ins_gp(24, fd, S1);
                }
                IrType::V128(V128Lane::I16x8) => {
                    for k in 0..8u32 {
                        if k == 0 {
                            e.ins_gp(2, fd, rb);
                        } else {
                            e.add_imm(false, S1, rb, k as u16, false);
                            e.ins_gp((k << 2) | 2, fd, S1);
                        }
                    }
                }
                IrType::V128(V128Lane::I8x16) => {
                    for k in 0..16u32 {
                        if k == 0 {
                            e.ins_gp(1, fd, rb);
                        } else {
                            e.add_imm(false, S1, rb, k as u16, false);
                            e.ins_gp((k << 1) | 1, fd, S1);
                        }
                    }
                }
                _ => {
                    for k in 0..4u32 {
                        if k == 0 {
                            e.ins_gp(4, fd, rb);
                        } else {
                            e.add_imm(false, S1, rb, k as u16, false);
                            e.ins_gp((k << 3) | 4, fd, S1);
                        }
                    }
                }
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VLoadExtend {
            ptr,
            offset,
            src_bytes,
            signed,
        } => {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            let IrType::V128(lane) = inst.ty else {
                return;
            };
            let n = lane.lanes();
            let sb = src_bytes as usize;
            let imm5_step: u32 = match lane {
                V128Lane::I64x2 => 8,
                V128Lane::I32x4 => 4,
                V128Lane::I16x8 => 2,
                _ => 1,
            };
            let imm5_shift: u32 = match lane {
                V128Lane::I64x2 => 4,
                V128Lane::I32x4 => 3,
                V128Lane::I16x8 => 2,
                _ => 1,
            };
            for k in 0..n {
                let off = offset + (k * sb) as i32;
                let base_r = if off != 0 {
                    e.mov_imm64(S1, off as i64 as u64);
                    e.add(true, S1, rp, S1);
                    S1
                } else {
                    rp
                };
                match (sb, signed) {
                    (1, false) => e.ldr_uoff(0, S1, base_r, 0),
                    (1, true) => {
                        e.ldr_uoff(0, S1, base_r, 0);
                        e.sxtb(true, S1, S1);
                    }
                    (2, false) => e.ldr_uoff(1, S1, base_r, 0),
                    (2, true) => {
                        e.ldr_uoff(1, S1, base_r, 0);
                        e.sxth(true, S1, S1);
                    }
                    (4, false) => e.ldr_uoff(2, S1, base_r, 0),
                    (4, true) => {
                        e.ldr_uoff(2, S1, base_r, 0);
                        e.sxtw(S1, S1);
                    }
                    _ => {}
                }
                e.ins_gp(((k as u32) << imm5_shift) | imm5_step, fd, S1);
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VTruncStore {
            ptr,
            offset,
            val,
            dst_bytes,
        } => {
            let rp = load_gp_reg(loc_of(ptr), S0, true, frame, buf);
            let fv = load_v128_reg(loc_of(val), FS0, frame, buf);
            let mut e = Arm64Enc::new(buf);
            let IrType::V128(lane) = func.val_ty(val) else {
                return;
            };
            let n = lane.lanes();
            let db = dst_bytes as usize;
            let is_q = matches!(lane, V128Lane::I64x2 | V128Lane::F64x2);
            let imm5_step: u32 = match lane {
                V128Lane::I64x2 | V128Lane::F64x2 => 8,
                V128Lane::I32x4 | V128Lane::F32x4 => 4,
                V128Lane::I16x8 => 2,
                V128Lane::I8x16 => 1,
            };
            let imm5_shift: u32 = match lane {
                V128Lane::I64x2 | V128Lane::F64x2 => 4,
                V128Lane::I32x4 | V128Lane::F32x4 => 3,
                V128Lane::I16x8 => 2,
                V128Lane::I8x16 => 1,
            };
            let sz_log2: u8 = match db {
                1 => 0,
                2 => 1,
                _ => 2,
            };
            let (base, base_off) = if offset >= 0
                && (offset as u32) % (db as u32) == 0
                && (((offset as u32).saturating_add(((n - 1) * db) as u32)) >> sz_log2) < 4096
            {
                (rp, offset as u32)
            } else {
                if offset > 0 && offset < 4096 {
                    e.add_imm(true, S0, rp, offset as u16, false);
                } else if offset < 0 && offset > -4096 {
                    e.sub_imm(true, S0, rp, (-offset) as u16, false);
                } else {
                    e.mov_imm64(S1, offset as i64 as u64);
                    e.add(true, S0, rp, S1);
                }
                (S0, 0u32)
            };
            for k in 0..n {
                e.umov_gp(is_q, ((k as u32) << imm5_shift) | imm5_step, S1, fv);
                e.str_uoff(sz_log2, S1, base, base_off + (k * db) as u32);
            }
        }
        Op::VCast { val, signed } => {
            let fa = load_v128_reg(loc_of(val), FS0, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            match (func.val_ty(val), inst.ty) {
                (IrType::V128(V128Lane::I32x4), IrType::V128(V128Lane::F32x4)) => {
                    let op = if signed { 0x4E21_D800 } else { 0x6E21_D800 };
                    e.emit(op | (fa.enc() << 5) | fd.enc());
                    asm!(e, "{} {}.4s, {}.4s", if signed { "scvtf" } else { "ucvtf" }, fd.v(), fa.v());
                }
                (IrType::V128(V128Lane::F32x4), IrType::V128(V128Lane::I32x4)) => {
                    let op = if signed { 0x4EA1_B800 } else { 0x6EA1_B800 };
                    e.emit(op | (fa.enc() << 5) | fd.enc());
                    asm!(e, "{} {}.4s, {}.4s", if signed { "fcvtzs" } else { "fcvtzu" }, fd.v(), fa.v());
                }
                (IrType::V128(V128Lane::I64x2), IrType::V128(V128Lane::F64x2)) => {
                    let op = if signed { 0x4E61_D800 } else { 0x6E61_D800 };
                    e.emit(op | (fa.enc() << 5) | fd.enc());
                    asm!(e, "{} {}.2d, {}.2d", if signed { "scvtf" } else { "ucvtf" }, fd.v(), fa.v());
                }
                (IrType::V128(V128Lane::F64x2), IrType::V128(V128Lane::I64x2)) => {
                    let op = if signed { 0x4EE1_B800 } else { 0x6EE1_B800 };
                    e.emit(op | (fa.enc() << 5) | fd.enc());
                    asm!(e, "{} {}.2d, {}.2d", if signed { "fcvtzs" } else { "fcvtzu" }, fd.v(), fa.v());
                }
                _ => {
                    if fd != fa {
                        e.mov_v128(fd, fa);
                    }
                }
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::VCmp(cc, a, b) => {
            let fa = load_v128_reg(loc_of(a), FS0, frame, buf);
            let fb = load_v128_reg(loc_of(b), FS1, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            match func.val_ty(a) {
                IrType::V128(V128Lane::F32x4) | IrType::V128(V128Lane::F64x2) => {
                    let sz: u32 = if matches!(func.val_ty(a), IrType::V128(V128Lane::F64x2)) {
                        1
                    } else {
                        0
                    };
                    let arr = if sz == 1 { "2d" } else { "4s" };
                    let fcmeq = |e: &mut Arm64Enc, d: Fpr, n: Fpr, m: Fpr| {
                        e.emit(0x4E20_E400 | (sz << 22) | (m.enc() << 16) | (n.enc() << 5) | d.enc());
                        asm!(e, "fcmeq {}.{}, {}.{}, {}.{}", d.v(), arr, n.v(), arr, m.v(), arr);
                    };
                    let fcmgt = |e: &mut Arm64Enc, d: Fpr, n: Fpr, m: Fpr| {
                        e.emit(0x6EA0_E400 | (sz << 22) | (m.enc() << 16) | (n.enc() << 5) | d.enc());
                        asm!(e, "fcmgt {}.{}, {}.{}, {}.{}", d.v(), arr, n.v(), arr, m.v(), arr);
                    };
                    let fcmge = |e: &mut Arm64Enc, d: Fpr, n: Fpr, m: Fpr| {
                        e.emit(0x6E20_E400 | (sz << 22) | (m.enc() << 16) | (n.enc() << 5) | d.enc());
                        asm!(e, "fcmge {}.{}, {}.{}, {}.{}", d.v(), arr, n.v(), arr, m.v(), arr);
                    };
                    match cc {
                        ICmpCond::Eq => fcmeq(&mut e, fd, fa, fb),
                        ICmpCond::Ne => {
                            fcmeq(&mut e, fd, fa, fb);
                            e.not_16b(fd, fd);
                        }
                        ICmpCond::Sgt | ICmpCond::Ugt => fcmgt(&mut e, fd, fa, fb),
                        ICmpCond::Sge | ICmpCond::Uge => fcmge(&mut e, fd, fa, fb),
                        ICmpCond::Slt | ICmpCond::Ult => fcmgt(&mut e, fd, fb, fa),
                        ICmpCond::Sle | ICmpCond::Ule => fcmge(&mut e, fd, fb, fa),
                    }
                }
                IrType::V128(lane) => {
                    let sz: u32 = match lane {
                        V128Lane::I8x16 => 0,
                        V128Lane::I16x8 => 1,
                        V128Lane::I32x4 => 2,
                        _ => 3,
                    };
                    let arr = ["16b", "8h", "4s", "2d"][sz as usize];
                    let cmeq = |e: &mut Arm64Enc, d: Fpr, n: Fpr, m: Fpr| {
                        e.emit(0x6E20_8C00 | (sz << 22) | (m.enc() << 16) | (n.enc() << 5) | d.enc());
                        asm!(e, "cmeq {}.{}, {}.{}, {}.{}", d.v(), arr, n.v(), arr, m.v(), arr);
                    };
                    let cmgt = |e: &mut Arm64Enc, d: Fpr, n: Fpr, m: Fpr| {
                        e.emit(0x4E20_3400 | (sz << 22) | (m.enc() << 16) | (n.enc() << 5) | d.enc());
                        asm!(e, "cmgt {}.{}, {}.{}, {}.{}", d.v(), arr, n.v(), arr, m.v(), arr);
                    };
                    let cmge = |e: &mut Arm64Enc, d: Fpr, n: Fpr, m: Fpr| {
                        e.emit(0x4E20_3C00 | (sz << 22) | (m.enc() << 16) | (n.enc() << 5) | d.enc());
                        asm!(e, "cmge {}.{}, {}.{}, {}.{}", d.v(), arr, n.v(), arr, m.v(), arr);
                    };
                    let cmhi = |e: &mut Arm64Enc, d: Fpr, n: Fpr, m: Fpr| {
                        e.emit(0x6E20_3400 | (sz << 22) | (m.enc() << 16) | (n.enc() << 5) | d.enc());
                        asm!(e, "cmhi {}.{}, {}.{}, {}.{}", d.v(), arr, n.v(), arr, m.v(), arr);
                    };
                    let cmhs = |e: &mut Arm64Enc, d: Fpr, n: Fpr, m: Fpr| {
                        e.emit(0x6E20_3C00 | (sz << 22) | (m.enc() << 16) | (n.enc() << 5) | d.enc());
                        asm!(e, "cmhs {}.{}, {}.{}, {}.{}", d.v(), arr, n.v(), arr, m.v(), arr);
                    };
                    match cc {
                        ICmpCond::Eq => cmeq(&mut e, fd, fa, fb),
                        ICmpCond::Ne => {
                            cmeq(&mut e, fd, fa, fb);
                            e.not_16b(fd, fd);
                        }
                        ICmpCond::Sgt => cmgt(&mut e, fd, fa, fb),
                        ICmpCond::Sge => cmge(&mut e, fd, fa, fb),
                        ICmpCond::Slt => cmgt(&mut e, fd, fb, fa),
                        ICmpCond::Sle => cmge(&mut e, fd, fb, fa),
                        ICmpCond::Ugt => cmhi(&mut e, fd, fa, fb),
                        ICmpCond::Uge => cmhs(&mut e, fd, fa, fb),
                        ICmpCond::Ult => cmhi(&mut e, fd, fb, fa),
                        ICmpCond::Ule => cmhs(&mut e, fd, fb, fa),
                    }
                }
                _ => {}
            }
            store_if_spilled_v128(dst_loc, fd, frame, buf);
        }
        Op::Select { cond, a, b } => {
            let is_64 = matches!(inst.ty, IrType::I64 | IrType::Ptr);
            let ci = cond.0 as usize;
            let csel_cond = if let Some(cc) = select_flags[ci] {
                cc
            } else if cfg.addr_folding
                && def_block[ci] == cur_bi
                && fused_skip[def_inst[ci] as usize]
            {
                if let Op::ICmp(cc, a, b) = func.insts[def_inst[ci] as usize].op {
                    emit_arm64_cmp_operands(
                        func,
                        locs,
                        frame,
                        cfg,
                        cc,
                        a,
                        b,
                        const_ints,
                        buf,
                    );
                    icmp_to_arm64(cc)
                } else {
                    let rc = load_gp_reg(loc_of(cond), S0, false, frame, buf);
                    Arm64Enc::new(buf).cmp_imm(false, rc, 0);
                    Cond::Ne
                }
            } else {
                let rc = load_gp_reg(loc_of(cond), S0, false, frame, buf);
                Arm64Enc::new(buf).cmp_imm(false, rc, 0);
                Cond::Ne
            };
            let ra = load_gp_reg(loc_of(a), S0, is_64, frame, buf);
            let rb = load_gp_reg(loc_of(b), S1, is_64, frame, buf);
            let rd = dst_gp_reg(dst_loc, S0);
            Arm64Enc::new(buf).csel(is_64, rd, ra, rb, csel_cond);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::VSelect { mask, a, b } => {
            // dst = (mask & a) | (~mask & b), safe even when all operands and dst are spilled.
            let lm = loc_of(mask);
            let la = loc_of(a);
            let lb = loc_of(b);
            let fd = dst_fp_reg(dst_loc, FS0);
            if matches!(lm, Loc::Remat(ri) if matches!(frame.remats[ri as usize], RematOp::VZero)) {
                emit_arm64_move(dst_loc, lb, inst.ty, frame, cfg, buf);
                return;
            }
            if matches!(lb, Loc::Remat(ri) if matches!(frame.remats[ri as usize], RematOp::VZero)) {
                let fm = load_v128_reg(lm, FS0, frame, buf);
                let fa = load_v128_reg(la, FS1, frame, buf);
                Arm64Enc::new(buf).and_16b(fd, fm, fa);
                store_if_spilled_v128(dst_loc, fd, frame, buf);
                return;
            }
            if matches!(la, Loc::Remat(ri) if matches!(frame.remats[ri as usize], RematOp::VZero)) {
                let fm = load_v128_reg(lm, FS0, frame, buf);
                let fb = load_v128_reg(lb, FS1, frame, buf);
                Arm64Enc::new(buf).bic_16b(fd, fb, fm);
                store_if_spilled_v128(dst_loc, fd, frame, buf);
                return;
            }
            if let (Loc::Reg(rm), Loc::Reg(ra), Loc::Reg(rb), Loc::Reg(rd)) = (lm, la, lb, dst_loc) {
                let mut e = Arm64Enc::new(buf);
                if rd == rm {
                    e.bsl_16b(fd, Fpr(ra.0), Fpr(rb.0));
                } else if rd == rb {
                    // `bit vd.16b, va.16b, vm.16b`: vd = (vm & va) | (~vm & vd)
                    e.emit(0x6EA0_1C00 | ((rm.0 as u32) << 16) | ((ra.0 as u32) << 5) | (rd.0 as u32));
                    asm!(e, "bit v{}.16b, v{}.16b, v{}.16b", rd.0, ra.0, rm.0);
                } else if rd == ra {
                    // `bif vd.16b, vb.16b, vm.16b`: vd = (~vm & vb) | (vm & vd)
                    e.emit(0x6EE0_1C00 | ((rm.0 as u32) << 16) | ((rb.0 as u32) << 5) | (rd.0 as u32));
                    asm!(e, "bif v{}.16b, v{}.16b, v{}.16b", rd.0, rb.0, rm.0);
                } else {
                    e.mov_v128(fd, Fpr(rm.0));
                    e.bsl_16b(fd, Fpr(ra.0), Fpr(rb.0));
                }
                return;
            }
            let fm = load_v128_reg(lm, FS0, frame, buf);
            let fa = load_v128_reg(la, FS1, frame, buf);
            Arm64Enc::new(buf).and_16b(FS0, fm, fa);
            match (lm, lb) {
                (Loc::Reg(rm), _) => {
                    let fb2 = load_v128_reg(lb, FS1, frame, buf);
                    let mut e = Arm64Enc::new(buf);
                    e.bic_16b(FS1, fb2, Fpr(rm.0));
                    e.orr_16b(fd, FS0, FS1);
                    store_if_spilled_v128(dst_loc, fd, frame, buf);
                }
                (_, Loc::Reg(rb)) => {
                    let fm2 = load_v128_reg(lm, FS1, frame, buf);
                    let mut e = Arm64Enc::new(buf);
                    e.bic_16b(FS1, Fpr(rb.0), fm2);
                    e.orr_16b(fd, FS0, FS1);
                    store_if_spilled_v128(dst_loc, fd, frame, buf);
                }
                _ => {
                    if let Loc::Reg(_) = dst_loc {
                        Arm64Enc::new(buf).mov_v128(fd, FS0);
                        let m2 = load_v128_reg(lm, FS0, frame, buf);
                        let b2 = load_v128_reg(lb, FS1, frame, buf);
                        let mut e = Arm64Enc::new(buf);
                        e.bic_16b(FS1, b2, m2);
                        e.orr_16b(fd, fd, FS1);
                    } else {
                        // Both `lm` and `lb` are spilled and `dst_loc` is spilled (may alias `lm` or `lb`).
                        let mut e = Arm64Enc::new(buf);
                        e.emit(0x3C9F_0FE0u32 | FS0.enc());
                        asm!(e, "str {}, [sp, #-16]!", FS0.q());
                        if let Loc::Spill(slot) = lm {
                            emit_arm64_ldr_q_sp(&mut e, FS0, arm64_spill_off(frame, slot) + 16, S1);
                        }
                        if let Loc::Spill(slot) = lb {
                            emit_arm64_ldr_q_sp(&mut e, FS1, arm64_spill_off(frame, slot) + 16, S1);
                        }
                        e.bic_16b(FS1, FS1, FS0);
                        e.emit(0x3CC1_07E0u32 | FS0.enc());
                        asm!(e, "ldr {}, [sp], #16", FS0.q());
                        e.orr_16b(FS0, FS0, FS1);
                        store_if_spilled_v128(dst_loc, FS0, frame, buf);
                    }
                }
            }
        }
        Op::VReduce { op, val, unsigned } => {
            let fa = load_v128_reg(loc_of(val), FS0, frame, buf);
            let mut e = Arm64Enc::new(buf);
            // Helper: combine FS0 = combine(FS0, FS1) for given lane type
            let emit_combine = |e: &mut Arm64Enc, lane: V128Lane, dst: Fpr, lhs: Fpr, rhs: Fpr| {
                match (lane, op) {
                    (V128Lane::F32x4, VReduceOp::Sum) => e.fadd_4s(dst, lhs, rhs),
                    (V128Lane::F32x4, VReduceOp::Prod) => e.fmul_4s(dst, lhs, rhs),
                    (V128Lane::F32x4, VReduceOp::Min) => {
                        e.emit(0x4EA0_C400 | (rhs.enc() << 16) | (lhs.enc() << 5) | dst.enc());
                        asm!(e, "fminnm {}.4s, {}.4s, {}.4s", dst.v(), lhs.v(), rhs.v());
                    }
                    (V128Lane::F32x4, VReduceOp::Max) => {
                        e.emit(0x4E20_C400 | (rhs.enc() << 16) | (lhs.enc() << 5) | dst.enc());
                        asm!(e, "fmaxnm {}.4s, {}.4s, {}.4s", dst.v(), lhs.v(), rhs.v());
                    }
                    (V128Lane::F64x2, VReduceOp::Sum) => e.fadd_2d(dst, lhs, rhs),
                    (V128Lane::F64x2, VReduceOp::Prod) => e.fmul_2d(dst, lhs, rhs),
                    (V128Lane::F64x2, VReduceOp::Min) => {
                        e.emit(0x4EE0_C400 | (rhs.enc() << 16) | (lhs.enc() << 5) | dst.enc());
                        asm!(e, "fminnm {}.2d, {}.2d, {}.2d", dst.v(), lhs.v(), rhs.v());
                    }
                    (V128Lane::F64x2, VReduceOp::Max) => {
                        e.emit(0x4E60_C400 | (rhs.enc() << 16) | (lhs.enc() << 5) | dst.enc());
                        asm!(e, "fmaxnm {}.2d, {}.2d, {}.2d", dst.v(), lhs.v(), rhs.v());
                    }
                    (_, VReduceOp::BitOr) => e.orr_16b(dst, lhs, rhs),
                    (_, VReduceOp::BitAnd) => e.and_16b(dst, lhs, rhs),
                    (V128Lane::I64x2, VReduceOp::Sum) => {
                        e.emit(0x4EE0_8400 | (rhs.enc() << 16) | (lhs.enc() << 5) | dst.enc());
                        asm!(e, "add {}.2d, {}.2d, {}.2d", dst.v(), lhs.v(), rhs.v());
                    }
                    (V128Lane::I64x2, VReduceOp::Prod) => {
                        e.umov_gp(true, 8, S0, lhs);
                        e.umov_gp(true, 8, S1, rhs);
                        e.mul(true, S0, S0, S1);
                        e.ins_gp(8, dst, S0);
                    }
                    (V128Lane::I64x2, VReduceOp::Min | VReduceOp::Max) => {
                        let (l, r) = if matches!(op, VReduceOp::Min) {
                            (rhs, lhs)
                        } else {
                            (lhs, rhs)
                        };
                        e.umov_gp(true, 8, S0, l);
                        e.umov_gp(true, 8, S1, r);
                        e.cmp(true, S0, S1);
                        let cc = if unsigned { Cond::Hi } else { Cond::Gt };
                        e.umov_gp(true, 8, S0, lhs);
                        e.umov_gp(true, 8, S1, rhs);
                        e.csel(true, S0, S0, S1, cc);
                        e.ins_gp(8, dst, S0);
                    }
                    (l, _) => {
                        let sz: u32 = match l {
                            V128Lane::I8x16 => 0,
                            V128Lane::I16x8 => 1,
                            _ => 2,
                        };
                        let arr = ["16b", "8h", "4s"][sz as usize];
                        match op {
                            VReduceOp::Sum => {
                                e.emit(
                                    0x4E20_8400 | (sz << 22) | (rhs.enc() << 16) | (lhs.enc() << 5) | dst.enc(),
                                );
                                asm!(e, "add {}.{}, {}.{}, {}.{}", dst.v(), arr, lhs.v(), arr, rhs.v(), arr);
                            }
                            VReduceOp::Prod => {
                                e.emit(
                                    0x4E20_9C00 | (sz << 22) | (rhs.enc() << 16) | (lhs.enc() << 5) | dst.enc(),
                                );
                                asm!(e, "mul {}.{}, {}.{}, {}.{}", dst.v(), arr, lhs.v(), arr, rhs.v(), arr);
                            }
                            VReduceOp::Min => {
                                let base = if unsigned { 0x6E20_6C00 } else { 0x4E20_6C00 };
                                e.emit(base | (sz << 22) | (rhs.enc() << 16) | (lhs.enc() << 5) | dst.enc());
                                asm!(e, "{} {}.{}, {}.{}, {}.{}", if unsigned { "umin" } else { "smin" }, dst.v(), arr, lhs.v(), arr, rhs.v(), arr);
                            }
                            VReduceOp::Max => {
                                let base = if unsigned { 0x6E20_6400 } else { 0x4E20_6400 };
                                e.emit(base | (sz << 22) | (rhs.enc() << 16) | (lhs.enc() << 5) | dst.enc());
                                asm!(e, "{} {}.{}, {}.{}, {}.{}", if unsigned { "umax" } else { "smax" }, dst.v(), arr, lhs.v(), arr, rhs.v(), arr);
                            }
                            _ => {}
                        }
                    }
                }
            };
            if let IrType::V128(lane) = func.val_ty(val) {
                if fa != FS0 {
                    e.mov_v128(FS0, fa);
                }
                // Deterministic pairwise tree reduction via EXT shifts:
                // For 4 lanes: combine(l0..l3, l1..l3) at step=4 gives [c(0,1), _, c(2,3), _],
                // then at step=8 gives [c(c(0,1), c(2,3)), ...].
                // Wait: shift by elem_bytes, 2*elem_bytes, 4*elem_bytes, ...!
                let mut shift = lane.elem_bytes() as u32;
                while shift < 16 {
                    e.ext_16b(FS1, FS0, FS0, shift);
                    emit_combine(&mut e, lane, FS0, FS0, FS1);
                    shift *= 2;
                }
                if inst.ty.is_float() {
                    let fd = dst_fp_reg(dst_loc, FS0);
                    if fd != FS0 {
                        e.fmov(inst.ty == IrType::F64, fd, FS0);
                    }
                    store_if_spilled_fp(dst_loc, fd, inst.ty == IrType::F64, frame, buf);
                } else {
                    let rd = dst_gp_reg(dst_loc, S0);
                    match lane {
                        V128Lane::I64x2 => e.umov_gp(true, 8, rd, FS0),
                        V128Lane::I32x4 => e.umov_gp(false, 4, rd, FS0),
                        V128Lane::I16x8 => e.umov_gp(false, 2, rd, FS0),
                        V128Lane::I8x16 => e.umov_gp(false, 1, rd, FS0),
                        _ => e.fmov_fp_to_gp(false, rd, FS0),
                    }
                    store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_arm64_cmp_operands(
    func: &IrFunc,
    locs: &[Loc],
    frame: &FramePlan,
    cfg: &OptConfig,
    cc: ICmpCond,
    a: ValueId,
    b: ValueId,
    const_ints: &[Option<i64>],
    buf: &mut CodeBuf,
) {
    let ty = func.val_ty(a);
    if matches!(ty, IrType::I8 | IrType::I16) {
        let is_signed = matches!(
            cc,
            ICmpCond::Slt | ICmpCond::Sle | ICmpCond::Sgt | ICmpCond::Sge
        );
        let ra_raw = load_gp_reg(locs[a.0 as usize], S0, false, frame, buf);
        {
            let mut e = Arm64Enc::new(buf);
            match (ty, is_signed) {
                (IrType::I8, true) => e.sxtb(false, S0, ra_raw),
                (IrType::I8, false) => e.and_low_mask(false, S0, ra_raw, 8),
                (IrType::I16, true) => e.sxth(false, S0, ra_raw),
                (IrType::I16, false) => e.and_low_mask(false, S0, ra_raw, 16),
                _ => unreachable!(),
            }
        }
        if cfg.addr_folding {
            if let Some(c) = const_ints[b.0 as usize] {
                let cn = match (ty, is_signed) {
                    (IrType::I8, true) => (c as i8) as i64,
                    (IrType::I8, false) => (c as u8) as i64,
                    (IrType::I16, true) => (c as i16) as i64,
                    (IrType::I16, false) => (c as u16) as i64,
                    _ => c,
                };
                if (0..4096).contains(&cn) {
                    Arm64Enc::new(buf).cmp_imm(false, S0, cn as u16);
                } else {
                    let mut e = Arm64Enc::new(buf);
                    e.mov_imm64(S1, cn as u64);
                    e.cmp(false, S0, S1);
                }
                return;
            }
        }
        let rb_raw = load_gp_reg(locs[b.0 as usize], S1, false, frame, buf);
        let mut e = Arm64Enc::new(buf);
        match (ty, is_signed) {
            (IrType::I8, true) => e.sxtb(false, S1, rb_raw),
            (IrType::I8, false) => e.and_low_mask(false, S1, rb_raw, 8),
            (IrType::I16, true) => e.sxth(false, S1, rb_raw),
            (IrType::I16, false) => e.and_low_mask(false, S1, rb_raw, 16),
            _ => unreachable!(),
        }
        e.cmp(false, S0, S1);
        return;
    }
    let is_64 = ty.is_64();
    let ra = load_gp_reg(locs[a.0 as usize], S0, is_64, frame, buf);
    if cfg.addr_folding {
        if let Some(c) = const_ints[b.0 as usize] {
            if (0..4096).contains(&c) {
                Arm64Enc::new(buf).cmp_imm(is_64, ra, c as u16);
                return;
            }
        }
    }
    let rb = load_gp_reg(locs[b.0 as usize], S1, is_64, frame, buf);
    Arm64Enc::new(buf).cmp(is_64, ra, rb);
}

#[allow(clippy::too_many_arguments)]
fn emit_arm64_call_args(
    func: &IrFunc,
    target: &TargetDesc,
    locs: &[Loc],
    frame: &FramePlan,
    cfg: &OptConfig,
    args: ArgRange,
    extra_callee: Option<(Loc, Gpr)>,
    call_conv: CallConv,
    tmp_copies: &mut Vec<(Loc, Loc, IrType)>,
    resolved: &mut Vec<CopyMove>,
    buf: &mut CodeBuf,
) {
    tmp_copies.clear();
    let mut gp_i = 0usize;
    let mut fp_i = 0usize;
    let mut stack_off = 0u32;
    let darwin_pack = target.target_os == TargetOs::MacOs
        && matches!(call_conv, CallConv::ExternC | CallConv::ExternCSretX8);
    for (arg_i, &a) in func.args[args.as_usize()].iter().enumerate() {
        let ty = func.val_ty(a);
        let src = locs[a.0 as usize];
        if arg_i == 0 && call_conv == CallConv::ExternCSretX8 {
            tmp_copies.push((Loc::Reg(PReg(Gpr::X8.0)), src, ty));
            continue;
        }
        let (align, slot_sz) = if matches!(ty, IrType::V128(_)) {
            (16u32, 16u32)
        } else if darwin_pack {
            let sz = ty.byte_size().max(1);
            (sz, sz)
        } else {
            (8u32, 8u32)
        };
        match TargetDesc::reg_class(ty) {
            Some(RegClass::Gp) => {
                if gp_i < target.gp_args.len() {
                    let r = Loc::Reg(PReg(target.gp_args[gp_i]));
                    gp_i += 1;
                    tmp_copies.push((r, src, ty));
                } else {
                    stack_off = (stack_off + align - 1) & !(align - 1);
                    let sz = if darwin_pack {
                        slot_sz.trailing_zeros() as u8
                    } else {
                        3u8
                    };
                    let rs = load_gp_reg(src, S0, sz == 3, frame, buf);
                    let mut e = Arm64Enc::new(buf);
                    if (stack_off >> sz) < 4096 {
                        e.str_uoff(sz, rs, Gpr::SP, stack_off);
                    } else {
                        let lo = emit_arm64_sp_page(&mut e, S1, stack_off);
                        e.str_uoff(sz, rs, S1, lo);
                    }
                    stack_off += slot_sz;
                }
            }
            Some(RegClass::Fp) => {
                if fp_i < target.fp_args.len() {
                    let r = Loc::Reg(PReg(target.fp_args[fp_i]));
                    fp_i += 1;
                    tmp_copies.push((r, src, ty));
                } else if matches!(ty, IrType::V128(_)) {
                    stack_off = (stack_off + 15) & !15;
                    let fs = load_v128_reg(src, FS0, frame, buf);
                    emit_arm64_str_q_sp(&mut Arm64Enc::new(buf), fs, stack_off, S1);
                    stack_off += 16;
                } else {
                    stack_off = (stack_off + align - 1) & !(align - 1);
                    let is_f64 = ty == IrType::F64;
                    let fs = load_fp_reg(src, FS0, is_f64, frame, buf);
                    emit_arm64_str_fp_sp(&mut Arm64Enc::new(buf), is_f64, fs, stack_off, S1);
                    stack_off += slot_sz;
                }
            }
            None => continue,
        }
    }
    if let Some((cloc, cgpr)) = extra_callee {
        tmp_copies.push((Loc::Reg(PReg(cgpr.0)), cloc, IrType::Ptr));
    }
    resolve_parallel_copies(tmp_copies, PReg(S0.0), PReg(FS0.0), resolved);
    for &mv in resolved.iter() {
        emit_arm64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_arm64_edge_copies(
    func: &IrFunc,
    locs: &[Loc],
    frame: &FramePlan,
    cfg: &OptConfig,
    target_bb: BlockId,
    args: ArgRange,
    tmp_copies: &mut Vec<(Loc, Loc, IrType)>,
    resolved: &mut Vec<CopyMove>,
    buf: &mut CodeBuf,
) {
    if args.len == 0 {
        return;
    }
    tmp_copies.clear();
    for (&arg, &param) in func.args[args.as_usize()]
        .iter()
        .zip(func.block_params(target_bb))
    {
        tmp_copies.push((
            locs[param.0 as usize],
            locs[arg.0 as usize],
            func.val_ty(param),
        ));
    }
    resolve_parallel_copies(tmp_copies, PReg(S0.0), PReg(FS0.0), resolved);
    for &mv in resolved.iter() {
        emit_arm64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
    }
}

fn emit_arm64_move(
    dst: Loc,
    src: Loc,
    ty: IrType,
    frame: &FramePlan,
    cfg: &OptConfig,
    buf: &mut CodeBuf,
) {
    if dst == Loc::None || src == Loc::None {
        return;
    }
    if cfg.peephole && dst == src {
        return;
    }
    let mut e = Arm64Enc::new(buf);
    if matches!(ty, IrType::V128(_)) {
        match (dst, src) {
            (Loc::Reg(d), Loc::Reg(s)) => e.mov_v128(Fpr(d.0), Fpr(s.0)),
            (Loc::Reg(d), Loc::Spill(slot)) => {
                emit_arm64_ldr_q_sp(&mut e, Fpr(d.0), arm64_spill_off(frame, slot), S1);
            }
            (Loc::Spill(slot), Loc::Reg(s)) => {
                emit_arm64_str_q_sp(&mut e, Fpr(s.0), arm64_spill_off(frame, slot), S1);
            }
            (Loc::Spill(ds), Loc::Spill(ss)) => {
                let soff = arm64_spill_off(frame, ss);
                let doff = arm64_spill_off(frame, ds);
                emit_arm64_ldr_q_sp(&mut e, FS1, soff, S1);
                emit_arm64_str_q_sp(&mut e, FS1, doff, S1);
            }
            (Loc::Reg(d), Loc::Remat(idx)) => {
                if let RematOp::VZero = frame.remats[idx as usize] {
                    e.eor_16b(Fpr(d.0), Fpr(d.0), Fpr(d.0));
                }
            }
            (Loc::Spill(slot), Loc::Remat(idx)) => {
                if let RematOp::VZero = frame.remats[idx as usize] {
                    e.eor_16b(FS1, FS1, FS1);
                    emit_arm64_str_q_sp(&mut e, FS1, arm64_spill_off(frame, slot), S1);
                }
            }
            _ => {}
        }
        return;
    }
    if ty.is_float() {
        let is_f64 = ty == IrType::F64;
        match (dst, src) {
            (Loc::Reg(d), Loc::Reg(s)) => e.fmov(is_f64, Fpr(d.0), Fpr(s.0)),
            (Loc::Reg(d), Loc::Spill(slot)) => {
                emit_arm64_ldr_fp_sp(&mut e, is_f64, Fpr(d.0), arm64_spill_off(frame, slot), S1);
            }
            (Loc::Spill(slot), Loc::Reg(s)) => {
                emit_arm64_str_fp_sp(&mut e, is_f64, Fpr(s.0), arm64_spill_off(frame, slot), S1);
            }
            (Loc::Spill(ds), Loc::Spill(ss)) => {
                emit_arm64_ldr_fp_sp(&mut e, is_f64, FS1, arm64_spill_off(frame, ss), S1);
                emit_arm64_str_fp_sp(&mut e, is_f64, FS1, arm64_spill_off(frame, ds), S1);
            }
            (Loc::Reg(d), Loc::Remat(idx)) => {
                if let RematOp::ConstFloat(bits, f64_flag) = frame.remats[idx as usize] {
                    if bits == 0 {
                        e.fmov_gp_to_fp(f64_flag, Fpr(d.0), Gpr::XZR);
                    } else {
                        e.mov_imm64(S1, bits);
                        e.fmov_gp_to_fp(f64_flag, Fpr(d.0), S1);
                    }
                }
            }
            (Loc::Spill(slot), Loc::Remat(idx)) => {
                if let RematOp::ConstFloat(bits, f64_flag) = frame.remats[idx as usize] {
                    if bits == 0 {
                        e.fmov_gp_to_fp(f64_flag, FS1, Gpr::XZR);
                    } else {
                        e.mov_imm64(S1, bits);
                        e.fmov_gp_to_fp(f64_flag, FS1, S1);
                    }
                    emit_arm64_str_fp_sp(&mut e, is_f64, FS1, arm64_spill_off(frame, slot), S1);
                }
            }
            _ => {}
        }
    } else {
        let is_64 = ty.is_64();
        match (dst, src) {
            (Loc::Reg(d), Loc::Reg(s)) => e.mov(is_64, Gpr(d.0), Gpr(s.0)),
            (Loc::Reg(d), Loc::Spill(slot)) => {
                emit_arm64_ldr_sp(&mut e, Gpr(d.0), arm64_spill_off(frame, slot));
            }
            (Loc::Reg(d), Loc::Remat(idx)) => {
                emit_arm64_remat_gp(&mut e, Gpr(d.0), frame.remats[idx as usize], frame);
            }
            (Loc::Spill(slot), Loc::Reg(s)) => {
                let rs = Gpr(s.0);
                let scratch = if rs == S1 { S0 } else { S1 };
                emit_arm64_str_sp(&mut e, rs, arm64_spill_off(frame, slot), scratch);
            }
            (Loc::Spill(slot), Loc::Remat(idx)) => {
                emit_arm64_remat_gp(&mut e, S0, frame.remats[idx as usize], frame);
                emit_arm64_str_sp(&mut e, S0, arm64_spill_off(frame, slot), S1);
            }
            (Loc::Spill(ds), Loc::Spill(ss)) => {
                let soff = arm64_spill_off(frame, ss);
                let doff = arm64_spill_off(frame, ds);
                if (doff >> 3) < 4096 {
                    emit_arm64_ldr_sp(&mut e, S1, soff);
                    e.str_uoff(3, S1, Gpr::SP, doff);
                } else {
                    // Preserve S0 (may hold a parallel-copy cycle temp) without touching FP/NEON regs.
                    e.emit(0xF81F_0FE0u32 | S0.enc());
                    asm!(e, "str {}, [sp, #-16]!", S0.x());
                    emit_arm64_ldr_sp(&mut e, S0, soff + 16);
                    emit_arm64_str_sp(&mut e, S0, doff + 16, S1);
                    e.emit(0xF841_07E0u32 | S0.enc());
                    asm!(e, "ldr {}, [sp], #16", S0.x());
                }
            }
            _ => {}
        }
    }
}

#[inline]
fn arm64_spill_off(frame: &FramePlan, slot: u16) -> u32 {
    frame.spill_base + slot as u32 * frame.spill_stride
}

#[inline]
fn emit_arm64_remat_gp(e: &mut Arm64Enc<'_>, rd: Gpr, rop: RematOp, frame: &FramePlan) {
    match rop {
        RematOp::ConstInt(c) => e.mov_imm64(rd, c as u64),
        RematOp::SlotAddr(slot, add_off) => {
            let off = frame.slot_offsets[slot.0 as usize].wrapping_add_signed(add_off);
            emit_arm64_sp_off(e, rd, off);
        }
        RematOp::DataAddr(did) => e.adr_data_reloc(rd, did.0),
        RematOp::ConstFloat(bits, _) => e.mov_imm64(rd, bits),
        RematOp::VZero => e.mov_imm64(rd, 0),
    }
}

#[inline]
fn load_gp_reg(loc: Loc, scratch: Gpr, _is_64: bool, frame: &FramePlan, buf: &mut CodeBuf) -> Gpr {
    match loc {
        Loc::Reg(r) => Gpr(r.0),
        Loc::Spill(slot) => {
            let prev = buf.push_origin(crate::link::OriginTag::SpillReload, slot);
            emit_arm64_ldr_sp(&mut Arm64Enc::new(buf), scratch, arm64_spill_off(frame, slot));
            buf.pop_origin(prev);
            scratch
        }
        Loc::Remat(idx) => {
            emit_arm64_remat_gp(&mut Arm64Enc::new(buf), scratch, frame.remats[idx as usize], frame);
            scratch
        }
        Loc::None => Gpr::XZR,
    }
}

#[inline]
fn dst_gp_reg(loc: Loc, scratch: Gpr) -> Gpr {
    match loc {
        Loc::Reg(r) => Gpr(r.0),
        _ => scratch,
    }
}

#[inline]
fn store_if_spilled_gp(loc: Loc, r: Gpr, frame: &FramePlan, buf: &mut CodeBuf) {
    if let Loc::Spill(slot) = loc {
        let prev = buf.push_origin(crate::link::OriginTag::SpillStore, slot);
        let scratch = if r == S1 { S0 } else { S1 };
        emit_arm64_str_sp(&mut Arm64Enc::new(buf), r, arm64_spill_off(frame, slot), scratch);
        buf.pop_origin(prev);
    }
}

#[inline]
fn load_fp_reg(loc: Loc, scratch: Fpr, is_f64: bool, frame: &FramePlan, buf: &mut CodeBuf) -> Fpr {
    match loc {
        Loc::Reg(r) => Fpr(r.0),
        Loc::Spill(slot) => {
            let prev = buf.push_origin(crate::link::OriginTag::SpillReload, slot);
            emit_arm64_ldr_fp_sp(
                &mut Arm64Enc::new(buf),
                is_f64,
                scratch,
                arm64_spill_off(frame, slot),
                S1,
            );
            buf.pop_origin(prev);
            scratch
        }
        Loc::Remat(idx) => {
            if let RematOp::ConstFloat(bits, f64_flag) = frame.remats[idx as usize] {
                let mut e = Arm64Enc::new(buf);
                if bits == 0 {
                    e.fmov_gp_to_fp(f64_flag, scratch, Gpr::XZR);
                } else {
                    e.mov_imm64(S1, bits);
                    e.fmov_gp_to_fp(f64_flag, scratch, S1);
                }
            }
            scratch
        }
        Loc::None => scratch,
    }
}

#[inline]
fn load_v128_reg(loc: Loc, scratch: Fpr, frame: &FramePlan, buf: &mut CodeBuf) -> Fpr {
    match loc {
        Loc::Reg(r) => Fpr(r.0),
        Loc::Spill(slot) => {
            let prev = buf.push_origin(crate::link::OriginTag::SpillReload, slot);
            emit_arm64_ldr_q_sp(&mut Arm64Enc::new(buf), scratch, arm64_spill_off(frame, slot), S1);
            buf.pop_origin(prev);
            scratch
        }
        Loc::Remat(idx) => {
            if let RematOp::VZero = frame.remats[idx as usize] {
                Arm64Enc::new(buf).eor_16b(scratch, scratch, scratch);
            }
            scratch
        }
        Loc::None => scratch,
    }
}

#[inline]
fn dst_fp_reg(loc: Loc, scratch: Fpr) -> Fpr {
    match loc {
        Loc::Reg(r) => Fpr(r.0),
        _ => scratch,
    }
}

#[inline]
fn store_if_spilled_fp(loc: Loc, r: Fpr, is_f64: bool, frame: &FramePlan, buf: &mut CodeBuf) {
    if let Loc::Spill(slot) = loc {
        let prev = buf.push_origin(crate::link::OriginTag::SpillStore, slot);
        emit_arm64_str_fp_sp(
            &mut Arm64Enc::new(buf),
            is_f64,
            r,
            arm64_spill_off(frame, slot),
            S1,
        );
        buf.pop_origin(prev);
    }
}

#[inline]
fn store_if_spilled_v128(loc: Loc, r: Fpr, frame: &FramePlan, buf: &mut CodeBuf) {
    if let Loc::Spill(slot) = loc {
        let prev = buf.push_origin(crate::link::OriginTag::SpillStore, slot);
        emit_arm64_str_q_sp(&mut Arm64Enc::new(buf), r, arm64_spill_off(frame, slot), S1);
        buf.pop_origin(prev);
    }
}

#[inline]
fn icmp_to_arm64(c: ICmpCond) -> Cond {
    match c {
        ICmpCond::Eq => Cond::Eq,
        ICmpCond::Ne => Cond::Ne,
        ICmpCond::Slt => Cond::Lt,
        ICmpCond::Sle => Cond::Le,
        ICmpCond::Sgt => Cond::Gt,
        ICmpCond::Sge => Cond::Ge,
        ICmpCond::Ult => Cond::Lo,
        ICmpCond::Ule => Cond::Ls,
        ICmpCond::Ugt => Cond::Hi,
        ICmpCond::Uge => Cond::Hs,
    }
}

#[inline]
fn fcmp_to_arm64(c: FCmpCond) -> Cond {
    match c {
        FCmpCond::Eq => Cond::Eq,
        FCmpCond::Ne => Cond::Ne,
        FCmpCond::Lt => Cond::Lo,
        FCmpCond::Le => Cond::Ls,
        FCmpCond::Gt => Cond::Gt,
        FCmpCond::Ge => Cond::Ge,
    }
}

fn is_low_bit_mask(c: i64, is_64: bool) -> bool {
    if c <= 0 {
        return false;
    }
    let u = c as u64;
    let max_bits = if is_64 { 63 } else { 31 };
    (u & (u + 1)) == 0 && (u + 1).trailing_zeros() <= max_bits
}

fn encode_pair_imm7(imm_bytes: i16) -> u32 {
    assert!(
        imm_bytes % 8 == 0,
        "pair offset must be 8-byte aligned: {imm_bytes}"
    );
    let scaled = imm_bytes / 8;
    assert!(
        (-64..=63).contains(&scaled),
        "pair offset out of range: {imm_bytes}"
    );
    (scaled as u32) & 0x7F
}

/// Table-driven encoding templates for AArch64/NEON `Op::AsmOp` instructions.
#[derive(Clone, Copy)]
enum Arm64EncKind {
    /// 3-register vector instruction: `base | (Rm << 16) | (Rn << 5) | Rd`.
    /// When `tied_arg0` is true, `arg[0]` is moved into `Rd` first (accumulating/destructive ops
    /// like `umlal`, `mla`, `mls`, `fmls`, `udot`), and `Rn = arg[1]`, `Rm = arg[2]`.
    Same3 {
        base: u32,
        tied_arg0: bool,
        mnem: &'static str,
        dst_arr: &'static str,
        src_arr: &'static str,
    },
    /// 2-register vector misc / unary instruction: `base | (Rn << 5) | Rd`.
    /// When `tied_arg0` is true, `arg[0]` is moved into `Rd` first (`xtn2`/`uqxtn2`/`sqxtn2`),
    /// and `Rn = arg[1]`.
    Misc2 {
        base: u32,
        tied_arg0: bool,
        mnem: &'static str,
        dst_arr: &'static str,
        src_arr: &'static str,
    },
    /// Narrowing right-shift immediate (`shrn`/`shrn2`/`rshrn`/`rshrn2`):
    /// `base | (imm7 << 16) | (Rn << 5) | Rd` where `imm7 = (2 * dst_bits) - shift`.
    ShiftNarrow {
        base: u32,
        tied_arg0: bool,
        dst_bits: u8,
        mnem: &'static str,
        dst_arr: &'static str,
        src_arr: &'static str,
    },
    /// Across-lane reduction into a GP scalar register (`addv`, `uaddlv`, `umaxv`, `uminv`, `smaxv`, `sminv`).
    AcrossGp {
        base: u32,
        umov_q: bool,
        umov_imm5: u32,
        mnem: &'static str,
        dst_scalar: &'static str,
        src_arr: &'static str,
    },
    /// Across-lane FP reduction directly into `Sd` (`fmaxnmv`, `fminnmv`).
    AcrossFp {
        base: u32,
        mnem: &'static str,
        src_arr: &'static str,
    },
    /// Non-uniform encoding handled explicitly in `emit_arm64_asm_op`.
    Custom,
}

fn arm64_enc(op: crate::asm_verify::AsmIntrinsic) -> Arm64EncKind {
    use crate::asm_verify::AsmIntrinsic as I;
    use Arm64EncKind as E;
    match op {
        // --- Multiply-accumulate / subtract ---
        I::NeonMlaU8 => E::Same3 { base: 0x4E20_9400, tied_arg0: true, mnem: "mla", dst_arr: "16b", src_arr: "16b" },
        I::NeonMlaU16 => E::Same3 { base: 0x4E60_9400, tied_arg0: true, mnem: "mla", dst_arr: "8h", src_arr: "8h" },
        I::NeonMlaU32 => E::Same3 { base: 0x4EA0_9400, tied_arg0: true, mnem: "mla", dst_arr: "4s", src_arr: "4s" },
        I::NeonMlsU8 => E::Same3 { base: 0x6E20_9400, tied_arg0: true, mnem: "mls", dst_arr: "16b", src_arr: "16b" },
        I::NeonMlsU16 => E::Same3 { base: 0x6E60_9400, tied_arg0: true, mnem: "mls", dst_arr: "8h", src_arr: "8h" },
        I::NeonMlsU32 => E::Same3 { base: 0x6EA0_9400, tied_arg0: true, mnem: "mls", dst_arr: "4s", src_arr: "4s" },
        I::NeonFmlsF32 => E::Same3 { base: 0x4EA0_CC00, tied_arg0: true, mnem: "fmls", dst_arr: "4s", src_arr: "4s" },
        I::NeonFmlsF64 => E::Same3 { base: 0x4EE0_CC00, tied_arg0: true, mnem: "fmls", dst_arr: "2d", src_arr: "2d" },

        // --- Widening multiply / multiply-add / add ---
        I::NeonUmullLoU8 => E::Same3 { base: 0x2E20_C000, tied_arg0: false, mnem: "umull", dst_arr: "8h", src_arr: "8b" },
        I::NeonUmullHiU8 => E::Same3 { base: 0x6E20_C000, tied_arg0: false, mnem: "umull2", dst_arr: "8h", src_arr: "16b" },
        I::NeonUmullLoU16 => E::Same3 { base: 0x2E60_C000, tied_arg0: false, mnem: "umull", dst_arr: "4s", src_arr: "4h" },
        I::NeonUmullHiU16 => E::Same3 { base: 0x6E60_C000, tied_arg0: false, mnem: "umull2", dst_arr: "4s", src_arr: "8h" },
        I::NeonUmullLoU32 => E::Same3 { base: 0x2EA0_C000, tied_arg0: false, mnem: "umull", dst_arr: "2d", src_arr: "2s" },
        I::NeonUmullHiU32 => E::Same3 { base: 0x6EA0_C000, tied_arg0: false, mnem: "umull2", dst_arr: "2d", src_arr: "4s" },
        I::NeonSmullLoI8 => E::Same3 { base: 0x0E20_C000, tied_arg0: false, mnem: "smull", dst_arr: "8h", src_arr: "8b" },
        I::NeonSmullHiI8 => E::Same3 { base: 0x4E20_C000, tied_arg0: false, mnem: "smull2", dst_arr: "8h", src_arr: "16b" },
        I::NeonSmullLoI16 => E::Same3 { base: 0x0E60_C000, tied_arg0: false, mnem: "smull", dst_arr: "4s", src_arr: "4h" },
        I::NeonSmullHiI16 => E::Same3 { base: 0x4E60_C000, tied_arg0: false, mnem: "smull2", dst_arr: "4s", src_arr: "8h" },
        I::NeonSmullLoI32 => E::Same3 { base: 0x0EA0_C000, tied_arg0: false, mnem: "smull", dst_arr: "2d", src_arr: "2s" },
        I::NeonSmullHiI32 => E::Same3 { base: 0x4EA0_C000, tied_arg0: false, mnem: "smull2", dst_arr: "2d", src_arr: "4s" },
        I::NeonUmlalLoU8 => E::Same3 { base: 0x2E20_8000, tied_arg0: true, mnem: "umlal", dst_arr: "8h", src_arr: "8b" },
        I::NeonUmlalHiU8 => E::Same3 { base: 0x6E20_8000, tied_arg0: true, mnem: "umlal2", dst_arr: "8h", src_arr: "16b" },
        I::NeonUmlalLoU16 => E::Same3 { base: 0x2E60_8000, tied_arg0: true, mnem: "umlal", dst_arr: "4s", src_arr: "4h" },
        I::NeonUmlalHiU16 => E::Same3 { base: 0x6E60_8000, tied_arg0: true, mnem: "umlal2", dst_arr: "4s", src_arr: "8h" },
        I::NeonUmlalLoU32 => E::Same3 { base: 0x2EA0_8000, tied_arg0: true, mnem: "umlal", dst_arr: "2d", src_arr: "2s" },
        I::NeonUmlalHiU32 => E::Same3 { base: 0x6EA0_8000, tied_arg0: true, mnem: "umlal2", dst_arr: "2d", src_arr: "4s" },
        I::NeonSmlalLoI8 => E::Same3 { base: 0x0E20_8000, tied_arg0: true, mnem: "smlal", dst_arr: "8h", src_arr: "8b" },
        I::NeonSmlalHiI8 => E::Same3 { base: 0x4E20_8000, tied_arg0: true, mnem: "smlal2", dst_arr: "8h", src_arr: "16b" },
        I::NeonSmlalLoI16 => E::Same3 { base: 0x0E60_8000, tied_arg0: true, mnem: "smlal", dst_arr: "4s", src_arr: "4h" },
        I::NeonSmlalHiI16 => E::Same3 { base: 0x4E60_8000, tied_arg0: true, mnem: "smlal2", dst_arr: "4s", src_arr: "8h" },
        I::NeonSmlalLoI32 => E::Same3 { base: 0x0EA0_8000, tied_arg0: true, mnem: "smlal", dst_arr: "2d", src_arr: "2s" },
        I::NeonSmlalHiI32 => E::Same3 { base: 0x4EA0_8000, tied_arg0: true, mnem: "smlal2", dst_arr: "2d", src_arr: "4s" },
        I::NeonUaddlLoU8 => E::Same3 { base: 0x2E20_0000, tied_arg0: false, mnem: "uaddl", dst_arr: "8h", src_arr: "8b" },
        I::NeonUaddlHiU8 => E::Same3 { base: 0x6E20_0000, tied_arg0: false, mnem: "uaddl2", dst_arr: "8h", src_arr: "16b" },
        I::NeonUaddlLoU16 => E::Same3 { base: 0x2E60_0000, tied_arg0: false, mnem: "uaddl", dst_arr: "4s", src_arr: "4h" },
        I::NeonUaddlHiU16 => E::Same3 { base: 0x6E60_0000, tied_arg0: false, mnem: "uaddl2", dst_arr: "4s", src_arr: "8h" },
        I::NeonUaddlLoU32 => E::Same3 { base: 0x2EA0_0000, tied_arg0: false, mnem: "uaddl", dst_arr: "2d", src_arr: "2s" },
        I::NeonUaddlHiU32 => E::Same3 { base: 0x6EA0_0000, tied_arg0: false, mnem: "uaddl2", dst_arr: "2d", src_arr: "4s" },

        // --- Narrowing ---
        I::NeonXtnLoU16 => E::Misc2 { base: 0x0E21_2800, tied_arg0: false, mnem: "xtn", dst_arr: "8b", src_arr: "8h" },
        I::NeonXtnHiU16 => E::Misc2 { base: 0x4E21_2800, tied_arg0: true, mnem: "xtn2", dst_arr: "16b", src_arr: "8h" },
        I::NeonXtnLoU32 => E::Misc2 { base: 0x0E61_2800, tied_arg0: false, mnem: "xtn", dst_arr: "4h", src_arr: "4s" },
        I::NeonXtnHiU32 => E::Misc2 { base: 0x4E61_2800, tied_arg0: true, mnem: "xtn2", dst_arr: "8h", src_arr: "4s" },
        I::NeonXtnLoU64 => E::Misc2 { base: 0x0EA1_2800, tied_arg0: false, mnem: "xtn", dst_arr: "2s", src_arr: "2d" },
        I::NeonXtnHiU64 => E::Misc2 { base: 0x4EA1_2800, tied_arg0: true, mnem: "xtn2", dst_arr: "4s", src_arr: "2d" },
        I::NeonUqxtnLoU16 => E::Misc2 { base: 0x2E21_4800, tied_arg0: false, mnem: "uqxtn", dst_arr: "8b", src_arr: "8h" },
        I::NeonUqxtnHiU16 => E::Misc2 { base: 0x6E21_4800, tied_arg0: true, mnem: "uqxtn2", dst_arr: "16b", src_arr: "8h" },
        I::NeonUqxtnLoU32 => E::Misc2 { base: 0x2E61_4800, tied_arg0: false, mnem: "uqxtn", dst_arr: "4h", src_arr: "4s" },
        I::NeonUqxtnHiU32 => E::Misc2 { base: 0x6E61_4800, tied_arg0: true, mnem: "uqxtn2", dst_arr: "8h", src_arr: "4s" },
        I::NeonUqxtnLoU64 => E::Misc2 { base: 0x2EA1_4800, tied_arg0: false, mnem: "uqxtn", dst_arr: "2s", src_arr: "2d" },
        I::NeonUqxtnHiU64 => E::Misc2 { base: 0x6EA1_4800, tied_arg0: true, mnem: "uqxtn2", dst_arr: "4s", src_arr: "2d" },
        I::NeonShrnLoU16 => E::ShiftNarrow { base: 0x0F00_8400, tied_arg0: false, dst_bits: 8, mnem: "shrn", dst_arr: "8b", src_arr: "8h" },
        I::NeonShrnHiU16 => E::ShiftNarrow { base: 0x4F00_8400, tied_arg0: true, dst_bits: 8, mnem: "shrn2", dst_arr: "16b", src_arr: "8h" },
        I::NeonShrnLoU32 => E::ShiftNarrow { base: 0x0F00_8400, tied_arg0: false, dst_bits: 16, mnem: "shrn", dst_arr: "4h", src_arr: "4s" },
        I::NeonShrnHiU32 => E::ShiftNarrow { base: 0x4F00_8400, tied_arg0: true, dst_bits: 16, mnem: "shrn2", dst_arr: "8h", src_arr: "4s" },
        I::NeonShrnLoU64 => E::ShiftNarrow { base: 0x0F00_8400, tied_arg0: false, dst_bits: 32, mnem: "shrn", dst_arr: "2s", src_arr: "2d" },
        I::NeonShrnHiU64 => E::ShiftNarrow { base: 0x4F00_8400, tied_arg0: true, dst_bits: 32, mnem: "shrn2", dst_arr: "4s", src_arr: "2d" },

        // --- Float rounding ---
        I::NeonFrintnF32 => E::Misc2 { base: 0x4E21_8800, tied_arg0: false, mnem: "frintn", dst_arr: "4s", src_arr: "4s" },
        I::NeonFrintnF64 => E::Misc2 { base: 0x4E61_8800, tied_arg0: false, mnem: "frintn", dst_arr: "2d", src_arr: "2d" },
        I::NeonFrintmF32 => E::Misc2 { base: 0x4E21_9800, tied_arg0: false, mnem: "frintm", dst_arr: "4s", src_arr: "4s" },
        I::NeonFrintmF64 => E::Misc2 { base: 0x4E61_9800, tied_arg0: false, mnem: "frintm", dst_arr: "2d", src_arr: "2d" },
        I::NeonFrintpF32 => E::Misc2 { base: 0x4EA1_8800, tied_arg0: false, mnem: "frintp", dst_arr: "4s", src_arr: "4s" },
        I::NeonFrintpF64 => E::Misc2 { base: 0x4EE1_8800, tied_arg0: false, mnem: "frintp", dst_arr: "2d", src_arr: "2d" },
        I::NeonFrintzF32 => E::Misc2 { base: 0x4EA1_9800, tied_arg0: false, mnem: "frintz", dst_arr: "4s", src_arr: "4s" },
        I::NeonFrintzF64 => E::Misc2 { base: 0x4EE1_9800, tied_arg0: false, mnem: "frintz", dst_arr: "2d", src_arr: "2d" },

        // --- Bitwise & bit-ops ---
        I::NeonBic => E::Same3 { base: 0x4E60_1C00, tied_arg0: false, mnem: "bic", dst_arr: "16b", src_arr: "16b" },
        I::NeonCntU8 => E::Misc2 { base: 0x4E20_5800, tied_arg0: false, mnem: "cnt", dst_arr: "16b", src_arr: "16b" },
        I::NeonRev16U8 => E::Misc2 { base: 0x4E20_1800, tied_arg0: false, mnem: "rev16", dst_arr: "16b", src_arr: "16b" },
        I::NeonRev32U8 => E::Misc2 { base: 0x6E20_0800, tied_arg0: false, mnem: "rev32", dst_arr: "16b", src_arr: "16b" },
        I::NeonRev32U16 => E::Misc2 { base: 0x6E60_0800, tied_arg0: false, mnem: "rev32", dst_arr: "8h", src_arr: "8h" },
        I::NeonRev64U8 => E::Misc2 { base: 0x4E20_0800, tied_arg0: false, mnem: "rev64", dst_arr: "16b", src_arr: "16b" },
        I::NeonRev64U16 => E::Misc2 { base: 0x4E60_0800, tied_arg0: false, mnem: "rev64", dst_arr: "8h", src_arr: "8h" },
        I::NeonRev64U32 => E::Misc2 { base: 0x4EA0_0800, tied_arg0: false, mnem: "rev64", dst_arr: "4s", src_arr: "4s" },

        // --- Pairwise & across-lane horizontal reductions ---
        I::NeonFaddpF32 => E::Same3 { base: 0x6E20_D400, tied_arg0: false, mnem: "faddp", dst_arr: "4s", src_arr: "4s" },
        I::NeonFaddpF64 => E::Same3 { base: 0x6E60_D400, tied_arg0: false, mnem: "faddp", dst_arr: "2d", src_arr: "2d" },
        I::NeonAddpU8 => E::Same3 { base: 0x4E20_BC00, tied_arg0: false, mnem: "addp", dst_arr: "16b", src_arr: "16b" },
        I::NeonAddpU16 => E::Same3 { base: 0x4E60_BC00, tied_arg0: false, mnem: "addp", dst_arr: "8h", src_arr: "8h" },
        I::NeonAddpU32 => E::Same3 { base: 0x4EA0_BC00, tied_arg0: false, mnem: "addp", dst_arr: "4s", src_arr: "4s" },
        I::NeonAddpU64 => E::Same3 { base: 0x4EE0_BC00, tied_arg0: false, mnem: "addp", dst_arr: "2d", src_arr: "2d" },
        I::NeonAddvU8 => E::AcrossGp { base: 0x4E31_B800, umov_q: false, umov_imm5: 1, mnem: "addv", dst_scalar: "b", src_arr: "16b" },
        I::NeonAddvU16 => E::AcrossGp { base: 0x4E71_B800, umov_q: false, umov_imm5: 2, mnem: "addv", dst_scalar: "h", src_arr: "8h" },
        I::NeonAddvU32 => E::AcrossGp { base: 0x4EB1_B800, umov_q: false, umov_imm5: 4, mnem: "addv", dst_scalar: "s", src_arr: "4s" },
        I::NeonUaddlvU8 => E::AcrossGp { base: 0x6E30_3800, umov_q: false, umov_imm5: 2, mnem: "uaddlv", dst_scalar: "h", src_arr: "16b" },
        I::NeonUaddlvU16 => E::AcrossGp { base: 0x6E70_3800, umov_q: false, umov_imm5: 4, mnem: "uaddlv", dst_scalar: "s", src_arr: "8h" },
        I::NeonUaddlvU32 => E::AcrossGp { base: 0x6EB0_3800, umov_q: true, umov_imm5: 8, mnem: "uaddlv", dst_scalar: "d", src_arr: "4s" },
        I::NeonUmaxvU8 => E::AcrossGp { base: 0x6E30_A800, umov_q: false, umov_imm5: 1, mnem: "umaxv", dst_scalar: "b", src_arr: "16b" },
        I::NeonUmaxvU16 => E::AcrossGp { base: 0x6E70_A800, umov_q: false, umov_imm5: 2, mnem: "umaxv", dst_scalar: "h", src_arr: "8h" },
        I::NeonUmaxvU32 => E::AcrossGp { base: 0x6EB0_A800, umov_q: false, umov_imm5: 4, mnem: "umaxv", dst_scalar: "s", src_arr: "4s" },
        I::NeonUminvU8 => E::AcrossGp { base: 0x6E31_A800, umov_q: false, umov_imm5: 1, mnem: "uminv", dst_scalar: "b", src_arr: "16b" },
        I::NeonUminvU16 => E::AcrossGp { base: 0x6E71_A800, umov_q: false, umov_imm5: 2, mnem: "uminv", dst_scalar: "h", src_arr: "8h" },
        I::NeonUminvU32 => E::AcrossGp { base: 0x6EB1_A800, umov_q: false, umov_imm5: 4, mnem: "uminv", dst_scalar: "s", src_arr: "4s" },
        I::NeonSmaxvI8 => E::AcrossGp { base: 0x4E30_A800, umov_q: false, umov_imm5: 1, mnem: "smaxv", dst_scalar: "b", src_arr: "16b" },
        I::NeonSmaxvI16 => E::AcrossGp { base: 0x4E70_A800, umov_q: false, umov_imm5: 2, mnem: "smaxv", dst_scalar: "h", src_arr: "8h" },
        I::NeonSmaxvI32 => E::AcrossGp { base: 0x4EB0_A800, umov_q: false, umov_imm5: 4, mnem: "smaxv", dst_scalar: "s", src_arr: "4s" },
        I::NeonSminvI8 => E::AcrossGp { base: 0x4E31_A800, umov_q: false, umov_imm5: 1, mnem: "sminv", dst_scalar: "b", src_arr: "16b" },
        I::NeonSminvI16 => E::AcrossGp { base: 0x4E71_A800, umov_q: false, umov_imm5: 2, mnem: "sminv", dst_scalar: "h", src_arr: "8h" },
        I::NeonSminvI32 => E::AcrossGp { base: 0x4EB1_A800, umov_q: false, umov_imm5: 4, mnem: "sminv", dst_scalar: "s", src_arr: "4s" },
        I::NeonFmaxnmvF32 => E::AcrossFp { base: 0x6E30_C800, mnem: "fmaxnmv", src_arr: "4s" },
        I::NeonFminnmvF32 => E::AcrossFp { base: 0x6EB0_C800, mnem: "fminnmv", src_arr: "4s" },

        // --- Permutes & shuffles ---
        I::NeonTbxU8 => E::Same3 { base: 0x4E00_1000, tied_arg0: true, mnem: "tbx", dst_arr: "16b", src_arr: "16b" },
        I::NeonZip1U8 => E::Same3 { base: 0x4E00_3800, tied_arg0: false, mnem: "zip1", dst_arr: "16b", src_arr: "16b" },
        I::NeonZip1U16 => E::Same3 { base: 0x4E40_3800, tied_arg0: false, mnem: "zip1", dst_arr: "8h", src_arr: "8h" },
        I::NeonZip1U32 | I::NeonZip1F32 => E::Same3 { base: 0x4E80_3800, tied_arg0: false, mnem: "zip1", dst_arr: "4s", src_arr: "4s" },
        I::NeonZip1U64 | I::NeonZip1F64 => E::Same3 { base: 0x4EC0_3800, tied_arg0: false, mnem: "zip1", dst_arr: "2d", src_arr: "2d" },
        I::NeonZip2U8 => E::Same3 { base: 0x4E00_7800, tied_arg0: false, mnem: "zip2", dst_arr: "16b", src_arr: "16b" },
        I::NeonZip2U16 => E::Same3 { base: 0x4E40_7800, tied_arg0: false, mnem: "zip2", dst_arr: "8h", src_arr: "8h" },
        I::NeonZip2U32 | I::NeonZip2F32 => E::Same3 { base: 0x4E80_7800, tied_arg0: false, mnem: "zip2", dst_arr: "4s", src_arr: "4s" },
        I::NeonZip2U64 | I::NeonZip2F64 => E::Same3 { base: 0x4EC0_7800, tied_arg0: false, mnem: "zip2", dst_arr: "2d", src_arr: "2d" },
        I::NeonUzp1U8 => E::Same3 { base: 0x4E00_1800, tied_arg0: false, mnem: "uzp1", dst_arr: "16b", src_arr: "16b" },
        I::NeonUzp1U16 => E::Same3 { base: 0x4E40_1800, tied_arg0: false, mnem: "uzp1", dst_arr: "8h", src_arr: "8h" },
        I::NeonUzp1U32 | I::NeonUzp1F32 => E::Same3 { base: 0x4E80_1800, tied_arg0: false, mnem: "uzp1", dst_arr: "4s", src_arr: "4s" },
        I::NeonUzp1U64 | I::NeonUzp1F64 => E::Same3 { base: 0x4EC0_1800, tied_arg0: false, mnem: "uzp1", dst_arr: "2d", src_arr: "2d" },
        I::NeonUzp2U8 => E::Same3 { base: 0x4E00_5800, tied_arg0: false, mnem: "uzp2", dst_arr: "16b", src_arr: "16b" },
        I::NeonUzp2U16 => E::Same3 { base: 0x4E40_5800, tied_arg0: false, mnem: "uzp2", dst_arr: "8h", src_arr: "8h" },
        I::NeonUzp2U32 | I::NeonUzp2F32 => E::Same3 { base: 0x4E80_5800, tied_arg0: false, mnem: "uzp2", dst_arr: "4s", src_arr: "4s" },
        I::NeonUzp2U64 | I::NeonUzp2F64 => E::Same3 { base: 0x4EC0_5800, tied_arg0: false, mnem: "uzp2", dst_arr: "2d", src_arr: "2d" },
        I::NeonTrn1U8 => E::Same3 { base: 0x4E00_2800, tied_arg0: false, mnem: "trn1", dst_arr: "16b", src_arr: "16b" },
        I::NeonTrn1U16 => E::Same3 { base: 0x4E40_2800, tied_arg0: false, mnem: "trn1", dst_arr: "8h", src_arr: "8h" },
        I::NeonTrn1U32 | I::NeonTrn1F32 => E::Same3 { base: 0x4E80_2800, tied_arg0: false, mnem: "trn1", dst_arr: "4s", src_arr: "4s" },
        I::NeonTrn1U64 | I::NeonTrn1F64 => E::Same3 { base: 0x4EC0_2800, tied_arg0: false, mnem: "trn1", dst_arr: "2d", src_arr: "2d" },
        I::NeonTrn2U8 => E::Same3 { base: 0x4E00_6800, tied_arg0: false, mnem: "trn2", dst_arr: "16b", src_arr: "16b" },
        I::NeonTrn2U16 => E::Same3 { base: 0x4E40_6800, tied_arg0: false, mnem: "trn2", dst_arr: "8h", src_arr: "8h" },
        I::NeonTrn2U32 | I::NeonTrn2F32 => E::Same3 { base: 0x4E80_6800, tied_arg0: false, mnem: "trn2", dst_arr: "4s", src_arr: "4s" },
        I::NeonTrn2U64 | I::NeonTrn2F64 => E::Same3 { base: 0x4EC0_6800, tied_arg0: false, mnem: "trn2", dst_arr: "2d", src_arr: "2d" },

        _ => E::Custom,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_arm64_asm_op(
    func: &IrFunc,
    locs: &[Loc],
    frame: &FramePlan,
    const_ints: &[Option<i64>],
    op: crate::asm_verify::AsmIntrinsic,
    args_start: u32,
    argc: u8,
    imm: u8,
    dst_loc: Loc,
    buf: &mut CodeBuf,
) {
    use crate::asm_verify::AsmIntrinsic as I;
    let loc_of = |v: ValueId| locs[v.0 as usize];
    let s = args_start as usize;
    let args = &func.args[s..s + (argc as usize)];

    match arm64_enc(op) {
        Arm64EncKind::Same3 {
            base,
            tied_arg0,
            mnem,
            dst_arr,
            src_arr,
        } => {
            if tied_arg0 {
                let mut fa = load_v128_reg(loc_of(args[1]), FS0, frame, buf);
                let mut fb = load_v128_reg(loc_of(args[2]), FS1, frame, buf);
                let fd = dst_fp_reg(dst_loc, FS0);
                if fd == FS0 && fa == FS0 && fb == FS1 {
                    let q18 = Fpr(18);
                    let mut e = Arm64Enc::new(buf);
                    e.emit(0x3C9F_0FE0u32 | q18.enc());
                    asm!(e, "str {}, [sp, #-16]!", q18.q());
                    match loc_of(args[0]) {
                        Loc::Reg(r) if r.0 != 18 => e.mov_v128(q18, Fpr(r.0)),
                        Loc::Spill(slot) => {
                            emit_arm64_ldr_q_sp(&mut e, q18, arm64_spill_off(frame, slot) + 16, S1);
                        }
                        Loc::Remat(ri) if matches!(frame.remats[ri as usize], RematOp::VZero) => {
                            e.eor_16b(q18, q18, q18);
                        }
                        _ => {}
                    }
                    e.emit(base | (fb.enc() << 16) | (fa.enc() << 5) | q18.enc());
                    asm!(
                        e,
                        "{} {}.{}, {}.{}, {}.{}",
                        mnem,
                        q18.v(),
                        dst_arr,
                        fa.v(),
                        src_arr,
                        fb.v(),
                        src_arr
                    );
                    e.mov_v128(FS0, q18);
                    e.emit(0x3CC1_07E0u32 | q18.enc());
                    asm!(e, "ldr {}, [sp], #16", q18.q());
                    store_if_spilled_v128(dst_loc, FS0, frame, buf);
                } else {
                    let mut e = Arm64Enc::new(buf);
                    if fd == FS0 && fa == FS0 {
                        e.mov_v128(FS1, FS0);
                        fa = FS1;
                    } else {
                        if fd == fa && fa != FS0 {
                            e.mov_v128(FS0, fa);
                            fa = FS0;
                        }
                        if fd == fb && fb != FS1 {
                            e.mov_v128(FS1, fb);
                            fb = FS1;
                        }
                    }
                    let facc = load_v128_reg(loc_of(args[0]), fd, frame, e.buf);
                    if fd != facc {
                        e.mov_v128(fd, facc);
                    }
                    e.emit(base | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc());
                    asm!(
                        e,
                        "{} {}.{}, {}.{}, {}.{}",
                        mnem,
                        fd.v(),
                        dst_arr,
                        fa.v(),
                        src_arr,
                        fb.v(),
                        src_arr
                    );
                    store_if_spilled_v128(dst_loc, fd, frame, buf);
                }
            } else {
                let fa = load_v128_reg(loc_of(args[0]), FS0, frame, buf);
                let fb = load_v128_reg(loc_of(args[1]), FS1, frame, buf);
                let fd = dst_fp_reg(dst_loc, FS0);
                let mut e = Arm64Enc::new(buf);
                e.emit(base | (fb.enc() << 16) | (fa.enc() << 5) | fd.enc());
                asm!(
                    e,
                    "{} {}.{}, {}.{}, {}.{}",
                    mnem,
                    fd.v(),
                    dst_arr,
                    fa.v(),
                    src_arr,
                    fb.v(),
                    src_arr
                );
                store_if_spilled_v128(dst_loc, fd, frame, buf);
            }
        }
        Arm64EncKind::Misc2 {
            base,
            tied_arg0,
            mnem,
            dst_arr,
            src_arr,
        } => {
            if tied_arg0 {
                let fd = dst_fp_reg(dst_loc, FS0);
                let mut fsrc = load_v128_reg(loc_of(args[1]), FS1, frame, buf);
                if fsrc == fd && fsrc != FS1 {
                    Arm64Enc::new(buf).mov_v128(FS1, fsrc);
                    fsrc = FS1;
                }
                let flo = load_v128_reg(loc_of(args[0]), fd, frame, buf);
                let mut e = Arm64Enc::new(buf);
                if fd != flo {
                    e.mov_v128(fd, flo);
                }
                e.emit(base | (fsrc.enc() << 5) | fd.enc());
                asm!(e, "{} {}.{}, {}.{}", mnem, fd.v(), dst_arr, fsrc.v(), src_arr);
                store_if_spilled_v128(dst_loc, fd, frame, buf);
            } else {
                let fa = load_v128_reg(loc_of(args[0]), FS0, frame, buf);
                let fd = dst_fp_reg(dst_loc, FS0);
                let mut e = Arm64Enc::new(buf);
                e.emit(base | (fa.enc() << 5) | fd.enc());
                asm!(e, "{} {}.{}, {}.{}", mnem, fd.v(), dst_arr, fa.v(), src_arr);
                store_if_spilled_v128(dst_loc, fd, frame, buf);
            }
        }
        Arm64EncKind::ShiftNarrow {
            base,
            tied_arg0,
            dst_bits,
            mnem,
            dst_arr,
            src_arr,
        } => {
            let imm7 = ((dst_bits as u32) * 2).saturating_sub(imm as u32) & 0x7F;
            if tied_arg0 {
                let fd = dst_fp_reg(dst_loc, FS0);
                let mut fsrc = load_v128_reg(loc_of(args[1]), FS1, frame, buf);
                if fsrc == fd && fsrc != FS1 {
                    Arm64Enc::new(buf).mov_v128(FS1, fsrc);
                    fsrc = FS1;
                }
                let flo = load_v128_reg(loc_of(args[0]), fd, frame, buf);
                let mut e = Arm64Enc::new(buf);
                if fd != flo {
                    e.mov_v128(fd, flo);
                }
                e.emit(base | (imm7 << 16) | (fsrc.enc() << 5) | fd.enc());
                asm!(e, "{} {}.{}, {}.{}, #{}", mnem, fd.v(), dst_arr, fsrc.v(), src_arr, imm);
                store_if_spilled_v128(dst_loc, fd, frame, buf);
            } else {
                let fsrc = load_v128_reg(loc_of(args[0]), FS0, frame, buf);
                let fd = dst_fp_reg(dst_loc, FS0);
                let mut e = Arm64Enc::new(buf);
                e.emit(base | (imm7 << 16) | (fsrc.enc() << 5) | fd.enc());
                asm!(e, "{} {}.{}, {}.{}, #{}", mnem, fd.v(), dst_arr, fsrc.v(), src_arr, imm);
                store_if_spilled_v128(dst_loc, fd, frame, buf);
            }
        }
        Arm64EncKind::AcrossGp {
            base,
            umov_q,
            umov_imm5,
            mnem,
            dst_scalar,
            src_arr,
        } => {
            let fa = load_v128_reg(loc_of(args[0]), FS0, frame, buf);
            let rd = dst_gp_reg(dst_loc, S0);
            let mut e = Arm64Enc::new(buf);
            e.emit(base | (fa.enc() << 5) | FS0.enc());
            asm!(e, "{} {}{}, {}.{}", mnem, dst_scalar, FS0.0, fa.v(), src_arr);
            e.umov_gp(umov_q, umov_imm5, rd, FS0);
            store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Arm64EncKind::AcrossFp {
            base,
            mnem,
            src_arr,
        } => {
            let fa = load_v128_reg(loc_of(args[0]), FS0, frame, buf);
            let fd = dst_fp_reg(dst_loc, FS0);
            let mut e = Arm64Enc::new(buf);
            e.emit(base | (fa.enc() << 5) | fd.enc());
            asm!(e, "{} s{}, {}.{}", mnem, fd.0, fa.v(), src_arr);
            store_if_spilled_fp(dst_loc, fd, false, frame, buf);
        }
        Arm64EncKind::Custom => match op {
            I::NeonExt => {
                let fa = load_v128_reg(loc_of(args[0]), FS0, frame, buf);
                let fb = load_v128_reg(loc_of(args[1]), FS1, frame, buf);
                let fd = dst_fp_reg(dst_loc, FS0);
                Arm64Enc::new(buf).ext_16b(fd, fa, fb, imm as u32);
                store_if_spilled_v128(dst_loc, fd, frame, buf);
            }
            I::Arm64RbitU32 | I::Arm64RbitU64 => {
                let is_64 = matches!(op, I::Arm64RbitU64);
                let ra = load_gp_reg(loc_of(args[0]), S0, is_64, frame, buf);
                let rd = dst_gp_reg(dst_loc, S0);
                Arm64Enc::new(buf).rbit(is_64, rd, ra);
                store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::Arm64RevU32 | I::Arm64RevU64 => {
                let is_64 = matches!(op, I::Arm64RevU64);
                let ra = load_gp_reg(loc_of(args[0]), S0, is_64, frame, buf);
                let rd = dst_gp_reg(dst_loc, S0);
                let mut e = Arm64Enc::new(buf);
                let base = if is_64 { 0xDAC0_0C00u32 } else { 0x5AC0_0800u32 };
                e.emit(base | (ra.enc() << 5) | rd.enc());
                asm!(e, "rev {}, {}", rd.name(is_64), ra.name(is_64));
                store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::Arm64PrfmPldl1Keep | I::Arm64PrfmPldl1Strm => {
                let prfop = if matches!(op, I::Arm64PrfmPldl1Strm) { 1u32 } else { 0u32 };
                let prf_name = if prfop == 1 { "pldl1strm" } else { "pldl1keep" };
                let rp = load_gp_reg(loc_of(args[0]), S0, true, frame, buf);
                let off_const = const_ints.get(args[1].0 as usize).copied().flatten();
                let mut e = Arm64Enc::new(buf);
                if let Some(off) = off_const
                    && off >= 0
                    && off % 8 == 0
                    && (off / 8) < 4096
                {
                    let imm12 = (off / 8) as u32;
                    e.emit(0xF980_0000 | (imm12 << 10) | (rp.enc() << 5) | prfop);
                    asm!(e, "prfm {}, [{}, #{}]", prf_name, rp.name(true), off);
                } else {
                    let roff = load_gp_reg(loc_of(args[1]), S1, true, frame, e.buf);
                    e.emit(0xF8A0_6800 | (roff.enc() << 16) | (rp.enc() << 5) | prfop);
                    asm!(e, "prfm {}, [{}, {}]", prf_name, rp.name(true), roff.name(true));
                }
            }
            I::Arm64Wfi => {
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD503_207Fu32);
                asm!(e, "wfi");
            }
            I::Arm64Wfe => {
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD503_205Fu32);
                asm!(e, "wfe");
            }
            I::Arm64Sev => {
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD503_209Fu32);
                asm!(e, "sev");
            }
            I::Arm64Isb => {
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD503_3FDFu32);
                asm!(e, "isb");
            }
            I::Arm64DsbSy => {
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD503_3F9Fu32);
                asm!(e, "dsb sy");
            }
            I::Arm64DmbSy => {
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD503_3FBFu32);
                asm!(e, "dmb sy");
            }
            I::Arm64DaifSet | I::Arm64DaifClr => {
                let mut e = Arm64Enc::new(buf);
                let imm4 = (imm & 15) as u32;
                if op == I::Arm64DaifSet {
                    e.emit(0xD503_40DFu32 | (imm4 << 8));
                    asm!(e, "msr daifset, #{imm4}");
                } else {
                    e.emit(0xD503_40FFu32 | (imm4 << 8));
                    asm!(e, "msr daifclr, #{imm4}");
                }
            }
            I::Arm64ReadTpidrEl1
            | I::Arm64ReadVbarEl1
            | I::Arm64ReadTtbr0El1
            | I::Arm64ReadSctlrEl1
            | I::Arm64ReadCntpct
            | I::Arm64ReadEsrEl1
            | I::Arm64ReadFarEl1
            | I::Arm64ReadElrEl1
            | I::Arm64ReadSpsrEl1
            | I::Arm64ReadSpEl0
            | I::Arm64ReadCurrentEl
            | I::Arm64ReadMpidrEl1
            | I::Arm64ReadTtbr1El1
            | I::Arm64ReadTcrEl1
            | I::Arm64ReadMairEl1
            | I::Arm64ReadCntfrqEl0 => {
                let (base, sr_name) = match op {
                    I::Arm64ReadTpidrEl1 => (0xD538_D080u32, "tpidr_el1"),
                    I::Arm64ReadVbarEl1 => (0xD538_C000u32, "vbar_el1"),
                    I::Arm64ReadTtbr0El1 => (0xD538_2000u32, "ttbr0_el1"),
                    I::Arm64ReadSctlrEl1 => (0xD538_1000u32, "sctlr_el1"),
                    I::Arm64ReadCntpct => (0xD53B_E020u32, "cntpct_el0"),
                    I::Arm64ReadEsrEl1 => (0xD538_5200u32, "esr_el1"),
                    I::Arm64ReadFarEl1 => (0xD538_6000u32, "far_el1"),
                    I::Arm64ReadElrEl1 => (0xD538_4020u32, "elr_el1"),
                    I::Arm64ReadSpsrEl1 => (0xD538_4000u32, "spsr_el1"),
                    I::Arm64ReadSpEl0 => (0xD538_4100u32, "sp_el0"),
                    I::Arm64ReadCurrentEl => (0xD538_4240u32, "CurrentEL"),
                    I::Arm64ReadMpidrEl1 => (0xD538_00A0u32, "mpidr_el1"),
                    I::Arm64ReadTtbr1El1 => (0xD538_2020u32, "ttbr1_el1"),
                    I::Arm64ReadTcrEl1 => (0xD538_2040u32, "tcr_el1"),
                    I::Arm64ReadMairEl1 => (0xD538_A200u32, "mair_el1"),
                    _ => (0xD53B_E000u32, "cntfrq_el0"),
                };
                let rd = dst_gp_reg(dst_loc, S0);
                let mut e = Arm64Enc::new(buf);
                e.emit(base | rd.enc());
                asm!(e, "mrs {}, {sr_name}", rd.name(true));
                store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::Arm64WriteTpidrEl1
            | I::Arm64WriteVbarEl1
            | I::Arm64WriteTtbr0El1
            | I::Arm64WriteSctlrEl1
            | I::Arm64WriteElrEl1
            | I::Arm64WriteSpsrEl1
            | I::Arm64WriteSpEl0
            | I::Arm64WriteTtbr1El1
            | I::Arm64WriteTcrEl1
            | I::Arm64WriteMairEl1
            | I::Arm64WriteCntpTvalEl0
            | I::Arm64WriteCntpCtlEl0 => {
                let (base, sr_name) = match op {
                    I::Arm64WriteTpidrEl1 => (0xD518_D080u32, "tpidr_el1"),
                    I::Arm64WriteVbarEl1 => (0xD518_C000u32, "vbar_el1"),
                    I::Arm64WriteTtbr0El1 => (0xD518_2000u32, "ttbr0_el1"),
                    I::Arm64WriteSctlrEl1 => (0xD518_1000u32, "sctlr_el1"),
                    I::Arm64WriteElrEl1 => (0xD518_4020u32, "elr_el1"),
                    I::Arm64WriteSpsrEl1 => (0xD518_4000u32, "spsr_el1"),
                    I::Arm64WriteSpEl0 => (0xD518_4100u32, "sp_el0"),
                    I::Arm64WriteTtbr1El1 => (0xD518_2020u32, "ttbr1_el1"),
                    I::Arm64WriteTcrEl1 => (0xD518_2040u32, "tcr_el1"),
                    I::Arm64WriteMairEl1 => (0xD518_A200u32, "mair_el1"),
                    I::Arm64WriteCntpTvalEl0 => (0xD51B_E200u32, "cntp_tval_el0"),
                    _ => (0xD51B_E220u32, "cntp_ctl_el0"),
                };
                let ra = load_gp_reg(loc_of(args[0]), S0, true, frame, buf);
                let mut e = Arm64Enc::new(buf);
                e.emit(base | ra.enc());
                asm!(e, "msr {sr_name}, {}", ra.name(true));
            }
            I::Arm64TlbiVmalle1 => {
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD508_871Fu32);
                asm!(e, "tlbi vmalle1");
            }
            I::Arm64TlbiVae1 => {
                let ra = load_gp_reg(loc_of(args[0]), S0, true, frame, buf);
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD508_8720u32 | ra.enc());
                asm!(e, "tlbi vae1, {}", ra.name(true));
            }
            I::Arm64DcCivac => {
                let ra = load_gp_reg(loc_of(args[0]), S0, true, frame, buf);
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD50B_7E20u32 | ra.enc());
                asm!(e, "dc civac, {}", ra.name(true));
            }
            I::Arm64IcIallu => {
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD508_751Fu32);
                asm!(e, "ic iallu");
            }
            I::Arm64Smc | I::Arm64Hvc => {
                let rd = dst_gp_reg(dst_loc, S0);
                let mut e = Arm64Enc::new(buf);
                e.stp_pre(Gpr::X0, Gpr::X1, Gpr::SP, -16);
                e.stp_pre(Gpr::X2, Gpr::X3, Gpr::SP, -16);
                let mut written_mask = 0u8;
                for i in 0..4usize {
                    let dst = Gpr(i as u8);
                    match loc_of(args[i]) {
                        Loc::Reg(r) => {
                            if r.0 == i as u8 {
                                continue;
                            }
                            if r.0 < 4 && (written_mask & (1u8 << r.0)) != 0 {
                                let off = match r.0 {
                                    0 => 16,
                                    1 => 24,
                                    2 => 0,
                                    _ => 8,
                                };
                                e.ldr_uoff(3, dst, Gpr::SP, off);
                            } else {
                                e.mov(true, dst, Gpr(r.0));
                            }
                        }
                        Loc::Spill(slot) => {
                            emit_arm64_ldr_sp(&mut e, dst, arm64_spill_off(frame, slot) + 32);
                        }
                        Loc::Remat(ri) => match frame.remats[ri as usize] {
                            RematOp::SlotAddr(s, disp) => {
                                let off = frame.slot_offsets[s.0 as usize]
                                    .wrapping_add_signed(disp)
                                    .wrapping_add(32);
                                emit_arm64_sp_off(&mut e, dst, off);
                            }
                            other => emit_arm64_remat_gp(&mut e, dst, other, frame),
                        },
                        Loc::None => continue,
                    }
                    written_mask |= 1u8 << i;
                }
                if op == I::Arm64Smc {
                    e.emit(0xD400_0003u32);
                    asm!(e, "smc #0");
                } else {
                    e.emit(0xD400_0002u32);
                    asm!(e, "hvc #0");
                }
                e.mov(true, S0, Gpr::X0);
                e.ldp_post(Gpr::X2, Gpr::X3, Gpr::SP, 16);
                e.ldp_post(Gpr::X0, Gpr::X1, Gpr::SP, 16);
                if rd != S0 {
                    Arm64Enc::new(buf).mov(true, rd, S0);
                }
                store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::Arm64SwitchStackAndJump => {
                // Never returns: args = (new_sp, entry, arg0) -> SP = new_sp & !15, X0 = arg0, br entry.
                let r_sp = load_gp_reg(loc_of(args[0]), S0, true, frame, buf);
                if r_sp != S0 { Arm64Enc::new(buf).mov(true, S0, r_sp); }
                let r_ent = load_gp_reg(loc_of(args[1]), S1, true, frame, buf);
                if r_ent != S1 { Arm64Enc::new(buf).mov(true, S1, r_ent); }
                let r_a0 = load_gp_reg(loc_of(args[2]), Gpr::X0, true, frame, buf);
                let mut e = Arm64Enc::new(buf);
                if r_a0 != Gpr::X0 { e.mov(true, Gpr::X0, r_a0); }
                e.mov_imm64(Gpr::X1, !15u64);
                e.and(true, S0, S0, Gpr::X1);
                e.add_imm(true, Gpr::SP, S0, 0, false);
                e.mov_imm64(Gpr::FP, 0);
                e.mov_imm64(Gpr::LR, 0);
                e.br(S1);
            }
            I::Arm64EretUser => {
                // Never returns: args = (elr, spsr, sp_el0).
                let r_elr = load_gp_reg(loc_of(args[0]), S0, true, frame, buf);
                if r_elr != S0 { Arm64Enc::new(buf).mov(true, S0, r_elr); }
                let r_spsr = load_gp_reg(loc_of(args[1]), S1, true, frame, buf);
                if r_spsr != S1 { Arm64Enc::new(buf).mov(true, S1, r_spsr); }
                let r_sp0 = load_gp_reg(loc_of(args[2]), Gpr::X0, true, frame, buf);
                let mut e = Arm64Enc::new(buf);
                e.emit(0xD518_4020u32 | S0.enc());
                asm!(e, "msr elr_el1, {}", S0.name(true));
                e.emit(0xD518_4000u32 | S1.enc());
                asm!(e, "msr spsr_el1, {}", S1.name(true));
                e.emit(0xD518_4100u32 | r_sp0.enc());
                asm!(e, "msr sp_el0, {}", r_sp0.name(true));
                e.emit(0xD69F_03E0u32);
                asm!(e, "eret");
            }
            I::Arm64VectorTable16 => {
                // Emit exact 2048-byte (16 x 128B) AArch64 VBAR_EL1 vector table.
                let resolve_fid = |mut v: ValueId| -> Option<u32> {
                    for _ in 0..8 {
                        let &idx = func.val_def.get(v.0 as usize)?;
                        if idx == u32::MAX {
                            return None;
                        }
                        match func.insts[idx as usize].op {
                            Op::FnAddr(fid) => return Some(fid),
                            Op::BitCast(inner)
                            | Op::Copy(inner)
                            | Op::ZExt(inner)
                            | Op::SExt(inner)
                            | Op::Trunc(inner) => v = inner,
                            _ => return None,
                        }
                    }
                    None
                };
                let f_sync_el1 = resolve_fid(args[0]);
                let f_irq_el1 = resolve_fid(args[1]);
                let f_sync_el0 = resolve_fid(args[2]);
                let f_irq_el0 = resolve_fid(args[3]);
                let slots = [
                    f_sync_el1, f_irq_el1, f_irq_el1, f_sync_el1, // EL1t
                    f_sync_el1, f_irq_el1, f_irq_el1, f_sync_el1, // EL1h
                    f_sync_el0, f_irq_el0, f_irq_el0, f_sync_el0, // EL0 64-bit
                    f_sync_el0, f_irq_el0, f_irq_el0, f_sync_el0, // EL0 32-bit
                ];
                let mut e = Arm64Enc::new(buf);
                for slot_fid in slots {
                    if let Some(fid) = slot_fid {
                        e.b_reloc(fid);
                    } else {
                        e.brk(0xFFF0);
                    }
                    for _ in 0..31 {
                        e.emit(0xD503_201Fu32);
                    }
                }
            }
            I::Arm64ContextSwitch => {
                let old_p = load_gp_reg(loc_of(args[0]), S0, true, frame, buf);
                if old_p != S0 {
                    Arm64Enc::new(buf).mov(true, S0, old_p);
                }
                let new_sp = load_gp_reg(loc_of(args[1]), S1, true, frame, buf);
                if new_sp != S1 {
                    Arm64Enc::new(buf).mov(true, S1, new_sp);
                }
                let mut e = Arm64Enc::new(buf);
                let adr_pos = e.buf.len();
                // adr x0, #68 (points immediately after `ret` below).
                e.emit(0x1000_0220u32);
                asm!(e, "adr x0, #68");
                e.stp_pre(Gpr::FP, Gpr::X0, Gpr::SP, -16);
                let pairs = [
                    (Gpr::X27, Gpr::X28),
                    (Gpr::X25, Gpr::X26),
                    (Gpr::X23, Gpr::X24),
                    (Gpr::X21, Gpr::X22),
                    (Gpr::X19, Gpr::X20),
                ];
                for (a, b) in pairs {
                    e.stp_pre(a, b, Gpr::SP, -16);
                }
                e.add_imm(true, Gpr::X0, Gpr::SP, 0, false);
                e.str_uoff(3, Gpr::X0, S0, 0);
                e.add_imm(true, Gpr::SP, S1, 0, false);
                for (a, b) in pairs.into_iter().rev() {
                    e.ldp_post(a, b, Gpr::SP, 16);
                }
                e.ldp_post(Gpr::FP, Gpr::LR, Gpr::SP, 16);
                e.ret();
                debug_assert_eq!(e.buf.len() - adr_pos, 68);
            }
            _ => {
                Arm64Enc::new(buf).brk(3);
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(buf: &CodeBuf) -> Vec<u32> {
        buf.bytes()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn arm64_core_gp_encodings() {
        let mut buf = CodeBuf::new();
        let mut e = Arm64Enc::new(&mut buf);
        e.add(true, Gpr::X0, Gpr::X1, Gpr::X2); // add x0, x1, x2
        e.add(false, Gpr::X0, Gpr::X1, Gpr::X2); // add w0, w1, w2
        e.sub(true, Gpr::X19, Gpr::X20, Gpr::X21); // sub x19, x20, x21
        e.cmp(true, Gpr::X0, Gpr::X1); // cmp x0, x1
        e.cmp_imm(true, Gpr::X0, 1); // cmp x0, #1
        e.mul(true, Gpr::X0, Gpr::X1, Gpr::X2); // mul x0, x1, x2
        e.madd(true, Gpr::X0, Gpr::X1, Gpr::X2, Gpr::X3); // madd x0, x1, x2, x3
        e.msub(true, Gpr::X0, Gpr::X1, Gpr::X2, Gpr::X3); // msub x0, x1, x2, x3
        e.stp_pre(Gpr::FP, Gpr::LR, Gpr::SP, -16); // stp x29, x30, [sp, #-16]!
        e.ldp_post(Gpr::FP, Gpr::LR, Gpr::SP, 16); // ldp x29, x30, [sp], #16
        e.mov(true, Gpr::FP, Gpr::SP); // mov x29, sp -> add x29, sp, #0
        e.cset(true, Gpr::X0, Cond::Le); // cset x0, le -> csinc x0, xzr, xzr, gt
        e.ret();

        assert_eq!(
            words(&buf),
            vec![
                0x8B02_0020,
                0x0B02_0020,
                0xCB15_0293,
                0xEB01_001F,
                0xF100_041F,
                0x9B02_7C20,
                0x9B02_0C20,
                0x9B02_8C20,
                0xA9BF_7BFD,
                0xA8C1_7BFD,
                0x9100_03FD,
                0x9A9F_C7E0,
                0xD65F_03C0,
            ]
        );
    }

    #[test]
    fn arm64_imm64_and_branch_fixups() {
        let mut buf = CodeBuf::new();
        let l_loop = buf.new_label();
        let l_done = buf.new_label();

        {
            let mut e = Arm64Enc::new(&mut buf);
            e.mov_imm64(Gpr::X0, 0); // 1 word: movz x0, #0
            e.mov_imm64(Gpr::X1, u64::MAX); // 1 word: movn x1, #0
            e.mov_imm64(Gpr::X2, 0x1234_5678_9ABC_DEF0); // 4 words
        }
        buf.bind_label(l_loop);
        {
            let mut e = Arm64Enc::new(&mut buf);
            e.cbz(true, Gpr::X0, l_done); // forward +8 bytes (+2 insts)
            e.b(l_loop); // backward -4 bytes (-1 inst)
        }
        buf.bind_label(l_done);
        {
            let mut e = Arm64Enc::new(&mut buf);
            e.ret();
        }
        buf.finish_labels().unwrap();

        let w = words(&buf);
        assert_eq!(w[0], 0xD280_0000); // movz x0, #0
        assert_eq!(w[1], 0x9280_0001); // movn x1, #0
        assert_eq!(w[2], 0xD29B_DE02); // movz x2, #0xdef0
        assert_eq!(w[3], 0xF2B3_5782); // movk x2, #0x9abc, lsl #16
        assert_eq!(w[4], 0xF2CA_CF02); // movk x2, #0x5678, lsl #32
        assert_eq!(w[5], 0xF2E2_4682); // movk x2, #0x1234, lsl #48
        assert_eq!(w[6], 0xB400_0040); // cbz x0, +8
        assert_eq!(w[7], 0x17FF_FFFF); // b -4
        assert_eq!(w[8], 0xD65F_03C0); // ret
    }

    #[test]
    fn arm64_fp_encodings() {
        let mut buf = CodeBuf::new();
        let mut e = Arm64Enc::new(&mut buf);
        e.fadd(true, Fpr::V0, Fpr::V1, Fpr::V2); // fadd d0, d1, d2
        e.fmul(false, Fpr::V3, Fpr::V4, Fpr::V5); // fmul s3, s4, s5
        e.fcmp(true, Fpr::V0, Fpr::V1); // fcmp d0, d1
        e.scvtf(true, true, Fpr::V0, Gpr::X1); // scvtf d0, x1
        e.fcvtzs(true, true, Gpr::X0, Fpr::V1); // fcvtzs x0, d1
        assert_eq!(
            words(&buf),
            vec![
                0x1E62_2820,
                0x1E25_0883,
                0x1E61_2000,
                0x9E62_0020,
                0x9E78_0020,
            ]
        );
    }

    #[test]
    fn arm64_large_frame_layout_and_probe() {
        use crate::config::TargetArch;
        use crate::regalloc::plan_frame;

        let mut func = IrFunc::new();
        func.slots.push(StackSlot {
            size: 40_960,
            align: 16,
            no_escape: false,
        });
        let target = TargetDesc::for_arch(TargetArch::AArch64);
        let alloc = RegAllocation {
            locs: Vec::new(),
            remats: Vec::new(),
            intervals: Vec::new(),
            block_order: Vec::new(),
            num_spills: 4,
            has_calls: true,
            max_out_bytes: 16,
            used_callee_gp: vec![PReg(19), PReg(20), PReg(21)],
            used_callee_fp: vec![PReg(8)],
            has_v128: false,
            has_v256: false,
        };
        let frame = plan_frame(&func, &target, &alloc, &OptConfig::default());

        // Spills and callee-saved regs stay at low SP offsets, below the 40 KB local slot.
        let cs_base = arm64_callee_save_base(&alloc, &frame);
        assert!(frame.spill_base < frame.slot_offsets[0]);
        assert!(cs_base < frame.slot_offsets[0]);
        assert!(cs_base <= 504);

        let sp_adjust = compute_arm64_sp_adjust(alloc.has_calls, &frame);
        assert!(sp_adjust > 40_960);

        let mut buf = CodeBuf::new();
        emit_arm64_prologue(&alloc, &frame, sp_adjust, alloc.has_calls, false, &mut buf);
        emit_arm64_epilogue(&alloc, &frame, sp_adjust, alloc.has_calls, false, &mut buf);
        buf.finish_labels().unwrap();

        let w = words(&buf);
        // Large-frame prologue starts with `stp x29, x30, [sp, #-16]!` and `mov x29, sp`.
        assert_eq!(w[0], 0xA9BF_7BFD);
        assert_eq!(w[1], 0x9100_03FD);
        // Inline 4 KB stack probe touches `[sp]` with `str xzr, [sp]`.
        assert!(w.contains(&0xF900_03FF));
        // Large-frame epilogue ends with `ldp x29, x30, [sp], #16`.
        assert_eq!(*w.last().unwrap(), 0xA8C1_7BFD);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn arm64_checked_multiply_with_spilled_operands() {
        use crate::driver::run_jit_i32;
        use std::fmt::Write;

        // Keep enough inputs and products live to spill both operands of MULH.
        const N: usize = 38;
        for (ty, start) in [("i64", -16), ("u64", 23)] {
            let mut src = format!("fn products(x: {ty}) -> {ty}:\n");
            let mut expected = 0;
            for i in 0..N {
                writeln!(src, "    a{i} = x + {i}").unwrap();
            }
            for i in 0..N {
                let next = (i + 1) % N;
                writeln!(src, "    b{i} = a{i} * a{next}").unwrap();
                expected += (start + i as i32) * (start + next as i32);
            }
            let sum = (0..N)
                .map(|i| format!("b{i}"))
                .collect::<Vec<_>>()
                .join(" + ");
            writeln!(
                src,
                "    return {sum}\n\nfn main() -> i32:\n    return products({start}) as i32"
            )
            .unwrap();
            assert_eq!(
                run_jit_i32(&src, Default::default()).unwrap(),
                expected,
                "{ty}"
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn arm64_large_frame_jit_execution() {
        use crate::config::{CompileOptions, TargetArch};
        use crate::driver::run_jit_i32;

        // Exercises > 40 KB local stack frame, > 8 params (stack-passed args at
        // SP + sp_adjust), helper calls (FP/LR chaining & callee-saves), spills,
        // and stack probing.
        let src = r#"
fn helper(x: i64) -> i64:
    return x * 2 + 1

fn big_frame(
    a0: i64, a1: i64, a2: i64, a3: i64,
    a4: i64, a5: i64, a6: i64, a7: i64,
    a8: i64, a9: i64,
) -> i64:
    mut buf: [i64, 5120] = splat(0)
    buf[0] = helper(a0 + a8)
    buf[2559] = helper(a1 + a2 + a3 + a4)
    buf[5119] = helper(a5 + a6 + a7 + a9)
    return buf[0] + buf[2559] + buf[5119]

fn main() -> i32:
    v: i64 = big_frame(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    return v as i32
"#;
        // Expected: helper(10)=21, helper(14)=29, helper(31)=63 => 113
        let opts = CompileOptions {
            target: TargetArch::AArch64,
            ..CompileOptions::default()
        };
        let res = run_jit_i32(src, opts).expect("large-frame JIT execution failed");
        assert_eq!(res, 113);
    }
}
