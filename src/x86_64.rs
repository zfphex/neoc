//! Pure x86-64 instruction encoder (+ Firewall #4 byte-level & edge-case tests).
//! Direct emission from `(IrFunc, RegAllocation, FramePlan)` will live here in Phase 1.

use crate::link::{CodeBuf, FixupKind, Label, RelocKind};

/// 64-bit / 32-bit general-purpose register (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Gpr(pub u8);

impl Gpr {
    pub const RAX: Self = Self(0);
    pub const RCX: Self = Self(1);
    pub const RDX: Self = Self(2);
    pub const RBX: Self = Self(3);
    pub const RSP: Self = Self(4);
    pub const RBP: Self = Self(5);
    pub const RSI: Self = Self(6);
    pub const RDI: Self = Self(7);
    pub const R8: Self = Self(8);
    pub const R9: Self = Self(9);
    pub const R10: Self = Self(10);
    pub const R11: Self = Self(11);
    pub const R12: Self = Self(12);
    pub const R13: Self = Self(13);
    pub const R14: Self = Self(14);
    pub const R15: Self = Self(15);

    #[inline]
    pub const fn low3(self) -> u8 {
        self.0 & 7
    }

    #[inline]
    pub const fn hi(self) -> bool {
        self.0 >= 8
    }

    #[inline]
    pub const fn name(self, is_64: bool) -> &'static str {
        const R64: [&str; 16] = [
            "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
            "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
        ];
        const R32: [&str; 16] = [
            "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
            "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
        ];
        if is_64 { R64[self.0 as usize] } else { R32[self.0 as usize] }
    }

    #[inline]
    pub const fn r64(self) -> &'static str {
        self.name(true)
    }

    #[inline]
    pub const fn r32(self) -> &'static str {
        self.name(false)
    }

    #[inline]
    pub const fn r16(self) -> &'static str {
        const R16: [&str; 16] = [
            "ax", "cx", "dx", "bx", "sp", "bp", "si", "di",
            "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w",
        ];
        R16[self.0 as usize]
    }

    #[inline]
    pub const fn r8(self) -> &'static str {
        const R8: [&str; 16] = [
            "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil",
            "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b",
        ];
        R8[self.0 as usize]
    }
}

/// 128-bit XMM register (`XMM0..=XMM15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Xmm(pub u8);

impl Xmm {
    pub const XMM0: Self = Self(0);
    pub const XMM1: Self = Self(1);
    pub const XMM2: Self = Self(2);
    pub const XMM3: Self = Self(3);
    pub const XMM4: Self = Self(4);
    pub const XMM5: Self = Self(5);
    pub const XMM6: Self = Self(6);
    pub const XMM7: Self = Self(7);
    pub const XMM8: Self = Self(8);
    pub const XMM15: Self = Self(15);

    #[inline]
    pub const fn low3(self) -> u8 {
        self.0 & 7
    }

    #[inline]
    pub const fn hi(self) -> bool {
        self.0 >= 8
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        const X: [&str; 16] = [
            "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
            "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
        ];
        X[self.0 as usize]
    }

    #[inline]
    pub const fn ymm_name(self) -> &'static str {
        const Y: [&str; 16] = [
            "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
            "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
        ];
        Y[self.0 as usize]
    }
}

/// x86-64 condition code (low nibble of `0x70+cc` / `0x0F 0x80+cc` / `0x0F 0x90+cc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    B = 0x2,  // unsigned <
    Ae = 0x3, // unsigned >=
    E = 0x4,  // ==
    Ne = 0x5, // !=
    Be = 0x6, // unsigned <=
    A = 0x7,  // unsigned >
    P = 0xA,  // parity (PF=1, NaN after ucomisd/ucomiss)
    Np = 0xB, // no parity (PF=0, ordered after ucomisd/ucomiss)
    L = 0xC,  // signed <
    Ge = 0xD, // signed >=
    Le = 0xE, // signed <=
    G = 0xF,  // signed >
}

impl Cond {
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Cond::B => Cond::Ae,
            Cond::Ae => Cond::B,
            Cond::E => Cond::Ne,
            Cond::Ne => Cond::E,
            Cond::Be => Cond::A,
            Cond::A => Cond::Be,
            Cond::P => Cond::Np,
            Cond::Np => Cond::P,
            Cond::L => Cond::Ge,
            Cond::Ge => Cond::L,
            Cond::Le => Cond::G,
            Cond::G => Cond::Le,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Cond::B => "b",
            Cond::Ae => "ae",
            Cond::E => "e",
            Cond::Ne => "ne",
            Cond::Be => "be",
            Cond::A => "a",
            Cond::P => "p",
            Cond::Np => "np",
            Cond::L => "l",
            Cond::Ge => "ge",
            Cond::Le => "le",
            Cond::G => "g",
        }
    }
}

/// Memory addressing operand: `[base + index*scale + disp]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mem {
    pub base: Gpr,
    pub index: Option<(Gpr, u8)>, // scale ∈ {1, 2, 4, 8}
    pub disp: i32,
}

impl std::fmt::Display for Mem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}", self.base.r64())?;
        if let Some((idx, scale)) = self.index {
            if scale == 1 {
                write!(f, " + {}", idx.r64())?;
            } else {
                write!(f, " + {}*{scale}", idx.r64())?;
            }
        }
        if self.disp > 0 {
            write!(f, " + {}", self.disp)?;
        } else if self.disp < 0 {
            write!(f, " - {}", -(self.disp as i64))?;
        }
        f.write_str("]")
    }
}

macro_rules! asm {
    ($enc:expr, $($arg:tt)*) => {
        if $enc.buf.asm_enabled() {
            $enc.buf.push_asm(format_args!($($arg)*));
        }
    };
}

impl Mem {
    #[inline]
    pub const fn base_disp(base: Gpr, disp: i32) -> Self {
        Self {
            base,
            index: None,
            disp,
        }
    }

    #[inline]
    pub const fn sib(base: Gpr, index: Gpr, scale: u8, disp: i32) -> Self {
        Self {
            base,
            index: Some((index, scale)),
            disp,
        }
    }
}

/// Pure x86-64 instruction emitter writing into a `CodeBuf`.
pub struct X64Enc<'a> {
    pub buf: &'a mut CodeBuf,
}

impl<'a> X64Enc<'a> {
    #[inline]
    pub fn new(buf: &'a mut CodeBuf) -> Self {
        Self { buf }
    }

    fn emit_rex(&mut self, w: bool, r: bool, x: bool, b: bool) {
        let byte = 0x40 | ((w as u8) << 3) | ((r as u8) << 2) | ((x as u8) << 1) | (b as u8);
        if byte != 0x40 {
            self.buf.emit_u8(byte);
        }
    }

    fn emit_rex_always(&mut self, w: bool, r: bool, x: bool, b: bool) {
        let byte = 0x40 | ((w as u8) << 3) | ((r as u8) << 2) | ((x as u8) << 1) | (b as u8);
        self.buf.emit_u8(byte);
    }

    #[inline]
    fn emit_modrm(&mut self, md: u8, reg: u8, rm: u8) {
        self.buf
            .emit_u8(((md & 3) << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    /// Emits REX (if needed) + opcode slice + ModRM + optional SIB + displacement.
    fn emit_mem_op(&mut self, w: bool, opcodes: &[u8], reg: u8, reg_hi: bool, mem: Mem) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_rex(w, reg_hi, idx_hi, mem.base.hi());
        self.buf.emit_bytes(opcodes);
        self.emit_mem_modrm(reg & 7, mem);
    }

    fn emit_mem_modrm(&mut self, reg_low3: u8, mem: Mem) {
        let needs_disp0_override = mem.base.low3() == 5; // RBP / R13 cannot use mod=00 without disp
        let (md, disp_len) = if mem.disp == 0 && !needs_disp0_override {
            (0b00, 0)
        } else if (-128..=127).contains(&mem.disp) {
            (0b01, 1)
        } else {
            (0b10, 4)
        };

        if let Some((index, scale)) = mem.index {
            assert!(index != Gpr::RSP, "x86-64 cannot use RSP as SIB index");
            let ss = match scale {
                1 => 0,
                2 => 1,
                4 => 2,
                8 => 3,
                _ => panic!("invalid SIB scale {scale}"),
            };
            self.emit_modrm(md, reg_low3, 4);
            self.buf
                .emit_u8((ss << 6) | (index.low3() << 3) | mem.base.low3());
        } else if mem.base.low3() == 4 {
            // RSP / R12 requires SIB byte (0x24 = scale 1, no index, base RSP/R12)
            self.emit_modrm(md, reg_low3, 4);
            self.buf.emit_u8(0x24);
        } else {
            self.emit_modrm(md, reg_low3, mem.base.low3());
        }

        match disp_len {
            0 => {}
            1 => self.buf.emit_u8(mem.disp as i8 as u8),
            4 => self.buf.emit_u32(mem.disp as u32),
            _ => unreachable!(),
        }
    }

    // --- Moves & Loads/Stores ---

    pub fn mov(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.emit_rex(is_64, src.hi(), false, dst.hi());
        self.buf.emit_u8(0x89);
        self.emit_modrm(0b11, src.low3(), dst.low3());
        asm!(self, "mov {}, {}", dst.name(is_64), src.name(is_64));
    }

    pub fn mov_imm32(&mut self, dst: Gpr, imm: u32) {
        self.emit_rex(false, false, false, dst.hi());
        self.buf.emit_u8(0xB8 + dst.low3());
        self.buf.emit_u32(imm);
        asm!(self, "mov {}, 0x{:x}", dst.r32(), imm);
    }

    pub fn mov_imm64(&mut self, dst: Gpr, imm: u64) {
        if imm == 0 {
            self.xor(false, dst, dst);
        } else if imm <= u32::MAX as u64 {
            self.mov_imm32(dst, imm as u32);
        } else if (imm as i64) >= i32::MIN as i64 && (imm as i64) <= i32::MAX as i64 {
            // Sign-extended 32-bit immediate (REX.W C7 /0 id)
            self.emit_rex(true, false, false, dst.hi());
            self.buf.emit_u8(0xC7);
            self.emit_modrm(0b11, 0, dst.low3());
            self.buf.emit_u32(imm as i32 as u32);
            asm!(self, "mov {}, {}", dst.r64(), imm as i32);
        } else {
            // Full movabs r64, imm64
            self.emit_rex(true, false, false, dst.hi());
            self.buf.emit_u8(0xB8 + dst.low3());
            self.buf.emit_u64(imm);
            asm!(self, "movabs {}, 0x{:x}", dst.r64(), imm);
        }
    }

    pub fn load(&mut self, is_64: bool, dst: Gpr, mem: Mem) {
        self.emit_mem_op(is_64, &[0x8B], dst.low3(), dst.hi(), mem);
        asm!(self, "mov {}, {}", dst.name(is_64), mem);
    }

    pub fn store(&mut self, is_64: bool, mem: Mem, src: Gpr) {
        self.emit_mem_op(is_64, &[0x89], src.low3(), src.hi(), mem);
        asm!(self, "mov {}, {}", mem, src.name(is_64));
    }

    pub fn lea(&mut self, dst: Gpr, mem: Mem) {
        self.emit_mem_op(true, &[0x8D], dst.low3(), dst.hi(), mem);
        asm!(self, "lea {}, {}", dst.r64(), mem);
    }

    pub fn push(&mut self, r: Gpr) {
        self.emit_rex(false, false, false, r.hi());
        self.buf.emit_u8(0x50 + r.low3());
        asm!(self, "push {}", r.r64());
    }

    pub fn pop(&mut self, r: Gpr) {
        self.emit_rex(false, false, false, r.hi());
        self.buf.emit_u8(0x58 + r.low3());
        asm!(self, "pop {}", r.r64());
    }

    pub fn rep_movsb(&mut self) {
        self.buf.emit_u8(0xF3);
        self.buf.emit_u8(0xA4);
        asm!(self, "rep movsb");
    }

    pub fn rep_stosb(&mut self) {
        self.buf.emit_u8(0xF3);
        self.buf.emit_u8(0xAA);
        asm!(self, "rep stosb");
    }

    // --- Integer ALU ---

    fn alu_rr(&mut self, is_64: bool, op: u8, dst: Gpr, src: Gpr) {
        self.emit_rex(is_64, src.hi(), false, dst.hi());
        self.buf.emit_u8(op);
        self.emit_modrm(0b11, src.low3(), dst.low3());
    }

    fn alu_ri(&mut self, is_64: bool, ext: u8, dst: Gpr, imm: i32) {
        self.emit_rex(is_64, false, false, dst.hi());
        if (-128..=127).contains(&imm) {
            self.buf.emit_u8(0x83);
            self.emit_modrm(0b11, ext, dst.low3());
            self.buf.emit_u8(imm as i8 as u8);
        } else {
            self.buf.emit_u8(0x81);
            self.emit_modrm(0b11, ext, dst.low3());
            self.buf.emit_u32(imm as u32);
        }
    }

    pub fn add(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.alu_rr(is_64, 0x01, dst, src);
        asm!(self, "add {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn add_imm(&mut self, is_64: bool, dst: Gpr, imm: i32) {
        self.alu_ri(is_64, 0, dst, imm);
        asm!(self, "add {}, {}", dst.name(is_64), imm);
    }
    pub fn sub(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.alu_rr(is_64, 0x29, dst, src);
        asm!(self, "sub {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn sub_imm(&mut self, is_64: bool, dst: Gpr, imm: i32) {
        self.alu_ri(is_64, 5, dst, imm);
        asm!(self, "sub {}, {}", dst.name(is_64), imm);
    }
    pub fn and(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.alu_rr(is_64, 0x21, dst, src);
        asm!(self, "and {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn and_imm(&mut self, is_64: bool, dst: Gpr, imm: i32) {
        self.alu_ri(is_64, 4, dst, imm);
        asm!(self, "and {}, {}", dst.name(is_64), imm);
    }
    pub fn or(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.alu_rr(is_64, 0x09, dst, src);
        asm!(self, "or {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn or_imm(&mut self, is_64: bool, dst: Gpr, imm: i32) {
        self.alu_ri(is_64, 1, dst, imm);
        asm!(self, "or {}, {}", dst.name(is_64), imm);
    }
    pub fn xor(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.alu_rr(is_64, 0x31, dst, src);
        asm!(self, "xor {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn xor_imm(&mut self, is_64: bool, dst: Gpr, imm: i32) {
        self.alu_ri(is_64, 6, dst, imm);
        asm!(self, "xor {}, {}", dst.name(is_64), imm);
    }
    pub fn bsf(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.emit_rex(is_64, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xBC]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "bsf {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn bsr(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.emit_rex(is_64, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xBD]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "bsr {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn cmove(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.emit_rex(is_64, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x44]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "cmove {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn cmovne(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.emit_rex(is_64, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x45]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "cmovne {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn cmovcc(&mut self, is_64: bool, cond: Cond, dst: Gpr, src: Gpr) {
        self.emit_rex(is_64, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x40 + (cond as u8)]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "cmov{} {}, {}", cond.name(), dst.name(is_64), src.name(is_64));
    }
    /// VEX.128.66.0F38.W0/W1 A8/A9 /r: `dst = dst * src1 + src2`.
    pub fn vfmadd213(&mut self, scalar: bool, is_f64: bool, dst: Xmm, src1: Xmm, src2: Xmm) {
        let r = if dst.hi() { 0u8 } else { 1u8 };
        let b = if src2.hi() { 0u8 } else { 1u8 };
        let w = if is_f64 { 1u8 } else { 0u8 };
        let vvvv = (!src1.0) & 0x0F;
        self.buf.emit_u8(0xC4);
        self.buf.emit_u8((r << 7) | (1 << 6) | (b << 5) | 0x02);
        self.buf.emit_u8((w << 7) | (vvvv << 3) | 0x01);
        self.buf.emit_u8(if scalar { 0xA9 } else { 0xA8 });
        self.emit_modrm(0b11, dst.low3(), src2.low3());
        let mnem = match (scalar, is_f64) {
            (false, false) => "vfmadd213ps",
            (false, true) => "vfmadd213pd",
            (true, false) => "vfmadd213ss",
            (true, true) => "vfmadd213sd",
        };
        asm!(self, "{} {}, {}, {}", mnem, dst.name(), src1.name(), src2.name());
    }
    #[inline]
    fn emit_vex3(
        &mut self,
        map: u8,
        pp: u8,
        l: bool,
        w: bool,
        r_hi: bool,
        x_hi: bool,
        b_hi: bool,
        vvvv: u8,
    ) {
        let r = if r_hi { 0u8 } else { 1u8 };
        let x = if x_hi { 0u8 } else { 1u8 };
        let b = if b_hi { 0u8 } else { 1u8 };
        let b1 = (r << 7) | (x << 6) | (b << 5) | (map & 0x1F);
        let b2 = ((w as u8) << 7) | (((!vvvv) & 0x0F) << 3) | ((l as u8) << 2) | (pp & 0x03);
        self.buf.emit_bytes(&[0xC4, b1, b2]);
    }
    pub fn vzeroupper(&mut self) {
        self.buf.emit_bytes(&[0xC5, 0xF8, 0x77]);
        asm!(self, "vzeroupper");
    }
    pub fn vmovups256_load(&mut self, dst: Xmm, mem: Mem) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_vex3(1, 0, true, false, dst.hi(), idx_hi, mem.base.hi(), 0);
        self.buf.emit_u8(0x10);
        self.emit_mem_modrm(dst.low3(), mem);
        asm!(self, "vmovups {}, {}", dst.ymm_name(), mem);
    }
    pub fn vmovups256_store(&mut self, mem: Mem, src: Xmm) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_vex3(1, 0, true, false, src.hi(), idx_hi, mem.base.hi(), 0);
        self.buf.emit_u8(0x11);
        self.emit_mem_modrm(src.low3(), mem);
        asm!(self, "vmovups {}, {}", mem, src.ymm_name());
    }
    pub fn vmovdqu128_load(&mut self, dst: Xmm, mem: Mem) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_vex3(1, 2, false, false, dst.hi(), idx_hi, mem.base.hi(), 0);
        self.buf.emit_u8(0x6F);
        self.emit_mem_modrm(dst.low3(), mem);
        asm!(self, "vmovdqu {}, {}", dst.name(), mem);
    }
    pub fn vmovdqu128_store(&mut self, mem: Mem, src: Xmm) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_vex3(1, 2, false, false, src.hi(), idx_hi, mem.base.hi(), 0);
        self.buf.emit_u8(0x7F);
        self.emit_mem_modrm(src.low3(), mem);
        asm!(self, "vmovdqu {}, {}", mem, src.name());
    }
    pub fn vmovdqu256_load(&mut self, dst: Xmm, mem: Mem) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_vex3(1, 2, true, false, dst.hi(), idx_hi, mem.base.hi(), 0);
        self.buf.emit_u8(0x6F);
        self.emit_mem_modrm(dst.low3(), mem);
        asm!(self, "vmovdqu {}, {}", dst.ymm_name(), mem);
    }
    pub fn vmovdqu256_store(&mut self, mem: Mem, src: Xmm) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_vex3(1, 2, true, false, src.hi(), idx_hi, mem.base.hi(), 0);
        self.buf.emit_u8(0x7F);
        self.emit_mem_modrm(src.low3(), mem);
        asm!(self, "vmovdqu {}, {}", mem, src.ymm_name());
    }
    pub fn vmovntdq256_store(&mut self, mem: Mem, src: Xmm) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_vex3(1, 1, true, false, src.hi(), idx_hi, mem.base.hi(), 0);
        self.buf.emit_u8(0xE7);
        self.emit_mem_modrm(src.low3(), mem);
        asm!(self, "vmovntdq {}, {}", mem, src.ymm_name());
    }
    pub fn vmovaps256(&mut self, dst: Xmm, src: Xmm) {
        self.emit_vex3(1, 0, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x28);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vmovaps {}, {}", dst.ymm_name(), src.ymm_name());
    }
    pub fn vbroadcastss256(&mut self, dst: Xmm, src: Xmm) {
        self.emit_vex3(2, 1, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x18);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vbroadcastss {}, {}", dst.ymm_name(), src.name());
    }
    pub fn vbroadcastss256_mem(&mut self, dst: Xmm, mem: Mem) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_vex3(2, 1, true, false, dst.hi(), idx_hi, mem.base.hi(), 0);
        self.buf.emit_u8(0x18);
        self.emit_mem_modrm(dst.low3(), mem);
        asm!(self, "vbroadcastss {}, {}", dst.ymm_name(), mem);
    }
    pub fn vbroadcastsd256(&mut self, dst: Xmm, src: Xmm) {
        self.emit_vex3(2, 1, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x19);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vbroadcastsd {}, {}", dst.ymm_name(), src.name());
    }
    pub fn vbroadcastsd256_mem(&mut self, dst: Xmm, mem: Mem) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_vex3(2, 1, true, false, dst.hi(), idx_hi, mem.base.hi(), 0);
        self.buf.emit_u8(0x19);
        self.emit_mem_modrm(dst.low3(), mem);
        asm!(self, "vbroadcastsd {}, {}", dst.ymm_name(), mem);
    }
    pub fn vpbroadcast256(&mut self, opcode: u8, mnem: &str, dst: Xmm, src: Xmm) {
        self.emit_vex3(2, 1, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(opcode);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "{mnem} {}, {}", dst.ymm_name(), src.name());
    }
    pub fn vmovq_gx(&mut self, dst: Xmm, src: Gpr) {
        self.emit_vex3(1, 1, false, true, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x6E);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vmovq {}, {}", dst.name(), src.name(true));
    }
    pub fn vpinsrq(&mut self, dst: Xmm, src1: Xmm, src2: Gpr, imm: u8) {
        self.emit_vex3(3, 1, false, true, dst.hi(), false, src2.hi(), src1.0);
        self.buf.emit_u8(0x22);
        self.emit_modrm(0b11, dst.low3(), src2.low3());
        self.buf.emit_u8(imm);
        asm!(self, "vpinsrq {}, {}, {}, {}", dst.name(), src1.name(), src2.name(true), imm);
    }
    pub fn vex256_rrr(
        &mut self,
        map: u8,
        pp: u8,
        opcode: u8,
        dst: Xmm,
        src1: Xmm,
        src2: Xmm,
        mnem: &str,
    ) {
        self.emit_vex3(map, pp, true, false, dst.hi(), false, src2.hi(), src1.0);
        self.buf.emit_u8(opcode);
        self.emit_modrm(0b11, dst.low3(), src2.low3());
        asm!(
            self,
            "{mnem} {}, {}, {}",
            dst.ymm_name(),
            src1.ymm_name(),
            src2.ymm_name()
        );
    }
    pub fn vex256_shift_imm(
        &mut self,
        opcode: u8,
        ext: u8,
        dst: Xmm,
        src: Xmm,
        imm: u8,
        mnem: &str,
    ) {
        self.emit_vex3(1, 1, true, false, false, false, src.hi(), dst.0);
        self.buf.emit_u8(opcode);
        self.emit_modrm(0b11, ext, src.low3());
        self.buf.emit_u8(imm);
        asm!(self, "{mnem} {}, {}, {}", dst.ymm_name(), src.ymm_name(), imm);
    }
    pub fn vsqrtps256(&mut self, dst: Xmm, src: Xmm) {
        self.emit_vex3(1, 0, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x51);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vsqrtps {}, {}", dst.ymm_name(), src.ymm_name());
    }
    pub fn vsqrtpd256(&mut self, dst: Xmm, src: Xmm) {
        self.emit_vex3(1, 1, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x51);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vsqrtpd {}, {}", dst.ymm_name(), src.ymm_name());
    }
    pub fn vpabsb256(&mut self, dst: Xmm, src: Xmm) {
        self.emit_vex3(2, 1, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x1C);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vpabsb {}, {}", dst.ymm_name(), src.ymm_name());
    }
    pub fn vcvtdq2ps256(&mut self, dst: Xmm, src: Xmm) {
        self.emit_vex3(1, 0, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x5B);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vcvtdq2ps {}, {}", dst.ymm_name(), src.ymm_name());
    }
    pub fn vcvttps2dq256(&mut self, dst: Xmm, src: Xmm) {
        self.emit_vex3(1, 2, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x5B);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vcvttps2dq {}, {}", dst.ymm_name(), src.ymm_name());
    }
    pub fn vpabsw256(&mut self, dst: Xmm, src: Xmm) {
        self.emit_vex3(2, 1, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x1D);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vpabsw {}, {}", dst.ymm_name(), src.ymm_name());
    }
    pub fn vpabsd256(&mut self, dst: Xmm, src: Xmm) {
        self.emit_vex3(2, 1, true, false, dst.hi(), false, src.hi(), 0);
        self.buf.emit_u8(0x1E);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "vpabsd {}, {}", dst.ymm_name(), src.ymm_name());
    }
    pub fn vcmpps256(&mut self, dst: Xmm, src1: Xmm, src2: Xmm, imm: u8) {
        self.emit_vex3(1, 0, true, false, dst.hi(), false, src2.hi(), src1.0);
        self.buf.emit_u8(0xC2);
        self.emit_modrm(0b11, dst.low3(), src2.low3());
        self.buf.emit_u8(imm);
        asm!(
            self,
            "vcmpps {}, {}, {}, {}",
            dst.ymm_name(),
            src1.ymm_name(),
            src2.ymm_name(),
            imm
        );
    }
    pub fn vblendvps256(&mut self, dst: Xmm, src1: Xmm, src2: Xmm, mask: Xmm) {
        self.emit_vex3(3, 1, true, false, dst.hi(), false, src2.hi(), src1.0);
        self.buf.emit_u8(0x4A);
        self.emit_modrm(0b11, dst.low3(), src2.low3());
        self.buf.emit_u8(mask.0 << 4);
        asm!(
            self,
            "vblendvps {}, {}, {}, {}",
            dst.ymm_name(),
            src1.ymm_name(),
            src2.ymm_name(),
            mask.ymm_name()
        );
    }
    pub fn vfmadd213ps256(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.emit_vex3(2, 1, true, false, dst.hi(), false, src2.hi(), src1.0);
        self.buf.emit_u8(0xA8);
        self.emit_modrm(0b11, dst.low3(), src2.low3());
        asm!(
            self,
            "vfmadd213ps {}, {}, {}",
            dst.ymm_name(),
            src1.ymm_name(),
            src2.ymm_name()
        );
    }
    pub fn vfmadd213pd256(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.emit_vex3(2, 1, true, true, dst.hi(), false, src2.hi(), src1.0);
        self.buf.emit_u8(0xA8);
        self.emit_modrm(0b11, dst.low3(), src2.low3());
        asm!(
            self,
            "vfmadd213pd {}, {}, {}",
            dst.ymm_name(),
            src1.ymm_name(),
            src2.ymm_name()
        );
    }
    pub fn vex256_rrr_w1(
        &mut self,
        map: u8,
        pp: u8,
        opcode: u8,
        dst: Xmm,
        src1: Xmm,
        src2: Xmm,
        mnem: &str,
    ) {
        self.emit_vex3(map, pp, true, true, dst.hi(), false, src2.hi(), src1.0);
        self.buf.emit_u8(opcode);
        self.emit_modrm(0b11, dst.low3(), src2.low3());
        asm!(
            self,
            "{mnem} {}, {}, {}",
            dst.ymm_name(),
            src1.ymm_name(),
            src2.ymm_name()
        );
    }
    pub fn vinserti128(&mut self, dst: Xmm, src1: Xmm, src2: Xmm, imm: u8) {
        self.emit_vex3(3, 1, true, false, dst.hi(), false, src2.hi(), src1.0);
        self.buf.emit_u8(0x38);
        self.emit_modrm(0b11, dst.low3(), src2.low3());
        self.buf.emit_u8(imm);
        asm!(
            self,
            "vinserti128 {}, {}, {}, {}",
            dst.ymm_name(),
            src1.ymm_name(),
            src2.name(),
            imm
        );
    }
    pub fn vpxor256_mem(&mut self, dst: Xmm, src1: Xmm, mem: Mem) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        self.emit_vex3(1, 1, true, false, dst.hi(), idx_hi, mem.base.hi(), src1.0);
        self.buf.emit_u8(0xEF);
        self.emit_mem_modrm(dst.low3(), mem);
        asm!(self, "vpxor {}, {}, {}", dst.ymm_name(), src1.ymm_name(), mem);
    }
    pub fn popcnt(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.buf.emit_u8(0xF3);
        self.emit_rex(is_64, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xB8]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "popcnt {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn cmp(&mut self, is_64: bool, lhs: Gpr, rhs: Gpr) {
        self.alu_rr(is_64, 0x39, lhs, rhs);
        asm!(self, "cmp {}, {}", lhs.name(is_64), rhs.name(is_64));
    }
    pub fn cmp_imm(&mut self, is_64: bool, lhs: Gpr, imm: i32) {
        self.alu_ri(is_64, 7, lhs, imm);
        asm!(self, "cmp {}, {}", lhs.name(is_64), imm);
    }
    pub fn test(&mut self, is_64: bool, lhs: Gpr, rhs: Gpr) {
        self.alu_rr(is_64, 0x85, lhs, rhs);
        asm!(self, "test {}, {}", lhs.name(is_64), rhs.name(is_64));
    }

    pub fn imul(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.emit_rex(is_64, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xAF]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "imul {}, {}", dst.name(is_64), src.name(is_64));
    }
    pub fn imul_imm32(&mut self, is_64: bool, dst: Gpr, src: Gpr, imm: i32) {
        self.emit_rex(is_64, dst.hi(), false, src.hi());
        self.buf.emit_u8(0x69);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        self.buf.emit_u32(imm as u32);
        asm!(
            self,
            "imul {}, {}, 0x{:x}",
            dst.name(is_64),
            src.name(is_64),
            imm as u32
        );
    }

    pub fn neg(&mut self, is_64: bool, dst: Gpr) {
        self.emit_rex(is_64, false, false, dst.hi());
        self.buf.emit_u8(0xF7);
        self.emit_modrm(0b11, 3, dst.low3());
        asm!(self, "neg {}", dst.name(is_64));
    }

    pub fn not(&mut self, is_64: bool, dst: Gpr) {
        self.emit_rex(is_64, false, false, dst.hi());
        self.buf.emit_u8(0xF7);
        self.emit_modrm(0b11, 2, dst.low3());
        asm!(self, "not {}", dst.name(is_64));
    }

    pub fn cqo(&mut self) {
        self.buf.emit_bytes(&[0x48, 0x99]);
        asm!(self, "cqo");
    }

    pub fn cdq(&mut self) {
        self.buf.emit_u8(0x99);
        asm!(self, "cdq");
    }

    pub fn idiv(&mut self, is_64: bool, divisor: Gpr) {
        self.emit_rex(is_64, false, false, divisor.hi());
        self.buf.emit_u8(0xF7);
        self.emit_modrm(0b11, 7, divisor.low3());
        asm!(self, "idiv {}", divisor.name(is_64));
    }

    pub fn div(&mut self, is_64: bool, divisor: Gpr) {
        self.emit_rex(is_64, false, false, divisor.hi());
        self.buf.emit_u8(0xF7);
        self.emit_modrm(0b11, 6, divisor.low3());
        asm!(self, "div {}", divisor.name(is_64));
    }

    pub fn shl_cl(&mut self, is_64: bool, dst: Gpr) {
        self.emit_rex(is_64, false, false, dst.hi());
        self.buf.emit_u8(0xD3);
        self.emit_modrm(0b11, 4, dst.low3());
        asm!(self, "shl {}, cl", dst.name(is_64));
    }

    pub fn shr_cl(&mut self, is_64: bool, dst: Gpr) {
        self.emit_rex(is_64, false, false, dst.hi());
        self.buf.emit_u8(0xD3);
        self.emit_modrm(0b11, 5, dst.low3());
        asm!(self, "shr {}, cl", dst.name(is_64));
    }

    pub fn sar_cl(&mut self, is_64: bool, dst: Gpr) {
        self.emit_rex(is_64, false, false, dst.hi());
        self.buf.emit_u8(0xD3);
        self.emit_modrm(0b11, 7, dst.low3());
        asm!(self, "sar {}, cl", dst.name(is_64));
    }

    pub fn shl_imm(&mut self, is_64: bool, dst: Gpr, imm: u8) {
        self.emit_rex(is_64, false, false, dst.hi());
        self.buf.emit_u8(0xC1);
        self.emit_modrm(0b11, 4, dst.low3());
        self.buf.emit_u8(imm);
        asm!(self, "shl {}, {}", dst.name(is_64), imm);
    }

    pub fn shr_imm(&mut self, is_64: bool, dst: Gpr, imm: u8) {
        self.emit_rex(is_64, false, false, dst.hi());
        self.buf.emit_u8(0xC1);
        self.emit_modrm(0b11, 5, dst.low3());
        self.buf.emit_u8(imm);
        asm!(self, "shr {}, {}", dst.name(is_64), imm);
    }

    pub fn sar_imm(&mut self, is_64: bool, dst: Gpr, imm: u8) {
        self.emit_rex(is_64, false, false, dst.hi());
        self.buf.emit_u8(0xC1);
        self.emit_modrm(0b11, 7, dst.low3());
        self.buf.emit_u8(imm);
        asm!(self, "sar {}, {}", dst.name(is_64), imm);
    }

    pub fn setcc(&mut self, cond: Cond, dst: Gpr) {
        // Needs REX prefix for spl/bpl/sil/dil (regs 4..7) or r8b..r15b (regs 8..15).
        if dst.0 >= 4 {
            self.emit_rex_always(false, false, false, dst.hi());
        }
        self.buf.emit_bytes(&[0x0F, 0x90 + (cond as u8)]);
        self.emit_modrm(0b11, 0, dst.low3());
        asm!(self, "set{} {}", cond.name(), dst.r8());
    }

    pub fn movzx_r8(&mut self, dst: Gpr, src: Gpr) {
        if dst.hi() || src.0 >= 4 {
            self.emit_rex_always(false, dst.hi(), false, src.hi());
        }
        self.buf.emit_bytes(&[0x0F, 0xB6]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "movzx {}, {}", dst.r32(), src.r8());
    }

    pub fn movzx_r16(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xB7]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "movzx {}, {}", dst.r32(), src.r16());
    }

    pub fn movsx_r8(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        if is_64 || dst.hi() || src.0 >= 4 {
            self.emit_rex_always(is_64, dst.hi(), false, src.hi());
        }
        self.buf.emit_bytes(&[0x0F, 0xBE]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "movsx {}, {}", dst.name(is_64), src.r8());
    }

    pub fn movsx_r16(&mut self, is_64: bool, dst: Gpr, src: Gpr) {
        self.emit_rex(is_64, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xBF]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "movsx {}, {}", dst.name(is_64), src.r16());
    }

    // --- Control Flow ---

    pub fn jmp(&mut self, label: Label) {
        self.buf.emit_u8(0xE9);
        let off = self.buf.len() as u32;
        self.buf.emit_u32(0);
        self.buf.add_fixup(off, label, FixupKind::X86Rel32);
        asm!(self, "jmp .L{}", label.0);
    }

    pub fn jcc(&mut self, cond: Cond, label: Label) {
        self.buf.emit_bytes(&[0x0F, 0x80 + (cond as u8)]);
        let off = self.buf.len() as u32;
        self.buf.emit_u32(0);
        self.buf.add_fixup(off, label, FixupKind::X86Rel32);
        asm!(self, "j{} .L{}", cond.name(), label.0);
    }

    pub fn call_reloc(&mut self, target_fn: u32) {
        self.buf.emit_u8(0xE8);
        let off = self.buf.len() as u32;
        self.buf.emit_u32(0);
        self.buf.add_reloc(off, target_fn, RelocKind::X86Rel32);
        asm!(self, "call @fn#{}", target_fn);
    }

    pub fn call_runtime_reloc(&mut self, rt_id: u32) {
        self.buf.emit_u8(0xE8);
        let off = self.buf.len() as u32;
        self.buf.emit_u32(0);
        self.buf.add_reloc(off, rt_id, RelocKind::X86RuntimeRel32);
        if self.buf.asm_enabled() {
            let sym = crate::runtime::RuntimeFn::from_u16(rt_id as u16)
                .map(|r| r.symbol_name())
                .unwrap_or("rt_unknown");
            self.buf.push_asm(format_args!("call {sym}"));
        }
    }

    pub fn jmp_reloc(&mut self, target_fn: u32) {
        self.buf.emit_u8(0xE9);
        let off = self.buf.len() as u32;
        self.buf.emit_u32(0);
        self.buf.add_reloc(off, target_fn, RelocKind::X86Rel32);
        asm!(self, "jmp @fn#{}", target_fn);
    }

    pub fn call_reg(&mut self, target: Gpr) {
        self.emit_rex(false, false, false, target.hi());
        self.buf.emit_u8(0xFF);
        self.emit_modrm(0b11, 2, target.low3());
        asm!(self, "call {}", target.r64());
    }

    pub fn jmp_reg(&mut self, target: Gpr) {
        self.emit_rex(false, false, false, target.hi());
        self.buf.emit_u8(0xFF);
        self.emit_modrm(0b11, 4, target.low3());
        asm!(self, "jmp {}", target.r64());
    }

    pub fn ret(&mut self) {
        self.buf.emit_u8(0xC3);
        asm!(self, "ret");
    }

    pub fn ud2(&mut self) {
        self.buf.emit_bytes(&[0x0F, 0x0B]);
        asm!(self, "ud2");
    }

    // --- Scalar SSE2 (f64 = 0xF2 prefix, f32 = 0xF3 prefix) ---

    fn sse_fp_rr(&mut self, is_f64: bool, op: u8, dst: Xmm, src: Xmm) {
        self.buf.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, op]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
    }

    pub fn movfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_fp_rr(is_f64, 0x10, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "movsd" } else { "movss" }, dst.name(), src.name());
    }
    pub fn addfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_fp_rr(is_f64, 0x58, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "addsd" } else { "addss" }, dst.name(), src.name());
    }
    pub fn subfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_fp_rr(is_f64, 0x5C, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "subsd" } else { "subss" }, dst.name(), src.name());
    }
    pub fn mulfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_fp_rr(is_f64, 0x59, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "mulsd" } else { "mulss" }, dst.name(), src.name());
    }
    pub fn divfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_fp_rr(is_f64, 0x5E, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "divsd" } else { "divss" }, dst.name(), src.name());
    }
    pub fn minfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_fp_rr(is_f64, 0x5D, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "minsd" } else { "minss" }, dst.name(), src.name());
    }
    pub fn maxfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_fp_rr(is_f64, 0x5F, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "maxsd" } else { "maxss" }, dst.name(), src.name());
    }

    pub fn ucomisd(&mut self, lhs: Xmm, rhs: Xmm) {
        self.buf.emit_u8(0x66);
        self.emit_rex(false, lhs.hi(), false, rhs.hi());
        self.buf.emit_bytes(&[0x0F, 0x2E]);
        self.emit_modrm(0b11, lhs.low3(), rhs.low3());
        asm!(self, "ucomisd {}, {}", lhs.name(), rhs.name());
    }

    pub fn ucomiss(&mut self, lhs: Xmm, rhs: Xmm) {
        self.emit_rex(false, lhs.hi(), false, rhs.hi());
        self.buf.emit_bytes(&[0x0F, 0x2E]);
        self.emit_modrm(0b11, lhs.low3(), rhs.low3());
        asm!(self, "ucomiss {}, {}", lhs.name(), rhs.name());
    }

    pub fn cvtsi2fp(&mut self, src_64: bool, dst_f64: bool, dst: Xmm, src: Gpr) {
        self.buf.emit_u8(if dst_f64 { 0xF2 } else { 0xF3 });
        self.emit_rex(src_64, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x2A]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "{} {}, {}", if dst_f64 { "cvtsi2sd" } else { "cvtsi2ss" }, dst.name(), src.name(src_64));
    }

    pub fn cvttfp2si(&mut self, dst_64: bool, src_f64: bool, dst: Gpr, src: Xmm) {
        self.buf.emit_u8(if src_f64 { 0xF2 } else { 0xF3 });
        self.emit_rex(dst_64, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x2C]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "{} {}, {}", if src_f64 { "cvttsd2si" } else { "cvttss2si" }, dst.name(dst_64), src.name());
    }

    pub fn movq_gx(&mut self, dst: Xmm, src: Gpr) {
        self.buf.emit_u8(0x66);
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x6E]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "movq {}, {}", dst.name(), src.r64());
    }

    pub fn movd_xg(&mut self, is_64: bool, dst: Gpr, src: Xmm) {
        self.buf.emit_u8(0x66);
        self.emit_rex(is_64, src.hi(), false, dst.hi());
        self.buf.emit_bytes(&[0x0F, 0x7E]);
        self.emit_modrm(0b11, src.low3(), dst.low3());
        asm!(self, "{} {}, {}", if is_64 { "movq" } else { "movd" }, dst.name(is_64), src.name());
    }

    pub fn load_fp(&mut self, is_f64: bool, dst: Xmm, mem: Mem) {
        self.buf.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
        self.emit_mem_op(false, &[0x0F, 0x10], dst.low3(), dst.hi(), mem);
        asm!(self, "{} {}, {}", if is_f64 { "movsd" } else { "movss" }, dst.name(), mem);
    }

    pub fn store_fp(&mut self, is_f64: bool, mem: Mem, src: Xmm) {
        self.buf.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
        self.emit_mem_op(false, &[0x0F, 0x11], src.low3(), src.hi(), mem);
        asm!(self, "{} {}, {}", if is_f64 { "movsd" } else { "movss" }, mem, src.name());
    }

    pub fn movsxd(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.buf.emit_u8(0x63);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "movsxd {}, {}", dst.r64(), src.r32());
    }

    pub fn lea_rip_data(&mut self, dst: Gpr, data_id: u32) {
        self.emit_rex(true, dst.hi(), false, false);
        self.buf.emit_u8(0x8D);
        self.emit_modrm(0b00, dst.low3(), 5); // [rip + disp32]
        let off = self.buf.len() as u32;
        self.buf.emit_u32(0);
        self.buf.add_reloc(off, data_id, RelocKind::X86DataRipRel32);
        asm!(self, "lea {}, [rip + @rodata#{}]", dst.r64(), data_id);
    }

    pub fn mov_rip_objc_ref(&mut self, dst: Gpr, data_id: u32, is_class: bool) {
        self.emit_rex(true, dst.hi(), false, false);
        self.buf.emit_u8(0x8B); // mov r64, [rip + disp32]
        self.emit_modrm(0b00, dst.low3(), 5);
        let off = self.buf.len() as u32;
        self.buf.emit_u32(0);
        self.buf.add_reloc(
            off,
            data_id,
            if is_class {
                RelocKind::X86ObjcClassRef
            } else {
                RelocKind::X86ObjcSelRef
            },
        );
        let tag = if is_class { "objc_classref" } else { "objc_selref" };
        asm!(self, "mov {}, [rip + @{}#{}]", dst.r64(), tag, data_id);
    }

    pub fn mov_rip_extern_data(&mut self, dst: Gpr, data_id: u32) {
        self.emit_rex(true, dst.hi(), false, false);
        self.buf.emit_u8(0x8B); // mov r64, [rip + disp32]
        self.emit_modrm(0b00, dst.low3(), 5);
        let off = self.buf.len() as u32;
        self.buf.emit_u32(0);
        self.buf.add_reloc(off, data_id, RelocKind::X86ExternDataGot);
        asm!(self, "mov {}, [rip + @ext_data#{}]", dst.r64(), data_id);
    }

    pub fn lea_rip_fn(&mut self, dst: Gpr, fn_id: u32) {
        self.emit_rex(true, dst.hi(), false, false);
        self.buf.emit_u8(0x8D);
        self.emit_modrm(0b00, dst.low3(), 5); // [rip + disp32]
        let off = self.buf.len() as u32;
        self.buf.emit_u32(0);
        self.buf.add_reloc(off, fn_id, RelocKind::X86FnRipRel32);
        asm!(self, "lea {}, [rip + @fn#{}]", dst.r64(), fn_id);
    }

    pub fn load_u8(&mut self, dst: Gpr, mem: Mem) {
        self.emit_mem_op(false, &[0x0F, 0xB6], dst.low3(), dst.hi(), mem);
        asm!(self, "movzx {}, byte ptr {}", dst.r32(), mem);
    }

    pub fn load_u16(&mut self, dst: Gpr, mem: Mem) {
        self.emit_mem_op(false, &[0x0F, 0xB7], dst.low3(), dst.hi(), mem);
        asm!(self, "movzx {}, word ptr {}", dst.r32(), mem);
    }

    pub fn store_u8(&mut self, mem: Mem, src: Gpr) {
        let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
        if src.0 >= 4 || idx_hi || mem.base.hi() {
            self.emit_rex_always(false, src.hi(), idx_hi, mem.base.hi());
        }
        self.buf.emit_u8(0x88);
        self.emit_mem_modrm(src.low3(), mem);
        asm!(self, "mov byte ptr {}, {}", mem, src.r8());
    }

    pub fn store_u16(&mut self, mem: Mem, src: Gpr) {
        self.buf.emit_u8(0x66);
        self.emit_mem_op(false, &[0x89], src.low3(), src.hi(), mem);
        asm!(self, "mov word ptr {}, {}", mem, src.r16());
    }

    // --- 128-bit SSE2 SIMD (`@simd` & `sys` kernels) ---

    pub fn movups_load(&mut self, dst: Xmm, mem: Mem) {
        self.emit_mem_op(false, &[0x0F, 0x10], dst.low3(), dst.hi(), mem);
        asm!(self, "movups {}, {}", dst.name(), mem);
    }

    pub fn movups_store(&mut self, mem: Mem, src: Xmm) {
        self.emit_mem_op(false, &[0x0F, 0x11], src.low3(), src.hi(), mem);
        asm!(self, "movups {}, {}", mem, src.name());
    }

    pub fn movaps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x28]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "movaps {}, {}", dst.name(), src.name());
    }

    pub fn shufps(&mut self, dst: Xmm, src: Xmm, imm8: u8) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xC6]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        self.buf.emit_u8(imm8);
        asm!(self, "shufps {}, {}, 0x{:x}", dst.name(), src.name(), imm8);
    }

    pub fn addps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x58]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "addps {}, {}", dst.name(), src.name());
    }

    pub fn subps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x5C]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "subps {}, {}", dst.name(), src.name());
    }

    pub fn mulps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x59]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "mulps {}, {}", dst.name(), src.name());
    }

    pub fn divps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x5E]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "divps {}, {}", dst.name(), src.name());
    }

    pub fn paddd(&mut self, dst: Xmm, src: Xmm) {
        self.buf.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xFE]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "paddd {}, {}", dst.name(), src.name());
    }

    pub fn psubd(&mut self, dst: Xmm, src: Xmm) {
        self.buf.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xFA]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "psubd {}, {}", dst.name(), src.name());
    }

    pub fn pcmpeqd(&mut self, dst: Xmm, src: Xmm) {
        self.buf.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x76]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "pcmpeqd {}, {}", dst.name(), src.name());
    }

    pub fn pmovmskb(&mut self, dst: Gpr, src: Xmm) {
        self.buf.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xD7]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "pmovmskb {}, {}", dst.r32(), src.name());
    }

    pub fn cmpps(&mut self, dst: Xmm, src: Xmm, imm8: u8) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0xC2]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        self.buf.emit_u8(imm8);
        asm!(self, "cmpps {}, {}, 0x{:x}", dst.name(), src.name(), imm8);
    }

    pub fn andps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x54]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "andps {}, {}", dst.name(), src.name());
    }

    pub fn orps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x56]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "orps {}, {}", dst.name(), src.name());
    }

    pub fn xorps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x57]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "xorps {}, {}", dst.name(), src.name());
    }

    pub fn movhlps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x12]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "movhlps {}, {}", dst.name(), src.name());
    }

    pub fn cvtss2sd(&mut self, dst: Xmm, src: Xmm) {
        self.buf.emit_u8(0xF3);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x5A]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "cvtss2sd {}, {}", dst.name(), src.name());
    }

    pub fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.buf.emit_u8(0xF2);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x5A]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "cvtsd2ss {}, {}", dst.name(), src.name());
    }

    pub fn sse_rr(
        &mut self,
        prefix: Option<u8>,
        op: &[u8],
        dst: Xmm,
        src: Xmm,
        imm: Option<u8>,
        mn: &str,
    ) {
        if let Some(p) = prefix {
            self.buf.emit_u8(p);
        }
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(op);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        if let Some(i) = imm {
            self.buf.emit_u8(i);
            asm!(self, "{mn} {}, {}, 0x{:x}", dst.name(), src.name(), i);
        } else {
            asm!(self, "{mn} {}, {}", dst.name(), src.name());
        }
    }

    pub fn sse_shift_imm(&mut self, opc: u8, ext: u8, dst: Xmm, imm: u8, mn: &str) {
        self.buf.emit_u8(0x66);
        self.emit_rex(false, false, false, dst.hi());
        self.buf.emit_bytes(&[0x0F, opc]);
        self.emit_modrm(0b11, ext, dst.low3());
        self.buf.emit_u8(imm);
        asm!(self, "{mn} {}, {}", dst.name(), imm);
    }

    pub fn pextrq(&mut self, dst: Gpr, src: Xmm, imm: u8) {
        self.buf.emit_u8(0x66);
        self.emit_rex(true, src.hi(), false, dst.hi());
        self.buf.emit_bytes(&[0x0F, 0x3A, 0x16]);
        self.emit_modrm(0b11, src.low3(), dst.low3());
        self.buf.emit_u8(imm);
        asm!(self, "pextrq {}, {}, {}", dst.r64(), src.name(), imm);
    }

    pub fn pinsrq(&mut self, dst: Xmm, src: Gpr, imm: u8) {
        self.buf.emit_u8(0x66);
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x3A, 0x22]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        self.buf.emit_u8(imm);
        asm!(self, "pinsrq {}, {}, {}", dst.name(), src.r64(), imm);
    }
}

// ---------------------------------------------------------------------------
// Direct IR → x86-64 Machine Code Emitter (SysV / Win64 ABI)
// ---------------------------------------------------------------------------

use crate::config::OptConfig;
use crate::ir::*;
use crate::regalloc::{
    CopyMove, FramePlan, Loc, PReg, RegAllocation, RegClass, RematOp, TargetDesc,
    resolve_parallel_copies,
};

const XS0: Gpr = Gpr::R10;
const XS1: Gpr = Gpr::R11;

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

#[derive(Clone, Copy, Debug)]
struct AddrTerm {
    reg_scale: u8, // 0xFF => none; else low 4 bits = Gpr, high 4 bits = scale (1, 2, 4, 8)
    _pad: u8,
    ver: u16,
    epoch: u16,   // u16::MAX => RSP (invariant across block)
    use_rel: u16, // block-relative inst index
}

impl AddrTerm {
    const NONE: Self = Self {
        reg_scale: 0xFF,
        _pad: 0,
        ver: 0,
        epoch: 0,
        use_rel: 0,
    };

    #[inline(always)]
    const fn is_some(self) -> bool {
        self.reg_scale != 0xFF
    }

    #[inline(always)]
    const fn reg(self) -> Gpr {
        Gpr(self.reg_scale & 0x0F)
    }

    #[inline(always)]
    const fn scale(self) -> u8 {
        self.reg_scale >> 4
    }

    #[inline(always)]
    const fn new(reg: Gpr, scale: u8, ver: u16, epoch: u16, use_rel: u16) -> Self {
        Self {
            reg_scale: (scale << 4) | (reg.0 & 0x0F),
            _pad: 0,
            ver,
            epoch,
            use_rel,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct AddrExpr {
    base: AddrTerm,
    idx: AddrTerm,
    disp: i32,
    uwrites: [u32; 4], // packed `(rel << 4) | gpr`
    child0: u16,       // index into `addr_exprs`, u16::MAX => none
    child1: u16,       // index into `addr_exprs`, u16::MAX => none
    rel: u16,
    folded: u16,
    uwrites_len: u8,
}

impl AddrExpr {
    const NONE: Self = Self {
        base: AddrTerm::NONE,
        idx: AddrTerm::NONE,
        disp: 0,
        uwrites: [0; 4],
        child0: u16::MAX,
        child1: u16::MAX,
        rel: 0,
        folded: 0,
        uwrites_len: 0,
    };
}

/// Reusable scratch buffers for zero-allocation x86-64 code emission.
#[derive(Debug, Default)]
pub struct X64EmitScratch {
    labels: Vec<Label>,
    use_counts: Vec<u32>,
    folded_uses: Vec<u32>,
    order: Vec<usize>,
    tmp_copies: Vec<(Loc, Loc, IrType)>,
    resolved: Vec<CopyMove>,
    pre_prologue_alloc_locs: Vec<Loc>,
    stack_loads: Vec<(Loc, i32, IrType)>,
    cold_traps: Vec<ColdBoundsTrap>,
    trap_files: Vec<(DataId, bool, Label)>,
    block_addr_flags: Vec<u8>,
    addr_exprs: Vec<AddrExpr>,
    addr_skip: Vec<u8>,
    addr_mem: Vec<(u32, Mem)>,
}

#[inline(always)]
fn const_int_of(func: &IrFunc, v: ValueId) -> Option<i64> {
    let ii = *func.val_def.get(v.0 as usize)?;
    if ii != u32::MAX && (ii as usize) < func.insts.len() {
        if let Op::ConstInt(c) = func.insts[ii as usize].op {
            return Some(c);
        }
    }
    None
}

#[inline(always)]
fn vsplat_const_of(func: &IrFunc, v: ValueId) -> Option<i64> {
    let ii = *func.val_def.get(v.0 as usize)?;
    if ii != u32::MAX && (ii as usize) < func.insts.len() {
        if let Op::VSplat(a) = func.insts[ii as usize].op {
            return const_int_of(func, a);
        }
    }
    None
}

#[inline(always)]
fn record_folded_const_use(func: &IrFunc, inst: Inst, folded_uses: &mut [u32]) {
    match inst.op {
        Op::Add(a, b) | Op::And(a, b) | Op::Or(a, b) | Op::Xor(a, b) => {
            let is_64 = inst.ty.is_64();
            if const_int_of(func, b).is_some_and(|c| !is_64 || i32::try_from(c).is_ok()) {
                folded_uses[b.0 as usize] += 1;
            } else if const_int_of(func, a).is_some_and(|c| !is_64 || i32::try_from(c).is_ok()) {
                folded_uses[a.0 as usize] += 1;
            }
        }
        Op::Mul(a, b) => {
            let is_64 = inst.ty.is_64();
            let max_shift = if is_64 { 63u32 } else { 31u32 };
            let ca = const_int_of(func, a);
            let cb = const_int_of(func, b);
            if let Some(c) = cb
                && c > 0
                && (c as u64).is_power_of_two()
                && (1..=max_shift).contains(&(c as u64).trailing_zeros())
            {
                folded_uses[b.0 as usize] += 1;
            } else if let Some(c) = ca
                && c > 0
                && (c as u64).is_power_of_two()
                && (1..=max_shift).contains(&(c as u64).trailing_zeros())
            {
                folded_uses[a.0 as usize] += 1;
            } else if cb.is_some_and(|c| !is_64 || i32::try_from(c).is_ok()) {
                folded_uses[b.0 as usize] += 1;
            } else if ca.is_some_and(|c| !is_64 || i32::try_from(c).is_ok()) {
                folded_uses[a.0 as usize] += 1;
            }
        }
        Op::Sub(_, b) => {
            let is_64 = inst.ty.is_64();
            if const_int_of(func, b).is_some_and(|c| !is_64 || i32::try_from(c).is_ok()) {
                folded_uses[b.0 as usize] += 1;
            }
        }
        Op::ICmp(_, a, b) => {
            let a_64 = func.val_ty(a).is_64();
            if const_int_of(func, b).is_some_and(|c| !a_64 || i32::try_from(c).is_ok()) {
                folded_uses[b.0 as usize] += 1;
            }
        }
        Op::Shl(_, b) | Op::LShr(_, b) | Op::AShr(_, b) => {
            if const_int_of(func, b).is_some() {
                folded_uses[b.0 as usize] += 1;
            }
        }
        Op::TrapBounds { len: b, .. } => {
            if const_int_of(func, b).is_some_and(|c| i32::try_from(c).is_ok()) {
                folded_uses[b.0 as usize] += 1;
            }
        }
        Op::UDiv(_, b) | Op::URem(_, b) if matches!(inst.ty, IrType::I32 | IrType::I64) => {
            if let Some(c) = const_int_of(func, b) {
                let u = c as u64;
                let is_p2 = u > 1
                    && u.is_power_of_two()
                    && (matches!(inst.op, Op::UDiv(..))
                        || !inst.ty.is_64()
                        || (u - 1) <= i32::MAX as u64);
                let is_u32_magic =
                    !inst.ty.is_64() && (c as u32) >= 3 && !(c as u32).is_power_of_two();
                if is_p2 || is_u32_magic {
                    folded_uses[b.0 as usize] += 1;
                }
            }
        }
        _ => {}
    }
}

impl X64EmitScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn emit_x64_with_mode(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    frame: &FramePlan,
    cfg: &OptConfig,
    aot: bool,
    opt_use_counts: Option<&[u32]>,
    scratch: &mut X64EmitScratch,
    buf: &mut CodeBuf,
) -> Result<(), String> {
    buf.clear();
    buf.reserve_bytes(func.insts.len() * 8 + 64);
    let mut abi_target_storage = None;
    let target = if let Some(t) = target.for_func_abi(func.call_conv, false) {
        abi_target_storage.insert(t)
    } else {
        target
    };
    #[cfg(target_arch = "x86_64")]
    let has_fma = std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let has_fma = false;

    let nblocks = func.blocks.len();
    scratch.labels.clear();
    scratch.labels.reserve(nblocks);
    for _ in 0..nblocks {
        scratch.labels.push(buf.new_label());
    }
    scratch.cold_traps.clear();
    scratch.trap_files.clear();

    let nvals = func.value_types.len();
    let do_fold = cfg.addr_folding || cfg.peephole;
    let use_counts: &[u32] = if !do_fold {
        &[]
    } else {
        scratch.folded_uses.clear();
        scratch.folded_uses.resize(nvals, 0);
        if cfg.addr_folding {
            scratch.block_addr_flags.clear();
            scratch.block_addr_flags.resize(nblocks, 0);
        }
        if let Some(uc) = opt_use_counts.filter(|u| u.len() >= nvals) {
            // Zero-rescan handoff: reuse Stage 2's exact use_counts and count immediate-foldable uses via val_def!
            for (bi, b) in func.blocks.iter().enumerate() {
                let mut bf = 0u8;
                for &inst in &func.insts[b.insts_range()] {
                    record_folded_const_use(func, inst, &mut scratch.folded_uses);
                    if cfg.addr_folding && bf != 3 {
                        match inst.op {
                            Op::Load { .. }
                            | Op::LoadMeta { .. }
                            | Op::VolatileLoad { .. }
                            | Op::VLoad { .. }
                            | Op::VLoadExtend { .. }
                            | Op::LoadRelaxed64 { .. }
                            | Op::Store { .. }
                            | Op::VolatileStore { .. }
                            | Op::VStore { .. }
                            | Op::StoreRelaxed64 { .. }
                            | Op::StoreRelease64 { .. }
                            | Op::AtomicOrRelaxed64 { .. } => bf |= 1,
                            Op::Add(..) | Op::Sub(..) | Op::Shl(..) | Op::Mul(..)
                                if inst.ty.is_64() =>
                            {
                                bf |= 2
                            }
                            Op::SlotAddr(_)
                                if inst.dst != ValueId::NONE && uc[inst.dst.0 as usize] == 1 =>
                            {
                                bf |= 2
                            }
                            _ => {}
                        }
                    }
                }
                if cfg.addr_folding {
                    scratch.block_addr_flags[bi] = bf;
                }
            }
            uc
        } else {
            scratch.use_counts.clear();
            scratch.use_counts.resize(nvals, 0);
            for (bi, b) in func.blocks.iter().enumerate() {
                let mut bf = 0u8;
                for &inst in &func.insts[b.insts_range()] {
                    func.for_each_inst_use(inst, |u| scratch.use_counts[u.0 as usize] += 1);
                    record_folded_const_use(func, inst, &mut scratch.folded_uses);
                    if cfg.addr_folding && bf != 3 {
                        match inst.op {
                            Op::Load { .. }
                            | Op::LoadMeta { .. }
                            | Op::VolatileLoad { .. }
                            | Op::VLoad { .. }
                            | Op::VLoadExtend { .. }
                            | Op::LoadRelaxed64 { .. }
                            | Op::Store { .. }
                            | Op::VolatileStore { .. }
                            | Op::VStore { .. }
                            | Op::StoreRelaxed64 { .. }
                            | Op::StoreRelease64 { .. }
                            | Op::AtomicOrRelaxed64 { .. } => bf |= 1,
                            Op::Add(..) | Op::Sub(..) | Op::Shl(..) | Op::Mul(..)
                                if inst.ty.is_64() =>
                            {
                                bf |= 2
                            }
                            Op::SlotAddr(_) => bf |= 2,
                            _ => {}
                        }
                    }
                }
                if cfg.addr_folding {
                    scratch.block_addr_flags[bi] = bf;
                }
                func.for_each_term_use(b.term, |u| scratch.use_counts[u.0 as usize] += 1);
            }
            scratch.use_counts.as_slice()
        }
    };

    // Compute exact 16-byte aligned RSP adjustment:
    // On entry, `call` pushed an 8-byte return address (RSP ≡ 8 mod 16).
    // Pushing `saved_gp.len()` (+ RBP when `frame_pointers`) changes parity; add 8 if even so RSP ≡ 0 mod 16.
    let is_naked = func.call_conv == CallConv::Naked;
    let is_interrupt = matches!(
        func.call_conv,
        CallConv::Interrupt | CallConv::InterruptErrorCode
    );
    let over_align = !is_naked && frame.stack_align > 16;
    let use_fp = !is_naked && (target.frame_pointers || over_align) && !is_interrupt;
    let isr_fp = is_interrupt && over_align;
    let pushed = frame.saved_gp.len() + usize::from(use_fp);
    let entry_misalign = usize::from(func.call_conv != CallConv::InterruptErrorCode);
    let align_pad = if (pushed + entry_misalign) % 2 == 1 { 8u32 } else { 0u32 };
    let sp_sub = if frame.omit_frame {
        0
    } else {
        frame.stack_size + align_pad
    };

    scratch.order.clear();
    scratch.order.reserve(nblocks);
    if let Some(sw) = frame.shrink_wrap {
        scratch.order.push(0);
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

    scratch.pre_prologue_alloc_locs.clear();
    if frame.shrink_wrap.is_some() {
        scratch.pre_prologue_alloc_locs.extend_from_slice(&alloc.locs);
        let entry = &func.blocks[0];
        let mut gp_i = 0usize;
        let mut fp_i = 0usize;
        let mut pos = 0usize;
        for &pv in &func.block_params[entry.params_range()] {
            let ty = func.val_ty(pv);
            if target.abi_is_win64 {
                match TargetDesc::reg_class(ty) {
                    Some(RegClass::Gp) => {
                        scratch.pre_prologue_alloc_locs[pv.0 as usize] =
                            Loc::Reg(PReg(target.gp_args[pos]));
                        pos += 1;
                    }
                    Some(RegClass::Fp) => {
                        scratch.pre_prologue_alloc_locs[pv.0 as usize] =
                            Loc::Reg(PReg(target.fp_args[pos]));
                        pos += 1;
                    }
                    None => {}
                }
            } else {
                match TargetDesc::reg_class(ty) {
                    Some(RegClass::Gp) => {
                        scratch.pre_prologue_alloc_locs[pv.0 as usize] =
                            Loc::Reg(PReg(target.gp_args[gp_i]));
                        gp_i += 1;
                    }
                    Some(RegClass::Fp) => {
                        scratch.pre_prologue_alloc_locs[pv.0 as usize] =
                            Loc::Reg(PReg(target.fp_args[fp_i]));
                        fp_i += 1;
                    }
                    None => {}
                }
            }
        }
    }

    let caller_arg_base = if over_align {
        16i32
    } else {
        (sp_sub + (pushed as u32) * 8 + 8) as i32
    };
    let caller_arg_reg = if over_align { Gpr::RBP } else { Gpr::RSP };
    let has_v256 = alloc.has_v256;

    if frame.shrink_wrap.is_none() && !is_naked {
        if !frame.omit_frame {
            emit_x64_prologue(
                frame,
                sp_sub,
                target.is_win64(),
                target.freestanding,
                use_fp,
                isr_fp,
                buf,
            );
        }
        if is_interrupt {
            // Clear direction flag (DF=0) so `rep movsb`/`rep stosb` never run backwards.
            let mut e = X64Enc::new(buf);
            e.buf.emit_u8(0xFC);
            asm!(e, "cld");
            // Synthesize `(frame: Ptr[InterruptFrame], [error_code: u64])` into ABI arg registers
            // before `emit_x64_entry_moves` moves them to their allocated locations.
            let (base_reg, saved_bytes) = if isr_fp {
                (Gpr::RBP, (pushed as i32) * 8)
            } else {
                (Gpr::RSP, sp_sub as i32 + (pushed as i32) * 8)
            };
            let has_err = func.call_conv == CallConv::InterruptErrorCode;
            let frame_off = saved_bytes + if has_err { 8 } else { 0 };
            let nparams = func.blocks[0].params_len;
            if nparams >= 1 {
                e.lea(Gpr(target.gp_args[0]), Mem::base_disp(base_reg, frame_off));
            }
            if has_err && nparams >= 2 {
                e.load(true, Gpr(target.gp_args[1]), Mem::base_disp(base_reg, saved_bytes));
            }
        }
        emit_x64_entry_moves(
            func,
            target,
            &alloc.locs,
            frame,
            cfg,
            caller_arg_reg,
            caller_arg_base,
            &mut scratch.tmp_copies,
            &mut scratch.resolved,
            &mut scratch.stack_loads,
            buf,
        );
    }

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
            emit_x64_prologue(
                frame,
                sp_sub,
                target.is_win64(),
                target.freestanding,
                use_fp,
                isr_fp,
                buf,
            );
            emit_x64_entry_moves(
                func,
                target,
                &alloc.locs,
                frame,
                cfg,
                caller_arg_reg,
                caller_arg_base,
                &mut scratch.tmp_copies,
                &mut scratch.resolved,
                &mut scratch.stack_loads,
                buf,
            );
        }

        let cur_locs: &[Loc] = if is_pre_prologue {
            &scratch.pre_prologue_alloc_locs
        } else {
            &alloc.locs
        };

        let b = &func.blocks[bi];
        let range = b.insts_range();
        let mut fused_br: Option<(usize, ICmpCond, ValueId, ValueId)> = None;
        if cfg.addr_folding {
            if let Term::BrIf { cond, .. } = b.term {
                if use_counts[cond.0 as usize] == 1 {
                    for ci in range.clone().rev() {
                        let cinst = func.insts[ci];
                        if !cinst.is_nop() {
                            if let Op::ICmp(cc, ca, cb) = cinst.op
                                && cinst.dst == cond
                            {
                                fused_br = Some((ci, cc, ca, cb));
                            }
                            break;
                        }
                    }
                }
            }
        }
        scratch.addr_mem.clear();
        let mut has_addr_skip = false;
        let blen = range.len();
        if cfg.addr_folding && scratch.block_addr_flags[bi] == 3 && blen >= 2 && blen < 65535 {
            scratch.addr_exprs.clear();
            let mut gp_ver = [0u16; 16];
            let mut call_epoch = 0u16;
            let fused_br_ii = fused_br.map_or(usize::MAX, |(ci, ..)| ci);

            for cur_ii in range.clone() {
                if cur_ii == fused_br_ii {
                    continue;
                }
                let inst = func.insts[cur_ii];
                if is_naked && !inst.has_side_effects() {
                    continue;
                }
                let rel = (cur_ii - range.start) as u16;
                match inst.op {
                    Op::Nop => continue,
                    Op::ConstInt(_) => {
                        if do_fold
                            && inst.dst != ValueId::NONE
                            && use_counts[inst.dst.0 as usize] > 0
                            && scratch.folded_uses[inst.dst.0 as usize]
                                == use_counts[inst.dst.0 as usize]
                        {
                            continue;
                        }
                        if inst.dst != ValueId::NONE
                            && let Loc::Reg(r) = cur_locs[inst.dst.0 as usize]
                        {
                            gp_ver[r.0 as usize] += 1;
                        }
                    }
                    Op::Call { .. }
                    | Op::CallIndirect { .. }
                    | Op::CallRuntime { .. }
                    | Op::AsmOp { .. } => {
                        call_epoch += 1;
                    }
                    Op::Load { ptr, offset }
                    | Op::LoadMeta { ptr, offset }
                    | Op::VolatileLoad { ptr, offset }
                    | Op::VLoad { ptr, offset }
                    | Op::VLoadExtend { ptr, offset, .. }
                    | Op::LoadRelaxed64 { ptr, offset }
                    | Op::Store { ptr, offset, .. }
                    | Op::VolatileStore { ptr, offset, .. }
                    | Op::VStore { ptr, offset, .. }
                    | Op::StoreRelaxed64 { ptr, offset, .. }
                    | Op::StoreRelease64 { ptr, offset, .. }
                    | Op::AtomicOrRelaxed64 { ptr, offset, .. } => {
                        let ptr_ok = match inst.op {
                            Op::Store { val, .. }
                            | Op::VolatileStore { val, .. }
                            | Op::VStore { val, .. }
                            | Op::StoreRelaxed64 { val, .. }
                            | Op::StoreRelease64 { val, .. }
                            | Op::AtomicOrRelaxed64 { val, .. } => val != ptr,
                            _ => true,
                        };
                        if ptr_ok && !scratch.addr_exprs.is_empty() {
                            let def_ii = func.val_def[ptr.0 as usize];
                            if def_ii != u32::MAX
                                && (def_ii as usize) >= range.start
                                && (def_ii as usize) < cur_ii
                            {
                                let drel = (def_ii as usize - range.start) as u16;
                                let mut found_ei = u16::MAX;
                                let mut ei = scratch.addr_exprs.len();
                                let stop = ei.saturating_sub(24);
                                while ei > stop {
                                    ei -= 1;
                                    let er = scratch.addr_exprs[ei].rel;
                                    if er == drel {
                                        found_ei = ei as u16;
                                        break;
                                    }
                                    if er < drel {
                                        break;
                                    }
                                }
                                if found_ei != u16::MAX {
                                    let e = scratch.addr_exprs[found_ei as usize];
                                    if let Some(disp) = e.disp.checked_add(offset) {
                                        let uw = &e.uwrites[..e.uwrites_len as usize];
                                        let (mut base, mut idx) = (e.base, e.idx);
                                        if !base.is_some() && idx.is_some() && idx.scale() == 1 {
                                            base = idx;
                                            idx = AddrTerm::NONE;
                                        }
                                        if base.is_some()
                                            && idx.is_some()
                                            && idx.scale() == 1
                                            && idx.reg() == Gpr::RSP
                                        {
                                            let tmp = base;
                                            base = idx;
                                            idx = tmp;
                                        }
                                        if base.is_some() && (!idx.is_some() || idx.reg() != Gpr::RSP) {
                                            let mut ok = true;
                                            for t in [base, idx] {
                                                if !t.is_some() || t.epoch == u16::MAX {
                                                    continue;
                                                }
                                                if t.epoch != call_epoch {
                                                    ok = false;
                                                    break;
                                                }
                                                let r = t.reg().0;
                                                let mut exp = 0u16;
                                                for &w in uw {
                                                    if (w >> 4) as u16 >= t.use_rel && (w & 0xF) as u8 == r {
                                                        exp += 1;
                                                    }
                                                }
                                                if gp_ver[r as usize] - t.ver != exp {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            if ok {
                                                scratch.addr_mem.push((
                                                    cur_ii as u32,
                                                    Mem {
                                                        base: base.reg(),
                                                        index: if idx.is_some() {
                                                            Some((idx.reg(), idx.scale()))
                                                        } else {
                                                            None
                                                        },
                                                        disp,
                                                    },
                                                ));
                                                scratch.addr_exprs[found_ei as usize].folded += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if inst.dst != ValueId::NONE
                            && TargetDesc::reg_class(inst.ty) == Some(RegClass::Gp)
                            && let Loc::Reg(r) = cur_locs[inst.dst.0 as usize]
                        {
                            gp_ver[r.0 as usize] += 1;
                        }
                    }
                    Op::SlotAddr(s) if !is_pre_prologue => {
                        if inst.dst != ValueId::NONE {
                            let dst_loc = cur_locs[inst.dst.0 as usize];
                            if !matches!(dst_loc, Loc::None | Loc::Remat(_))
                                && use_counts[inst.dst.0 as usize] == 1
                            {
                                let mut expr = AddrExpr::NONE;
                                expr.base = AddrTerm::new(Gpr::RSP, 1, 0, u16::MAX, u16::MAX);
                                expr.disp = frame.slot_offsets[s.0 as usize] as i32;
                                expr.rel = rel;
                                scratch.addr_exprs.push(expr);
                            }
                            if let Loc::Reg(r) = dst_loc {
                                gp_ver[r.0 as usize] += 1;
                            }
                        }
                    }
                    Op::Add(a, b) | Op::Sub(a, b) | Op::Shl(a, b) | Op::Mul(a, b) => {
                        let dst_loc = if inst.dst == ValueId::NONE {
                            Loc::None
                        } else {
                            cur_locs[inst.dst.0 as usize]
                        };
                        let dst_gp = if let Loc::Reg(r) = dst_loc {
                            Some(r.0)
                        } else {
                            None
                        };
                        if inst.ty.is_64()
                            && inst.dst != ValueId::NONE
                            && !matches!(dst_loc, Loc::None | Loc::Remat(_))
                            && use_counts[inst.dst.0 as usize] > 0
                        {
                            let unique = use_counts[inst.dst.0 as usize] == 1;
                            let mut op_vals = [ValueId::NONE; 2];
                            let mut op_count = 0usize;
                            let mut op_scale = 0u8;
                            let mut sub_disp = 0i32;
                            match inst.op {
                                Op::Add(..) => {
                                    op_vals = [a, b];
                                    op_count = 2;
                                }
                                Op::Sub(..) => {
                                    if let Some(c) = const_int_of(func, b)
                                        && let Some(neg) = c.checked_neg()
                                        && let Ok(neg32) = i32::try_from(neg)
                                    {
                                        op_vals[0] = a;
                                        op_count = 1;
                                        sub_disp = neg32;
                                    }
                                }
                                Op::Shl(..) => {
                                    op_scale = match const_int_of(func, b) {
                                        Some(1) => 2,
                                        Some(2) => 4,
                                        Some(3) => 8,
                                        _ => 0,
                                    };
                                    if op_scale != 0 {
                                        op_vals[0] = a;
                                        op_count = 1;
                                    }
                                }
                                Op::Mul(..) => {
                                    let pair = match (const_int_of(func, a), const_int_of(func, b)) {
                                        (_, Some(2)) => Some((a, 2u8)),
                                        (_, Some(4)) => Some((a, 4u8)),
                                        (_, Some(8)) => Some((a, 8u8)),
                                        (Some(2), _) => Some((b, 2u8)),
                                        (Some(4), _) => Some((b, 4u8)),
                                        (Some(8), _) => Some((b, 8u8)),
                                        _ => None,
                                    };
                                    if let Some((v, s)) = pair {
                                        op_vals[0] = v;
                                        op_scale = s;
                                        op_count = 1;
                                    }
                                }
                                _ => {}
                            }

                            if op_count > 0 {
                                let mut res = [AddrExpr::NONE; 2];
                                let mut res_child = [u16::MAX; 2];
                                let mut plain = [AddrExpr::NONE; 2];
                                let mut all_ok = true;
                                for slot in 0..op_count {
                                    let v = op_vals[slot];
                                    if let Some(c) = const_int_of(func, v) {
                                        if let Ok(c32) = i32::try_from(c) {
                                            res[slot].disp = c32;
                                            continue;
                                        }
                                        all_ok = false;
                                        break;
                                    }
                                    if func.val_ty(v).is_64()
                                        && let Loc::Reg(r) = cur_locs[v.0 as usize]
                                    {
                                        plain[slot].base =
                                            AddrTerm::new(Gpr(r.0), 1, gp_ver[r.0 as usize], call_epoch, rel);
                                    }
                                    if !scratch.addr_exprs.is_empty() {
                                        let def_ii = func.val_def[v.0 as usize];
                                        if def_ii != u32::MAX
                                            && (def_ii as usize) >= range.start
                                            && (def_ii as usize) < cur_ii
                                        {
                                            let drel = (def_ii as usize - range.start) as u16;
                                            let mut found_ei = u16::MAX;
                                            let mut ei = scratch.addr_exprs.len();
                                            let stop = ei.saturating_sub(24);
                                            while ei > stop {
                                                ei -= 1;
                                                let er = scratch.addr_exprs[ei].rel;
                                                if er == drel {
                                                    found_ei = ei as u16;
                                                    break;
                                                }
                                                if er < drel {
                                                    break;
                                                }
                                            }
                                            if found_ei != u16::MAX {
                                                let e = scratch.addr_exprs[found_ei as usize];
                                                let uw = if unique {
                                                    &e.uwrites[..e.uwrites_len as usize]
                                                } else {
                                                    &[]
                                                };
                                                let mut alive = true;
                                                for t in [e.base, e.idx] {
                                                    if !t.is_some() || t.epoch == u16::MAX {
                                                        continue;
                                                    }
                                                    if t.epoch != call_epoch {
                                                        alive = false;
                                                        break;
                                                    }
                                                    let r = t.reg().0;
                                                    let mut exp = 0u16;
                                                    for &w in uw {
                                                        if (w >> 4) as u16 >= t.use_rel
                                                            && (w & 0xF) as u8 == r
                                                        {
                                                            exp += 1;
                                                        }
                                                    }
                                                    if gp_ver[r as usize] - t.ver != exp {
                                                        alive = false;
                                                        break;
                                                    }
                                                }
                                                if alive {
                                                    res[slot] = e;
                                                    res_child[slot] = found_ei;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                    if !is_pre_prologue
                                        && let Loc::Remat(ri) = cur_locs[v.0 as usize]
                                        && let RematOp::SlotAddr(s, d) = frame.remats[ri as usize]
                                        && let Some(disp) =
                                            (frame.slot_offsets[s.0 as usize] as i32).checked_add(d)
                                    {
                                        res[slot].base =
                                            AddrTerm::new(Gpr::RSP, 1, 0, u16::MAX, u16::MAX);
                                        res[slot].disp = disp;
                                        continue;
                                    }
                                    if plain[slot].base.is_some() {
                                        res[slot] = plain[slot];
                                    } else {
                                        all_ok = false;
                                        break;
                                    }
                                }

                                if all_ok {
                                    let mut expr = AddrExpr::NONE;
                                    let mut valid = false;
                                    let mut src_a = AddrExpr::NONE;
                                    let mut src_b = AddrExpr::NONE;
                                    if op_count == 2 {
                                        for attempt in 0..4u8 {
                                            let (ea, ca) = if (attempt & 1) == 0 {
                                                (res[0], res_child[0])
                                            } else if res_child[0] != u16::MAX && plain[0].base.is_some() {
                                                (plain[0], u16::MAX)
                                            } else {
                                                continue;
                                            };
                                            let (eb, cb) = if (attempt & 2) == 0 {
                                                (res[1], res_child[1])
                                            } else if res_child[1] != u16::MAX && plain[1].base.is_some() {
                                                (plain[1], u16::MAX)
                                            } else {
                                                continue;
                                            };
                                            let Some(disp) = ea.disp.checked_add(eb.disp) else {
                                                continue;
                                            };
                                            let mut base = ea.base;
                                            let mut idx = ea.idx;
                                            let mut fits = true;
                                            if eb.base.is_some() {
                                                if !base.is_some() {
                                                    base = eb.base;
                                                } else if !idx.is_some() {
                                                    idx = eb.base;
                                                } else {
                                                    fits = false;
                                                }
                                            }
                                            if fits && eb.idx.is_some() {
                                                if !idx.is_some() {
                                                    idx = eb.idx;
                                                } else if !base.is_some() && eb.idx.scale() == 1 {
                                                    base = eb.idx;
                                                } else if !base.is_some() && idx.scale() == 1 {
                                                    base = idx;
                                                    idx = eb.idx;
                                                } else {
                                                    fits = false;
                                                }
                                            }
                                            if fits && (base.is_some() || idx.is_some()) {
                                                expr.base = base;
                                                expr.idx = idx;
                                                expr.disp = disp;
                                                expr.child0 = ca;
                                                expr.child1 = cb;
                                                src_a = ea;
                                                src_b = eb;
                                                valid = true;
                                                break;
                                            }
                                        }
                                    } else if op_scale != 0 {
                                        let ea = res[0];
                                        let scaled = if ea.base.is_some()
                                            && !ea.idx.is_some()
                                            && ea.base.reg() != Gpr::RSP
                                        {
                                            Some(AddrTerm::new(
                                                ea.base.reg(),
                                                op_scale,
                                                ea.base.ver,
                                                ea.base.epoch,
                                                ea.base.use_rel,
                                            ))
                                        } else if !ea.base.is_some()
                                            && ea.idx.is_some()
                                            && ea.idx.reg() != Gpr::RSP
                                            && (ea.idx.scale() as u16) * (op_scale as u16) <= 8
                                        {
                                            Some(AddrTerm::new(
                                                ea.idx.reg(),
                                                ea.idx.scale() * op_scale,
                                                ea.idx.ver,
                                                ea.idx.epoch,
                                                ea.idx.use_rel,
                                            ))
                                        } else {
                                            None
                                        };
                                        if let Some(it) = scaled
                                            && let Some(d64) = (ea.disp as i64).checked_mul(op_scale as i64)
                                            && let Ok(disp) = i32::try_from(d64)
                                        {
                                            expr.idx = it;
                                            expr.disp = disp;
                                            expr.child0 = res_child[0];
                                            src_a = ea;
                                            valid = true;
                                        }
                                    } else {
                                        let ea = res[0];
                                        if (ea.base.is_some() || ea.idx.is_some())
                                            && let Some(disp) = ea.disp.checked_add(sub_disp)
                                        {
                                            expr.base = ea.base;
                                            expr.idx = ea.idx;
                                            expr.disp = disp;
                                            expr.child0 = res_child[0];
                                            src_a = ea;
                                            valid = true;
                                        }
                                    }

                                    if valid {
                                        let total_uw = if unique {
                                            src_a.uwrites_len as usize
                                                + src_b.uwrites_len as usize
                                                + usize::from(dst_gp.is_some())
                                        } else {
                                            0
                                        };
                                        if total_uw <= expr.uwrites.len() {
                                            if unique {
                                                let mut n = 0usize;
                                                for k in 0..src_a.uwrites_len as usize {
                                                    expr.uwrites[n] = src_a.uwrites[k];
                                                    n += 1;
                                                }
                                                for k in 0..src_b.uwrites_len as usize {
                                                    expr.uwrites[n] = src_b.uwrites[k];
                                                    n += 1;
                                                }
                                                if let Some(r) = dst_gp {
                                                    expr.uwrites[n] = ((rel as u32) << 4) | (r as u32);
                                                    n += 1;
                                                }
                                                expr.uwrites_len = n as u8;
                                            }
                                            expr.rel = rel;
                                            scratch.addr_exprs.push(expr);
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(r) = dst_gp {
                            gp_ver[r as usize] += 1;
                        }
                    }
                    Op::Copy(a) => {
                        if inst.dst != ValueId::NONE
                            && TargetDesc::reg_class(inst.ty) == Some(RegClass::Gp)
                            && let Loc::Reg(r) = cur_locs[inst.dst.0 as usize]
                            && cur_locs[a.0 as usize] != Loc::Reg(r)
                        {
                            gp_ver[r.0 as usize] += 1;
                        }
                    }
                    _ => {
                        if inst.dst != ValueId::NONE
                            && TargetDesc::reg_class(inst.ty) == Some(RegClass::Gp)
                            && let Loc::Reg(r) = cur_locs[inst.dst.0 as usize]
                        {
                            gp_ver[r.0 as usize] += 1;
                        }
                    }
                }
            }

            if !scratch.addr_mem.is_empty() {
                for ei in (0..scratch.addr_exprs.len()).rev() {
                    let e = scratch.addr_exprs[ei];
                    if e.folded == 0 {
                        continue;
                    }
                    let inst = func.insts[range.start + e.rel as usize];
                    if inst.dst != ValueId::NONE
                        && e.folded as u32 == use_counts[inst.dst.0 as usize]
                    {
                        if !has_addr_skip {
                            scratch.addr_skip.clear();
                            scratch.addr_skip.resize(blen, 0);
                            has_addr_skip = true;
                        }
                        scratch.addr_skip[e.rel as usize] = 1;
                        if e.child0 != u16::MAX {
                            scratch.addr_exprs[e.child0 as usize].folded += 1;
                        }
                        if e.child1 != u16::MAX {
                            scratch.addr_exprs[e.child1 as usize].folded += 1;
                        }
                    }
                }
            }
        }
        let mut mem_cursor = 0usize;
        let mut ii = range.start;
        while ii < range.end {
            let cur_ii = ii;
            ii += 1;
            if let Some((ci, ..)) = fused_br {
                if cur_ii == ci {
                    continue;
                }
            }
            if has_addr_skip && scratch.addr_skip[cur_ii - range.start] != 0 {
                continue;
            }
            let inst = func.insts[cur_ii];
            if is_naked && !inst.has_side_effects() {
                continue;
            }
            if do_fold
                && matches!(inst.op, Op::ConstInt(_))
                && inst.dst != ValueId::NONE
                && use_counts[inst.dst.0 as usize] > 0
                && scratch.folded_uses[inst.dst.0 as usize] == use_counts[inst.dst.0 as usize]
            {
                continue;
            }
            if cfg.addr_folding && ii < range.end {
                if let Op::ICmp(cc, ca, cb) = inst.op {
                    if inst.dst != ValueId::NONE && use_counts[inst.dst.0 as usize] == 1 {
                        let sel = func.insts[ii];
                        if let Op::Select { cond: sc, a: sa, b: sb } = sel.op
                            && sc == inst.dst
                        {
                            if matches!(cur_locs[sa.0 as usize], Loc::Reg(_))
                                && matches!(cur_locs[sb.0 as usize], Loc::Reg(_))
                            {
                                if buf.inspect_enabled() {
                                    let (sp, orig) = func.inst_meta.get(ii).copied().unwrap_or((
                                        crate::span::Span::DUMMY,
                                        crate::link::OriginTag::UserWork,
                                    ));
                                    buf.set_inspect_ctx(ii as u32, sp, orig);
                                }
                                ii += 1;
                                let dst_loc = cur_locs[sel.dst.0 as usize];
                                let sel_64 = matches!(sel.ty, IrType::I64 | IrType::Ptr);
                                emit_x64_cmp_operands(
                                    func,
                                    cur_locs,
                                    frame,
                                    cc,
                                    ca,
                                    cb,
                                    buf,
                                );
                                let ra =
                                    x64_load_gp(cur_locs[sa.0 as usize], XS1, sel_64, frame, buf);
                                let rb =
                                    x64_load_gp(cur_locs[sb.0 as usize], XS0, sel_64, frame, buf);
                                let rd = x64_dst_gp(dst_loc, XS0);
                                let cond_x64 = icmp_to_x64(cc);
                                {
                                    let mut e = X64Enc::new(buf);
                                    if rd == ra {
                                        if rd != rb {
                                            e.cmovcc(sel_64, cond_x64.invert(), rd, rb);
                                        }
                                    } else {
                                        if rd != rb {
                                            e.mov(sel_64, rd, rb);
                                        }
                                        e.cmovcc(sel_64, cond_x64, rd, ra);
                                    }
                                }
                                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                                continue;
                            }
                        }
                    }
                }
            }
            if buf.inspect_enabled() {
                let (sp, orig) = func
                    .inst_meta
                    .get(cur_ii)
                    .copied()
                    .unwrap_or((crate::span::Span::DUMMY, crate::link::OriginTag::UserWork));
                buf.set_inspect_ctx(cur_ii as u32, sp, orig);
            }
            // Single-pass paired `UDiv`/`SDiv` + `URem`/`SRem` -> single `div`/`idiv`.
            let const_fast_udiv = matches!(inst.ty, IrType::I32 | IrType::I64)
                && matches!(inst.op, Op::UDiv(_, b) if const_int_of(func, b).is_some_and(|c| {
                    let u = c as u64;
                    (u > 1 && u.is_power_of_two() && (!inst.ty.is_64() || (u - 1) <= i32::MAX as u64))
                        || (!inst.ty.is_64() && (c as u32) >= 3)
                }));
            if cfg.addr_folding && matches!(inst.op, Op::UDiv(..) | Op::SDiv(..)) && !const_fast_udiv {
                let mut scan = ii;
                while scan < range.end {
                    let s = func.insts[scan];
                    let folded_const = do_fold
                        && matches!(s.op, Op::ConstInt(_))
                        && s.dst != ValueId::NONE
                        && use_counts[s.dst.0 as usize] > 0
                        && scratch.folded_uses[s.dst.0 as usize]
                            == use_counts[s.dst.0 as usize];
                    if s.is_nop() || folded_const {
                        scan += 1;
                    } else {
                        break;
                    }
                }
                if scan < range.end {
                    let next = func.insts[scan];
                    let pair = match (inst.op, next.op) {
                        (Op::UDiv(a1, b1), Op::URem(a2, b2)) if a1 == a2 && b1 == b2 && inst.ty == next.ty => Some((a1, b1, false)),
                        (Op::SDiv(a1, b1), Op::SRem(a2, b2)) if a1 == a2 && b1 == b2 && inst.ty == next.ty => Some((a1, b1, true)),
                        _ => None,
                    };
                    if let Some((a, b, is_signed)) = pair {
                        let is_64 = inst.ty.is_64();
                        let ra = x64_load_gp(cur_locs[a.0 as usize], XS0, is_64, frame, buf);
                        let rb = x64_load_gp(cur_locs[b.0 as usize], XS1, is_64, frame, buf);
                        {
                            let mut e = X64Enc::new(buf);
                            match (inst.ty, is_signed) {
                                (IrType::I8, true) => {
                                    e.movsx_r8(false, XS1, rb);
                                    e.movsx_r8(false, XS0, ra);
                                }
                                (IrType::I8, false) => {
                                    e.movzx_r8(XS1, rb);
                                    e.movzx_r8(XS0, ra);
                                }
                                (IrType::I16, true) => {
                                    e.movsx_r16(false, XS1, rb);
                                    e.movsx_r16(false, XS0, ra);
                                }
                                (IrType::I16, false) => {
                                    e.movzx_r16(XS1, rb);
                                    e.movzx_r16(XS0, ra);
                                }
                                _ => {
                                    e.mov(is_64, XS1, rb);
                                    e.mov(is_64, XS0, ra);
                                }
                            }
                            e.push(Gpr::RAX);
                            e.push(Gpr::RDX);
                            e.mov(is_64, Gpr::RAX, XS0);
                            if is_signed {
                                if is_64 {
                                    e.cqo();
                                } else {
                                    e.cdq();
                                }
                                e.idiv(is_64, XS1);
                            } else {
                                e.xor(false, Gpr::RDX, Gpr::RDX);
                                e.div(is_64, XS1);
                            }
                            e.mov(is_64, XS0, Gpr::RAX);
                            e.mov(is_64, XS1, Gpr::RDX);
                            e.pop(Gpr::RDX);
                            e.pop(Gpr::RAX);
                        }
                        let q_loc = cur_locs[inst.dst.0 as usize];
                        let r_loc = cur_locs[next.dst.0 as usize];
                        let rq = x64_dst_gp(q_loc, XS0);
                        if rq != XS0 {
                            X64Enc::new(buf).mov(is_64, rq, XS0);
                        }
                        x64_store_if_spilled_gp(q_loc, rq, frame, buf);
                        let rr = x64_dst_gp(r_loc, XS1);
                        if rr != XS1 {
                            X64Enc::new(buf).mov(is_64, rr, XS1);
                        }
                        x64_store_if_spilled_gp(r_loc, rr, frame, buf);
                        ii = scan + 1;
                        continue;
                    }
                }
            }
            if let Op::TrapBounds { idx, len, loc_id } = inst.op {
                let is_ule = (loc_id & TRAP_BOUNDS_ULE) != 0;
                let tl = func.trap_locs[(loc_id & !TRAP_BOUNDS_ULE) as usize];
                let trap_lbl = buf.new_label();
                let idx_loc = cur_locs[idx.0 as usize];
                let len_loc = cur_locs[len.0 as usize];
                let idx_const = const_int_of(func, idx);
                let len_const = const_int_of(func, len);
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
                    if matches!(idx_loc, Loc::Reg(_))
                        && (!do_fold || scratch.folded_uses[idx.0 as usize] != use_counts[idx.0 as usize])
                    {
                        x64_load_gp(idx_loc, XS0, true, frame, buf)
                    } else {
                        X64Enc::new(buf).mov_imm64(XS0, c as u64);
                        XS0
                    }
                } else {
                    x64_load_gp(idx_loc, XS0, true, frame, buf)
                };
                if let Some(c) = len_const && let Ok(c32) = i32::try_from(c) {
                    X64Enc::new(buf).cmp_imm(true, r_idx, c32);
                } else {
                    let r_len = x64_load_gp(len_loc, XS1, true, frame, buf);
                    X64Enc::new(buf).cmp(true, r_idx, r_len);
                }
                X64Enc::new(buf).jcc(if is_ule { Cond::A } else { Cond::Ae }, trap_lbl);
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
                    emit_x64_inst(
                        func,
                        target,
                        cur_locs,
                        has_v256,
                        has_fma,
                        frame,
                        cfg,
                        aot,
                        call_no_dst,
                        None,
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
                            let r = PReg(target.gp_rets[gp_i]);
                            gp_i += 1;
                            if inst.dst != ValueId::NONE
                                && cur_locs[inst.dst.0 as usize] != Loc::None
                            {
                                let gr = Gpr(r.0);
                                match inst_ty {
                                    IrType::I8 => X64Enc::new(buf).movzx_r8(gr, gr),
                                    IrType::I16 => X64Enc::new(buf).movzx_r16(gr, gr),
                                    _ => {}
                                }
                            }
                            Loc::Reg(r)
                        }
                        Some(RegClass::Fp) => {
                            let r = PReg(target.fp_rets[fp_i]);
                            fp_i += 1;
                            Loc::Reg(r)
                        }
                        None => Loc::None,
                    };
                    if inst.dst != ValueId::NONE && ret0_loc != Loc::None {
                        let dst_loc = cur_locs[inst.dst.0 as usize];
                        if dst_loc != Loc::None {
                            scratch.tmp_copies.push((dst_loc, ret0_loc, inst_ty));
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
                        if rinst.dst != ValueId::NONE && rloc != Loc::None {
                            let dloc = cur_locs[rinst.dst.0 as usize];
                            if dloc != Loc::None {
                                scratch.tmp_copies.push((dloc, rloc, rty));
                            }
                        }
                        ii += 1;
                    }
                    resolve_parallel_copies(
                        &scratch.tmp_copies,
                        PReg(XS0.0),
                        PReg(target.fp_scratch0),
                        &mut scratch.resolved,
                    );
                    for &mv in &scratch.resolved {
                        emit_x64_move(
                            mv.dst,
                            mv.src,
                            mv.ty,
                            Xmm(target.fp_scratch1),
                            frame,
                            cfg,
                            buf,
                        );
                    }
                    continue;
                }
            }
            let folded_mem = if mem_cursor < scratch.addr_mem.len()
                && scratch.addr_mem[mem_cursor].0 == cur_ii as u32
            {
                let m = scratch.addr_mem[mem_cursor].1;
                mem_cursor += 1;
                Some(m)
            } else {
                None
            };
            emit_x64_inst(
                func,
                target,
                cur_locs,
                has_v256,
                has_fma,
                frame,
                cfg,
                aot,
                inst,
                folded_mem,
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
            Term::None | Term::Unreachable => X64Enc::new(buf).ud2(),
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
                        scratch.tmp_copies.push((ret_loc, cur_locs[v.0 as usize], ty));
                    }
                    resolve_parallel_copies(
                        &scratch.tmp_copies,
                        PReg(XS0.0),
                        PReg(target.fp_scratch0),
                        &mut scratch.resolved,
                    );
                    for &mv in &scratch.resolved {
                        emit_x64_move(
                            mv.dst,
                            mv.src,
                            mv.ty,
                            Xmm(target.fp_scratch1),
                            frame,
                            cfg,
                            buf,
                        );
                    }
                }
                let need_vzeroupper = if has_v256 {
                    if is_fast_exit {
                        let uses_v256 = |b_idx: usize| {
                            func.insts[func.blocks[b_idx].insts_range()]
                                .iter()
                                .any(|inst| matches!(inst.ty, IrType::V256(_)))
                        };
                        uses_v256(0) || uses_v256(bi)
                    } else {
                        true
                    }
                } else {
                    false
                };
                if need_vzeroupper {
                    X64Enc::new(buf).vzeroupper();
                }
                if !frame.omit_frame && !is_fast_exit {
                    emit_x64_epilogue(frame, sp_sub, use_fp, isr_fp, buf);
                }
                if is_naked {
                    // `@naked` functions emit no epilogue or `ret`.
                } else if is_interrupt {
                    let mut e = X64Enc::new(buf);
                    if func.call_conv == CallConv::InterruptErrorCode {
                        e.add_imm(true, Gpr::RSP, 8);
                    }
                    e.buf.emit_bytes(&[0x48, 0xCF]);
                    asm!(e, "iretq");
                } else {
                    X64Enc::new(buf).ret();
                }
            }
            Term::TailCall {
                target_fn,
                args,
                call_conv,
            } => {
                #[cfg(debug_assertions)]
                {
                    let (tc_win64, tc_gp_args, tc_fp_args) = target.call_conv_args(call_conv);
                    let (mut gp_n, mut fp_n, mut pos_n) = (0usize, 0usize, 0usize);
                    for &a in &func.args[args.as_usize()] {
                        if let Some(cls) = TargetDesc::reg_class(func.val_ty(a)) {
                            if tc_win64 {
                                pos_n += 1;
                                debug_assert!(
                                    pos_n <= tc_gp_args.len(),
                                    "tail call in fn#{} spills stack args on Win64",
                                    func.fn_id
                                );
                            } else {
                                match cls {
                                    RegClass::Gp => {
                                        gp_n += 1;
                                        debug_assert!(
                                            gp_n <= tc_gp_args.len(),
                                            "tail call in fn#{} spills GP stack args on SysV",
                                            func.fn_id
                                        );
                                    }
                                    RegClass::Fp => {
                                        fp_n += 1;
                                        debug_assert!(
                                            fp_n <= tc_fp_args.len(),
                                            "tail call in fn#{} spills FP stack args on SysV",
                                            func.fn_id
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                emit_x64_call_args(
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
                if has_v256 {
                    X64Enc::new(buf).vzeroupper();
                }
                if !frame.omit_frame && !is_fast_exit {
                    emit_x64_epilogue(frame, sp_sub, use_fp, isr_fp, buf);
                }
                X64Enc::new(buf).jmp_reloc(target_fn);
            }
            Term::Br { target: tb, args } => {
                emit_x64_edge_copies(
                    func,
                    target,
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
                    X64Enc::new(buf).jmp(scratch.labels[tb.0 as usize]);
                }
            }
            Term::BrIf {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                if buf.inspect_enabled() {
                    if let Some(di) = range.clone().rev().find(|&ii| func.insts[ii].dst == cond) {
                        if let Some(&(sp, orig)) = func.inst_meta.get(di) {
                            buf.set_inspect_ctx(di as u32, sp, orig);
                        }
                    }
                }
                let fused_cmp = match fused_br {
                    Some((_, cc, a, b)) => Some((cc, a, b)),
                    None => None,
                };

                let emit_br_cond = |buf: &mut CodeBuf, invert: bool, target_lbl: Label| {
                    if let Some((cc, a, b)) = fused_cmp {
                        let cond_x64 = if invert {
                            icmp_to_x64(cc).invert()
                        } else {
                            icmp_to_x64(cc)
                        };
                        emit_x64_cmp_operands(
                            func,
                            cur_locs,
                            frame,
                            cc,
                            a,
                            b,
                            buf,
                        );
                        X64Enc::new(buf).jcc(cond_x64, target_lbl);
                    } else {
                        let rc = x64_load_gp(cur_locs[cond.0 as usize], XS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.test(false, rc, rc);
                        e.jcc(if invert { Cond::E } else { Cond::Ne }, target_lbl);
                    }
                };

                if else_args.len == 0 && (then_args.len > 0 || next_bb != Some(else_bb.0 as usize))
                {
                    emit_br_cond(buf, true, scratch.labels[else_bb.0 as usize]);
                    emit_x64_edge_copies(
                        func,
                        target,
                        cur_locs,
                        frame,
                        cfg,
                        then_bb,
                        then_args,
                        &mut scratch.tmp_copies,
                        &mut scratch.resolved,
                        buf,
                    );
                    if !(cfg.peephole && next_bb == Some(then_bb.0 as usize)) {
                        X64Enc::new(buf).jmp(scratch.labels[then_bb.0 as usize]);
                    }
                } else if then_args.len == 0 {
                    emit_br_cond(buf, false, scratch.labels[then_bb.0 as usize]);
                    emit_x64_edge_copies(
                        func,
                        target,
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
                        X64Enc::new(buf).jmp(scratch.labels[else_bb.0 as usize]);
                    }
                } else {
                    let l_else_edge = buf.new_label();
                    emit_br_cond(buf, true, l_else_edge);
                    emit_x64_edge_copies(
                        func,
                        target,
                        cur_locs,
                        frame,
                        cfg,
                        then_bb,
                        then_args,
                        &mut scratch.tmp_copies,
                        &mut scratch.resolved,
                        buf,
                    );
                    X64Enc::new(buf).jmp(scratch.labels[then_bb.0 as usize]);
                    buf.bind_label(l_else_edge);
                    emit_x64_edge_copies(
                        func,
                        target,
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
                        X64Enc::new(buf).jmp(scratch.labels[else_bb.0 as usize]);
                    }
                }
            }
        }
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
            X64Enc::new(buf).ud2();
        } else {
            let (rt_win64, rt_gp_args, _) = target.call_conv_args(CallConv::ExternC);
            let a0 = Gpr(rt_gp_args[0]);
            let a1 = Gpr(rt_gp_args[1]);
            let a2 = Gpr(rt_gp_args[2]);
            let a3 = Gpr(rt_gp_args[3]);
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
                    let mut e = X64Enc::new(buf);
                    e.lea_rip_data(a2, ct.contract_did.0);
                    e.mov_imm32(a1, ct.packed_line_col);
                    e.jmp(common_lbl);
                } else {
                    // Move `(idx -> a2, len -> a3)` safely even if their registers cross.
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
                            PReg(XS0.0),
                            PReg(target.fp_scratch0),
                            &mut scratch.resolved,
                        );
                        for &mv in &scratch.resolved {
                            emit_x64_move(
                                mv.dst,
                                mv.src,
                                mv.ty,
                                Xmm(target.fp_scratch1),
                                frame,
                                cfg,
                                buf,
                            );
                        }
                    }
                    let mut e = X64Enc::new(buf);
                    if let Some(c) = ct.idx_const {
                        e.mov_imm64(a2, c as u64);
                    }
                    if let Some(c) = ct.len_const {
                        e.mov_imm64(a3, c as u64);
                    }
                    e.mov_imm32(a1, ct.packed_line_col);
                    e.jmp(common_lbl);
                }
            }
            for &(file_did, is_contract, common_lbl) in &scratch.trap_files {
                buf.bind_label(common_lbl);
                let mut e = X64Enc::new(buf);
                e.lea_rip_data(a0, file_did.0);
                if has_v256 {
                    e.vzeroupper();
                }
                // Align RSP to 16 bytes for noreturn call (safe even when `omit_frame` is true).
                e.and_imm(true, Gpr::RSP, -16);
                if rt_win64 {
                    e.sub_imm(true, Gpr::RSP, 32);
                }
                let rt = if is_contract {
                    crate::runtime::RuntimeFn::TrapContractLoc
                } else {
                    crate::runtime::RuntimeFn::TrapBoundsLoc
                };
                if aot {
                    e.call_runtime_reloc(rt as u32);
                } else {
                    e.mov_imm64(XS0, rt.addr() as u64);
                    e.call_reg(XS0);
                }
                e.ud2();
            }
        }
    }

    buf.finish_labels()
}

#[allow(clippy::too_many_arguments)]
fn emit_x64_entry_moves(
    func: &IrFunc,
    target: &TargetDesc,
    locs: &[Loc],
    frame: &FramePlan,
    cfg: &OptConfig,
    caller_arg_reg: Gpr,
    caller_arg_base: i32,
    tmp_copies: &mut Vec<(Loc, Loc, IrType)>,
    resolved: &mut Vec<CopyMove>,
    stack_loads: &mut Vec<(Loc, i32, IrType)>,
    buf: &mut CodeBuf,
) {
    let entry = &func.blocks[0];
    tmp_copies.clear();
    stack_loads.clear();
    let mut gp_i = 0usize;
    let mut fp_i = 0usize;
    let mut pos = 0usize;
    let mut stack_off = 0i32;
    let mut win_stack_off = 32i32;
    #[allow(non_snake_case)]
    let XFS0 = Xmm(target.fp_scratch0);
    for &pv in &func.block_params[entry.params_range()] {
        let dst = locs[pv.0 as usize];
        let ty = func.val_ty(pv);
        let slot_sz: i32 = match ty {
            IrType::V128(_) => 16,
            IrType::V256(_) => 32,
            _ => 8,
        };
        if target.abi_is_win64 {
            let cls = match TargetDesc::reg_class(ty) {
                Some(c) => c,
                None => continue,
            };
            if pos < target.gp_args.len() {
                let src = match cls {
                    RegClass::Gp => Loc::Reg(PReg(target.gp_args[pos])),
                    RegClass::Fp => Loc::Reg(PReg(target.fp_args[pos])),
                };
                tmp_copies.push((dst, src, ty));
            } else {
                if dst != Loc::None {
                    stack_loads.push((dst, caller_arg_base + win_stack_off, ty));
                }
                win_stack_off += slot_sz;
            }
            pos += 1;
        } else {
            match TargetDesc::reg_class(ty) {
                Some(RegClass::Gp) => {
                    if gp_i < target.gp_args.len() {
                        tmp_copies.push((dst, Loc::Reg(PReg(target.gp_args[gp_i])), ty));
                        gp_i += 1;
                    } else {
                        if dst != Loc::None {
                            stack_loads.push((dst, caller_arg_base + stack_off, ty));
                        }
                        stack_off += slot_sz;
                    }
                }
                Some(RegClass::Fp) => {
                    if fp_i < target.fp_args.len() {
                        tmp_copies.push((dst, Loc::Reg(PReg(target.fp_args[fp_i])), ty));
                        fp_i += 1;
                    } else {
                        if dst != Loc::None {
                            stack_loads.push((dst, caller_arg_base + stack_off, ty));
                        }
                        stack_off += slot_sz;
                    }
                }
                None => continue,
            }
        }
    }
    resolve_parallel_copies(tmp_copies, PReg(XS0.0), PReg(XFS0.0), resolved);
    for &mv in resolved.iter() {
        emit_x64_move(mv.dst, mv.src, mv.ty, Xmm(target.fp_scratch1), frame, cfg, buf);
    }
    for &(dst, off, ty) in stack_loads.iter() {
        let mem = Mem::base_disp(caller_arg_reg, off);
        if let IrType::V256(lane) = ty {
            let xd = x64_dst_fp(dst, XFS0);
            if lane.is_float() {
                X64Enc::new(buf).vmovups256_load(xd, mem);
            } else {
                X64Enc::new(buf).vmovdqu256_load(xd, mem);
            }
            x64_store_if_spilled_v256(dst, xd, frame, buf);
        } else if matches!(ty, IrType::V128(_)) {
            let xd = x64_dst_fp(dst, XFS0);
            X64Enc::new(buf).movups_load(xd, mem);
            x64_store_if_spilled_v128(dst, xd, frame, buf);
        } else if ty.is_float() {
            let f64 = ty == IrType::F64;
            let xd = x64_dst_fp(dst, XFS0);
            X64Enc::new(buf).load_fp(f64, xd, mem);
            x64_store_if_spilled_fp(dst, xd, f64, frame, buf);
        } else {
            let rd = x64_dst_gp(dst, XS0);
            X64Enc::new(buf).load(true, rd, mem);
            x64_store_if_spilled_gp(dst, rd, frame, buf);
        }
    }
}

fn emit_x64_prologue(
    frame: &FramePlan,
    sp_sub: u32,
    is_win64: bool,
    freestanding: bool,
    use_fp: bool,
    isr_fp: bool,
    buf: &mut CodeBuf,
) {
    let over_align = frame.stack_align > 16;
    let prev = buf.push_origin(crate::link::OriginTag::PrologueEpilogue, u16::MAX);
    let prolog_start = buf.len() as u32;
    // Stack-allocated Win64 UNWIND_CODE entries `(slot_count, [w0, w1, w2])` in forward order.
    let mut uw_entries: [(u8, [u16; 3]); 64] = [(0, [0; 3]); 64];
    let mut uw_len = 0usize;
    let mut uw_overflow = over_align;
    {
        let mut e = X64Enc::new(buf);
        if use_fp {
            e.push(Gpr::RBP);
            if is_win64 && uw_len < uw_entries.len() {
                let off = (e.buf.len() as u32 - prolog_start) as u16;
                uw_entries[uw_len] = (1, [off | ((Gpr::RBP.0 as u16) << 12), 0, 0]);
                uw_len += 1;
            }
            e.mov(true, Gpr::RBP, Gpr::RSP);
        }
        for &r in &frame.saved_gp {
            e.push(Gpr(r.0));
            if is_win64 {
                if uw_len < uw_entries.len() {
                    let off = (e.buf.len() as u32 - prolog_start) as u16;
                    uw_entries[uw_len] = (1, [off | ((r.0 as u16) << 12), 0, 0]);
                    uw_len += 1;
                } else {
                    uw_overflow = true;
                }
            }
        }
        if isr_fp {
            e.mov(true, Gpr::RBP, Gpr::RSP);
        }
        let probe_total = sp_sub.saturating_add(if over_align { frame.stack_align } else { 0 });
        if sp_sub > 0 || over_align {
            if is_win64 && !freestanding && probe_total >= 4096 {
                // Probe 4 KB stack guard pages downward via volatile R10/R11 before one single
                // `sub rsp, sp_sub` so Win64 UNWIND_INFO stays a single UWOP_ALLOC_LARGE entry
                // and never exceeds the 255-byte SizeOfProlog limit for huge frames.
                e.mov(true, Gpr::R10, Gpr::RSP);
                e.mov(true, Gpr::R11, Gpr::RSP);
                e.sub_imm(true, Gpr::R11, probe_total as i32);
                let probe_loop = e.buf.new_label();
                let probe_done = e.buf.new_label();
                e.buf.bind_label(probe_loop);
                e.sub_imm(true, Gpr::R10, 4096);
                e.cmp(true, Gpr::R10, Gpr::R11);
                e.jcc(Cond::Be, probe_done);
                e.store(false, Mem::base_disp(Gpr::R10, 0), Gpr::RAX);
                e.jmp(probe_loop);
                e.buf.bind_label(probe_done);
                e.store(false, Mem::base_disp(Gpr::R11, 0), Gpr::RAX);
            }
            if sp_sub > 0 {
                e.sub_imm(true, Gpr::RSP, sp_sub as i32);
                if is_win64 {
                    if uw_len < uw_entries.len() {
                        let off = (e.buf.len() as u32 - prolog_start) as u16;
                        if sp_sub <= 128 && (sp_sub & 7) == 0 {
                            uw_entries[uw_len] =
                                (1, [off | (2 << 8) | ((((sp_sub / 8) - 1) as u16) << 12), 0, 0]);
                        } else if sp_sub <= 512 * 1024 - 8 && (sp_sub & 7) == 0 {
                            uw_entries[uw_len] = (2, [off | (1 << 8), (sp_sub / 8) as u16, 0]);
                        } else {
                            uw_entries[uw_len] = (
                                3,
                                [
                                    off | (1 << 8) | (1 << 12),
                                    (sp_sub & 0xFFFF) as u16,
                                    (sp_sub >> 16) as u16,
                                ],
                            );
                        }
                        uw_len += 1;
                    } else {
                        uw_overflow = true;
                    }
                }
            }
            if over_align {
                e.and_imm(true, Gpr::RSP, -(frame.stack_align as i32));
            }
        }
        for (i, &r) in frame.saved_fp.iter().enumerate() {
            let slot_off = frame.fp_save_base + i as u32 * 16;
            e.movups_store(Mem::base_disp(Gpr::RSP, slot_off as i32), Xmm(r.0));
            if is_win64 {
                if uw_len < uw_entries.len() {
                    let off = (e.buf.len() as u32 - prolog_start) as u16;
                    if slot_off / 16 <= 0xFFFF {
                        uw_entries[uw_len] = (
                            2,
                            [
                                off | (8 << 8) | ((r.0 as u16) << 12),
                                (slot_off / 16) as u16,
                                0,
                            ],
                        );
                    } else {
                        uw_entries[uw_len] = (
                            3,
                            [
                                off | (9 << 8) | ((r.0 as u16) << 12),
                                (slot_off & 0xFFFF) as u16,
                                (slot_off >> 16) as u16,
                            ],
                        );
                    }
                    uw_len += 1;
                } else {
                    uw_overflow = true;
                }
            }
        }
    }
    if is_win64 && !uw_overflow && uw_len > 0 {
        let prolog_size = buf.len() as u32 - prolog_start;
        if prolog_size <= 255 {
            // Win64 UNWIND_INFO requires entries ordered from highest code offset to lowest.
            let mut flat = [0u16; 128];
            let mut flen = 0usize;
            let mut fits = true;
            for idx in (0..uw_len).rev() {
                let (cnt, words) = uw_entries[idx];
                if flen + cnt as usize > flat.len() {
                    fits = false;
                    break;
                }
                for w in &words[..cnt as usize] {
                    flat[flen] = *w;
                    flen += 1;
                }
            }
            if fits && flen <= 255 {
                buf.set_win64_unwind(prolog_start, prolog_size as u8, &flat[..flen]);
            }
        }
    }
    buf.pop_origin(prev);
}

fn emit_x64_epilogue(
    frame: &FramePlan,
    sp_sub: u32,
    use_fp: bool,
    isr_fp: bool,
    buf: &mut CodeBuf,
) {
    let prev = buf.push_origin(crate::link::OriginTag::PrologueEpilogue, u16::MAX);
    let mut e = X64Enc::new(buf);
    for (i, &r) in frame.saved_fp.iter().enumerate() {
        e.movups_load(
            Xmm(r.0),
            Mem::base_disp(Gpr::RSP, (frame.fp_save_base + i as u32 * 16) as i32),
        );
    }
    if isr_fp {
        e.mov(true, Gpr::RSP, Gpr::RBP);
    } else if frame.stack_align > 16 {
        let saved_gp_bytes = (frame.saved_gp.len() as i32) * 8;
        if saved_gp_bytes == 0 {
            e.mov(true, Gpr::RSP, Gpr::RBP);
        } else {
            e.lea(Gpr::RSP, Mem::base_disp(Gpr::RBP, -saved_gp_bytes));
        }
    } else if sp_sub > 0 {
        e.add_imm(true, Gpr::RSP, sp_sub as i32);
    }
    for &r in frame.saved_gp.iter().rev() {
        e.pop(Gpr(r.0));
    }
    if use_fp {
        e.pop(Gpr::RBP);
    }
    buf.pop_origin(prev);
}

#[allow(clippy::too_many_arguments)]
fn emit_x64_inst(
    func: &IrFunc,
    target: &TargetDesc,
    locs: &[Loc],
    has_v256: bool,
    has_fma: bool,
    frame: &FramePlan,
    cfg: &OptConfig,
    aot: bool,
    inst: Inst,
    mem_override: Option<Mem>,
    tmp_copies: &mut Vec<(Loc, Loc, IrType)>,
    resolved: &mut Vec<CopyMove>,
    buf: &mut CodeBuf,
) {
    if inst.is_nop() {
        return;
    }
    #[allow(non_snake_case)]
    let XFS0 = Xmm(target.fp_scratch0);
    #[allow(non_snake_case)]
    let XFS1 = Xmm(target.fp_scratch1);
    let is_64 = inst.ty.is_64();
    let dst_loc = if inst.dst == ValueId::NONE {
        Loc::None
    } else {
        locs[inst.dst.0 as usize]
    };
    if inst.dst != ValueId::NONE
        && matches!(dst_loc, Loc::None | Loc::Remat(_))
        && !matches!(
            inst.op,
            Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. }
        )
    {
        return;
    }

    match inst.op {
        Op::Nop => {}
        Op::ConstInt(c) => {
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).mov_imm64(rd, c as u64);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::ConstFloat(bits) => {
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.mov_imm64(XS0, bits);
            e.movq_gx(xd, XS0);
            x64_store_if_spilled_fp(dst_loc, xd, inst.ty == IrType::F64, frame, buf);
        }
        Op::Copy(a) => emit_x64_move(
            dst_loc,
            locs[a.0 as usize],
            inst.ty,
            Xmm(target.fp_scratch1),
            frame,
            cfg,
            buf,
        ),
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::And(a, b)
        | Op::Or(a, b)
        | Op::Xor(a, b) => {
            if let Op::Mul(ma, mb) = inst.op {
                let max_shift = if is_64 { 63u32 } else { 31u32 };
                let ca = const_int_of(func, ma);
                let cb = const_int_of(func, mb);
                let pow2 = if let Some(c) = cb
                    && c > 0
                    && (c as u64).is_power_of_two()
                    && (1..=max_shift).contains(&(c as u64).trailing_zeros())
                {
                    Some((ma, (c as u64).trailing_zeros() as u8))
                } else if let Some(c) = ca
                    && c > 0
                    && (c as u64).is_power_of_two()
                    && (1..=max_shift).contains(&(c as u64).trailing_zeros())
                {
                    Some((mb, (c as u64).trailing_zeros() as u8))
                } else {
                    None
                };
                if let Some((src, shift)) = pow2 {
                    let ra = x64_load_gp(locs[src.0 as usize], XS0, is_64, frame, buf);
                    let rd = x64_dst_gp(dst_loc, XS0);
                    let mut e = X64Enc::new(buf);
                    if rd != ra {
                        e.mov(is_64, rd, ra);
                    }
                    e.shl_imm(is_64, rd, shift);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                    return;
                }
                let imm_mul = if let Some(c) = cb
                    && (!is_64 || i32::try_from(c).is_ok())
                {
                    Some((ma, c as i32))
                } else if let Some(c) = ca
                    && (!is_64 || i32::try_from(c).is_ok())
                {
                    Some((mb, c as i32))
                } else {
                    None
                };
                if let Some((src, imm)) = imm_mul {
                    let ra = x64_load_gp(locs[src.0 as usize], XS0, is_64, frame, buf);
                    let rd = x64_dst_gp(dst_loc, XS0);
                    X64Enc::new(buf).imul_imm32(is_64, rd, ra, imm);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                    return;
                }
            } else {
                let fits_i32 = |c: i64| !is_64 || i32::try_from(c).is_ok();
                let imm_pair = match inst.op {
                    Op::Sub(sa, sb) => const_int_of(func, sb)
                        .filter(|&c| fits_i32(c))
                        .map(|c| (sa, c as i32)),
                    _ => const_int_of(func, b)
                        .filter(|&c| fits_i32(c))
                        .map(|c| (a, c as i32))
                        .or_else(|| {
                            const_int_of(func, a)
                                .filter(|&c| fits_i32(c))
                                .map(|c| (b, c as i32))
                        }),
                };
                if let Some((src, imm)) = imm_pair {
                    let ra = x64_load_gp(locs[src.0 as usize], XS0, is_64, frame, buf);
                    let rd = x64_dst_gp(dst_loc, XS0);
                    let mut e = X64Enc::new(buf);
                    if rd != ra {
                        e.mov(is_64, rd, ra);
                    }
                    match inst.op {
                        Op::Add(..) => e.add_imm(is_64, rd, imm),
                        Op::Sub(..) => e.sub_imm(is_64, rd, imm),
                        Op::And(..) => e.and_imm(is_64, rd, imm),
                        Op::Or(..) => e.or_imm(is_64, rd, imm),
                        Op::Xor(..) => e.xor_imm(is_64, rd, imm),
                        _ => unreachable!(),
                    }
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                    return;
                }
            }
            let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
            let rb = x64_load_gp(locs[b.0 as usize], XS1, is_64, frame, buf);
            // Compute safely in XS0 if `rd == rb && rd != ra` so we never clobber `rb`.
            let rd = x64_dst_gp(dst_loc, XS0);
            let work = if rd == rb && rd != ra { XS0 } else { rd };
            let mut e = X64Enc::new(buf);
            if work != ra {
                e.mov(is_64, work, ra);
            }
            match inst.op {
                Op::Add(..) => e.add(is_64, work, rb),
                Op::Sub(..) => e.sub(is_64, work, rb),
                Op::Mul(..) => e.imul(is_64, work, rb),
                Op::And(..) => e.and(is_64, work, rb),
                Op::Or(..) => e.or(is_64, work, rb),
                Op::Xor(..) => e.xor(is_64, work, rb),
                _ => unreachable!(),
            }
            if work != rd {
                e.mov(is_64, rd, work);
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::SAddTrap(a, b)
        | Op::UAddTrap(a, b)
        | Op::SSubTrap(a, b)
        | Op::USubTrap(a, b)
        | Op::SMulTrap(a, b)
        | Op::UMulTrap(a, b) => {
            let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
            let rb = x64_load_gp(locs[b.0 as usize], XS1, is_64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            let signed = matches!(
                inst.op,
                Op::SAddTrap(..) | Op::SSubTrap(..) | Op::SMulTrap(..)
            );
            match inst.ty {
                IrType::I8 | IrType::I16 => {
                    let is_8 = inst.ty == IrType::I8;
                    e.mov(false, XS0, ra);
                    e.mov(false, XS1, rb);
                    if signed {
                        if is_8 {
                            e.shl_imm(false, XS0, 24);
                            e.sar_imm(false, XS0, 24);
                            e.shl_imm(false, XS1, 24);
                            e.sar_imm(false, XS1, 24);
                        } else {
                            e.shl_imm(false, XS0, 16);
                            e.sar_imm(false, XS0, 16);
                            e.shl_imm(false, XS1, 16);
                            e.sar_imm(false, XS1, 16);
                        }
                    } else if is_8 {
                        e.movzx_r8(XS0, XS0);
                        e.movzx_r8(XS1, XS1);
                    } else {
                        e.shl_imm(false, XS0, 16);
                        e.shr_imm(false, XS0, 16);
                        e.shl_imm(false, XS1, 16);
                        e.shr_imm(false, XS1, 16);
                    }
                    match inst.op {
                        Op::SAddTrap(..) | Op::UAddTrap(..) => e.add(false, XS0, XS1),
                        Op::SSubTrap(..) | Op::USubTrap(..) => e.sub(false, XS0, XS1),
                        Op::SMulTrap(..) | Op::UMulTrap(..) => e.imul(false, XS0, XS1),
                        _ => unreachable!(),
                    }
                    e.mov(false, XS1, XS0);
                    if signed {
                        if is_8 {
                            e.shl_imm(false, XS1, 24);
                            e.sar_imm(false, XS1, 24);
                        } else {
                            e.shl_imm(false, XS1, 16);
                            e.sar_imm(false, XS1, 16);
                        }
                    } else if is_8 {
                        e.movzx_r8(XS1, XS1);
                    } else {
                        e.shl_imm(false, XS1, 16);
                        e.shr_imm(false, XS1, 16);
                    }
                    e.cmp(false, XS0, XS1);
                    e.buf.emit_u8(0x74); // JE +2 (skip UD2)
                    e.buf.emit_u8(0x02);
                    asm!(e, "je +2");
                    e.ud2();
                    if is_8 {
                        e.movzx_r8(rd, XS0);
                    } else {
                        e.mov(false, rd, XS0);
                        e.shl_imm(false, rd, 16);
                        e.shr_imm(false, rd, 16);
                    }
                }
                _ => match inst.op {
                    Op::UMulTrap(..) => {
                        e.mov(is_64, XS1, rb);
                        e.mov(is_64, XS0, ra);
                        e.push(Gpr::RAX);
                        e.push(Gpr::RDX);
                        e.mov(is_64, Gpr::RAX, XS0);
                        // MUL r/m32 or r/m64 (`F7 /4`)
                        e.emit_rex(is_64, false, false, XS1.hi());
                        e.buf.emit_u8(0xF7);
                        e.emit_modrm(0b11, 4, XS1.low3());
                        asm!(e, "mul {}", XS1.name(is_64));
                        e.buf.emit_u8(0x73); // JNC +2 (skip UD2)
                        e.buf.emit_u8(0x02);
                        asm!(e, "jnc +2");
                        e.ud2();
                        e.mov(is_64, XS0, Gpr::RAX);
                        e.pop(Gpr::RDX);
                        e.pop(Gpr::RAX);
                        if rd != XS0 {
                            e.mov(is_64, rd, XS0);
                        }
                    }
                    _ => {
                        let work = if rd == rb && rd != ra { XS0 } else { rd };
                        if work != ra {
                            e.mov(is_64, work, ra);
                        }
                        match inst.op {
                            Op::SAddTrap(..) | Op::UAddTrap(..) => e.add(is_64, work, rb),
                            Op::SSubTrap(..) | Op::USubTrap(..) => e.sub(is_64, work, rb),
                            Op::SMulTrap(..) => e.imul(is_64, work, rb),
                            _ => unreachable!(),
                        }
                        // JNO (0x71) for signed overflow, JNC (0x73) for unsigned carry/borrow
                        e.buf.emit_u8(if signed { 0x71 } else { 0x73 });
                        e.buf.emit_u8(0x02); // skip 2-byte UD2
                        asm!(e, "{} +2", if signed { "jno" } else { "jnc" });
                        e.ud2();
                        if work != rd {
                            e.mov(is_64, rd, work);
                        }
                    }
                },
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::SDiv(a, b) | Op::UDiv(a, b) | Op::SRem(a, b) | Op::URem(a, b) => {
            let want_rem = matches!(inst.op, Op::SRem(..) | Op::URem(..));
            let is_unsigned = matches!(inst.op, Op::UDiv(..) | Op::URem(..));
            if is_unsigned
                && matches!(inst.ty, IrType::I32 | IrType::I64)
                && let Some(c) = const_int_of(func, b)
            {
                let d64 = if is_64 { c as u64 } else { (c as u32) as u64 };
                if d64 > 1 && d64.is_power_of_two() && (!want_rem || !is_64 || (d64 - 1) <= i32::MAX as u64) {
                    let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
                    let rd = x64_dst_gp(dst_loc, XS0);
                    let mut e = X64Enc::new(buf);
                    if rd != ra {
                        e.mov(is_64, rd, ra);
                    }
                    if want_rem {
                        e.and_imm(is_64, rd, (d64 - 1) as i32);
                    } else {
                        e.shr_imm(is_64, rd, d64.trailing_zeros() as u8);
                    }
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                    return;
                }
                if !is_64 && (d64 as u32) >= 3 && !(d64 as u32).is_power_of_two() {
                    let d32 = d64 as u32;
                    let (mult, shift, needs_add) = magic_udiv32(d32);
                    let ra = x64_load_gp(locs[a.0 as usize], XS0, false, frame, buf);
                    let mut e = X64Enc::new(buf);
                    // Zero-extend 32-bit numerator into 64-bit XS0.
                    e.mov(false, XS0, ra);
                    e.mov_imm32(XS1, mult);
                    e.imul(true, XS1, XS0);
                    if needs_add {
                        e.shr_imm(true, XS1, 32);
                        e.add(true, XS1, XS0);
                        e.shr_imm(true, XS1, shift);
                    } else {
                        e.shr_imm(true, XS1, shift);
                    }
                    let res_reg = if want_rem {
                        e.imul_imm32(false, XS1, XS1, d32 as i32);
                        e.sub(false, XS0, XS1);
                        XS0
                    } else {
                        XS1
                    };
                    let rd = x64_dst_gp(dst_loc, res_reg);
                    if rd != res_reg {
                        e.mov(false, rd, res_reg);
                    }
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                    return;
                }
            }
            let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
            let rb = x64_load_gp(locs[b.0 as usize], XS1, is_64, frame, buf);
            let mut e = X64Enc::new(buf);
            match (inst.ty, is_unsigned) {
                (IrType::I8, false) => {
                    e.movsx_r8(false, XS1, rb);
                    e.movsx_r8(false, XS0, ra);
                }
                (IrType::I8, true) => {
                    e.movzx_r8(XS1, rb);
                    e.movzx_r8(XS0, ra);
                }
                (IrType::I16, false) => {
                    e.movsx_r16(false, XS1, rb);
                    e.movsx_r16(false, XS0, ra);
                }
                (IrType::I16, true) => {
                    e.movzx_r16(XS1, rb);
                    e.movzx_r16(XS0, ra);
                }
                _ => {
                    e.mov(is_64, XS1, rb);
                    e.mov(is_64, XS0, ra);
                }
            }
            // Preserve RAX & RDX across idiv/div.
            e.push(Gpr::RAX);
            e.push(Gpr::RDX);
            e.mov(is_64, Gpr::RAX, XS0);
            match inst.op {
                Op::SDiv(..) | Op::SRem(..) => {
                    if is_64 {
                        e.cqo();
                    } else {
                        e.cdq();
                    }
                    e.idiv(is_64, XS1);
                }
                _ => {
                    e.xor(false, Gpr::RDX, Gpr::RDX);
                    e.div(is_64, XS1);
                }
            }
            e.mov(is_64, XS0, if want_rem { Gpr::RDX } else { Gpr::RAX });
            e.pop(Gpr::RDX);
            e.pop(Gpr::RAX);
            let rd = x64_dst_gp(dst_loc, XS0);
            if rd != XS0 {
                X64Enc::new(buf).mov(is_64, rd, XS0);
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Shl(a, b) | Op::LShr(a, b) | Op::AShr(a, b) => {
            if let Some(c) = const_int_of(func, b) {
                let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
                let rd = x64_dst_gp(dst_loc, XS0);
                let imm = (c as u64 & if is_64 { 63 } else { 31 }) as u8;
                let mut e = X64Enc::new(buf);
                match (inst.op, inst.ty) {
                    (Op::LShr(..), IrType::I8) => e.movzx_r8(rd, ra),
                    (Op::LShr(..), IrType::I16) => e.movzx_r16(rd, ra),
                    (Op::AShr(..), IrType::I8) => e.movsx_r8(false, rd, ra),
                    (Op::AShr(..), IrType::I16) => e.movsx_r16(false, rd, ra),
                    _ if rd != ra => e.mov(is_64, rd, ra),
                    _ => {}
                }
                if imm != 0 {
                    match inst.op {
                        Op::Shl(..) => e.shl_imm(is_64, rd, imm),
                        Op::LShr(..) => e.shr_imm(is_64, rd, imm),
                        Op::AShr(..) => e.sar_imm(is_64, rd, imm),
                        _ => unreachable!(),
                    }
                }
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                return;
            }
            let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
            let rb = x64_load_gp(locs[b.0 as usize], XS1, false, frame, buf);
            let mut e = X64Enc::new(buf);
            match (inst.op, inst.ty) {
                (Op::LShr(..), IrType::I8) => e.movzx_r8(XS0, ra),
                (Op::LShr(..), IrType::I16) => e.movzx_r16(XS0, ra),
                (Op::AShr(..), IrType::I8) => e.movsx_r8(false, XS0, ra),
                (Op::AShr(..), IrType::I16) => e.movsx_r16(false, XS0, ra),
                _ => e.mov(is_64, XS0, ra),
            }
            e.mov(false, XS1, rb);
            e.push(Gpr::RCX);
            e.mov(false, Gpr::RCX, XS1);
            match inst.op {
                Op::Shl(..) => e.shl_cl(is_64, XS0),
                Op::LShr(..) => e.shr_cl(is_64, XS0),
                Op::AShr(..) => e.sar_cl(is_64, XS0),
                _ => unreachable!(),
            }
            e.pop(Gpr::RCX);
            let rd = x64_dst_gp(dst_loc, XS0);
            if rd != XS0 {
                X64Enc::new(buf).mov(is_64, rd, XS0);
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Neg(a) => {
            let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            if rd != ra {
                e.mov(is_64, rd, ra);
            }
            e.neg(is_64, rd);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Not(a) => {
            let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            if rd != ra {
                e.mov(is_64, rd, ra);
            }
            e.not(is_64, rd);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Ctz(a) => {
            let src_64 = func.val_ty(a).is_64();
            let ra = x64_load_gp(locs[a.0 as usize], XS0, src_64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            e.bsf(src_64, XS1, ra);
            e.mov_imm32(rd, if src_64 { 64 } else { 32 });
            e.cmovne(false, rd, XS1);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Clz(a) => {
            let src_64 = func.val_ty(a).is_64();
            let ra = x64_load_gp(locs[a.0 as usize], XS0, src_64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            e.bsr(src_64, XS1, ra);
            e.mov_imm32(rd, if src_64 { 127 } else { 63 });
            e.cmovne(false, rd, XS1);
            e.xor_imm(false, rd, if src_64 { 63 } else { 31 });
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Popcnt(a) => {
            let src_64 = func.val_ty(a).is_64();
            let ra = x64_load_gp(locs[a.0 as usize], XS0, src_64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).popcnt(src_64, rd, ra);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::FAdd(a, b)
        | Op::FSub(a, b)
        | Op::FMul(a, b)
        | Op::FDiv(a, b)
        | Op::FMin(a, b)
        | Op::FMax(a, b) => {
            let f64 = inst.ty == IrType::F64;
            let xa = x64_load_fp(locs[a.0 as usize], XFS0, f64, frame, buf);
            let xb = x64_load_fp(locs[b.0 as usize], XFS1, f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let work = if xd == xb && xd != xa { XFS0 } else { xd };
            let mut e = X64Enc::new(buf);
            if work != xa {
                e.movfp(f64, work, xa);
            }
            match inst.op {
                Op::FAdd(..) => e.addfp(f64, work, xb),
                Op::FSub(..) => e.subfp(f64, work, xb),
                Op::FMul(..) => e.mulfp(f64, work, xb),
                Op::FDiv(..) => e.divfp(f64, work, xb),
                Op::FMin(..) => e.minfp(f64, work, xb),
                Op::FMax(..) => e.maxfp(f64, work, xb),
                _ => unreachable!(),
            }
            if work != xd {
                e.movfp(f64, xd, work);
            }
            x64_store_if_spilled_fp(dst_loc, xd, f64, frame, buf);
        }
        Op::ICmp(cc, a, b) => {
            emit_x64_cmp_operands(func, locs, frame, cc, a, b, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            e.setcc(icmp_to_x64(cc), rd);
            e.movzx_r8(rd, rd);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::FCmp(cc, a, b) => {
            let f64 = func.val_ty(a) == IrType::F64;
            let xa = x64_load_fp(locs[a.0 as usize], XFS0, f64, frame, buf);
            let xb = x64_load_fp(locs[b.0 as usize], XFS1, f64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            match cc {
                FCmpCond::Lt => {
                    // Swap operands: `xb > xa` (seta: CF=0 && ZF=0) is false on NaN.
                    if f64 { e.ucomisd(xb, xa); } else { e.ucomiss(xb, xa); }
                    e.setcc(Cond::A, rd);
                    e.movzx_r8(rd, rd);
                }
                FCmpCond::Le => {
                    // Swap operands: `xb >= xa` (setae: CF=0) is false on NaN.
                    if f64 { e.ucomisd(xb, xa); } else { e.ucomiss(xb, xa); }
                    e.setcc(Cond::Ae, rd);
                    e.movzx_r8(rd, rd);
                }
                FCmpCond::Gt => {
                    if f64 { e.ucomisd(xa, xb); } else { e.ucomiss(xa, xb); }
                    e.setcc(Cond::A, rd);
                    e.movzx_r8(rd, rd);
                }
                FCmpCond::Ge => {
                    if f64 { e.ucomisd(xa, xb); } else { e.ucomiss(xa, xb); }
                    e.setcc(Cond::Ae, rd);
                    e.movzx_r8(rd, rd);
                }
                FCmpCond::Eq => {
                    if f64 { e.ucomisd(xa, xb); } else { e.ucomiss(xa, xb); }
                    e.setcc(Cond::E, rd);
                    e.setcc(Cond::Np, XS1);
                    e.and(false, rd, XS1);
                    e.movzx_r8(rd, rd);
                }
                FCmpCond::Ne => {
                    if f64 { e.ucomisd(xa, xb); } else { e.ucomiss(xa, xb); }
                    e.setcc(Cond::Ne, rd);
                    e.setcc(Cond::P, XS1);
                    e.or(false, rd, XS1);
                    e.movzx_r8(rd, rd);
                }
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::SExt(a) => {
            let src_ty = func.val_ty(a);
            let ra = x64_load_gp(locs[a.0 as usize], XS0, src_ty.is_64(), frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            match src_ty {
                IrType::I8 => X64Enc::new(buf).movsx_r8(is_64, rd, ra),
                IrType::I16 => X64Enc::new(buf).movsx_r16(is_64, rd, ra),
                IrType::I32 if is_64 => X64Enc::new(buf).movsxd(rd, ra),
                _ => X64Enc::new(buf).mov(is_64, rd, ra),
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::ZExt(a) => {
            let src_ty = func.val_ty(a);
            let ra = x64_load_gp(locs[a.0 as usize], XS0, src_ty.is_64(), frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            match src_ty {
                IrType::I8 => X64Enc::new(buf).movzx_r8(rd, ra),
                IrType::I16 => X64Enc::new(buf).movzx_r16(rd, ra),
                IrType::I32 => X64Enc::new(buf).mov(false, rd, ra),
                _ => X64Enc::new(buf).mov(is_64, rd, ra),
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Trunc(a) => {
            let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            match inst.ty {
                IrType::I8 => X64Enc::new(buf).movzx_r8(rd, ra),
                IrType::I16 => X64Enc::new(buf).movzx_r16(rd, ra),
                _ => X64Enc::new(buf).mov(is_64, rd, ra),
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::IntToFloat { src, signed } => {
            let src_ty = func.val_ty(src);
            let ra = x64_load_gp(locs[src.0 as usize], XS0, src_ty.is_64(), frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let dst_f64 = inst.ty == IrType::F64;
            let mut e = X64Enc::new(buf);
            if !signed && src_ty == IrType::I32 {
                // Zero-extend u32 to 64-bit signed i64 (exact fit) and convert.
                e.mov(false, XS0, ra);
                e.cvtsi2fp(true, dst_f64, xd, XS0);
            } else if !signed && src_ty == IrType::I64 {
                // Unsigned u64 -> f64/f32: if MSB clear, direct cvtsi2fp; else halve-with-sticky-bit and double.
                let lbl_big = e.buf.new_label();
                let lbl_done = e.buf.new_label();
                e.test(true, ra, ra);
                e.jcc(Cond::L, lbl_big);
                e.cvtsi2fp(true, dst_f64, xd, ra);
                e.jmp(lbl_done);
                e.buf.bind_label(lbl_big);
                e.mov(true, XS1, ra);
                e.shr_imm(true, XS1, 1);
                e.mov(true, XS0, ra);
                e.and_imm(true, XS0, 1);
                e.or(true, XS1, XS0);
                e.cvtsi2fp(true, dst_f64, xd, XS1);
                e.addfp(dst_f64, xd, xd);
                e.buf.bind_label(lbl_done);
            } else {
                let (use_64, cvt_reg) = match src_ty {
                    IrType::I8 => {
                        if signed {
                            e.movsx_r8(false, XS0, ra);
                        } else {
                            e.movzx_r8(XS0, ra);
                        }
                        (false, XS0)
                    }
                    IrType::I16 => {
                        if signed {
                            e.movsx_r16(false, XS0, ra);
                        } else {
                            e.movzx_r16(XS0, ra);
                        }
                        (false, XS0)
                    }
                    _ => (src_ty.is_64(), ra),
                };
                e.cvtsi2fp(use_64, dst_f64, xd, cvt_reg);
            }
            x64_store_if_spilled_fp(dst_loc, xd, dst_f64, frame, buf);
        }
        Op::FloatToInt { src, signed } => {
            let src_f64 = func.val_ty(src) == IrType::F64;
            let xa = x64_load_fp(locs[src.0 as usize], XFS0, src_f64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            if !signed && is_64 {
                let mut e = X64Enc::new(buf);
                let lbl_big = e.buf.new_label();
                let lbl_done = e.buf.new_label();
                if src_f64 {
                    e.mov_imm64(XS1, 0x43E0_0000_0000_0000u64);
                    e.movq_gx(XFS1, XS1);
                    e.ucomisd(xa, XFS1);
                } else {
                    e.mov_imm32(XS1, 0x5F00_0000u32);
                    e.movq_gx(XFS1, XS1);
                    e.ucomiss(xa, XFS1);
                }
                e.jcc(Cond::Ae, lbl_big);
                e.cvttfp2si(true, src_f64, rd, xa);
                e.jmp(lbl_done);
                e.buf.bind_label(lbl_big);
                if xa != XFS0 {
                    e.movfp(src_f64, XFS0, xa);
                }
                e.subfp(src_f64, XFS0, XFS1);
                e.cvttfp2si(true, src_f64, rd, XFS0);
                e.mov_imm64(XS1, 0x8000_0000_0000_0000u64);
                e.or(true, rd, XS1);
                e.buf.bind_label(lbl_done);
            } else {
                // For unsigned u32/u16/u8, convert to 64-bit signed (covers full [0, 2^32-1]).
                let cvt_64 = is_64 || !signed;
                X64Enc::new(buf).cvttfp2si(cvt_64, src_f64, rd, xa);
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::SlotAddr(slot) => {
            let off = frame.slot_offsets[slot.0 as usize] as i32;
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).lea(rd, Mem::base_disp(Gpr::RSP, off));
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::DataAddr(did) => {
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).lea_rip_data(rd, did.0);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::ObjcSelRef(did) => {
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).mov_rip_objc_ref(rd, did.0, false);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::ObjcClassRef(did) => {
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).mov_rip_objc_ref(rd, did.0, true);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::ExternDataAddr(did) => {
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).mov_rip_extern_data(rd, did.0);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::FnAddr(fid) => {
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).lea_rip_fn(rd, fid);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Load { ptr, offset } | Op::LoadMeta { ptr, offset } | Op::VolatileLoad { ptr, offset } => {
            let mem = if let Some(m) = mem_override {
                m
            } else if let Loc::Remat(ri) = locs[ptr.0 as usize]
                && let RematOp::SlotAddr(s, d) = frame.remats[ri as usize]
                && let Some(disp) = (frame.slot_offsets[s.0 as usize] as i32)
                    .checked_add(d)
                    .and_then(|x| x.checked_add(offset))
            {
                Mem::base_disp(Gpr::RSP, disp)
            } else {
                let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            if let IrType::V256(lane) = inst.ty {
                let xd = x64_dst_fp(dst_loc, XFS0);
                if lane.is_float() {
                    X64Enc::new(buf).vmovups256_load(xd, mem);
                } else {
                    X64Enc::new(buf).vmovdqu256_load(xd, mem);
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
            } else if matches!(inst.ty, IrType::V128(_)) {
                let xd = x64_dst_fp(dst_loc, XFS0);
                X64Enc::new(buf).movups_load(xd, mem);
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
            } else if inst.ty.is_float() {
                let xd = x64_dst_fp(dst_loc, XFS0);
                X64Enc::new(buf).load_fp(inst.ty == IrType::F64, xd, mem);
                x64_store_if_spilled_fp(dst_loc, xd, inst.ty == IrType::F64, frame, buf);
            } else {
                let rd = x64_dst_gp(dst_loc, XS0);
                match inst.ty {
                    IrType::I8 => X64Enc::new(buf).load_u8(rd, mem),
                    IrType::I16 => X64Enc::new(buf).load_u16(rd, mem),
                    _ => X64Enc::new(buf).load(is_64, rd, mem),
                }
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
        }
        Op::Store { ptr, offset, val } | Op::VolatileStore { ptr, offset, val } => {
            let mem = if let Some(m) = mem_override {
                m
            } else if let Loc::Remat(ri) = locs[ptr.0 as usize]
                && let RematOp::SlotAddr(s, d) = frame.remats[ri as usize]
                && let Some(disp) = (frame.slot_offsets[s.0 as usize] as i32)
                    .checked_add(d)
                    .and_then(|x| x.checked_add(offset))
            {
                Mem::base_disp(Gpr::RSP, disp)
            } else {
                let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            let vty = func.val_ty(val);
            if let IrType::V256(lane) = vty {
                let xv = x64_load_v256(locs[val.0 as usize], XFS0, frame, buf);
                if lane.is_float() {
                    X64Enc::new(buf).vmovups256_store(mem, xv);
                } else {
                    X64Enc::new(buf).vmovdqu256_store(mem, xv);
                }
            } else if matches!(vty, IrType::V128(_)) {
                let xv = x64_load_v128(locs[val.0 as usize], XFS0, frame, buf);
                X64Enc::new(buf).movups_store(mem, xv);
            } else if vty.is_float() {
                let xv = x64_load_fp(locs[val.0 as usize], XFS0, vty == IrType::F64, frame, buf);
                X64Enc::new(buf).store_fp(vty == IrType::F64, mem, xv);
            } else {
                let rv = x64_load_gp(locs[val.0 as usize], XS1, vty.is_64(), frame, buf);
                match vty {
                    IrType::I8 => X64Enc::new(buf).store_u8(mem, rv),
                    IrType::I16 => X64Enc::new(buf).store_u16(mem, rv),
                    _ => X64Enc::new(buf).store(vty.is_64(), mem, rv),
                }
            }
        }
        Op::Memcpy { dst, src, size } => {
            if size == 0 {
                return;
            }
            let rd = x64_load_gp(locs[dst.0 as usize], XS0, true, frame, buf);
            let rs = x64_load_gp(locs[src.0 as usize], XS1, true, frame, buf);
            let mut e = X64Enc::new(buf);
            if size > 256 {
                if rd != XS0 {
                    e.mov(true, XS0, rd);
                }
                if rs != XS1 {
                    e.mov(true, XS1, rs);
                }
                e.push(Gpr::RDI);
                e.push(Gpr::RSI);
                e.push(Gpr::RCX);
                e.mov(true, Gpr::RDI, XS0);
                e.mov(true, Gpr::RSI, XS1);
                e.mov_imm32(Gpr::RCX, size);
                e.rep_movsb();
                e.pop(Gpr::RCX);
                e.pop(Gpr::RSI);
                e.pop(Gpr::RDI);
                return;
            }
            let sz = size as i32;
            let allow_simd = !func.no_simd
                && !matches!(func.call_conv, CallConv::Interrupt | CallConv::InterruptErrorCode);
            if allow_simd && has_v256 && sz >= 32 {
                let mut off = 0i32;
                while off + 32 <= sz {
                    e.vmovdqu256_load(XFS0, Mem::base_disp(rs, off));
                    e.vmovdqu256_store(Mem::base_disp(rd, off), XFS0);
                    off += 32;
                }
                if off < sz {
                    e.vmovdqu256_load(XFS0, Mem::base_disp(rs, sz - 32));
                    e.vmovdqu256_store(Mem::base_disp(rd, sz - 32), XFS0);
                }
                return;
            }
            if allow_simd && sz >= 16 {
                let mut off = 0i32;
                if has_v256 {
                    while off + 16 <= sz {
                        e.vmovdqu128_load(XFS0, Mem::base_disp(rs, off));
                        e.vmovdqu128_store(Mem::base_disp(rd, off), XFS0);
                        off += 16;
                    }
                    if off < sz {
                        e.vmovdqu128_load(XFS0, Mem::base_disp(rs, sz - 16));
                        e.vmovdqu128_store(Mem::base_disp(rd, sz - 16), XFS0);
                    }
                } else {
                    while off + 16 <= sz {
                        e.movups_load(XFS0, Mem::base_disp(rs, off));
                        e.movups_store(Mem::base_disp(rd, off), XFS0);
                        off += 16;
                    }
                    if off < sz {
                        e.movups_load(XFS0, Mem::base_disp(rs, sz - 16));
                        e.movups_store(Mem::base_disp(rd, sz - 16), XFS0);
                    }
                }
                return;
            }
            let (tmp, saved_rax) = if rd != XS0 && rs != XS0 {
                (XS0, false)
            } else if rd != XS1 && rs != XS1 {
                (XS1, false)
            } else {
                e.push(Gpr::RAX);
                (Gpr::RAX, true)
            };
            if sz >= 8 {
                let mut off = 0i32;
                while off + 8 <= sz {
                    e.load(true, tmp, Mem::base_disp(rs, off));
                    e.store(true, Mem::base_disp(rd, off), tmp);
                    off += 8;
                }
                if off < sz {
                    e.load(true, tmp, Mem::base_disp(rs, sz - 8));
                    e.store(true, Mem::base_disp(rd, sz - 8), tmp);
                }
            } else if sz >= 4 {
                e.load(false, tmp, Mem::base_disp(rs, 0));
                e.store(false, Mem::base_disp(rd, 0), tmp);
                if sz > 4 {
                    e.load(false, tmp, Mem::base_disp(rs, sz - 4));
                    e.store(false, Mem::base_disp(rd, sz - 4), tmp);
                }
            } else if sz >= 2 {
                e.load_u16(tmp, Mem::base_disp(rs, 0));
                e.store_u16(Mem::base_disp(rd, 0), tmp);
                if sz > 2 {
                    e.load_u16(tmp, Mem::base_disp(rs, sz - 2));
                    e.store_u16(Mem::base_disp(rd, sz - 2), tmp);
                }
            } else {
                e.load_u8(tmp, Mem::base_disp(rs, 0));
                e.store_u8(Mem::base_disp(rd, 0), tmp);
            }
            if saved_rax {
                e.pop(Gpr::RAX);
            }
        }
        Op::MemZero { dst, size } => {
            let rd = x64_load_gp(locs[dst.0 as usize], XS0, true, frame, buf);
            let mut e = X64Enc::new(buf);
            if rd != XS0 {
                e.mov(true, XS0, rd);
            }
            if size > 128 {
                e.push(Gpr::RDI);
                e.push(Gpr::RCX);
                e.push(Gpr::RAX);
                e.mov(true, Gpr::RDI, XS0);
                e.xor(false, Gpr::RAX, Gpr::RAX);
                e.mov_imm32(Gpr::RCX, size);
                e.rep_stosb();
                e.pop(Gpr::RAX);
                e.pop(Gpr::RCX);
                e.pop(Gpr::RDI);
            } else {
                e.xor(false, XS1, XS1);
                let mut off = 0i32;
                let sz = size as i32;
                while off + 8 <= sz {
                    e.store(true, Mem::base_disp(XS0, off), XS1);
                    off += 8;
                }
                if off + 4 <= sz {
                    e.store(false, Mem::base_disp(XS0, off), XS1);
                    off += 4;
                }
                if off + 2 <= sz {
                    e.store_u16(Mem::base_disp(XS0, off), XS1);
                    off += 2;
                }
                if off < sz {
                    e.store_u8(Mem::base_disp(XS0, off), XS1);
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
                emit_x64_move(
                    dst_loc,
                    ret_loc,
                    inst.ty,
                    Xmm(target.fp_scratch1),
                    frame,
                    cfg,
                    buf,
                );
            }
        }
        Op::Call { .. } | Op::CallIndirect { .. } | Op::CallRuntime { .. } => {
            match inst.op {
                Op::Call {
                    target_fn,
                    args,
                    call_conv,
                } => {
                    emit_x64_call_args(
                        func, target, locs, frame, cfg, args, None, call_conv, tmp_copies,
                        resolved, buf,
                    );
                    if has_v256 {
                        X64Enc::new(buf).vzeroupper();
                    }
                    X64Enc::new(buf).call_reloc(target_fn);
                }
                Op::CallIndirect { callee, args, call_conv } => {
                    emit_x64_call_args(
                        func,
                        target,
                        locs,
                        frame,
                        cfg,
                        args,
                        Some((locs[callee.0 as usize], Gpr::RAX)),
                        call_conv,
                        tmp_copies,
                        resolved,
                        buf,
                    );
                    if has_v256 {
                        X64Enc::new(buf).vzeroupper();
                    }
                    X64Enc::new(buf).call_reg(Gpr::RAX);
                }
                Op::CallRuntime { func: rt, args } => {
                    emit_x64_call_args(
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
                    let mut e = X64Enc::new(buf);
                    if has_v256 {
                        e.vzeroupper();
                    }
                    if aot {
                        e.call_runtime_reloc(rt as u32);
                    } else {
                        e.mov_imm64(XS0, rt.addr() as u64);
                        e.call_reg(XS0);
                    }
                }
                _ => unreachable!(),
            }
            if inst.dst != ValueId::NONE && dst_loc != Loc::None {
                let ret_loc = match TargetDesc::reg_class(inst.ty) {
                    Some(RegClass::Gp) => {
                        // C-ABI narrow integer returns (u8/i8/u16/i16/bool) leave upper bits
                        // of RAX undefined; sanitize to 32-bit zero-extended before use.
                        let r = Gpr(target.gp_ret);
                        match inst.ty {
                            IrType::I8 => X64Enc::new(buf).movzx_r8(r, r),
                            IrType::I16 => X64Enc::new(buf).movzx_r16(r, r),
                            _ => {}
                        }
                        Loc::Reg(PReg(target.gp_ret))
                    }
                    Some(RegClass::Fp) => Loc::Reg(PReg(target.fp_ret)),
                    None => Loc::None,
                };
                emit_x64_move(
                    dst_loc,
                    ret_loc,
                    inst.ty,
                    Xmm(target.fp_scratch1),
                    frame,
                    cfg,
                    buf,
                );
            }
        }
        Op::VLoad { ptr, offset } => {
            let mem = if let Some(m) = mem_override {
                m
            } else if let Loc::Remat(ri) = locs[ptr.0 as usize]
                && let RematOp::SlotAddr(s, d) = frame.remats[ri as usize]
                && let Some(disp) = (frame.slot_offsets[s.0 as usize] as i32)
                    .checked_add(d)
                    .and_then(|x| x.checked_add(offset))
            {
                Mem::base_disp(Gpr::RSP, disp)
            } else {
                let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            let xd = x64_dst_fp(dst_loc, XFS0);
            if let IrType::V256(lane) = inst.ty {
                if lane.is_float() {
                    X64Enc::new(buf).vmovups256_load(xd, mem);
                } else {
                    X64Enc::new(buf).vmovdqu256_load(xd, mem);
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
            } else {
                X64Enc::new(buf).movups_load(xd, mem);
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
            }
        }
        Op::VStore { ptr, offset, val } => {
            let mem = if let Some(m) = mem_override {
                m
            } else if let Loc::Remat(ri) = locs[ptr.0 as usize]
                && let RematOp::SlotAddr(s, d) = frame.remats[ri as usize]
                && let Some(disp) = (frame.slot_offsets[s.0 as usize] as i32)
                    .checked_add(d)
                    .and_then(|x| x.checked_add(offset))
            {
                Mem::base_disp(Gpr::RSP, disp)
            } else {
                let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            if let IrType::V256(lane) = func.val_ty(val) {
                let xv = x64_load_v256(locs[val.0 as usize], XFS0, frame, buf);
                if lane.is_float() {
                    X64Enc::new(buf).vmovups256_store(mem, xv);
                } else {
                    X64Enc::new(buf).vmovdqu256_store(mem, xv);
                }
            } else {
                let xv = x64_load_v128(locs[val.0 as usize], XFS0, frame, buf);
                X64Enc::new(buf).movups_store(mem, xv);
            }
        }
        Op::VStreamStore {
            ptr,
            offset,
            val,
            aligned,
        } => {
            let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
            if let IrType::V256(lane) = func.val_ty(val) {
                let xv = x64_load_v256(locs[val.0 as usize], XFS0, frame, buf);
                let mut e = X64Enc::new(buf);
                let base = if offset != 0 {
                    e.lea(XS0, Mem::base_disp(rp, offset));
                    XS0
                } else {
                    rp
                };
                if aligned {
                    e.vmovntdq256_store(Mem::base_disp(base, 0), xv);
                } else {
                    // Guard `vmovntdq` with a 32-byte alignment check so unaligned addresses never GPF.
                    e.emit_rex(false, false, false, base.hi());
                    e.buf.emit_u8(0xF7);
                    e.emit_modrm(0b11, 0, base.low3());
                    e.buf.emit_u32(31);
                    asm!(e, "test {}, 31", base.name(false));
                    let unaligned = e.buf.new_label();
                    let done = e.buf.new_label();
                    e.jcc(Cond::Ne, unaligned);
                    e.vmovntdq256_store(Mem::base_disp(base, 0), xv);
                    e.jmp(done);
                    e.buf.bind_label(unaligned);
                    if lane.is_float() {
                        e.vmovups256_store(Mem::base_disp(base, 0), xv);
                    } else {
                        e.vmovdqu256_store(Mem::base_disp(base, 0), xv);
                    }
                    e.buf.bind_label(done);
                }
                return;
            }
            let xv = x64_load_v128(locs[val.0 as usize], XFS0, frame, buf);
            let mut e = X64Enc::new(buf);
            let base = if offset != 0 {
                e.lea(XS0, Mem::base_disp(rp, offset));
                XS0
            } else {
                rp
            };
            if aligned {
                // Statically 16-byte aligned: emit branchless `movntdq [base], xv` (66 [REX] 0F E7 /r)
                e.buf.emit_u8(0x66);
                e.emit_mem_op(false, &[0x0F, 0xE7], xv.low3(), xv.hi(), Mem::base_disp(base, 0));
                asm!(e, "movntdq [{}], {}", base.name(true), xv.name());
            } else {
                // Guard `movntdq` with a 16-byte alignment check so unaligned addresses never GPF.
                // test r32, 15
                e.emit_rex(false, false, false, base.hi());
                e.buf.emit_u8(0xF7);
                e.emit_modrm(0b11, 0, base.low3());
                e.buf.emit_u32(15);
                asm!(e, "test {}, 15", base.name(false));
                let unaligned = e.buf.new_label();
                let done = e.buf.new_label();
                e.jcc(Cond::Ne, unaligned);
                // movntdq [base], xv  (66 [REX] 0F E7 /r)
                e.buf.emit_u8(0x66);
                e.emit_mem_op(false, &[0x0F, 0xE7], xv.low3(), xv.hi(), Mem::base_disp(base, 0));
                asm!(e, "movntdq [{}], {}", base.name(true), xv.name());
                e.jmp(done);
                e.buf.bind_label(unaligned);
                e.movups_store(Mem::base_disp(base, 0), xv);
                e.buf.bind_label(done);
            }
        }
        Op::StoreFence => {
            let e = X64Enc::new(buf);
            e.buf.emit_u8(0x0F);
            e.buf.emit_u8(0xAE);
            e.buf.emit_u8(0xF8);
            asm!(e, "sfence");
        }
        Op::CpuRelax => {
            let e = X64Enc::new(buf);
            e.buf.emit_u8(0xF3);
            e.buf.emit_u8(0x90);
            asm!(e, "pause");
        }
        Op::AtomicFence(ord) => {
            if ord >= 4 {
                let e = X64Enc::new(buf);
                e.buf.emit_bytes(&[0x0F, 0xAE, 0xF0]);
                asm!(e, "mfence");
            }
        }
        Op::AtomicLoad { ptr, .. } => {
            let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mem = Mem::base_disp(rp, 0);
            let mut e = X64Enc::new(buf);
            match inst.ty {
                IrType::I8 => e.load_u8(rd, mem),
                IrType::I16 => e.load_u16(rd, mem),
                IrType::I32 => e.load(false, rd, mem),
                _ => e.load(true, rd, mem),
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::AtomicStore { ptr, val, width, ord } => {
            let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
            let rv = x64_load_gp(locs[val.0 as usize], XS1, width == 8, frame, buf);
            let mem = Mem::base_disp(rp, 0);
            let mut e = X64Enc::new(buf);
            match width {
                1 => e.store_u8(mem, rv),
                2 => e.store_u16(mem, rv),
                4 => e.store(false, mem, rv),
                _ => e.store(true, mem, rv),
            }
            if ord >= 4 {
                e.buf.emit_bytes(&[0x0F, 0xAE, 0xF0]);
                asm!(e, "mfence");
            }
        }
        Op::AtomicRmw { kind, ptr, val, .. } => {
            use crate::ir::AtomicRmwKind;
            let width: u8 = match inst.ty {
                IrType::I8 => 1,
                IrType::I16 => 2,
                IrType::I32 => 4,
                _ => 8,
            };
            let is_64 = width == 8;
            let discard = inst.dst == ValueId::NONE;
            let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
            let rv = x64_load_gp(locs[val.0 as usize], XS1, is_64, frame, buf);
            let rd = if discard { XS1 } else { x64_dst_gp(dst_loc, XS1) };
            let mem = Mem::base_disp(rp, 0);
            let mut e = X64Enc::new(buf);
            let emit_rmw_mem = |e: &mut X64Enc, opcodes: &[u8], reg: Gpr, m: Mem| {
                let idx_hi = m.index.is_some_and(|(idx, _)| idx.hi());
                if width == 1 {
                    if reg.0 >= 4 || idx_hi || m.base.hi() {
                        e.emit_rex_always(false, reg.hi(), idx_hi, m.base.hi());
                    }
                    e.buf.emit_bytes(opcodes);
                    e.emit_mem_modrm(reg.low3(), m);
                } else {
                    if width == 2 {
                        e.buf.emit_u8(0x66);
                    }
                    e.emit_mem_op(is_64, opcodes, reg.low3(), reg.hi(), m);
                }
            };
            match kind {
                AtomicRmwKind::Swap => {
                    if rv != XS1 {
                        e.mov(is_64, XS1, rv);
                    }
                    emit_rmw_mem(&mut e, if width == 1 { &[0x86] } else { &[0x87] }, XS1, mem);
                    asm!(e, "xchg {}, {}", mem, XS1.name(is_64));
                    if !discard {
                        if width == 1 {
                            e.movzx_r8(rd, XS1);
                        } else if width == 2 {
                            e.movzx_r16(rd, XS1);
                        } else if rd != XS1 {
                            e.mov(is_64, rd, XS1);
                        }
                    }
                }
                AtomicRmwKind::Add | AtomicRmwKind::Sub => {
                    if rv != XS1 {
                        e.mov(is_64, XS1, rv);
                    }
                    if matches!(kind, AtomicRmwKind::Sub) {
                        e.neg(is_64, XS1);
                    }
                    e.buf.emit_u8(0xF0);
                    emit_rmw_mem(&mut e, if width == 1 { &[0x0F, 0xC0] } else { &[0x0F, 0xC1] }, XS1, mem);
                    asm!(e, "lock xadd {}, {}", mem, XS1.name(is_64));
                    if !discard {
                        if width == 1 {
                            e.movzx_r8(rd, XS1);
                        } else if width == 2 {
                            e.movzx_r16(rd, XS1);
                        } else if rd != XS1 {
                            e.mov(is_64, rd, XS1);
                        }
                    }
                }
                AtomicRmwKind::Or | AtomicRmwKind::And | AtomicRmwKind::Xor => {
                    if discard {
                        e.buf.emit_u8(0xF0);
                        let opc: &[u8] = match (kind, width == 1) {
                            (AtomicRmwKind::Or, true) => &[0x08],
                            (AtomicRmwKind::Or, false) => &[0x09],
                            (AtomicRmwKind::And, true) => &[0x20],
                            (AtomicRmwKind::And, false) => &[0x21],
                            (AtomicRmwKind::Xor, true) => &[0x30],
                            _ => &[0x31],
                        };
                        emit_rmw_mem(&mut e, opc, rv, mem);
                        let mn = match kind {
                            AtomicRmwKind::Or => "or",
                            AtomicRmwKind::And => "and",
                            _ => "xor",
                        };
                        asm!(e, "lock {mn} {}, {}", mem, rv.name(is_64));
                    } else {
                        // Return old value via `lock cmpxchg` loop (`rax` = expected/old, `XS1` = desired).
                        let save_rax = rd != Gpr::RAX;
                        if save_rax {
                            e.push(Gpr::RAX);
                        }
                        let mut ptr_reg = rp;
                        let mut val_reg = rv;
                        let mut pushed_rcx = false;
                        // Move `ptr_reg` out of `RAX`/`RCX` first so `RAX` (cmpxchg) and `RCX` (temp for `val_reg`) never alias it.
                        if ptr_reg == Gpr::RAX || ptr_reg == Gpr::RCX {
                            e.mov(true, XS0, ptr_reg);
                            ptr_reg = XS0;
                        }
                        // Move `val_reg` out of `RAX`/`XS1` since the loop overwrites both on every iteration.
                        if val_reg == Gpr::RAX || val_reg == XS1 {
                            e.push(Gpr::RCX);
                            pushed_rcx = true;
                            e.mov(is_64, Gpr::RCX, val_reg);
                            val_reg = Gpr::RCX;
                        }
                        let loop_mem = Mem::base_disp(ptr_reg, 0);
                        match width {
                            1 => e.load_u8(Gpr::RAX, loop_mem),
                            2 => e.load_u16(Gpr::RAX, loop_mem),
                            4 => e.load(false, Gpr::RAX, loop_mem),
                            _ => e.load(true, Gpr::RAX, loop_mem),
                        }
                        let loop_start = e.buf.len();
                        e.mov(is_64, XS1, Gpr::RAX);
                        match kind {
                            AtomicRmwKind::Or => e.or(is_64, XS1, val_reg),
                            AtomicRmwKind::And => e.and(is_64, XS1, val_reg),
                            _ => e.xor(is_64, XS1, val_reg),
                        }
                        e.buf.emit_u8(0xF0);
                        emit_rmw_mem(
                            &mut e,
                            if width == 1 { &[0x0F, 0xB0] } else { &[0x0F, 0xB1] },
                            XS1,
                            loop_mem,
                        );
                        asm!(e, "lock cmpxchg {}, {}", loop_mem, XS1.name(is_64));
                        let rel = (loop_start as isize) - ((e.buf.len() + 2) as isize);
                        e.buf.emit_bytes(&[0x75, rel as i8 as u8]);
                        asm!(e, "jne {rel}");
                        if pushed_rcx {
                            e.pop(Gpr::RCX);
                        }
                        if width == 1 {
                            e.movzx_r8(rd, Gpr::RAX);
                        } else if width == 2 {
                            e.movzx_r16(rd, Gpr::RAX);
                        } else if rd != Gpr::RAX {
                            e.mov(is_64, rd, Gpr::RAX);
                        }
                        if save_rax {
                            e.pop(Gpr::RAX);
                        }
                    }
                }
            }
            if !discard {
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
        }
        Op::AtomicCas { ptr, expected, desired, width, .. } => {
            let is_64 = width == 8;
            let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
            if rp != XS0 {
                X64Enc::new(buf).mov(true, XS0, rp);
            }
            let rdes = x64_load_gp(locs[desired.0 as usize], XS1, is_64, frame, buf);
            if rdes != XS1 {
                X64Enc::new(buf).mov(is_64, XS1, rdes);
            }
            let rd = x64_dst_gp(dst_loc, XS1);
            let save_rax = rd != Gpr::RAX;
            let mut e = X64Enc::new(buf);
            if save_rax {
                e.push(Gpr::RAX);
            }
            let sp_delta = if save_rax { 8i32 } else { 0i32 };
            match locs[expected.0 as usize] {
                Loc::Reg(r) => {
                    if r.0 != Gpr::RAX.0 {
                        e.mov(is_64, Gpr::RAX, Gpr(r.0));
                    }
                }
                Loc::Spill(slot) => {
                    let off = (frame.spill_base + slot as u32 * frame.spill_stride) as i32 + sp_delta;
                    e.load(is_64, Gpr::RAX, Mem::base_disp(Gpr::RSP, off));
                }
                Loc::Remat(ri) => match frame.remats[ri as usize] {
                    RematOp::ConstInt(c) => e.mov_imm64(Gpr::RAX, c as u64),
                    RematOp::SlotAddr(s, disp) => {
                        let off = frame.slot_offsets[s.0 as usize] as i32 + disp + sp_delta;
                        e.lea(Gpr::RAX, Mem::base_disp(Gpr::RSP, off));
                    }
                    RematOp::DataAddr(d) => e.lea_rip_data(Gpr::RAX, d.0),
                    RematOp::ConstFloat(bits, _) => e.mov_imm64(Gpr::RAX, bits),
                    RematOp::VZero => e.xor(false, Gpr::RAX, Gpr::RAX),
                },
                Loc::None => {}
            }
            let mem = Mem::base_disp(XS0, 0);
            e.buf.emit_u8(0xF0); // lock
            if width == 1 {
                e.emit_rex_always(false, XS1.hi(), false, XS0.hi());
                e.buf.emit_bytes(&[0x0F, 0xB0]);
                e.emit_mem_modrm(XS1.low3(), mem);
                asm!(e, "lock cmpxchg byte ptr [{}], {}", XS0.name(true), XS1.name(false));
            } else if width == 2 {
                e.buf.emit_u8(0x66);
                e.emit_mem_op(false, &[0x0F, 0xB1], XS1.low3(), XS1.hi(), mem);
                asm!(e, "lock cmpxchg word ptr [{}], {}", XS0.name(true), XS1.name(false));
            } else {
                e.emit_mem_op(is_64, &[0x0F, 0xB1], XS1.low3(), XS1.hi(), mem);
                asm!(e, "lock cmpxchg [{}], {}", XS0.name(true), XS1.name(is_64));
            }
            // sete XS1_low; movzx XS1, XS1_low
            e.emit_rex_always(false, false, false, XS1.hi());
            e.buf.emit_bytes(&[0x0F, 0x94, 0xC0 | XS1.low3()]);
            asm!(e, "sete {}b", XS1.name(false));
            e.movzx_r8(XS1, XS1);
            if save_rax {
                e.pop(Gpr::RAX);
            }
            if rd != XS1 {
                e.mov(false, rd, XS1);
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::LoadRelaxed64 { ptr, offset } => {
            let mem = if let Some(m) = mem_override {
                m
            } else {
                let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).load(true, rd, mem);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::StoreRelaxed64 { ptr, offset, val } | Op::StoreRelease64 { ptr, offset, val } => {
            let mem = if let Some(m) = mem_override {
                m
            } else {
                let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            let rv = x64_load_gp(locs[val.0 as usize], XS1, true, frame, buf);
            X64Enc::new(buf).store(true, mem, rv);
        }
        Op::AtomicOrRelaxed64 { ptr, offset, val } => {
            let mem = if let Some(m) = mem_override {
                m
            } else {
                let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            let rv = x64_load_gp(locs[val.0 as usize], XS1, true, frame, buf);
            let mut e = X64Enc::new(buf);
            e.buf.emit_u8(0xF0);
            e.emit_mem_op(true, &[0x09], rv.low3(), rv.hi(), mem);
            asm!(e, "lock or {}, {}", mem, rv.name(true));
        }
        Op::AsmOp { op, args_start, argc, imm } => {
            emit_x64_asm_op(
                func,
                target,
                op,
                &func.args[args_start as usize..(args_start as usize) + (argc as usize)],
                imm,
                dst_loc,
                locs,
                frame,
                XFS0,
                XFS1,
                buf,
            );
        }
        Op::Arm64LdN { .. }
        | Op::Arm64LdNLane { .. }
        | Op::Arm64StN { .. } => {
            unreachable!("AArch64-only op reached x86-64 backend")
        }
        Op::VExtractLane { .. }
        | Op::VInsertLane { .. }
        | Op::VPermuteU8 { .. }
        | Op::VMoveMask(..)
        | Op::VSplat(..)
        | Op::VAdd(..)
        | Op::VSub(..)
        | Op::VMul(..)
        | Op::VDiv(..)
        | Op::VUAddSat(..)
        | Op::VUSubSat(..)
        | Op::VSAddSat(..)
        | Op::VSSubSat(..)
        | Op::VNeg(..)
        | Op::VAnd(..)
        | Op::VOr(..)
        | Op::VXor(..)
        | Op::VNot(..)
        | Op::VShlImm(..)
        | Op::VLShrImm(..)
        | Op::VAShrImm(..)
        | Op::VShl(..)
        | Op::VLShr(..)
        | Op::VAShr(..)
        | Op::VFma(..)
        | Op::VSqrt(..)
        | Op::VAbs(..)
        | Op::VMin(..)
        | Op::VMax(..)
        | Op::VStep(..)
        | Op::VLoadExtend { .. }
        | Op::VTruncStore { .. }
        | Op::VCast { .. }
        | Op::VCmp(..)
        | Op::VSelect { .. }
        | Op::VReduce { .. } => {
            emit_x64_simd_inst(
                func,
                locs,
                has_fma,
                frame,
                inst,
                dst_loc,
                mem_override,
                XFS0,
                XFS1,
                buf,
            );
        }
        Op::Select { cond, a, b } => {
            let is_64 = matches!(inst.ty, IrType::I64 | IrType::Ptr);
            // `x64_load_gp` can emit `xor r, r` for rematerialized 0, which clobbers ZF.
            // When `cond` is in a register, load `b` and `a` BEFORE `test` so `xor` is safe;
            // otherwise load `b`/`a` using `mov_imm32(scratch, 0)` to preserve flags after `test`.
            let (rb, ra) = if let Loc::Reg(rc_r) = locs[cond.0 as usize] {
                let rb = x64_load_gp(locs[b.0 as usize], XS0, is_64, frame, buf);
                let ra = x64_load_gp(locs[a.0 as usize], XS1, is_64, frame, buf);
                X64Enc::new(buf).test(false, Gpr(rc_r.0), Gpr(rc_r.0));
                (rb, ra)
            } else {
                let rc = x64_load_gp(locs[cond.0 as usize], XS0, false, frame, buf);
                X64Enc::new(buf).test(false, rc, rc);
                let rb = match locs[b.0 as usize] {
                    Loc::Remat(idx)
                        if matches!(
                            frame.remats[idx as usize],
                            RematOp::ConstInt(0) | RematOp::ConstFloat(0, _) | RematOp::VZero
                        ) =>
                    {
                        X64Enc::new(buf).mov_imm32(XS0, 0);
                        XS0
                    }
                    loc => x64_load_gp(loc, XS0, is_64, frame, buf),
                };
                let ra = match locs[a.0 as usize] {
                    Loc::Remat(idx)
                        if matches!(
                            frame.remats[idx as usize],
                            RematOp::ConstInt(0) | RematOp::ConstFloat(0, _) | RematOp::VZero
                        ) =>
                    {
                        X64Enc::new(buf).mov_imm32(XS1, 0);
                        XS1
                    }
                    loc => x64_load_gp(loc, XS1, is_64, frame, buf),
                };
                (rb, ra)
            };
            let rd = x64_dst_gp(dst_loc, XS0);
            {
                let mut e = X64Enc::new(buf);
                if rd == ra {
                    if rd != rb {
                        e.cmove(is_64, rd, rb);
                    }
                } else {
                    if rd != rb {
                        e.mov(is_64, rd, rb);
                    }
                    e.cmovne(is_64, rd, ra);
                }
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::FNeg(a) => {
            let is_f64 = inst.ty == IrType::F64;
            let xa = x64_load_fp(locs[a.0 as usize], XFS1, is_f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.xorps(XFS0, XFS0);
            e.subfp(is_f64, XFS0, xa);
            if xd != XFS0 {
                e.movfp(is_f64, xd, XFS0);
            }
            x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
        }
        Op::FAbs(a) => {
            let is_f64 = inst.ty == IrType::F64;
            let xa = x64_load_fp(locs[a.0 as usize], XFS1, is_f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mask = if xd == xa { XFS0 } else { xd };
            let mut e = X64Enc::new(buf);
            // mask = all-1s >> 1 (0x7FFF_FFFF per lane or 0x7FFF_FFFF_FFFF_FFFF)
            e.pcmpeqd(mask, mask);
            e.sse_shift_imm(
                if is_f64 { 0x73 } else { 0x72 },
                2,
                mask,
                1,
                if is_f64 { "psrlq" } else { "psrld" },
            );
            if xd == xa {
                e.andps(xd, mask);
            } else {
                e.andps(xd, xa);
            }
            x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
        }
        Op::FSqrt(a) => {
            let is_f64 = inst.ty == IrType::F64;
            let xa = x64_load_fp(locs[a.0 as usize], XFS1, is_f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            X64Enc::new(buf).sse_rr(
                Some(if is_f64 { 0xF2 } else { 0xF3 }),
                &[0x0F, 0x51],
                xd,
                xa,
                None,
                if is_f64 { "sqrtsd" } else { "sqrtss" },
            );
            x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
        }
        Op::FFloor(a) | Op::FCeil(a) | Op::FTrunc(a) => {
            let is_f64 = inst.ty == IrType::F64;
            let xa = x64_load_fp(locs[a.0 as usize], XFS1, is_f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let imm8: u8 = match inst.op {
                Op::FFloor(_) => 0x09,
                Op::FCeil(_) => 0x0A,
                Op::FTrunc(_) => 0x0B,
                _ => unreachable!(),
            };
            X64Enc::new(buf).sse_rr(
                Some(0x66),
                &[0x0F, 0x3A, if is_f64 { 0x0B } else { 0x0A }],
                xd,
                xa,
                Some(imm8),
                if is_f64 { "roundsd" } else { "roundss" },
            );
            x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
        }
        Op::FRound(a) => {
            // Ties away from zero: trunc(x + copysign(prev_half, x))
            // prev_half = 0.5 - 1 ulp so ±0.49999997 stays 0 and ±0.5 rounds to ±1.
            let is_f64 = inst.ty == IrType::F64;
            let xa = x64_load_fp(locs[a.0 as usize], XFS1, is_f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.movd_xg(true, XS0, xa);
            let (sign_mask, prev_half) = if is_f64 {
                (0x8000_0000_0000_0000u64, 0x3FDF_FFFF_FFFF_FFFFu64)
            } else {
                (0x8000_0000u64, 0x3EFF_FFFFu64)
            };
            e.mov_imm64(XS1, sign_mask);
            e.and(true, XS0, XS1);
            e.mov_imm64(XS1, prev_half);
            e.or(true, XS0, XS1);
            e.movq_gx(XFS0, XS0);
            e.addfp(is_f64, XFS0, xa);
            e.sse_rr(
                Some(0x66),
                &[0x0F, 0x3A, if is_f64 { 0x0B } else { 0x0A }],
                xd,
                XFS0,
                Some(0x0B),
                if is_f64 { "roundsd" } else { "roundss" },
            );
            x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
        }
        Op::FFma(a, b, c) => {
            let is_f64 = inst.ty == IrType::F64;
            let use_fma = has_fma
                && (!matches!(locs[b.0 as usize], Loc::Spill(_) | Loc::Remat(_))
                    || !matches!(locs[c.0 as usize], Loc::Spill(_) | Loc::Remat(_)));
            let xa = x64_load_fp(locs[a.0 as usize], XFS0, is_f64, frame, buf);
            if use_fma {
                if xa != XFS0 {
                    X64Enc::new(buf).movfp(is_f64, XFS0, xa);
                }
                let xb = x64_load_fp(locs[b.0 as usize], XFS1, is_f64, frame, buf);
                let xc = x64_load_fp(locs[c.0 as usize], XFS1, is_f64, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                e.vfmadd213(true, is_f64, XFS0, xb, xc);
                if xd != XFS0 {
                    e.movfp(is_f64, xd, XFS0);
                }
                x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
            } else {
                let xb = x64_load_fp(locs[b.0 as usize], XFS1, is_f64, frame, buf);
                {
                    let mut e = X64Enc::new(buf);
                    if xa != XFS0 {
                        e.movfp(is_f64, XFS0, xa);
                    }
                    e.mulfp(is_f64, XFS0, xb);
                }
                let xc = x64_load_fp(locs[c.0 as usize], XFS1, is_f64, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                e.addfp(is_f64, XFS0, xc);
                if xd != XFS0 {
                    e.movfp(is_f64, xd, XFS0);
                }
                x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
            }
        }
        Op::FloatCast(a) => {
            let src_f64 = func.val_ty(a) == IrType::F64;
            let dst_f64 = inst.ty == IrType::F64;
            let xa = x64_load_fp(locs[a.0 as usize], XFS1, src_f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            match (src_f64, dst_f64) {
                (false, true) => e.cvtss2sd(xd, xa),
                (true, false) => e.cvtsd2ss(xd, xa),
                (true, true) => {
                    if xd != xa {
                        e.movfp(true, xd, xa);
                    }
                }
                (false, false) => {
                    if xd != xa {
                        e.movfp(false, xd, xa);
                    }
                }
            }
            x64_store_if_spilled_fp(dst_loc, xd, dst_f64, frame, buf);
        }
        Op::BitCast(a) => {
            let src_ty = func.val_ty(a);
            match (src_ty, inst.ty) {
                (IrType::I32, IrType::F32) | (IrType::I64, IrType::F64) => {
                    let is_64 = inst.ty == IrType::F64;
                    let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
                    let xd = x64_dst_fp(dst_loc, XFS0);
                    X64Enc::new(buf).movq_gx(xd, ra);
                    x64_store_if_spilled_fp(dst_loc, xd, is_64, frame, buf);
                }
                (IrType::F32, IrType::I32) | (IrType::F64, IrType::I64) => {
                    let is_64 = src_ty == IrType::F64;
                    let xa = x64_load_fp(locs[a.0 as usize], XFS0, is_64, frame, buf);
                    let rd = x64_dst_gp(dst_loc, XS0);
                    X64Enc::new(buf).movd_xg(is_64, rd, xa);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                _ => emit_x64_move(
                    dst_loc,
                    locs[a.0 as usize],
                    inst.ty,
                    Xmm(target.fp_scratch1),
                    frame,
                    cfg,
                    buf,
                ),
            }
        }
        Op::TrapBounds { .. } | Op::Assume { .. } | Op::SlotDead(_) => {}
        Op::Trap => {
            X64Enc::new(buf).ud2();
        }
    }
}

/// Table-driven encoding descriptors for x86-64 / SSE4.2 / AVX2 `Op::AsmOp` intrinsics.
#[derive(Clone, Copy)]
enum X64EncKind {
    /// SSE 2-operand destructive `dst = op(dst, src)` (`[prefix] 0F [map2] op /r [ib]`).
    SseRr {
        prefix: u8,
        map: u8,
        op: u8,
        has_imm: bool,
        mn: &'static str,
    },
    /// SSE unary `dst = op(src)` (`[prefix] 0F [map2] op /r [ib]`).
    SseUnary {
        prefix: u8,
        map: u8,
        op: u8,
        has_imm: bool,
        mn: &'static str,
    },
    /// SSE 128-bit byte shift `66 0F 73 /ext ib`.
    SseByteShift { ext: u8, mn: &'static str },
    /// SSE4.1 implicit-XMM0 variable blend `66 0F 38 op /r` (`a`, `b`, `mask`).
    SseBlendV { op: u8, mn: &'static str },
    /// VEX-256 3-operand `dst = op(src1[vvvv], src2[rm])` (`[ib]`).
    VexRrr {
        map: u8,
        pp: u8,
        w: bool,
        op: u8,
        has_imm: bool,
        mn: &'static str,
    },
    /// VEX-256 unary `dst = op(src[rm])` (`[ib]`), with optional 128-bit src/dst width.
    VexUnary {
        map: u8,
        pp: u8,
        w: bool,
        op: u8,
        has_imm: bool,
        src_v128: bool,
        dst_v128: bool,
        mn: &'static str,
    },
    /// VEX-256 FMA3 231 form: `dst(tied arg0), src1(vvvv=arg1), src2(rm=arg2)`.
    VexFma231 { w: bool, op: u8, mn: &'static str },
    /// VEX-256 4-operand variable blend `VEX.256.66.0F3A.W0 op /r /is4`.
    VexBlendV { op: u8, mn: &'static str },
    /// VEX-256 per-128-bit-lane byte shift `VEX.256.66.0F 73 /ext ib`.
    VexByteShift { ext: u8, mn: &'static str },
    /// Custom encoding (`bswap`, `prefetch`, scalar `roundss`/`roundsd`, `ptest`/`vptest`, `vextract*128`/`vinsert*128`/`vbroadcast*128`).
    Custom,
}

const fn x64_enc(op: crate::asm_verify::AsmIntrinsic) -> X64EncKind {
    use crate::asm_verify::AsmIntrinsic as I;
    use X64EncKind as E;
    match op {
        // --- SSE 2-operand destructive ---
        I::SsePmulhw => E::SseRr { prefix: 0x66, map: 1, op: 0xE5, has_imm: false, mn: "pmulhw" },
        I::SsePmulhuw => E::SseRr { prefix: 0x66, map: 1, op: 0xE4, has_imm: false, mn: "pmulhuw" },
        I::SsePmuludq => E::SseRr { prefix: 0x66, map: 1, op: 0xF4, has_imm: false, mn: "pmuludq" },
        I::SsePmuldq => E::SseRr { prefix: 0x66, map: 2, op: 0x28, has_imm: false, mn: "pmuldq" },
        I::SsePavgb => E::SseRr { prefix: 0x66, map: 1, op: 0xE0, has_imm: false, mn: "pavgb" },
        I::SsePavgw => E::SseRr { prefix: 0x66, map: 1, op: 0xE3, has_imm: false, mn: "pavgw" },
        I::SsePmaddwd => E::SseRr { prefix: 0x66, map: 1, op: 0xF5, has_imm: false, mn: "pmaddwd" },
        I::SsePmaddubsw => E::SseRr { prefix: 0x66, map: 2, op: 0x04, has_imm: false, mn: "pmaddubsw" },
        I::SsePsadbw => E::SseRr { prefix: 0x66, map: 1, op: 0xF6, has_imm: false, mn: "psadbw" },
        I::SsePhaddw => E::SseRr { prefix: 0x66, map: 2, op: 0x01, has_imm: false, mn: "phaddw" },
        I::SsePhaddd => E::SseRr { prefix: 0x66, map: 2, op: 0x02, has_imm: false, mn: "phaddd" },
        I::SsePhsubw => E::SseRr { prefix: 0x66, map: 2, op: 0x05, has_imm: false, mn: "phsubw" },
        I::SsePhsubd => E::SseRr { prefix: 0x66, map: 2, op: 0x06, has_imm: false, mn: "phsubd" },
        I::SseHaddps => E::SseRr { prefix: 0xF2, map: 1, op: 0x7C, has_imm: false, mn: "haddps" },
        I::SseHsubps => E::SseRr { prefix: 0xF2, map: 1, op: 0x7D, has_imm: false, mn: "hsubps" },
        I::SseHaddpd => E::SseRr { prefix: 0x66, map: 1, op: 0x7C, has_imm: false, mn: "haddpd" },
        I::SseHsubpd => E::SseRr { prefix: 0x66, map: 1, op: 0x7D, has_imm: false, mn: "hsubpd" },
        I::SsePandn => E::SseRr { prefix: 0x66, map: 1, op: 0xDF, has_imm: false, mn: "pandn" },
        I::SsePblendw => E::SseRr { prefix: 0x66, map: 3, op: 0x0E, has_imm: true, mn: "pblendw" },
        I::SsePackuswb => E::SseRr { prefix: 0x66, map: 1, op: 0x67, has_imm: false, mn: "packuswb" },
        I::SsePacksswb => E::SseRr { prefix: 0x66, map: 1, op: 0x63, has_imm: false, mn: "packsswb" },
        I::SsePackusdw => E::SseRr { prefix: 0x66, map: 2, op: 0x2B, has_imm: false, mn: "packusdw" },
        I::SsePackssdw => E::SseRr { prefix: 0x66, map: 1, op: 0x6B, has_imm: false, mn: "packssdw" },
        I::SsePshufb => E::SseRr { prefix: 0x66, map: 2, op: 0x00, has_imm: false, mn: "pshufb" },
        I::SseShufps => E::SseRr { prefix: 0, map: 1, op: 0xC6, has_imm: true, mn: "shufps" },
        I::SseShufpd => E::SseRr { prefix: 0x66, map: 1, op: 0xC6, has_imm: true, mn: "shufpd" },
        I::SsePalignr => E::SseRr { prefix: 0x66, map: 3, op: 0x0F, has_imm: true, mn: "palignr" },
        I::SsePunpcklbw => E::SseRr { prefix: 0x66, map: 1, op: 0x60, has_imm: false, mn: "punpcklbw" },
        I::SsePunpckhbw => E::SseRr { prefix: 0x66, map: 1, op: 0x68, has_imm: false, mn: "punpckhbw" },
        I::SsePunpcklwd => E::SseRr { prefix: 0x66, map: 1, op: 0x61, has_imm: false, mn: "punpcklwd" },
        I::SsePunpckhwd => E::SseRr { prefix: 0x66, map: 1, op: 0x69, has_imm: false, mn: "punpckhwd" },
        I::SsePunpckldq => E::SseRr { prefix: 0x66, map: 1, op: 0x62, has_imm: false, mn: "punpckldq" },
        I::SsePunpckhdq => E::SseRr { prefix: 0x66, map: 1, op: 0x6A, has_imm: false, mn: "punpckhdq" },
        I::SsePunpcklqdq => E::SseRr { prefix: 0x66, map: 1, op: 0x6C, has_imm: false, mn: "punpcklqdq" },
        I::SsePunpckhqdq => E::SseRr { prefix: 0x66, map: 1, op: 0x6D, has_imm: false, mn: "punpckhqdq" },
        I::SseUnpcklps => E::SseRr { prefix: 0, map: 1, op: 0x14, has_imm: false, mn: "unpcklps" },
        I::SseUnpckhps => E::SseRr { prefix: 0, map: 1, op: 0x15, has_imm: false, mn: "unpckhps" },
        I::SseUnpcklpd => E::SseRr { prefix: 0x66, map: 1, op: 0x14, has_imm: false, mn: "unpcklpd" },
        I::SseUnpckhpd => E::SseRr { prefix: 0x66, map: 1, op: 0x15, has_imm: false, mn: "unpckhpd" },

        // --- SSE unary ---
        I::SseRcpps => E::SseUnary { prefix: 0, map: 1, op: 0x53, has_imm: false, mn: "rcpps" },
        I::SseRsqrtps => E::SseUnary { prefix: 0, map: 1, op: 0x52, has_imm: false, mn: "rsqrtps" },
        I::SseRoundps => E::SseUnary { prefix: 0x66, map: 3, op: 0x08, has_imm: true, mn: "roundps" },
        I::SseRoundpd => E::SseUnary { prefix: 0x66, map: 3, op: 0x09, has_imm: true, mn: "roundpd" },
        I::SseCvtps2dq => E::SseUnary { prefix: 0x66, map: 1, op: 0x5B, has_imm: false, mn: "cvtps2dq" },
        I::SseCvtdq2pd => E::SseUnary { prefix: 0xF3, map: 1, op: 0xE6, has_imm: false, mn: "cvtdq2pd" },
        I::SseCvttpd2dq => E::SseUnary { prefix: 0x66, map: 1, op: 0xE6, has_imm: false, mn: "cvttpd2dq" },
        I::SseCvtps2pd => E::SseUnary { prefix: 0, map: 1, op: 0x5A, has_imm: false, mn: "cvtps2pd" },
        I::SseCvtpd2ps => E::SseUnary { prefix: 0x66, map: 1, op: 0x5A, has_imm: false, mn: "cvtpd2ps" },
        I::SsePmovzxbw => E::SseUnary { prefix: 0x66, map: 2, op: 0x30, has_imm: false, mn: "pmovzxbw" },
        I::SsePmovzxbd => E::SseUnary { prefix: 0x66, map: 2, op: 0x31, has_imm: false, mn: "pmovzxbd" },
        I::SsePmovzxbq => E::SseUnary { prefix: 0x66, map: 2, op: 0x32, has_imm: false, mn: "pmovzxbq" },
        I::SsePmovzxwd => E::SseUnary { prefix: 0x66, map: 2, op: 0x33, has_imm: false, mn: "pmovzxwd" },
        I::SsePmovzxwq => E::SseUnary { prefix: 0x66, map: 2, op: 0x34, has_imm: false, mn: "pmovzxwq" },
        I::SsePmovzxdq => E::SseUnary { prefix: 0x66, map: 2, op: 0x35, has_imm: false, mn: "pmovzxdq" },
        I::SsePmovsxbw => E::SseUnary { prefix: 0x66, map: 2, op: 0x20, has_imm: false, mn: "pmovsxbw" },
        I::SsePmovsxbd => E::SseUnary { prefix: 0x66, map: 2, op: 0x21, has_imm: false, mn: "pmovsxbd" },
        I::SsePmovsxbq => E::SseUnary { prefix: 0x66, map: 2, op: 0x22, has_imm: false, mn: "pmovsxbq" },
        I::SsePmovsxwd => E::SseUnary { prefix: 0x66, map: 2, op: 0x23, has_imm: false, mn: "pmovsxwd" },
        I::SsePmovsxwq => E::SseUnary { prefix: 0x66, map: 2, op: 0x24, has_imm: false, mn: "pmovsxwq" },
        I::SsePmovsxdq => E::SseUnary { prefix: 0x66, map: 2, op: 0x25, has_imm: false, mn: "pmovsxdq" },
        I::SsePshufd => E::SseUnary { prefix: 0x66, map: 1, op: 0x70, has_imm: true, mn: "pshufd" },
        I::SsePshuflw => E::SseUnary { prefix: 0xF2, map: 1, op: 0x70, has_imm: true, mn: "pshuflw" },
        I::SsePshufhw => E::SseUnary { prefix: 0xF3, map: 1, op: 0x70, has_imm: true, mn: "pshufhw" },

        // --- SSE byte shifts & implicit-XMM0 blends ---
        I::SsePslldq => E::SseByteShift { ext: 7, mn: "pslldq" },
        I::SsePsrldq => E::SseByteShift { ext: 3, mn: "psrldq" },
        I::SsePblendvb => E::SseBlendV { op: 0x10, mn: "pblendvb" },
        I::SseBlendvps => E::SseBlendV { op: 0x14, mn: "blendvps" },
        I::SseBlendvpd => E::SseBlendV { op: 0x15, mn: "blendvpd" },

        // --- AVX2 3-operand VEX-256 ---
        I::Avx2Vpmulhw => E::VexRrr { map: 1, pp: 1, w: false, op: 0xE5, has_imm: false, mn: "vpmulhw" },
        I::Avx2Vpmulhuw => E::VexRrr { map: 1, pp: 1, w: false, op: 0xE4, has_imm: false, mn: "vpmulhuw" },
        I::Avx2Vpmuludq => E::VexRrr { map: 1, pp: 1, w: false, op: 0xF4, has_imm: false, mn: "vpmuludq" },
        I::Avx2Vpmuldq => E::VexRrr { map: 2, pp: 1, w: false, op: 0x28, has_imm: false, mn: "vpmuldq" },
        I::Avx2Vpavgb => E::VexRrr { map: 1, pp: 1, w: false, op: 0xE0, has_imm: false, mn: "vpavgb" },
        I::Avx2Vpavgw => E::VexRrr { map: 1, pp: 1, w: false, op: 0xE3, has_imm: false, mn: "vpavgw" },
        I::Avx2Vpmaddwd => E::VexRrr { map: 1, pp: 1, w: false, op: 0xF5, has_imm: false, mn: "vpmaddwd" },
        I::Avx2Vpmaddubsw => E::VexRrr { map: 2, pp: 1, w: false, op: 0x04, has_imm: false, mn: "vpmaddubsw" },
        I::Avx2Vpsadbw => E::VexRrr { map: 1, pp: 1, w: false, op: 0xF6, has_imm: false, mn: "vpsadbw" },
        I::Avx2Vphaddw => E::VexRrr { map: 2, pp: 1, w: false, op: 0x01, has_imm: false, mn: "vphaddw" },
        I::Avx2Vphaddd => E::VexRrr { map: 2, pp: 1, w: false, op: 0x02, has_imm: false, mn: "vphaddd" },
        I::Avx2Vphsubw => E::VexRrr { map: 2, pp: 1, w: false, op: 0x05, has_imm: false, mn: "vphsubw" },
        I::Avx2Vphsubd => E::VexRrr { map: 2, pp: 1, w: false, op: 0x06, has_imm: false, mn: "vphsubd" },
        I::Avx2Vhaddps => E::VexRrr { map: 1, pp: 3, w: false, op: 0x7C, has_imm: false, mn: "vhaddps" },
        I::Avx2Vhsubps => E::VexRrr { map: 1, pp: 3, w: false, op: 0x7D, has_imm: false, mn: "vhsubps" },
        I::Avx2Vhaddpd => E::VexRrr { map: 1, pp: 1, w: false, op: 0x7C, has_imm: false, mn: "vhaddpd" },
        I::Avx2Vhsubpd => E::VexRrr { map: 1, pp: 1, w: false, op: 0x7D, has_imm: false, mn: "vhsubpd" },
        I::Avx2Vpandn => E::VexRrr { map: 1, pp: 1, w: false, op: 0xDF, has_imm: false, mn: "vpandn" },
        I::Avx2Vpblendw => E::VexRrr { map: 3, pp: 1, w: false, op: 0x0E, has_imm: true, mn: "vpblendw" },
        I::Avx2Vpblendd => E::VexRrr { map: 3, pp: 1, w: false, op: 0x02, has_imm: true, mn: "vpblendd" },
        I::Avx2Vpackuswb => E::VexRrr { map: 1, pp: 1, w: false, op: 0x67, has_imm: false, mn: "vpackuswb" },
        I::Avx2Vpacksswb => E::VexRrr { map: 1, pp: 1, w: false, op: 0x63, has_imm: false, mn: "vpacksswb" },
        I::Avx2Vpackusdw => E::VexRrr { map: 2, pp: 1, w: false, op: 0x2B, has_imm: false, mn: "vpackusdw" },
        I::Avx2Vpackssdw => E::VexRrr { map: 1, pp: 1, w: false, op: 0x6B, has_imm: false, mn: "vpackssdw" },
        I::Avx2Vpshufb => E::VexRrr { map: 2, pp: 1, w: false, op: 0x00, has_imm: false, mn: "vpshufb" },
        I::Avx2Vshufps => E::VexRrr { map: 1, pp: 0, w: false, op: 0xC6, has_imm: true, mn: "vshufps" },
        I::Avx2Vshufpd => E::VexRrr { map: 1, pp: 1, w: false, op: 0xC6, has_imm: true, mn: "vshufpd" },
        I::Avx2Vpalignr => E::VexRrr { map: 3, pp: 1, w: false, op: 0x0F, has_imm: true, mn: "vpalignr" },
        I::Avx2Vperm2i128 => E::VexRrr { map: 3, pp: 1, w: false, op: 0x46, has_imm: true, mn: "vperm2i128" },
        I::Avx2Vpermd => E::VexRrr { map: 2, pp: 1, w: false, op: 0x36, has_imm: false, mn: "vpermd" },
        I::Avx2Vpermps => E::VexRrr { map: 2, pp: 1, w: false, op: 0x16, has_imm: false, mn: "vpermps" },
        I::Avx2Vpunpcklbw => E::VexRrr { map: 1, pp: 1, w: false, op: 0x60, has_imm: false, mn: "vpunpcklbw" },
        I::Avx2Vpunpckhbw => E::VexRrr { map: 1, pp: 1, w: false, op: 0x68, has_imm: false, mn: "vpunpckhbw" },
        I::Avx2Vpunpcklwd => E::VexRrr { map: 1, pp: 1, w: false, op: 0x61, has_imm: false, mn: "vpunpcklwd" },
        I::Avx2Vpunpckhwd => E::VexRrr { map: 1, pp: 1, w: false, op: 0x69, has_imm: false, mn: "vpunpckhwd" },
        I::Avx2Vpunpckldq => E::VexRrr { map: 1, pp: 1, w: false, op: 0x62, has_imm: false, mn: "vpunpckldq" },
        I::Avx2Vpunpckhdq => E::VexRrr { map: 1, pp: 1, w: false, op: 0x6A, has_imm: false, mn: "vpunpckhdq" },
        I::Avx2Vpunpcklqdq => E::VexRrr { map: 1, pp: 1, w: false, op: 0x6C, has_imm: false, mn: "vpunpcklqdq" },
        I::Avx2Vpunpckhqdq => E::VexRrr { map: 1, pp: 1, w: false, op: 0x6D, has_imm: false, mn: "vpunpckhqdq" },
        I::Avx2Vunpcklps => E::VexRrr { map: 1, pp: 0, w: false, op: 0x14, has_imm: false, mn: "vunpcklps" },
        I::Avx2Vunpckhps => E::VexRrr { map: 1, pp: 0, w: false, op: 0x15, has_imm: false, mn: "vunpckhps" },
        I::Avx2Vunpcklpd => E::VexRrr { map: 1, pp: 1, w: false, op: 0x14, has_imm: false, mn: "vunpcklpd" },
        I::Avx2Vunpckhpd => E::VexRrr { map: 1, pp: 1, w: false, op: 0x15, has_imm: false, mn: "vunpckhpd" },

        // --- AVX2 unary VEX-256 ---
        I::Avx2Vrcpps => E::VexUnary { map: 1, pp: 0, w: false, op: 0x53, has_imm: false, src_v128: false, dst_v128: false, mn: "vrcpps" },
        I::Avx2Vrsqrtps => E::VexUnary { map: 1, pp: 0, w: false, op: 0x52, has_imm: false, src_v128: false, dst_v128: false, mn: "vrsqrtps" },
        I::Avx2Vroundps => E::VexUnary { map: 3, pp: 1, w: false, op: 0x08, has_imm: true, src_v128: false, dst_v128: false, mn: "vroundps" },
        I::Avx2Vroundpd => E::VexUnary { map: 3, pp: 1, w: false, op: 0x09, has_imm: true, src_v128: false, dst_v128: false, mn: "vroundpd" },
        I::Avx2Vcvtps2dq => E::VexUnary { map: 1, pp: 1, w: false, op: 0x5B, has_imm: false, src_v128: false, dst_v128: false, mn: "vcvtps2dq" },
        I::Avx2Vcvtdq2pd => E::VexUnary { map: 1, pp: 2, w: false, op: 0xE6, has_imm: false, src_v128: true, dst_v128: false, mn: "vcvtdq2pd" },
        I::Avx2Vcvttpd2dq => E::VexUnary { map: 1, pp: 1, w: false, op: 0xE6, has_imm: false, src_v128: false, dst_v128: true, mn: "vcvttpd2dq" },
        I::Avx2Vcvtps2pd => E::VexUnary { map: 1, pp: 0, w: false, op: 0x5A, has_imm: false, src_v128: true, dst_v128: false, mn: "vcvtps2pd" },
        I::Avx2Vcvtpd2ps => E::VexUnary { map: 1, pp: 1, w: false, op: 0x5A, has_imm: false, src_v128: false, dst_v128: true, mn: "vcvtpd2ps" },
        I::Avx2Vpmovzxbw => E::VexUnary { map: 2, pp: 1, w: false, op: 0x30, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovzxbw" },
        I::Avx2Vpmovzxbd => E::VexUnary { map: 2, pp: 1, w: false, op: 0x31, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovzxbd" },
        I::Avx2Vpmovzxbq => E::VexUnary { map: 2, pp: 1, w: false, op: 0x32, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovzxbq" },
        I::Avx2Vpmovzxwd => E::VexUnary { map: 2, pp: 1, w: false, op: 0x33, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovzxwd" },
        I::Avx2Vpmovzxwq => E::VexUnary { map: 2, pp: 1, w: false, op: 0x34, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovzxwq" },
        I::Avx2Vpmovzxdq => E::VexUnary { map: 2, pp: 1, w: false, op: 0x35, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovzxdq" },
        I::Avx2Vpmovsxbw => E::VexUnary { map: 2, pp: 1, w: false, op: 0x20, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovsxbw" },
        I::Avx2Vpmovsxbd => E::VexUnary { map: 2, pp: 1, w: false, op: 0x21, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovsxbd" },
        I::Avx2Vpmovsxbq => E::VexUnary { map: 2, pp: 1, w: false, op: 0x22, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovsxbq" },
        I::Avx2Vpmovsxwd => E::VexUnary { map: 2, pp: 1, w: false, op: 0x23, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovsxwd" },
        I::Avx2Vpmovsxwq => E::VexUnary { map: 2, pp: 1, w: false, op: 0x24, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovsxwq" },
        I::Avx2Vpmovsxdq => E::VexUnary { map: 2, pp: 1, w: false, op: 0x25, has_imm: false, src_v128: true, dst_v128: false, mn: "vpmovsxdq" },
        I::Avx2Vpshufd => E::VexUnary { map: 1, pp: 1, w: false, op: 0x70, has_imm: true, src_v128: false, dst_v128: false, mn: "vpshufd" },
        I::Avx2Vpshuflw => E::VexUnary { map: 1, pp: 3, w: false, op: 0x70, has_imm: true, src_v128: false, dst_v128: false, mn: "vpshuflw" },
        I::Avx2Vpshufhw => E::VexUnary { map: 1, pp: 2, w: false, op: 0x70, has_imm: true, src_v128: false, dst_v128: false, mn: "vpshufhw" },
        I::Avx2Vpermq => E::VexUnary { map: 3, pp: 1, w: true, op: 0x00, has_imm: true, src_v128: false, dst_v128: false, mn: "vpermq" },
        I::Avx2Vpermpd => E::VexUnary { map: 3, pp: 1, w: true, op: 0x01, has_imm: true, src_v128: false, dst_v128: false, mn: "vpermpd" },

        // --- AVX2 FMA3 231, 4-op blend, byte shift ---
        I::Avx2Vfmsub231ps => E::VexFma231 { w: false, op: 0xBA, mn: "vfmsub231ps" },
        I::Avx2Vfmsub231pd => E::VexFma231 { w: true, op: 0xBA, mn: "vfmsub231pd" },
        I::Avx2Vfnmadd231ps => E::VexFma231 { w: false, op: 0xBC, mn: "vfnmadd231ps" },
        I::Avx2Vfnmadd231pd => E::VexFma231 { w: true, op: 0xBC, mn: "vfnmadd231pd" },
        I::Avx2Vpblendvb => E::VexBlendV { op: 0x4C, mn: "vpblendvb" },
        I::Avx2Vblendvps => E::VexBlendV { op: 0x4A, mn: "vblendvps" },
        I::Avx2Vblendvpd => E::VexBlendV { op: 0x4B, mn: "vblendvpd" },
        I::Avx2Vpslldq => E::VexByteShift { ext: 7, mn: "vpslldq" },
        I::Avx2Vpsrldq => E::VexByteShift { ext: 3, mn: "vpsrldq" },

        _ => E::Custom,
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments, non_snake_case)]
fn emit_x64_simd_inst(
    func: &IrFunc,
    locs: &[Loc],
    has_fma: bool,
    frame: &FramePlan,
    inst: Inst,
    dst_loc: Loc,
    mem_override: Option<Mem>,
    XFS0: Xmm,
    XFS1: Xmm,
    buf: &mut CodeBuf,
) {
    match inst.op {
        Op::VExtractLane { vec, lane } => {
            let xv = x64_load_v128(locs[vec.0 as usize], XFS0, frame, buf);
            match func.val_ty(vec) {
                IrType::V128(V128Lane::I8x16) => {
                    let rd = x64_dst_gp(dst_loc, XS0);
                    let mut e = X64Enc::new(buf);
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, xv.hi(), false, rd.hi());
                    e.buf.emit_bytes(&[0x0F, 0x3A, 0x14]);
                    e.emit_modrm(0b11, xv.low3(), rd.low3());
                    e.buf.emit_u8(lane);
                    asm!(e, "pextrb {}, {}, {}", rd.r32(), xv.name(), lane);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                IrType::V128(V128Lane::I16x8) => {
                    let rd = x64_dst_gp(dst_loc, XS0);
                    let mut e = X64Enc::new(buf);
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, rd.hi(), false, xv.hi());
                    e.buf.emit_bytes(&[0x0F, 0xC5]);
                    e.emit_modrm(0b11, rd.low3(), xv.low3());
                    e.buf.emit_u8(lane);
                    asm!(e, "pextrw {}, {}, {}", rd.r32(), xv.name(), lane);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                IrType::V128(V128Lane::I32x4) => {
                    let rd = x64_dst_gp(dst_loc, XS0);
                    let mut e = X64Enc::new(buf);
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, xv.hi(), false, rd.hi());
                    e.buf.emit_bytes(&[0x0F, 0x3A, 0x16]);
                    e.emit_modrm(0b11, xv.low3(), rd.low3());
                    e.buf.emit_u8(lane);
                    asm!(e, "pextrd {}, {}, {}", rd.r32(), xv.name(), lane);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                IrType::V128(V128Lane::I64x2) => {
                    let rd = x64_dst_gp(dst_loc, XS0);
                    let mut e = X64Enc::new(buf);
                    e.buf.emit_u8(0x66);
                    e.emit_rex(true, xv.hi(), false, rd.hi());
                    e.buf.emit_bytes(&[0x0F, 0x3A, 0x16]);
                    e.emit_modrm(0b11, xv.low3(), rd.low3());
                    e.buf.emit_u8(lane);
                    asm!(e, "pextrq {}, {}, {}", rd.r64(), xv.name(), lane);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                IrType::V128(V128Lane::F32x4) => {
                    let xd = x64_dst_fp(dst_loc, XFS0);
                    let mut e = X64Enc::new(buf);
                    if lane == 0 {
                        if xd != xv {
                            e.movaps(xd, xv);
                        }
                    } else {
                        let imm = lane & 3;
                        e.sse_rr(Some(0x66), &[0x0F, 0x70], xd, xv, Some(imm), "pshufd");
                    }
                    x64_store_if_spilled_fp(dst_loc, xd, false, frame, buf);
                }
                IrType::V128(V128Lane::F64x2) => {
                    let xd = x64_dst_fp(dst_loc, XFS0);
                    let mut e = X64Enc::new(buf);
                    if lane == 0 {
                        if xd != xv {
                            e.movaps(xd, xv);
                        }
                    } else {
                        e.sse_rr(Some(0x66), &[0x0F, 0x70], xd, xv, Some(0xEE), "pshufd");
                    }
                    x64_store_if_spilled_fp(dst_loc, xd, true, frame, buf);
                }
                _ => unreachable!("unsupported VExtractLane type on x86-64"),
            }
        }
        Op::VInsertLane { vec, val, lane } => {
            let xv = x64_load_v128(locs[vec.0 as usize], XFS0, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            match inst.ty {
                IrType::V128(V128Lane::I8x16) => {
                    let rv = x64_load_gp(locs[val.0 as usize], XS0, false, frame, buf);
                    let mut e = X64Enc::new(buf);
                    if xd != xv {
                        e.movaps(xd, xv);
                    }
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, xd.hi(), false, rv.hi());
                    e.buf.emit_bytes(&[0x0F, 0x3A, 0x20]);
                    e.emit_modrm(0b11, xd.low3(), rv.low3());
                    e.buf.emit_u8(lane);
                    asm!(e, "pinsrb {}, {}, {}", xd.name(), rv.r32(), lane);
                }
                IrType::V128(V128Lane::I16x8) => {
                    let rv = x64_load_gp(locs[val.0 as usize], XS0, false, frame, buf);
                    let mut e = X64Enc::new(buf);
                    if xd != xv {
                        e.movaps(xd, xv);
                    }
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, xd.hi(), false, rv.hi());
                    e.buf.emit_bytes(&[0x0F, 0xC4]);
                    e.emit_modrm(0b11, xd.low3(), rv.low3());
                    e.buf.emit_u8(lane);
                    asm!(e, "pinsrw {}, {}, {}", xd.name(), rv.r32(), lane);
                }
                IrType::V128(V128Lane::I32x4) => {
                    let rv = x64_load_gp(locs[val.0 as usize], XS0, false, frame, buf);
                    let mut e = X64Enc::new(buf);
                    if xd != xv {
                        e.movaps(xd, xv);
                    }
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, xd.hi(), false, rv.hi());
                    e.buf.emit_bytes(&[0x0F, 0x3A, 0x22]);
                    e.emit_modrm(0b11, xd.low3(), rv.low3());
                    e.buf.emit_u8(lane);
                    asm!(e, "pinsrd {}, {}, {}", xd.name(), rv.r32(), lane);
                }
                IrType::V128(V128Lane::I64x2) => {
                    let rv = x64_load_gp(locs[val.0 as usize], XS0, true, frame, buf);
                    let mut e = X64Enc::new(buf);
                    if xd != xv {
                        e.movaps(xd, xv);
                    }
                    e.buf.emit_u8(0x66);
                    e.emit_rex(true, xd.hi(), false, rv.hi());
                    e.buf.emit_bytes(&[0x0F, 0x3A, 0x22]);
                    e.emit_modrm(0b11, xd.low3(), rv.low3());
                    e.buf.emit_u8(lane);
                    asm!(e, "pinsrq {}, {}, {}", xd.name(), rv.r64(), lane);
                }
                IrType::V128(V128Lane::F32x4) => {
                    let xval = x64_load_fp(locs[val.0 as usize], XFS1, false, frame, buf);
                    let work = if xd == xval && xd != xv { XFS0 } else { xd };
                    let mut e = X64Enc::new(buf);
                    if work != xv {
                        e.movaps(work, xv);
                    }
                    e.sse_rr(Some(0x66), &[0x0F, 0x3A, 0x21], work, xval, Some((lane & 3) << 4), "insertps");
                    if work != xd {
                        e.movaps(xd, work);
                    }
                }
                IrType::V128(V128Lane::F64x2) => {
                    let xval = x64_load_fp(locs[val.0 as usize], XFS1, true, frame, buf);
                    let work = if xd == xval && xd != xv { XFS0 } else { xd };
                    let mut e = X64Enc::new(buf);
                    if work != xv {
                        e.movaps(work, xv);
                    }
                    if lane == 0 {
                        e.movfp(true, work, xval);
                    } else {
                        e.sse_rr(None, &[0x0F, 0x16], work, xval, None, "movlhps");
                    }
                    if work != xd {
                        e.movaps(xd, work);
                    }
                }
                _ => unreachable!("unsupported VInsertLane type on x86-64"),
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VPermuteU8 { lut, idx, bounded } => {
            let xlut = x64_load_v128(locs[lut.0 as usize], XFS0, frame, buf);
            let xidx = x64_load_v128(locs[idx.0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            let work = if xd != xidx && xd != XFS1 { xd } else { XFS0 };
            if work != xlut {
                e.movaps(work, xlut);
            }
            let idx_reg = if bounded {
                xidx
            } else {
                e.mov_imm64(XS0, 0x7070_7070_7070_7070u64);
                if xidx != XFS1 {
                    e.movq_gx(XFS1, XS0);
                    e.sse_rr(Some(0x66), &[0x0F, 0x6C], XFS1, XFS1, None, "punpcklqdq");
                    e.sse_rr(Some(0x66), &[0x0F, 0xDC], XFS1, xidx, None, "paddusb");
                } else if work != XFS0 {
                    e.movq_gx(XFS0, XS0);
                    e.sse_rr(Some(0x66), &[0x0F, 0x6C], XFS0, XFS0, None, "punpcklqdq");
                    e.sse_rr(Some(0x66), &[0x0F, 0xDC], XFS1, XFS0, None, "paddusb");
                } else {
                    e.sub_imm(true, Gpr::RSP, 16);
                    e.movups_store(Mem::base_disp(Gpr::RSP, 0), XFS0);
                    e.movq_gx(XFS0, XS0);
                    e.sse_rr(Some(0x66), &[0x0F, 0x6C], XFS0, XFS0, None, "punpcklqdq");
                    e.sse_rr(Some(0x66), &[0x0F, 0xDC], XFS1, XFS0, None, "paddusb");
                    e.movups_load(XFS0, Mem::base_disp(Gpr::RSP, 0));
                    e.add_imm(true, Gpr::RSP, 16);
                }
                XFS1
            };
            e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x00], work, idx_reg, None, "pshufb");
            if work != xd {
                e.movaps(xd, work);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VMoveMask(a) => {
            if let IrType::V256(lane) = func.val_ty(a) {
                let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                let rd = x64_dst_gp(dst_loc, XS0);
                let mut e = X64Enc::new(buf);
                match lane {
                    V256Lane::F64x4 | V256Lane::I64x4 => {
                        e.emit_vex3(1, 1, true, false, rd.hi(), false, xa.hi(), 0);
                        e.buf.emit_u8(0x50);
                        e.emit_modrm(0b11, rd.low3(), xa.low3());
                        asm!(e, "vmovmskpd {}, {}", rd.name(false), xa.ymm_name());
                    }
                    V256Lane::I8x32 => {
                        e.emit_vex3(1, 1, true, false, rd.hi(), false, xa.hi(), 0);
                        e.buf.emit_u8(0xD7);
                        e.emit_modrm(0b11, rd.low3(), xa.low3());
                        asm!(e, "vpmovmskb {}, {}", rd.name(false), xa.ymm_name());
                    }
                    V256Lane::I16x16 => {
                        e.vex256_shift_imm(0x71, 4, XFS0, xa, 15, "vpsraw");
                        // vextracti128 XFS1, XFS0, 1 (VEX.256.66.0F3A.W0 39 /r ib, MR)
                        e.emit_vex3(3, 1, true, false, XFS0.hi(), false, XFS1.hi(), 0);
                        e.buf.emit_u8(0x39);
                        e.emit_modrm(0b11, XFS0.low3(), XFS1.low3());
                        e.buf.emit_u8(1);
                        asm!(e, "vextracti128 {}, {}, 1", XFS1.name(), XFS0.ymm_name());
                        // vpacksswb XFS0, XFS0, XFS1 (VEX.128.66.0F.WIG 63 /r)
                        e.emit_vex3(1, 1, false, false, XFS0.hi(), false, XFS1.hi(), XFS0.0);
                        e.buf.emit_u8(0x63);
                        e.emit_modrm(0b11, XFS0.low3(), XFS1.low3());
                        asm!(e, "vpacksswb {}, {}, {}", XFS0.name(), XFS0.name(), XFS1.name());
                        // vpmovmskb rd, XFS0 (VEX.128.66.0F.WIG D7 /r, zero-extends 16-bit mask)
                        e.emit_vex3(1, 1, false, false, rd.hi(), false, XFS0.hi(), 0);
                        e.buf.emit_u8(0xD7);
                        e.emit_modrm(0b11, rd.low3(), XFS0.low3());
                        asm!(e, "vpmovmskb {}, {}", rd.name(false), XFS0.name());
                    }
                    V256Lane::F32x8 | V256Lane::I32x8 => {
                        e.emit_vex3(1, 0, true, false, rd.hi(), false, xa.hi(), 0);
                        e.buf.emit_u8(0x50);
                        e.emit_modrm(0b11, rd.low3(), xa.low3());
                        asm!(e, "vmovmskps {}, {}", rd.name(false), xa.ymm_name());
                    }
                }
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                return;
            }
            let xa = x64_load_v128(locs[a.0 as usize], XFS0, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            match func.val_ty(a) {
                IrType::V128(V128Lane::F64x2 | V128Lane::I64x2) => {
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, rd.hi(), false, xa.hi());
                    e.buf.emit_bytes(&[0x0F, 0x50]);
                    e.emit_modrm(0b11, rd.low3(), xa.low3());
                    asm!(e, "movmskpd {}, {}", rd.name(false), xa.name());
                }
                IrType::V128(V128Lane::I8x16) => e.pmovmskb(rd, xa),
                IrType::V128(V128Lane::I16x8) => {
                    if xa != XFS0 {
                        e.movaps(XFS0, xa);
                    }
                    e.sse_shift_imm(0x71, 4, XFS0, 15, "psraw");
                    e.sse_rr(Some(0x66), &[0x0F, 0x63], XFS0, XFS0, None, "packsswb");
                    e.pmovmskb(rd, XFS0);
                    e.and_imm(false, rd, 0xFF);
                }
                _ => {
                    e.emit_rex(false, rd.hi(), false, xa.hi());
                    e.buf.emit_bytes(&[0x0F, 0x50]);
                    e.emit_modrm(0b11, rd.low3(), xa.low3());
                    asm!(e, "movmskps {}, {}", rd.name(false), xa.name());
                }
            }
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::VSplat(a) => {
            let xd = x64_dst_fp(dst_loc, XFS0);
            if let IrType::V256(lane) = inst.ty {
                match lane {
                    V256Lane::F32x8 => match locs[a.0 as usize] {
                        Loc::Reg(r) => X64Enc::new(buf).vbroadcastss256(xd, Xmm(r.0)),
                        Loc::Spill(slot) => X64Enc::new(buf).vbroadcastss256_mem(
                            xd,
                            Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                        ),
                        Loc::Remat(_) => {
                            let xa = x64_load_fp(locs[a.0 as usize], XFS1, false, frame, buf);
                            X64Enc::new(buf).vbroadcastss256(xd, xa);
                        }
                        Loc::None => {}
                    },
                    V256Lane::F64x4 => match locs[a.0 as usize] {
                        Loc::Reg(r) => X64Enc::new(buf).vbroadcastsd256(xd, Xmm(r.0)),
                        Loc::Spill(slot) => X64Enc::new(buf).vbroadcastsd256_mem(
                            xd,
                            Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                        ),
                        Loc::Remat(_) => {
                            let xa = x64_load_fp(locs[a.0 as usize], XFS1, true, frame, buf);
                            X64Enc::new(buf).vbroadcastsd256(xd, xa);
                        }
                        Loc::None => {}
                    },
                    V256Lane::I8x32 => {
                        let ra = x64_load_gp(locs[a.0 as usize], XS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.vmovq_gx(xd, ra);
                        e.vpbroadcast256(0x78, "vpbroadcastb", xd, xd);
                    }
                    V256Lane::I16x16 => {
                        let ra = x64_load_gp(locs[a.0 as usize], XS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.vmovq_gx(xd, ra);
                        e.vpbroadcast256(0x79, "vpbroadcastw", xd, xd);
                    }
                    V256Lane::I32x8 => {
                        let ra = x64_load_gp(locs[a.0 as usize], XS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.vmovq_gx(xd, ra);
                        e.vpbroadcast256(0x58, "vpbroadcastd", xd, xd);
                    }
                    V256Lane::I64x4 => {
                        let ra = x64_load_gp(locs[a.0 as usize], XS0, true, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.vmovq_gx(xd, ra);
                        e.vpbroadcast256(0x59, "vpbroadcastq", xd, xd);
                    }
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            match inst.ty {
                IrType::V128(V128Lane::F64x2) => {
                    let xa = x64_load_fp(locs[a.0 as usize], XFS0, true, frame, buf);
                    let mut e = X64Enc::new(buf);
                    if xd != xa {
                        e.movaps(xd, xa);
                    }
                    e.sse_rr(Some(0x66), &[0x0F, 0x6C], xd, xd, None, "punpcklqdq");
                }
                IrType::V128(V128Lane::I64x2) => {
                    let ra = x64_load_gp(locs[a.0 as usize], XS0, true, frame, buf);
                    let mut e = X64Enc::new(buf);
                    e.movq_gx(xd, ra);
                    e.sse_rr(Some(0x66), &[0x0F, 0x6C], xd, xd, None, "punpcklqdq");
                }
                IrType::V128(V128Lane::I16x8) => {
                    let ra = x64_load_gp(locs[a.0 as usize], XS0, false, frame, buf);
                    let mut e = X64Enc::new(buf);
                    e.movq_gx(xd, ra);
                    e.sse_rr(Some(0xF2), &[0x0F, 0x70], xd, xd, Some(0), "pshuflw");
                    e.sse_rr(Some(0x66), &[0x0F, 0x70], xd, xd, Some(0), "pshufd");
                }
                IrType::V128(V128Lane::I8x16) => {
                    let ra = x64_load_gp(locs[a.0 as usize], XS0, false, frame, buf);
                    let mut e = X64Enc::new(buf);
                    e.movq_gx(xd, ra);
                    e.sse_rr(Some(0x66), &[0x0F, 0x60], xd, xd, None, "punpcklbw");
                    e.sse_rr(Some(0x66), &[0x0F, 0x61], xd, xd, None, "punpcklwd");
                    e.sse_rr(Some(0x66), &[0x0F, 0x70], xd, xd, Some(0), "pshufd");
                }
                _ => {
                    if func.val_ty(a).is_float() {
                        let xa = x64_load_fp(locs[a.0 as usize], XFS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        if xd != xa {
                            e.movaps(xd, xa);
                        }
                        e.shufps(xd, xd, 0x00);
                    } else {
                        let ra = x64_load_gp(locs[a.0 as usize], XS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.movq_gx(xd, ra);
                        e.shufps(xd, xd, 0x00);
                    }
                }
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VAdd(a, b)
        | Op::VSub(a, b)
        | Op::VMul(a, b)
        | Op::VDiv(a, b)
        | Op::VUAddSat(a, b)
        | Op::VSAddSat(a, b)
        | Op::VUSubSat(a, b)
        | Op::VSSubSat(a, b) => {
            if let IrType::V256(lane) = inst.ty {
                let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                match (inst.op, lane) {
                    (Op::VAdd(..), V256Lane::F32x8) => e.vex256_rrr(1, 0, 0x58, xd, xa, xb, "vaddps"),
                    (Op::VSub(..), V256Lane::F32x8) => e.vex256_rrr(1, 0, 0x5C, xd, xa, xb, "vsubps"),
                    (Op::VMul(..), V256Lane::F32x8) => e.vex256_rrr(1, 0, 0x59, xd, xa, xb, "vmulps"),
                    (Op::VDiv(..), V256Lane::F32x8) => e.vex256_rrr(1, 0, 0x5E, xd, xa, xb, "vdivps"),
                    (Op::VAdd(..), V256Lane::F64x4) => e.vex256_rrr(1, 1, 0x58, xd, xa, xb, "vaddpd"),
                    (Op::VSub(..), V256Lane::F64x4) => e.vex256_rrr(1, 1, 0x5C, xd, xa, xb, "vsubpd"),
                    (Op::VMul(..), V256Lane::F64x4) => e.vex256_rrr(1, 1, 0x59, xd, xa, xb, "vmulpd"),
                    (Op::VDiv(..), V256Lane::F64x4) => e.vex256_rrr(1, 1, 0x5E, xd, xa, xb, "vdivpd"),
                    (Op::VAdd(..), V256Lane::I64x4) => e.vex256_rrr(1, 1, 0xD4, xd, xa, xb, "vpaddq"),
                    (Op::VSub(..), V256Lane::I64x4) => e.vex256_rrr(1, 1, 0xFB, xd, xa, xb, "vpsubq"),
                    (Op::VAdd(..), V256Lane::I32x8) => e.vex256_rrr(1, 1, 0xFE, xd, xa, xb, "vpaddd"),
                    (Op::VSub(..), V256Lane::I32x8) => e.vex256_rrr(1, 1, 0xFA, xd, xa, xb, "vpsubd"),
                    (Op::VMul(..), V256Lane::I32x8) => e.vex256_rrr(2, 1, 0x40, xd, xa, xb, "vpmulld"),
                    (Op::VAdd(..), V256Lane::I16x16) => e.vex256_rrr(1, 1, 0xFD, xd, xa, xb, "vpaddw"),
                    (Op::VSub(..), V256Lane::I16x16) => e.vex256_rrr(1, 1, 0xF9, xd, xa, xb, "vpsubw"),
                    (Op::VMul(..), V256Lane::I16x16) => e.vex256_rrr(1, 1, 0xD5, xd, xa, xb, "vpmullw"),
                    (Op::VUAddSat(..), V256Lane::I16x16) => e.vex256_rrr(1, 1, 0xDD, xd, xa, xb, "vpaddusw"),
                    (Op::VSAddSat(..), V256Lane::I16x16) => e.vex256_rrr(1, 1, 0xED, xd, xa, xb, "vpaddsw"),
                    (Op::VUSubSat(..), V256Lane::I16x16) => e.vex256_rrr(1, 1, 0xD9, xd, xa, xb, "vpsubusw"),
                    (Op::VSSubSat(..), V256Lane::I16x16) => e.vex256_rrr(1, 1, 0xE9, xd, xa, xb, "vpsubsw"),
                    (Op::VAdd(..), V256Lane::I8x32) => e.vex256_rrr(1, 1, 0xFC, xd, xa, xb, "vpaddb"),
                    (Op::VSub(..), V256Lane::I8x32) => e.vex256_rrr(1, 1, 0xF8, xd, xa, xb, "vpsubb"),
                    (Op::VUAddSat(..), V256Lane::I8x32) => e.vex256_rrr(1, 1, 0xDC, xd, xa, xb, "vpaddusb"),
                    (Op::VSAddSat(..), V256Lane::I8x32) => e.vex256_rrr(1, 1, 0xEC, xd, xa, xb, "vpaddsb"),
                    (Op::VUSubSat(..), V256Lane::I8x32) => e.vex256_rrr(1, 1, 0xD8, xd, xa, xb, "vpsubusb"),
                    (Op::VSSubSat(..), V256Lane::I8x32) => e.vex256_rrr(1, 1, 0xE8, xd, xa, xb, "vpsubsb"),
                    (Op::VMul(..), V256Lane::I8x32) => {
                        if xd != xa && xd != xb {
                            e.vex256_rrr(1, 1, 0xD5, xd, xa, xb, "vpmullw");
                            e.vex256_shift_imm(0x71, 6, xd, xd, 8, "vpsllw");
                            e.vex256_shift_imm(0x71, 2, xd, xd, 8, "vpsrlw");
                            e.vex256_shift_imm(0x71, 2, XFS0, xa, 8, "vpsrlw");
                            e.vex256_shift_imm(0x71, 2, XFS1, xb, 8, "vpsrlw");
                            e.vex256_rrr(1, 1, 0xD5, XFS0, XFS0, XFS1, "vpmullw");
                            e.vex256_shift_imm(0x71, 6, XFS0, XFS0, 8, "vpsllw");
                            e.vex256_rrr(1, 1, 0xEB, xd, xd, XFS0, "vpor");
                        } else {
                            e.sub_imm(true, Gpr::RSP, 64);
                            e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 0), xa);
                            e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 32), xb);
                            e.vex256_rrr(1, 1, 0xD5, XFS0, xa, xb, "vpmullw");
                            e.vex256_shift_imm(0x71, 6, XFS0, XFS0, 8, "vpsllw");
                            e.vex256_shift_imm(0x71, 2, XFS0, XFS0, 8, "vpsrlw");
                            e.vmovdqu256_load(XFS1, Mem::base_disp(Gpr::RSP, 0));
                            e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 0), XFS0);
                            e.vmovdqu256_load(XFS0, Mem::base_disp(Gpr::RSP, 32));
                            e.vex256_shift_imm(0x71, 2, XFS1, XFS1, 8, "vpsrlw");
                            e.vex256_shift_imm(0x71, 2, XFS0, XFS0, 8, "vpsrlw");
                            e.vex256_rrr(1, 1, 0xD5, XFS0, XFS0, XFS1, "vpmullw");
                            e.vex256_shift_imm(0x71, 6, XFS0, XFS0, 8, "vpsllw");
                            e.vmovdqu256_load(XFS1, Mem::base_disp(Gpr::RSP, 0));
                            e.vex256_rrr(1, 1, 0xEB, xd, XFS0, XFS1, "vpor");
                            e.add_imm(true, Gpr::RSP, 64);
                        }
                    }
                    (Op::VMul(..), V256Lane::I64x4) => {
                        e.sub_imm(true, Gpr::RSP, 64);
                        e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 0), xa);
                        e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 32), xb);
                        for k in 0..4 {
                            let off = k * 8;
                            e.load(true, XS0, Mem::base_disp(Gpr::RSP, off));
                            e.load(true, XS1, Mem::base_disp(Gpr::RSP, 32 + off));
                            e.imul(true, XS0, XS1);
                            e.store(true, Mem::base_disp(Gpr::RSP, off), XS0);
                        }
                        e.vmovdqu256_load(xd, Mem::base_disp(Gpr::RSP, 0));
                        e.add_imm(true, Gpr::RSP, 64);
                    }
                    (
                        Op::VDiv(..),
                        V256Lane::I8x32 | V256Lane::I16x16 | V256Lane::I32x8 | V256Lane::I64x4,
                    ) => {
                        let elem_bytes = lane.elem_bytes() as i32;
                        let is_64 = elem_bytes == 8;
                        e.sub_imm(true, Gpr::RSP, 64);
                        e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 0), xa);
                        e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 32), xb);
                        e.push(Gpr::RAX);
                        e.push(Gpr::RDX);
                        e.xor(false, XS0, XS0);
                        let lbl_loop = e.buf.new_label();
                        e.buf.bind_label(lbl_loop);
                        let mem_a = Mem::sib(Gpr::RSP, XS0, 1, 16);
                        let mem_b = Mem::sib(Gpr::RSP, XS0, 1, 48);
                        match elem_bytes {
                            1 => {
                                e.load_u8(Gpr::RAX, mem_a);
                                e.movsx_r8(false, Gpr::RAX, Gpr::RAX);
                                e.load_u8(XS1, mem_b);
                                e.movsx_r8(false, XS1, XS1);
                            }
                            2 => {
                                e.load_u16(Gpr::RAX, mem_a);
                                e.movsx_r16(false, Gpr::RAX, Gpr::RAX);
                                e.load_u16(XS1, mem_b);
                                e.movsx_r16(false, XS1, XS1);
                            }
                            4 => {
                                e.load(false, Gpr::RAX, mem_a);
                                e.load(false, XS1, mem_b);
                            }
                            _ => {
                                e.load(true, Gpr::RAX, mem_a);
                                e.load(true, XS1, mem_b);
                            }
                        }
                        if is_64 {
                            e.cqo();
                        } else {
                            e.cdq();
                        }
                        e.idiv(is_64, XS1);
                        match elem_bytes {
                            1 => e.store_u8(mem_a, Gpr::RAX),
                            2 => e.store_u16(mem_a, Gpr::RAX),
                            4 => e.store(false, mem_a, Gpr::RAX),
                            _ => e.store(true, mem_a, Gpr::RAX),
                        }
                        e.add_imm(false, XS0, elem_bytes);
                        e.cmp_imm(false, XS0, 32);
                        e.jcc(Cond::L, lbl_loop);
                        e.pop(Gpr::RDX);
                        e.pop(Gpr::RAX);
                        e.vmovdqu256_load(xd, Mem::base_disp(Gpr::RSP, 0));
                        e.add_imm(true, Gpr::RSP, 64);
                    }
                    _ => e.ud2(),
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(locs[a.0 as usize], XFS0, frame, buf);
            let xb = x64_load_v128(locs[b.0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            if matches!(inst.op, Op::VMul(..)) && inst.ty == IrType::V128(V128Lane::I8x16) {
                let mut e = X64Enc::new(buf);
                if xd != XFS0 && xd != xa && xd != xb {
                    e.movaps(xd, xa);
                    e.sse_rr(Some(0x66), &[0x0F, 0xD5], xd, xb, None, "pmullw");
                    e.sse_shift_imm(0x71, 6, xd, 8, "psllw");
                    e.sse_shift_imm(0x71, 2, xd, 8, "psrlw");
                    if xa != XFS0 {
                        e.movaps(XFS0, xa);
                    }
                    if xb != XFS1 {
                        e.movaps(XFS1, xb);
                    }
                    e.sse_shift_imm(0x71, 2, XFS0, 8, "psrlw");
                    e.sse_shift_imm(0x71, 2, XFS1, 8, "psrlw");
                    e.sse_rr(Some(0x66), &[0x0F, 0xD5], XFS0, XFS1, None, "pmullw");
                    e.sse_shift_imm(0x71, 6, XFS0, 8, "psllw");
                    e.orps(xd, XFS0);
                } else {
                    e.sub_imm(true, Gpr::RSP, 32);
                    e.movups_store(Mem::base_disp(Gpr::RSP, 0), xa);
                    e.movups_store(Mem::base_disp(Gpr::RSP, 16), xb);
                    if xa != XFS0 {
                        e.movaps(XFS0, xa);
                    }
                    e.sse_rr(Some(0x66), &[0x0F, 0xD5], XFS0, xb, None, "pmullw");
                    e.sse_shift_imm(0x71, 6, XFS0, 8, "psllw");
                    e.sse_shift_imm(0x71, 2, XFS0, 8, "psrlw");
                    e.movups_load(XFS1, Mem::base_disp(Gpr::RSP, 0));
                    e.movups_store(Mem::base_disp(Gpr::RSP, 0), XFS0);
                    e.movups_load(XFS0, Mem::base_disp(Gpr::RSP, 16));
                    e.sse_shift_imm(0x71, 2, XFS1, 8, "psrlw");
                    e.sse_shift_imm(0x71, 2, XFS0, 8, "psrlw");
                    e.sse_rr(Some(0x66), &[0x0F, 0xD5], XFS0, XFS1, None, "pmullw");
                    e.sse_shift_imm(0x71, 6, XFS0, 8, "psllw");
                    e.movups_load(XFS1, Mem::base_disp(Gpr::RSP, 0));
                    e.orps(XFS0, XFS1);
                    e.add_imm(true, Gpr::RSP, 32);
                    if xd != XFS0 {
                        e.movaps(xd, XFS0);
                    }
                }
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                return;
            }
            if matches!(inst.op, Op::VMul(..)) && inst.ty == IrType::V128(V128Lane::I64x2) {
                let mut e = X64Enc::new(buf);
                e.movd_xg(true, XS0, xa);
                e.movd_xg(true, XS1, xb);
                e.imul(true, XS0, XS1);
                e.push(XS0);
                e.pextrq(XS0, xa, 1);
                e.pextrq(XS1, xb, 1);
                e.imul(true, XS0, XS1);
                e.pop(XS1);
                e.movq_gx(xd, XS1);
                e.pinsrq(xd, XS0, 1);
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                return;
            }
            if matches!(inst.op, Op::VDiv(..))
                && let IrType::V128(lane) = inst.ty
                && !lane.is_float()
            {
                let elem_bytes = lane.elem_bytes() as i32;
                let is_64 = elem_bytes == 8;
                let mut e = X64Enc::new(buf);
                e.sub_imm(true, Gpr::RSP, 32);
                e.movups_store(Mem::base_disp(Gpr::RSP, 0), xa);
                e.movups_store(Mem::base_disp(Gpr::RSP, 16), xb);
                e.push(Gpr::RAX);
                e.push(Gpr::RDX);
                e.xor(false, XS0, XS0);
                let lbl_loop = e.buf.new_label();
                e.buf.bind_label(lbl_loop);
                let mem_a = Mem::sib(Gpr::RSP, XS0, 1, 16);
                let mem_b = Mem::sib(Gpr::RSP, XS0, 1, 32);
                match elem_bytes {
                    1 => {
                        e.load_u8(Gpr::RAX, mem_a);
                        e.movsx_r8(false, Gpr::RAX, Gpr::RAX);
                        e.load_u8(XS1, mem_b);
                        e.movsx_r8(false, XS1, XS1);
                    }
                    2 => {
                        e.load_u16(Gpr::RAX, mem_a);
                        e.movsx_r16(false, Gpr::RAX, Gpr::RAX);
                        e.load_u16(XS1, mem_b);
                        e.movsx_r16(false, XS1, XS1);
                    }
                    4 => {
                        e.load(false, Gpr::RAX, mem_a);
                        e.load(false, XS1, mem_b);
                    }
                    _ => {
                        e.load(true, Gpr::RAX, mem_a);
                        e.load(true, XS1, mem_b);
                    }
                }
                if is_64 {
                    e.cqo();
                } else {
                    e.cdq();
                }
                e.idiv(is_64, XS1);
                match elem_bytes {
                    1 => e.store_u8(mem_a, Gpr::RAX),
                    2 => e.store_u16(mem_a, Gpr::RAX),
                    4 => e.store(false, mem_a, Gpr::RAX),
                    _ => e.store(true, mem_a, Gpr::RAX),
                }
                e.add_imm(false, XS0, elem_bytes);
                e.cmp_imm(false, XS0, 16);
                e.jcc(Cond::L, lbl_loop);
                e.pop(Gpr::RDX);
                e.pop(Gpr::RAX);
                e.movups_load(xd, Mem::base_disp(Gpr::RSP, 0));
                e.add_imm(true, Gpr::RSP, 32);
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                return;
            }
            let work = if xd == xb && xd != xa { XFS0 } else { xd };
            let mut e = X64Enc::new(buf);
            if work != xa {
                e.movaps(work, xa);
            }
            match (inst.op, inst.ty) {
                (Op::VAdd(..), IrType::V128(V128Lane::F32x4)) => e.addps(work, xb),
                (Op::VSub(..), IrType::V128(V128Lane::F32x4)) => e.subps(work, xb),
                (Op::VMul(..), IrType::V128(V128Lane::F32x4)) => e.mulps(work, xb),
                (Op::VDiv(..), IrType::V128(V128Lane::F32x4)) => e.divps(work, xb),
                (Op::VAdd(..), IrType::V128(V128Lane::F64x2)) => e.sse_rr(Some(0x66), &[0x0F, 0x58], work, xb, None, "addpd"),
                (Op::VSub(..), IrType::V128(V128Lane::F64x2)) => e.sse_rr(Some(0x66), &[0x0F, 0x5C], work, xb, None, "subpd"),
                (Op::VMul(..), IrType::V128(V128Lane::F64x2)) => e.sse_rr(Some(0x66), &[0x0F, 0x59], work, xb, None, "mulpd"),
                (Op::VDiv(..), IrType::V128(V128Lane::F64x2)) => e.sse_rr(Some(0x66), &[0x0F, 0x5E], work, xb, None, "divpd"),
                (Op::VAdd(..), IrType::V128(V128Lane::I64x2)) => e.sse_rr(Some(0x66), &[0x0F, 0xD4], work, xb, None, "paddq"),
                (Op::VSub(..), IrType::V128(V128Lane::I64x2)) => e.sse_rr(Some(0x66), &[0x0F, 0xFB], work, xb, None, "psubq"),
                (Op::VAdd(..), IrType::V128(V128Lane::I8x16)) => e.sse_rr(Some(0x66), &[0x0F, 0xFC], work, xb, None, "paddb"),
                (Op::VSub(..), IrType::V128(V128Lane::I8x16)) => e.sse_rr(Some(0x66), &[0x0F, 0xF8], work, xb, None, "psubb"),
                (Op::VAdd(..), IrType::V128(V128Lane::I16x8)) => e.sse_rr(Some(0x66), &[0x0F, 0xFD], work, xb, None, "paddw"),
                (Op::VSub(..), IrType::V128(V128Lane::I16x8)) => e.sse_rr(Some(0x66), &[0x0F, 0xF9], work, xb, None, "psubw"),
                (Op::VMul(..), IrType::V128(V128Lane::I16x8)) => e.sse_rr(Some(0x66), &[0x0F, 0xD5], work, xb, None, "pmullw"),
                (Op::VMul(..), IrType::V128(V128Lane::I32x4)) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x40], work, xb, None, "pmulld"),
                (Op::VAdd(..), _) => e.paddd(work, xb),
                (Op::VSub(..), _) => e.psubd(work, xb),
                (Op::VUAddSat(..), IrType::V128(V128Lane::I8x16)) => e.sse_rr(Some(0x66), &[0x0F, 0xDC], work, xb, None, "paddusb"),
                (Op::VSAddSat(..), IrType::V128(V128Lane::I8x16)) => e.sse_rr(Some(0x66), &[0x0F, 0xEC], work, xb, None, "paddsb"),
                (Op::VUSubSat(..), IrType::V128(V128Lane::I8x16)) => e.sse_rr(Some(0x66), &[0x0F, 0xD8], work, xb, None, "psubusb"),
                (Op::VSSubSat(..), IrType::V128(V128Lane::I8x16)) => e.sse_rr(Some(0x66), &[0x0F, 0xE8], work, xb, None, "psubsb"),
                (Op::VUAddSat(..), IrType::V128(V128Lane::I16x8)) => e.sse_rr(Some(0x66), &[0x0F, 0xDD], work, xb, None, "paddusw"),
                (Op::VSAddSat(..), IrType::V128(V128Lane::I16x8)) => e.sse_rr(Some(0x66), &[0x0F, 0xED], work, xb, None, "paddsw"),
                (Op::VUSubSat(..), IrType::V128(V128Lane::I16x8)) => e.sse_rr(Some(0x66), &[0x0F, 0xD9], work, xb, None, "psubusw"),
                (Op::VSSubSat(..), IrType::V128(V128Lane::I16x8)) => e.sse_rr(Some(0x66), &[0x0F, 0xE9], work, xb, None, "psubsw"),
                _ => e.ud2(),
            }
            if work != xd {
                e.movaps(xd, work);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VNeg(a) => {
            if let IrType::V256(lane) = inst.ty {
                let xa = x64_load_v256(locs[a.0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                e.vex256_rrr(1, 0, 0x57, XFS0, XFS0, XFS0, "vxorps");
                match lane {
                    V256Lane::F32x8 => e.vex256_rrr(1, 0, 0x5C, xd, XFS0, xa, "vsubps"),
                    V256Lane::F64x4 => e.vex256_rrr(1, 1, 0x5C, xd, XFS0, xa, "vsubpd"),
                    V256Lane::I64x4 => e.vex256_rrr(1, 1, 0xFB, xd, XFS0, xa, "vpsubq"),
                    V256Lane::I32x8 => e.vex256_rrr(1, 1, 0xFA, xd, XFS0, xa, "vpsubd"),
                    V256Lane::I16x16 => e.vex256_rrr(1, 1, 0xF9, xd, XFS0, xa, "vpsubw"),
                    V256Lane::I8x32 => e.vex256_rrr(1, 1, 0xF8, xd, XFS0, xa, "vpsubb"),
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(locs[a.0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.xorps(XFS0, XFS0);
            match inst.ty {
                IrType::V128(V128Lane::F32x4) => e.subps(XFS0, xa),
                IrType::V128(V128Lane::F64x2) => e.sse_rr(Some(0x66), &[0x0F, 0x5C], XFS0, xa, None, "subpd"),
                IrType::V128(V128Lane::I64x2) => e.sse_rr(Some(0x66), &[0x0F, 0xFB], XFS0, xa, None, "psubq"),
                IrType::V128(V128Lane::I16x8) => e.sse_rr(Some(0x66), &[0x0F, 0xF9], XFS0, xa, None, "psubw"),
                IrType::V128(V128Lane::I8x16) => e.sse_rr(Some(0x66), &[0x0F, 0xF8], XFS0, xa, None, "psubb"),
                _ => e.psubd(XFS0, xa),
            }
            if xd != XFS0 {
                e.movaps(xd, XFS0);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VAnd(a, b) | Op::VOr(a, b) | Op::VXor(a, b) => {
            if matches!(inst.ty, IrType::V256(_)) {
                let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                match inst.op {
                    Op::VAnd(..) => e.vex256_rrr(1, 1, 0xDB, xd, xa, xb, "vpand"),
                    Op::VOr(..) => e.vex256_rrr(1, 1, 0xEB, xd, xa, xb, "vpor"),
                    Op::VXor(..) => e.vex256_rrr(1, 1, 0xEF, xd, xa, xb, "vpxor"),
                    _ => unreachable!(),
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(locs[a.0 as usize], XFS0, frame, buf);
            let xb = x64_load_v128(locs[b.0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let work = if xd == xb && xd != xa { XFS0 } else { xd };
            let mut e = X64Enc::new(buf);
            if work != xa {
                e.movaps(work, xa);
            }
            if matches!(inst.ty, IrType::V128(V128Lane::F32x4 | V128Lane::F64x2)) {
                match inst.op {
                    Op::VAnd(..) => e.andps(work, xb),
                    Op::VOr(..) => e.orps(work, xb),
                    Op::VXor(..) => e.xorps(work, xb),
                    _ => unreachable!(),
                }
            } else {
                let (mn, opc) = match inst.op {
                    Op::VAnd(..) => ("pand", 0xDBu8),
                    Op::VOr(..) => ("por", 0xEBu8),
                    Op::VXor(..) => ("pxor", 0xEFu8),
                    _ => unreachable!(),
                };
                e.sse_rr(Some(0x66), &[0x0F, opc], work, xb, None, mn);
            }
            if work != xd {
                e.movaps(xd, work);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VNot(a) => {
            if matches!(inst.ty, IrType::V256(_)) {
                let xa = x64_load_v256(locs[a.0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                e.vex256_rrr(1, 1, 0x76, XFS0, XFS0, XFS0, "vpcmpeqd");
                e.vex256_rrr(1, 1, 0xEF, xd, XFS0, xa, "vpxor");
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(locs[a.0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.pcmpeqd(XFS0, XFS0);
            e.xorps(XFS0, xa);
            if xd != XFS0 {
                e.movaps(xd, XFS0);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VShlImm(..)
        | Op::VLShrImm(..)
        | Op::VAShrImm(..)
        | Op::VShl(..)
        | Op::VLShr(..)
        | Op::VAShr(..) => {
            let (a, b_opt, const_imm, is_shl, is_ashr) = match inst.op {
                Op::VShlImm(a, imm) => (a, None, Some(imm), true, false),
                Op::VLShrImm(a, imm) => (a, None, Some(imm), false, false),
                Op::VAShrImm(a, imm) => (a, None, Some(imm), false, true),
                Op::VShl(a, b) => (
                    a,
                    Some(b),
                    vsplat_const_of(func, b).map(|c| (c as u64).min(255) as u8),
                    true,
                    false,
                ),
                Op::VLShr(a, b) => (
                    a,
                    Some(b),
                    vsplat_const_of(func, b).map(|c| (c as u64).min(255) as u8),
                    false,
                    false,
                ),
                Op::VAShr(a, b) => (
                    a,
                    Some(b),
                    vsplat_const_of(func, b).map(|c| (c as u64).min(255) as u8),
                    false,
                    true,
                ),
                _ => unreachable!(),
            };
            if let IrType::V256(lane) = inst.ty {
                let xd = x64_dst_fp(dst_loc, XFS0);
                if let Some(imm) = const_imm {
                    let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                    let mut e = X64Enc::new(buf);
                    if lane == V256Lane::I64x4 && is_ashr {
                        let s = imm.min(63);
                        if s == 0 {
                            if xd != xa {
                                e.vmovaps256(xd, xa);
                            }
                        } else {
                            e.vex256_rrr(1, 1, 0x76, XFS1, XFS1, XFS1, "vpcmpeqd");
                            e.vex256_shift_imm(0x73, 6, XFS1, XFS1, 63, "vpsllq");
                            e.vex256_rrr(1, 1, 0xEF, xd, xa, XFS1, "vpxor");
                            e.vex256_shift_imm(0x73, 2, xd, xd, s, "vpsrlq");
                            e.vex256_shift_imm(0x73, 2, XFS1, XFS1, s, "vpsrlq");
                            e.vex256_rrr(1, 1, 0xFB, xd, xd, XFS1, "vpsubq");
                        }
                    } else if lane == V256Lane::I8x32 {
                        if is_ashr {
                            let s = imm.min(7);
                            if s == 0 {
                                if xd != xa {
                                    e.vmovaps256(xd, xa);
                                }
                            } else {
                                let m = 0xFFu8 >> s;
                                e.mov_imm32(XS0, u32::from_ne_bytes([m, m, m, m]));
                                e.vmovq_gx(XFS1, XS0);
                                e.vpbroadcast256(0x58, "vpbroadcastd", XFS1, XFS1);
                                e.vex256_shift_imm(0x71, 2, xd, xa, s, "vpsrlw");
                                e.vex256_rrr(1, 1, 0xDB, xd, xd, XFS1, "vpand");
                                let sb = 0x80u8 >> s;
                                e.mov_imm32(XS0, u32::from_ne_bytes([sb, sb, sb, sb]));
                                e.vmovq_gx(XFS1, XS0);
                                e.vpbroadcast256(0x58, "vpbroadcastd", XFS1, XFS1);
                                e.vex256_rrr(1, 1, 0xEF, xd, xd, XFS1, "vpxor");
                                e.vex256_rrr(1, 1, 0xF8, xd, xd, XFS1, "vpsubb");
                            }
                        } else if imm >= 8 {
                            e.vex256_rrr(1, 1, 0xEF, xd, xd, xd, "vpxor");
                        } else if imm == 0 {
                            if xd != xa {
                                e.vmovaps256(xd, xa);
                            }
                        } else {
                            let (mn, ext, m) = if is_shl {
                                ("vpsllw", 6u8, 0xFFu8 << imm)
                            } else {
                                ("vpsrlw", 2u8, 0xFFu8 >> imm)
                            };
                            e.vex256_shift_imm(0x71, ext, xd, xa, imm, mn);
                            e.mov_imm32(XS0, u32::from_ne_bytes([m, m, m, m]));
                            e.vmovq_gx(XFS1, XS0);
                            e.vpbroadcast256(0x58, "vpbroadcastd", XFS1, XFS1);
                            e.vex256_rrr(1, 1, 0xDB, xd, xd, XFS1, "vpand");
                        }
                    } else {
                        let (opc, mn, ext) = match (lane, is_shl, is_ashr) {
                            (V256Lane::I16x16, true, _) => (0x71u8, "vpsllw", 6u8),
                            (V256Lane::I16x16, false, false) => (0x71, "vpsrlw", 2),
                            (V256Lane::I16x16, false, true) => (0x71, "vpsraw", 4),
                            (V256Lane::I64x4, true, _) => (0x73, "vpsllq", 6),
                            (V256Lane::I64x4, false, _) => (0x73, "vpsrlq", 2),
                            (_, true, _) => (0x72, "vpslld", 6),
                            (_, false, false) => (0x72, "vpsrld", 2),
                            (_, false, true) => (0x72, "vpsrad", 4),
                        };
                        e.vex256_shift_imm(opc, ext, xd, xa, imm, mn);
                    }
                } else {
                    let b = b_opt.unwrap();
                    if lane == V256Lane::I64x4 && is_ashr {
                        let a_loc = locs[a.0 as usize];
                        let b_loc = locs[b.0 as usize];
                        if matches!(b_loc, Loc::Remat(_)) {
                            let xa = x64_load_v256(a_loc, XFS0, frame, buf);
                            if xd != xa {
                                X64Enc::new(buf).vmovaps256(xd, xa);
                            }
                        } else {
                            {
                                let mut e = X64Enc::new(buf);
                                e.vex256_rrr(1, 1, 0x76, XFS0, XFS0, XFS0, "vpcmpeqd");
                                e.vex256_shift_imm(0x73, 6, XFS0, XFS0, 63, "vpsllq");
                                match a_loc {
                                    Loc::Reg(r) => e.vex256_rrr(1, 1, 0xEF, XFS0, Xmm(r.0), XFS0, "vpxor"),
                                    Loc::Spill(slot) => e.vpxor256_mem(
                                        XFS0,
                                        XFS0,
                                        Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                                    ),
                                    Loc::Remat(_) | Loc::None => {}
                                }
                            }
                            let xb = x64_load_v256(b_loc, XFS1, frame, buf);
                            let mut e = X64Enc::new(buf);
                            e.vex256_rrr_w1(2, 1, 0x45, XFS0, XFS0, xb, "vpsrlvq");
                            if xb != XFS1 {
                                e.vex256_rrr(1, 1, 0x76, XFS1, XFS1, XFS1, "vpcmpeqd");
                                e.vex256_shift_imm(0x73, 6, XFS1, XFS1, 63, "vpsllq");
                                e.vex256_rrr_w1(2, 1, 0x45, XFS1, XFS1, xb, "vpsrlvq");
                                e.vex256_rrr(1, 1, 0xFB, xd, XFS0, XFS1, "vpsubq");
                            } else if xd != XFS0 {
                                e.vex256_rrr(1, 1, 0x76, xd, xd, xd, "vpcmpeqd");
                                e.vex256_shift_imm(0x73, 6, xd, xd, 63, "vpsllq");
                                e.vex256_rrr_w1(2, 1, 0x45, xd, xd, XFS1, "vpsrlvq");
                                e.vex256_rrr(1, 1, 0xFB, xd, XFS0, xd, "vpsubq");
                            } else if let Loc::Spill(slot_d) = dst_loc {
                                let mem_d = Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot_d));
                                e.vmovups256_store(mem_d, XFS0);
                                e.vex256_rrr(1, 1, 0x76, XFS0, XFS0, XFS0, "vpcmpeqd");
                                e.vex256_shift_imm(0x73, 6, XFS0, XFS0, 63, "vpsllq");
                                e.vex256_rrr_w1(2, 1, 0x45, XFS0, XFS0, XFS1, "vpsrlvq");
                                e.vmovups256_load(XFS1, mem_d);
                                e.vex256_rrr(1, 1, 0xFB, XFS0, XFS1, XFS0, "vpsubq");
                            }
                        }
                    } else if matches!(lane, V256Lane::I8x32 | V256Lane::I16x16) {
                        let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                        let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                        let elem_bytes = lane.elem_bytes() as i32;
                        let mut e = X64Enc::new(buf);
                        e.sub_imm(true, Gpr::RSP, 64);
                        e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 0), xa);
                        e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 32), xb);
                        e.push(Gpr::RCX);
                        e.xor(false, XS0, XS0);
                        let lbl_loop = e.buf.new_label();
                        e.buf.bind_label(lbl_loop);
                        let mem_a = Mem::sib(Gpr::RSP, XS0, 1, 8);
                        let mem_b = Mem::sib(Gpr::RSP, XS0, 1, 40);
                        e.load_u8(Gpr::RCX, mem_b);
                        if elem_bytes == 1 {
                            e.load_u8(XS1, mem_a);
                            if is_ashr {
                                e.movsx_r8(false, XS1, XS1);
                            }
                            e.and_imm(false, Gpr::RCX, 7);
                        } else {
                            e.load_u16(XS1, mem_a);
                            if is_ashr {
                                e.movsx_r16(false, XS1, XS1);
                            }
                            e.and_imm(false, Gpr::RCX, 15);
                        }
                        if is_shl {
                            e.shl_cl(false, XS1);
                        } else if is_ashr {
                            e.sar_cl(false, XS1);
                        } else {
                            e.shr_cl(false, XS1);
                        }
                        if elem_bytes == 1 {
                            e.store_u8(mem_a, XS1);
                        } else {
                            e.store_u16(mem_a, XS1);
                        }
                        e.add_imm(false, XS0, elem_bytes);
                        e.cmp_imm(false, XS0, 32);
                        e.jcc(Cond::L, lbl_loop);
                        e.pop(Gpr::RCX);
                        e.vmovdqu256_load(xd, Mem::base_disp(Gpr::RSP, 0));
                        e.add_imm(true, Gpr::RSP, 64);
                    } else if lane == V256Lane::I64x4 {
                        let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                        let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                        let (mn, opc) = if is_shl {
                            ("vpsllvq", 0x47u8)
                        } else {
                            ("vpsrlvq", 0x45u8)
                        };
                        X64Enc::new(buf).vex256_rrr_w1(2, 1, opc, xd, xa, xb, mn);
                    } else {
                        let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                        let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                        let (mn, opc) = if is_shl {
                            ("vpsllvd", 0x47u8)
                        } else if !is_ashr {
                            ("vpsrlvd", 0x45u8)
                        } else {
                            ("vpsravd", 0x46u8)
                        };
                        X64Enc::new(buf).vex256_rrr(2, 1, opc, xd, xa, xb, mn);
                    }
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            if let Some(imm) = const_imm {
                let xa = x64_load_v128(locs[a.0 as usize], XFS0, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                if xd != xa {
                    e.movaps(xd, xa);
                }
                if inst.ty == IrType::V128(V128Lane::I64x2) && is_ashr {
                    let s = imm.min(63);
                    if s > 0 {
                        e.pcmpeqd(XFS1, XFS1);
                        e.sse_shift_imm(0x73, 6, XFS1, 63, "psllq");
                        e.sse_rr(Some(0x66), &[0x0F, 0xEF], xd, XFS1, None, "pxor");
                        e.sse_shift_imm(0x73, 2, xd, s, "psrlq");
                        e.sse_shift_imm(0x73, 2, XFS1, s, "psrlq");
                        e.sse_rr(Some(0x66), &[0x0F, 0xFB], xd, XFS1, None, "psubq");
                    }
                } else if inst.ty == IrType::V128(V128Lane::I8x16) {
                    if is_ashr {
                        let s = imm.min(7);
                        if s > 0 {
                            e.sse_shift_imm(0x71, 2, xd, s, "psrlw");
                            let m = 0xFFu8 >> s;
                            e.mov_imm32(XS0, u32::from_ne_bytes([m, m, m, m]));
                            e.movq_gx(XFS1, XS0);
                            e.sse_rr(Some(0x66), &[0x0F, 0x70], XFS1, XFS1, Some(0), "pshufd");
                            e.sse_rr(Some(0x66), &[0x0F, 0xDB], xd, XFS1, None, "pand");
                            let sb = 0x80u8 >> s;
                            e.mov_imm32(XS0, u32::from_ne_bytes([sb, sb, sb, sb]));
                            e.movq_gx(XFS1, XS0);
                            e.sse_rr(Some(0x66), &[0x0F, 0x70], XFS1, XFS1, Some(0), "pshufd");
                            e.sse_rr(Some(0x66), &[0x0F, 0xEF], xd, XFS1, None, "pxor");
                            e.sse_rr(Some(0x66), &[0x0F, 0xF8], xd, XFS1, None, "psubb");
                        }
                    } else if imm >= 8 {
                        e.sse_rr(Some(0x66), &[0x0F, 0xEF], xd, xd, None, "pxor");
                    } else if imm > 0 {
                        let (mn, ext, m) = if is_shl {
                            ("psllw", 6u8, 0xFFu8 << imm)
                        } else {
                            ("psrlw", 2u8, 0xFFu8 >> imm)
                        };
                        e.sse_shift_imm(0x71, ext, xd, imm, mn);
                        e.mov_imm32(XS0, u32::from_ne_bytes([m, m, m, m]));
                        e.movq_gx(XFS1, XS0);
                        e.sse_rr(Some(0x66), &[0x0F, 0x70], XFS1, XFS1, Some(0), "pshufd");
                        e.sse_rr(Some(0x66), &[0x0F, 0xDB], xd, XFS1, None, "pand");
                    }
                } else {
                    let (mn, op_b, ext) = match (inst.ty, is_shl, is_ashr) {
                        (IrType::V128(V128Lane::I16x8), true, _) => ("psllw", 0x71u8, 6u8),
                        (IrType::V128(V128Lane::I16x8), false, false) => ("psrlw", 0x71, 2),
                        (IrType::V128(V128Lane::I16x8), false, true) => ("psraw", 0x71, 4),
                        (IrType::V128(V128Lane::I32x4), true, _) => ("pslld", 0x72, 6),
                        (IrType::V128(V128Lane::I32x4), false, false) => ("psrld", 0x72, 2),
                        (IrType::V128(V128Lane::I32x4), false, true) => ("psrad", 0x72, 4),
                        (IrType::V128(V128Lane::I64x2), true, _) => ("psllq", 0x73, 6),
                        _ => ("psrlq", 0x73, 2),
                    };
                    e.sse_shift_imm(op_b, ext, xd, imm, mn);
                }
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                return;
            }
            let b = b_opt.unwrap();
            let xa = x64_load_v128(locs[a.0 as usize], XFS0, frame, buf);
            let xb = x64_load_v128(locs[b.0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let b_is_splat = func
                .val_def
                .get(b.0 as usize)
                .copied()
                .filter(|&ii| ii != u32::MAX && (ii as usize) < func.insts.len())
                .is_some_and(|ii| matches!(func.insts[ii as usize].op, Op::VSplat(_)));
            if b_is_splat
                && matches!(
                    inst.ty,
                    IrType::V128(V128Lane::I16x8 | V128Lane::I32x4)
                        | IrType::V128(V128Lane::I64x2)
                )
                && !(inst.ty == IrType::V128(V128Lane::I64x2) && is_ashr)
            {
                let mut e = X64Enc::new(buf);
                if xa != XFS0 {
                    e.movaps(XFS0, xa);
                }
                let mask = match inst.ty {
                    IrType::V128(V128Lane::I16x8) => 15,
                    IrType::V128(V128Lane::I32x4) => 31,
                    _ => 63,
                };
                e.movd_xg(false, XS0, xb);
                e.and_imm(false, XS0, mask);
                e.movq_gx(XFS1, XS0);
                let (mn, opc) = match (inst.ty, is_shl, is_ashr) {
                    (IrType::V128(V128Lane::I32x4), true, _) => ("pslld", 0xF2u8),
                    (IrType::V128(V128Lane::I32x4), false, false) => ("psrld", 0xD2),
                    (IrType::V128(V128Lane::I32x4), false, true) => ("psrad", 0xE2),
                    (IrType::V128(V128Lane::I16x8), true, _) => ("psllw", 0xF1),
                    (IrType::V128(V128Lane::I16x8), false, false) => ("psrlw", 0xD1),
                    (IrType::V128(V128Lane::I16x8), false, true) => ("psraw", 0xE1),
                    (IrType::V128(V128Lane::I64x2), true, _) => ("psllq", 0xF3),
                    _ => ("psrlq", 0xD3),
                };
                e.sse_rr(Some(0x66), &[0x0F, opc], XFS0, XFS1, None, mn);
                if xd != XFS0 {
                    e.movaps(xd, XFS0);
                }
            } else if let IrType::V128(lane) = inst.ty {
                let elem_bytes = lane.elem_bytes() as i32;
                let is_64 = elem_bytes == 8;
                let mut e = X64Enc::new(buf);
                e.sub_imm(true, Gpr::RSP, 32);
                e.movups_store(Mem::base_disp(Gpr::RSP, 0), xa);
                e.movups_store(Mem::base_disp(Gpr::RSP, 16), xb);
                e.push(Gpr::RCX);
                e.xor(false, XS0, XS0);
                let lbl_loop = e.buf.new_label();
                e.buf.bind_label(lbl_loop);
                let mem_a = Mem::sib(Gpr::RSP, XS0, 1, 8);
                let mem_b = Mem::sib(Gpr::RSP, XS0, 1, 24);
                e.load_u8(Gpr::RCX, mem_b);
                match elem_bytes {
                    1 => {
                        e.load_u8(XS1, mem_a);
                        if is_ashr {
                            e.movsx_r8(false, XS1, XS1);
                        }
                        e.and_imm(false, Gpr::RCX, 7);
                    }
                    2 => {
                        e.load_u16(XS1, mem_a);
                        if is_ashr {
                            e.movsx_r16(false, XS1, XS1);
                        }
                        e.and_imm(false, Gpr::RCX, 15);
                    }
                    4 => e.load(false, XS1, mem_a),
                    _ => e.load(true, XS1, mem_a),
                }
                if is_shl {
                    e.shl_cl(is_64, XS1);
                } else if is_ashr {
                    e.sar_cl(is_64, XS1);
                } else {
                    e.shr_cl(is_64, XS1);
                }
                match elem_bytes {
                    1 => e.store_u8(mem_a, XS1),
                    2 => e.store_u16(mem_a, XS1),
                    4 => e.store(false, mem_a, XS1),
                    _ => e.store(true, mem_a, XS1),
                }
                e.add_imm(false, XS0, elem_bytes);
                e.cmp_imm(false, XS0, 16);
                e.jcc(Cond::L, lbl_loop);
                e.pop(Gpr::RCX);
                e.movups_load(xd, Mem::base_disp(Gpr::RSP, 0));
                e.add_imm(true, Gpr::RSP, 32);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VFma(a, b, c) => {
            if let IrType::V256(lane) = inst.ty {
                let is_f64 = lane == V256Lane::F64x4;
                let fma_hw = if cfg!(target_arch = "x86_64") {
                    has_fma
                } else {
                    true
                };
                let use_fma = fma_hw
                    && (!matches!(locs[b.0 as usize], Loc::Spill(_) | Loc::Remat(_))
                        || !matches!(locs[c.0 as usize], Loc::Spill(_) | Loc::Remat(_)));
                let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                if use_fma {
                    let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                    let xc = x64_load_v256(locs[c.0 as usize], XFS1, frame, buf);
                    if xd != xb && xd != xc {
                        let mut e = X64Enc::new(buf);
                        if xa != xd {
                            e.vmovaps256(xd, xa);
                        }
                        if is_f64 {
                            e.vfmadd213pd256(xd, xb, xc);
                        } else {
                            e.vfmadd213ps256(xd, xb, xc);
                        }
                    } else {
                        let mut e = X64Enc::new(buf);
                        if xa != XFS0 {
                            e.vmovaps256(XFS0, xa);
                        }
                        if is_f64 {
                            e.vfmadd213pd256(XFS0, xb, xc);
                        } else {
                            e.vfmadd213ps256(XFS0, xb, xc);
                        }
                        if xd != XFS0 {
                            e.vmovaps256(xd, XFS0);
                        }
                    }
                } else {
                    let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                    if is_f64 {
                        X64Enc::new(buf).vex256_rrr(1, 1, 0x59, XFS0, xa, xb, "vmulpd");
                    } else {
                        X64Enc::new(buf).vex256_rrr(1, 0, 0x59, XFS0, xa, xb, "vmulps");
                    }
                    let xc = x64_load_v256(locs[c.0 as usize], XFS1, frame, buf);
                    if is_f64 {
                        X64Enc::new(buf).vex256_rrr(1, 1, 0x58, xd, XFS0, xc, "vaddpd");
                    } else {
                        X64Enc::new(buf).vex256_rrr(1, 0, 0x58, xd, XFS0, xc, "vaddps");
                    }
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let is_f64 = matches!(inst.ty, IrType::V128(V128Lane::F64x2));
            let use_fma = has_fma
                && (!matches!(locs[b.0 as usize], Loc::Spill(_) | Loc::Remat(_))
                    || !matches!(locs[c.0 as usize], Loc::Spill(_) | Loc::Remat(_)));
            let xa = x64_load_v128(locs[a.0 as usize], XFS0, frame, buf);
            if use_fma {
                let xb = x64_load_v128(locs[b.0 as usize], XFS1, frame, buf);
                let xc = x64_load_v128(locs[c.0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                if xd != xb && xd != xc {
                    let mut e = X64Enc::new(buf);
                    if xa != xd {
                        e.movaps(xd, xa);
                    }
                    e.vfmadd213(false, is_f64, xd, xb, xc);
                    x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                } else {
                    if xa != XFS0 {
                        X64Enc::new(buf).movaps(XFS0, xa);
                    }
                    let mut e = X64Enc::new(buf);
                    e.vfmadd213(false, is_f64, XFS0, xb, xc);
                    if xd != XFS0 {
                        e.movaps(xd, XFS0);
                    }
                    x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                }
            } else {
                let xb = x64_load_v128(locs[b.0 as usize], XFS1, frame, buf);
                {
                    let mut e = X64Enc::new(buf);
                    if xa != XFS0 {
                        e.movaps(XFS0, xa);
                    }
                    if is_f64 {
                        e.sse_rr(Some(0x66), &[0x0F, 0x59], XFS0, xb, None, "mulpd");
                    } else {
                        e.mulps(XFS0, xb);
                    }
                }
                let xc = x64_load_v128(locs[c.0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                if is_f64 {
                    e.sse_rr(Some(0x66), &[0x0F, 0x58], XFS0, xc, None, "addpd");
                } else {
                    e.addps(XFS0, xc);
                }
                if xd != XFS0 {
                    e.movaps(xd, XFS0);
                }
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
            }
        }
        Op::VSqrt(a) => {
            if let IrType::V256(lane) = inst.ty {
                let xa = x64_load_v256(locs[a.0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                if lane == V256Lane::F64x4 {
                    X64Enc::new(buf).vsqrtpd256(xd, xa);
                } else {
                    X64Enc::new(buf).vsqrtps256(xd, xa);
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(locs[a.0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            match inst.ty {
                IrType::V128(V128Lane::F32x4) => e.sse_rr(None, &[0x0F, 0x51], xd, xa, None, "sqrtps"),
                IrType::V128(V128Lane::F64x2) => e.sse_rr(Some(0x66), &[0x0F, 0x51], xd, xa, None, "sqrtpd"),
                _ => {}
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VAbs(a) => {
            if let IrType::V256(lane) = inst.ty {
                let xa = x64_load_v256(locs[a.0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                match lane {
                    V256Lane::F32x8 => {
                        e.vex256_rrr(1, 1, 0x76, XFS0, XFS0, XFS0, "vpcmpeqd");
                        e.vex256_shift_imm(0x72, 2, XFS0, XFS0, 1, "vpsrld");
                        e.vex256_rrr(1, 0, 0x54, xd, XFS0, xa, "vandps");
                    }
                    V256Lane::F64x4 => {
                        e.vex256_rrr(1, 1, 0x76, XFS0, XFS0, XFS0, "vpcmpeqd");
                        e.vex256_shift_imm(0x73, 2, XFS0, XFS0, 1, "vpsrlq");
                        e.vex256_rrr(1, 1, 0x54, xd, XFS0, xa, "vandpd");
                    }
                    V256Lane::I64x4 => {
                        e.vex256_rrr(1, 1, 0xEF, XFS0, XFS0, XFS0, "vpxor");
                        e.vex256_rrr(2, 1, 0x37, XFS0, XFS0, xa, "vpcmpgtq");
                        e.vex256_rrr(1, 1, 0xEF, xd, xa, XFS0, "vpxor");
                        e.vex256_rrr(1, 1, 0xFB, xd, xd, XFS0, "vpsubq");
                    }
                    V256Lane::I32x8 => e.vpabsd256(xd, xa),
                    V256Lane::I16x16 => e.vpabsw256(xd, xa),
                    V256Lane::I8x32 => e.vpabsb256(xd, xa),
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(locs[a.0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            match inst.ty {
                IrType::V128(V128Lane::F32x4) => {
                    e.pcmpeqd(XFS0, XFS0);
                    e.sse_shift_imm(0x72, 2, XFS0, 1, "psrld");
                    e.andps(XFS0, xa);
                }
                IrType::V128(V128Lane::F64x2) => {
                    e.pcmpeqd(XFS0, XFS0);
                    e.sse_shift_imm(0x73, 2, XFS0, 1, "psrlq");
                    e.andps(XFS0, xa);
                }
                IrType::V128(V128Lane::I32x4) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x1E], XFS0, xa, None, "pabsd"),
                IrType::V128(V128Lane::I16x8) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x1D], XFS0, xa, None, "pabsw"),
                IrType::V128(V128Lane::I8x16) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x1C], XFS0, xa, None, "pabsb"),
                IrType::V128(V128Lane::I64x2) => {
                    if xa != XFS1 {
                        e.movaps(XFS1, xa);
                    }
                    e.sse_rr(Some(0x66), &[0x0F, 0xEF], XFS0, XFS0, None, "pxor");
                    e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x37], XFS0, XFS1, None, "pcmpgtq");
                    e.sse_rr(Some(0x66), &[0x0F, 0xEF], XFS1, XFS0, None, "pxor");
                    e.sse_rr(Some(0x66), &[0x0F, 0xFB], XFS1, XFS0, None, "psubq");
                    e.movaps(XFS0, XFS1);
                }
                _ => {
                    if xa != XFS0 {
                        e.movaps(XFS0, xa);
                    }
                }
            }
            if xd != XFS0 {
                e.movaps(xd, XFS0);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VMin(a, b, unsigned) | Op::VMax(a, b, unsigned) => {
            let is_min = matches!(inst.op, Op::VMin(..));
            if let IrType::V256(lane) = inst.ty {
                let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                match (lane, is_min, unsigned) {
                    (V256Lane::F32x8, true, _) => e.vex256_rrr(1, 0, 0x5D, xd, xa, xb, "vminps"),
                    (V256Lane::F32x8, false, _) => e.vex256_rrr(1, 0, 0x5F, xd, xa, xb, "vmaxps"),
                    (V256Lane::F64x4, true, _) => e.vex256_rrr(1, 1, 0x5D, xd, xa, xb, "vminpd"),
                    (V256Lane::F64x4, false, _) => e.vex256_rrr(1, 1, 0x5F, xd, xa, xb, "vmaxpd"),
                    (V256Lane::I32x8, true, false) => e.vex256_rrr(2, 1, 0x39, xd, xa, xb, "vpminsd"),
                    (V256Lane::I32x8, false, false) => e.vex256_rrr(2, 1, 0x3D, xd, xa, xb, "vpmaxsd"),
                    (V256Lane::I32x8, true, true) => e.vex256_rrr(2, 1, 0x3B, xd, xa, xb, "vpminud"),
                    (V256Lane::I32x8, false, true) => e.vex256_rrr(2, 1, 0x3F, xd, xa, xb, "vpmaxud"),
                    (V256Lane::I16x16, true, false) => e.vex256_rrr(1, 1, 0xEA, xd, xa, xb, "vpminsw"),
                    (V256Lane::I16x16, false, false) => e.vex256_rrr(1, 1, 0xEE, xd, xa, xb, "vpmaxsw"),
                    (V256Lane::I16x16, true, true) => e.vex256_rrr(2, 1, 0x3A, xd, xa, xb, "vpminuw"),
                    (V256Lane::I16x16, false, true) => e.vex256_rrr(2, 1, 0x3E, xd, xa, xb, "vpmaxuw"),
                    (V256Lane::I8x32, true, false) => e.vex256_rrr(2, 1, 0x38, xd, xa, xb, "vpminsb"),
                    (V256Lane::I8x32, false, false) => e.vex256_rrr(2, 1, 0x3C, xd, xa, xb, "vpmaxsb"),
                    (V256Lane::I8x32, true, true) => e.vex256_rrr(1, 1, 0xDA, xd, xa, xb, "vpminub"),
                    (V256Lane::I8x32, false, true) => e.vex256_rrr(1, 1, 0xDE, xd, xa, xb, "vpmaxub"),
                    (V256Lane::I64x4, _, _) => {
                        let cc = match (is_min, unsigned) {
                            (true, true) => Cond::B,
                            (true, false) => Cond::L,
                            (false, true) => Cond::A,
                            (false, false) => Cond::G,
                        };
                        e.sub_imm(true, Gpr::RSP, 64);
                        e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 0), xa);
                        e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 32), xb);
                        for k in 0..4 {
                            let off = k * 8;
                            e.load(true, XS0, Mem::base_disp(Gpr::RSP, off));
                            e.load(true, XS1, Mem::base_disp(Gpr::RSP, 32 + off));
                            e.cmp(true, XS1, XS0);
                            e.cmovcc(true, cc, XS0, XS1);
                            e.store(true, Mem::base_disp(Gpr::RSP, off), XS0);
                        }
                        e.vmovdqu256_load(xd, Mem::base_disp(Gpr::RSP, 0));
                        e.add_imm(true, Gpr::RSP, 64);
                    }
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(locs[a.0 as usize], XFS0, frame, buf);
            let xb = x64_load_v128(locs[b.0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            if inst.ty == IrType::V128(V128Lane::I64x2) {
                let cc = match (is_min, unsigned) {
                    (true, true) => Cond::B,
                    (true, false) => Cond::L,
                    (false, true) => Cond::A,
                    (false, false) => Cond::G,
                };
                let mut e = X64Enc::new(buf);
                e.movd_xg(true, XS0, xa);
                e.movd_xg(true, XS1, xb);
                e.cmp(true, XS1, XS0);
                e.cmovcc(true, cc, XS0, XS1);
                e.push(XS0);
                e.pextrq(XS0, xa, 1);
                e.pextrq(XS1, xb, 1);
                e.cmp(true, XS1, XS0);
                e.cmovcc(true, cc, XS0, XS1);
                e.pop(XS1);
                e.movq_gx(xd, XS1);
                e.pinsrq(xd, XS0, 1);
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                return;
            }
            let work = if xd == xb && xd != xa { XFS0 } else { xd };
            let mut e = X64Enc::new(buf);
            if work != xa {
                e.movaps(work, xa);
            }
            match (inst.ty, is_min, unsigned) {
                (IrType::V128(V128Lane::F32x4), true, _) => e.sse_rr(None, &[0x0F, 0x5D], work, xb, None, "minps"),
                (IrType::V128(V128Lane::F32x4), false, _) => e.sse_rr(None, &[0x0F, 0x5F], work, xb, None, "maxps"),
                (IrType::V128(V128Lane::F64x2), true, _) => e.sse_rr(Some(0x66), &[0x0F, 0x5D], work, xb, None, "minpd"),
                (IrType::V128(V128Lane::F64x2), false, _) => e.sse_rr(Some(0x66), &[0x0F, 0x5F], work, xb, None, "maxpd"),
                (IrType::V128(V128Lane::I8x16), true, true) => e.sse_rr(Some(0x66), &[0x0F, 0xDA], work, xb, None, "pminub"),
                (IrType::V128(V128Lane::I8x16), false, true) => e.sse_rr(Some(0x66), &[0x0F, 0xDE], work, xb, None, "pmaxub"),
                (IrType::V128(V128Lane::I8x16), true, false) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x38], work, xb, None, "pminsb"),
                (IrType::V128(V128Lane::I8x16), false, false) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x3C], work, xb, None, "pmaxsb"),
                (IrType::V128(V128Lane::I16x8), true, false) => e.sse_rr(Some(0x66), &[0x0F, 0xEA], work, xb, None, "pminsw"),
                (IrType::V128(V128Lane::I16x8), false, false) => e.sse_rr(Some(0x66), &[0x0F, 0xEE], work, xb, None, "pmaxsw"),
                (IrType::V128(V128Lane::I16x8), true, true) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x3A], work, xb, None, "pminuw"),
                (IrType::V128(V128Lane::I16x8), false, true) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x3E], work, xb, None, "pmaxuw"),
                (IrType::V128(V128Lane::I32x4), true, false) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x39], work, xb, None, "pminsd"),
                (IrType::V128(V128Lane::I32x4), false, false) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x3D], work, xb, None, "pmaxsd"),
                (IrType::V128(V128Lane::I32x4), true, true) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x3B], work, xb, None, "pminud"),
                (IrType::V128(V128Lane::I32x4), false, true) => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x3F], work, xb, None, "pmaxud"),
                _ => e.ud2(),
            }
            if work != xd {
                e.movaps(xd, work);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VStep(base) => {
            let rb = x64_load_gp(locs[base.0 as usize], XS0, func.val_ty(base).is_64(), frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            if matches!(inst.ty, IrType::V256(_)) {
                let mut e = X64Enc::new(buf);
                // Pure VEX sequence: XFS1 = [0..7], broadcast rb, vpaddd
                e.mov_imm64(XS1, 0x0000_0001_0000_0000u64);
                e.vmovq_gx(XFS1, XS1);
                e.mov_imm64(XS1, 0x0000_0003_0000_0002u64);
                e.vpinsrq(XFS1, XFS1, XS1, 1);
                e.mov_imm64(XS1, 0x0000_0005_0000_0004u64);
                e.vmovq_gx(xd, XS1);
                e.mov_imm64(XS1, 0x0000_0007_0000_0006u64);
                e.vpinsrq(xd, xd, XS1, 1);
                e.vinserti128(XFS1, XFS1, xd, 1);
                e.vmovq_gx(xd, rb);
                e.vbroadcastss256(xd, xd);
                e.vex256_rrr(1, 1, 0xFE, xd, xd, XFS1, "vpaddd");
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let mut e = X64Enc::new(buf);
            match inst.ty {
                IrType::V128(V128Lane::I64x2) => {
                    e.movq_gx(xd, rb);
                    e.mov(true, XS1, rb);
                    e.add_imm(true, XS1, 1);
                    e.movq_gx(XFS1, XS1);
                    e.sse_rr(Some(0x66), &[0x0F, 0x6C], xd, XFS1, None, "punpcklqdq");
                }
                IrType::V128(V128Lane::I16x8) => {
                    e.movq_gx(xd, rb);
                    e.sse_rr(Some(0xF2), &[0x0F, 0x70], xd, xd, Some(0), "pshuflw");
                    e.sse_rr(Some(0x66), &[0x0F, 0x6C], xd, xd, None, "punpcklqdq");
                    e.mov_imm64(XS1, 0x0003_0002_0001_0000u64);
                    e.movq_gx(XFS1, XS1);
                    e.mov_imm64(XS1, 0x0007_0006_0005_0004u64);
                    e.pinsrq(XFS1, XS1, 1);
                    e.sse_rr(Some(0x66), &[0x0F, 0xFD], xd, XFS1, None, "paddw");
                }
                IrType::V128(V128Lane::I8x16) => {
                    e.movq_gx(xd, rb);
                    e.xorps(XFS1, XFS1);
                    e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x00], xd, XFS1, None, "pshufb");
                    e.mov_imm64(XS1, 0x0706_0504_0302_0100u64);
                    e.movq_gx(XFS1, XS1);
                    e.mov_imm64(XS1, 0x0F0E_0D0C_0B0A_0908u64);
                    e.pinsrq(XFS1, XS1, 1);
                    e.sse_rr(Some(0x66), &[0x0F, 0xFC], xd, XFS1, None, "paddb");
                }
                _ => {
                    // Default I32x4: splat base, then add [0, 1, 2, 3]
                    e.movq_gx(xd, rb);
                    e.shufps(xd, xd, 0x00);
                    e.mov_imm64(XS1, 0x0000_0001_0000_0000u64);
                    e.movq_gx(XFS1, XS1);
                    e.mov_imm64(XS1, 0x0000_0003_0000_0002u64);
                    e.pinsrq(XFS1, XS1, 1);
                    e.paddd(xd, XFS1);
                }
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VLoadExtend {
            ptr,
            offset,
            src_bytes,
            signed,
        } => {
            let mem = if let Some(m) = mem_override {
                m
            } else {
                let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            let spec = match (inst.ty, src_bytes, signed) {
                (IrType::V128(V128Lane::I16x8), 1, false) => Some(("pmovzxbw", 0x30u8)),
                (IrType::V128(V128Lane::I16x8), 1, true) => Some(("pmovsxbw", 0x20)),
                (IrType::V128(V128Lane::I32x4), 1, false) => Some(("pmovzxbd", 0x31)),
                (IrType::V128(V128Lane::I32x4), 1, true) => Some(("pmovsxbd", 0x21)),
                (IrType::V128(V128Lane::I64x2), 1, false) => Some(("pmovzxbq", 0x32)),
                (IrType::V128(V128Lane::I64x2), 1, true) => Some(("pmovsxbq", 0x22)),
                (IrType::V128(V128Lane::I32x4), 2, false) => Some(("pmovzxwd", 0x33)),
                (IrType::V128(V128Lane::I32x4), 2, true) => Some(("pmovsxwd", 0x23)),
                (IrType::V128(V128Lane::I64x2), 2, false) => Some(("pmovzxwq", 0x34)),
                (IrType::V128(V128Lane::I64x2), 2, true) => Some(("pmovsxwq", 0x24)),
                (IrType::V128(V128Lane::I64x2), 4, false) => Some(("pmovzxdq", 0x35)),
                (IrType::V128(V128Lane::I64x2), 4, true) => Some(("pmovsxdq", 0x25)),
                _ => None,
            };
            if let Some((mn, op)) = spec {
                let idx_hi = mem.index.is_some_and(|(idx, _)| idx.hi());
                e.buf.emit_u8(0x66);
                e.emit_rex(false, xd.hi(), idx_hi, mem.base.hi());
                e.buf.emit_bytes(&[0x0F, 0x38, op]);
                e.emit_mem_modrm(xd.low3(), mem);
                asm!(e, "{mn} {}, {}", xd.name(), mem);
            } else {
                e.ud2();
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VTruncStore {
            ptr,
            offset,
            val,
            dst_bytes,
        } => {
            let rp = x64_load_gp(locs[ptr.0 as usize], XS0, true, frame, buf);
            let xv = x64_load_v128(locs[val.0 as usize], XFS0, frame, buf);
            let mut e = X64Enc::new(buf);
            if let IrType::V128(lane) = func.val_ty(val) {
                let n = lane.lanes();
                let db = dst_bytes as i32;
                for k in 0..n {
                    match lane {
                        V128Lane::I8x16 => {
                            // PEXTRB r/m32, xmm, imm8: 66 [REX] 0F 3A 14 /r ib (reg = src xmm, rm = dst gp)
                            e.buf.emit_u8(0x66);
                            e.emit_rex(false, xv.hi(), false, XS1.hi());
                            e.buf.emit_bytes(&[0x0F, 0x3A, 0x14]);
                            e.emit_modrm(0b11, xv.low3(), XS1.low3());
                            e.buf.emit_u8(k as u8);
                            asm!(e, "pextrb {}, {}, {}", XS1.r32(), xv.name(), k);
                        }
                        V128Lane::I16x8 => {
                            // PEXTRW r32, xmm, imm8: 66 [REX] 0F C5 /r ib (reg = dst gp, rm = src xmm)
                            e.buf.emit_u8(0x66);
                            e.emit_rex(false, XS1.hi(), false, xv.hi());
                            e.buf.emit_bytes(&[0x0F, 0xC5]);
                            e.emit_modrm(0b11, XS1.low3(), xv.low3());
                            e.buf.emit_u8(k as u8);
                            asm!(e, "pextrw {}, {}, {}", XS1.r32(), xv.name(), k);
                        }
                        _ => {
                            let is_64 = matches!(lane, V128Lane::I64x2 | V128Lane::F64x2);
                            e.buf.emit_u8(0x66);
                            e.emit_rex(is_64, xv.hi(), false, XS1.hi());
                            e.buf.emit_bytes(&[0x0F, 0x3A, 0x16]); // PEXTRD / PEXTRQ r/m, xmm, imm8
                            e.emit_modrm(0b11, xv.low3(), XS1.low3());
                            e.buf.emit_u8(k as u8);
                            asm!(e, "{} {}, {}, {}", if is_64 { "pextrq" } else { "pextrd" }, XS1.name(is_64), xv.name(), k);
                        }
                    }
                    let m = Mem::base_disp(rp, offset + (k as i32) * db);
                    match db {
                        1 => e.store_u8(m, XS1),
                        2 => e.store_u16(m, XS1),
                        _ => e.store(false, m, XS1),
                    }
                }
            }
        }
        Op::VCast { val, signed } => {
            let val_loc = locs[val.0 as usize];
            if matches!(inst.ty, IrType::V256(_)) {
                let xd = x64_dst_fp(dst_loc, XFS0);
                match (func.val_ty(val), inst.ty, signed) {
                    (IrType::V256(V256Lane::I32x8), IrType::V256(V256Lane::F32x8), true) => {
                        let xa = x64_load_v256(val_loc, XFS0, frame, buf);
                        X64Enc::new(buf).vcvtdq2ps256(xd, xa);
                    }
                    (IrType::V256(V256Lane::I32x8), IrType::V256(V256Lane::F32x8), false) => {
                        let xa1 = x64_load_v256(val_loc, XFS1, frame, buf);
                        {
                            let mut e = X64Enc::new(buf);
                            e.vex256_shift_imm(0x72, 2, XFS1, xa1, 16, "vpsrld");
                            e.vcvtdq2ps256(XFS1, XFS1);
                            e.mov_imm32(XS0, 0x4780_0000u32);
                            e.vmovq_gx(XFS0, XS0);
                            e.vbroadcastss256(XFS0, XFS0);
                            e.vex256_rrr(1, 0, 0x59, XFS1, XFS1, XFS0, "vmulps");
                        }
                        let xa0 = x64_load_v256(val_loc, XFS0, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.vex256_shift_imm(0x72, 6, XFS0, xa0, 16, "vpslld");
                        e.vex256_shift_imm(0x72, 2, XFS0, XFS0, 16, "vpsrld");
                        e.vcvtdq2ps256(XFS0, XFS0);
                        e.vex256_rrr(1, 0, 0x58, xd, XFS0, XFS1, "vaddps");
                    }
                    (IrType::V256(V256Lane::F32x8), IrType::V256(V256Lane::I32x8), true) => {
                        let xa = x64_load_v256(val_loc, XFS0, frame, buf);
                        X64Enc::new(buf).vcvttps2dq256(xd, xa);
                    }
                    (IrType::V256(V256Lane::F32x8), IrType::V256(V256Lane::I32x8), false) => {
                        {
                            let mut e = X64Enc::new(buf);
                            e.mov_imm32(XS0, 0x4F00_0000u32);
                            e.vmovq_gx(XFS0, XS0);
                            e.vbroadcastss256(XFS0, XFS0);
                        }
                        let xa1 = x64_load_v256(val_loc, XFS1, frame, buf);
                        {
                            let mut e = X64Enc::new(buf);
                            e.vcmpps256(XFS0, XFS0, xa1, 2);
                            e.vmovq_gx(XFS1, XS0);
                            e.vbroadcastss256(XFS1, XFS1);
                            e.vex256_rrr(1, 0, 0x54, XFS0, XFS0, XFS1, "vandps");
                        }
                        let xa2 = x64_load_v256(val_loc, XFS1, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.vex256_rrr(1, 0, 0x5C, XFS1, xa2, XFS0, "vsubps");
                        e.vcvttps2dq256(XFS1, XFS1);
                        e.vex256_shift_imm(0x72, 6, XFS0, XFS0, 7, "vpslld");
                        e.vex256_rrr(1, 0, 0x56, xd, XFS1, XFS0, "vorps");
                    }
                    _ => {
                        let xa = x64_load_v256(val_loc, XFS0, frame, buf);
                        if xd != xa {
                            X64Enc::new(buf).vmovaps256(xd, xa);
                        }
                    }
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xd = x64_dst_fp(dst_loc, XFS0);
            match (func.val_ty(val), inst.ty, signed) {
                (IrType::V128(V128Lane::I32x4), IrType::V128(V128Lane::F32x4), true) => {
                    let xa = x64_load_v128(val_loc, XFS0, frame, buf);
                    X64Enc::new(buf).sse_rr(None, &[0x0F, 0x5B], xd, xa, None, "cvtdq2ps");
                }
                (IrType::V128(V128Lane::I32x4), IrType::V128(V128Lane::F32x4), false) => {
                    let xa1 = x64_load_v128(val_loc, XFS1, frame, buf);
                    {
                        let mut e = X64Enc::new(buf);
                        if xa1 != XFS1 {
                            e.movaps(XFS1, xa1);
                        }
                        e.sse_shift_imm(0x72, 2, XFS1, 16, "psrld");
                        e.sse_rr(None, &[0x0F, 0x5B], XFS1, XFS1, None, "cvtdq2ps");
                        e.mov_imm32(XS0, 0x4780_0000u32);
                        e.movq_gx(XFS0, XS0);
                        e.shufps(XFS0, XFS0, 0x00);
                        e.mulps(XFS1, XFS0);
                    }
                    let xa0 = x64_load_v128(val_loc, XFS0, frame, buf);
                    let mut e = X64Enc::new(buf);
                    if xa0 != XFS0 {
                        e.movaps(XFS0, xa0);
                    }
                    e.sse_shift_imm(0x72, 6, XFS0, 16, "pslld");
                    e.sse_shift_imm(0x72, 2, XFS0, 16, "psrld");
                    e.sse_rr(None, &[0x0F, 0x5B], XFS0, XFS0, None, "cvtdq2ps");
                    e.addps(XFS0, XFS1);
                    if xd != XFS0 {
                        e.movaps(xd, XFS0);
                    }
                }
                (IrType::V128(V128Lane::F32x4), IrType::V128(V128Lane::I32x4), true) => {
                    let xa = x64_load_v128(val_loc, XFS0, frame, buf);
                    X64Enc::new(buf).sse_rr(Some(0xF3), &[0x0F, 0x5B], xd, xa, None, "cvttps2dq");
                }
                (IrType::V128(V128Lane::F32x4), IrType::V128(V128Lane::I32x4), false) => {
                    {
                        let mut e = X64Enc::new(buf);
                        e.mov_imm32(XS0, 0x4F00_0000u32);
                        e.movq_gx(XFS0, XS0);
                        e.shufps(XFS0, XFS0, 0x00);
                    }
                    let xa1 = x64_load_v128(val_loc, XFS1, frame, buf);
                    {
                        let mut e = X64Enc::new(buf);
                        e.cmpps(XFS0, xa1, 2);
                        e.movq_gx(XFS1, XS0);
                        e.shufps(XFS1, XFS1, 0x00);
                        e.andps(XFS0, XFS1);
                    }
                    let xa2 = x64_load_v128(val_loc, XFS1, frame, buf);
                    let mut e = X64Enc::new(buf);
                    if xa2 != XFS1 {
                        e.movaps(XFS1, xa2);
                    }
                    e.subps(XFS1, XFS0);
                    e.sse_rr(Some(0xF3), &[0x0F, 0x5B], XFS1, XFS1, None, "cvttps2dq");
                    e.sse_shift_imm(0x72, 6, XFS0, 7, "pslld");
                    e.orps(XFS1, XFS0);
                    if xd != XFS1 {
                        e.movaps(xd, XFS1);
                    }
                }
                (IrType::V128(V128Lane::I64x2), IrType::V128(V128Lane::F64x2), _) => {
                    let xa = x64_load_v128(val_loc, XFS0, frame, buf);
                    let mut e = X64Enc::new(buf);
                    // Convert lane 1 into XFS1 first so `xa` (possibly XFS0) remains intact.
                    for lane_i in [1u8, 0u8] {
                        let dst_x = if lane_i == 1 { XFS1 } else { XFS0 };
                        if lane_i == 1 {
                            e.pextrq(XS0, xa, 1);
                        } else {
                            e.movd_xg(true, XS0, xa);
                        }
                        if signed {
                            e.cvtsi2fp(true, true, dst_x, XS0);
                        } else {
                            let lbl_big = e.buf.new_label();
                            let lbl_done = e.buf.new_label();
                            e.test(true, XS0, XS0);
                            e.jcc(Cond::L, lbl_big);
                            e.cvtsi2fp(true, true, dst_x, XS0);
                            e.jmp(lbl_done);
                            e.buf.bind_label(lbl_big);
                            e.mov(true, XS1, XS0);
                            e.shr_imm(true, XS1, 1);
                            e.and_imm(true, XS0, 1);
                            e.or(true, XS1, XS0);
                            e.cvtsi2fp(true, true, dst_x, XS1);
                            e.addfp(true, dst_x, dst_x);
                            e.buf.bind_label(lbl_done);
                        }
                    }
                    e.sse_rr(Some(0x66), &[0x0F, 0x6C], XFS0, XFS1, None, "punpcklqdq");
                    if xd != XFS0 {
                        e.movaps(xd, XFS0);
                    }
                }
                (IrType::V128(V128Lane::F64x2), IrType::V128(V128Lane::I64x2), true) => {
                    let xa = x64_load_v128(val_loc, XFS0, frame, buf);
                    let mut e = X64Enc::new(buf);
                    e.cvttfp2si(true, true, XS0, xa);
                    e.movhlps(XFS1, xa);
                    e.cvttfp2si(true, true, XS1, XFS1);
                    e.movq_gx(xd, XS0);
                    e.pinsrq(xd, XS1, 1);
                }
                (IrType::V128(V128Lane::F64x2), IrType::V128(V128Lane::I64x2), false) => {
                    let xa = x64_load_v128(val_loc, XFS0, frame, buf);
                    let mut e = X64Enc::new(buf);
                    if xa != XFS0 {
                        e.movaps(XFS0, xa);
                    }
                    e.mov_imm64(XS1, 0x43E0_0000_0000_0000u64);
                    e.movq_gx(XFS1, XS1);
                    for lane_i in 0..2 {
                        if lane_i == 1 {
                            e.movhlps(XFS0, XFS0);
                        }
                        let lbl_big = e.buf.new_label();
                        let lbl_done = e.buf.new_label();
                        e.ucomisd(XFS0, XFS1);
                        e.jcc(Cond::Ae, lbl_big);
                        e.cvttfp2si(true, true, XS0, XFS0);
                        e.jmp(lbl_done);
                        e.buf.bind_label(lbl_big);
                        e.subfp(true, XFS0, XFS1);
                        e.cvttfp2si(true, true, XS0, XFS0);
                        e.mov_imm64(XS1, 0x8000_0000_0000_0000u64);
                        e.or(true, XS0, XS1);
                        e.buf.bind_label(lbl_done);
                        if lane_i == 0 {
                            e.push(XS0);
                        }
                    }
                    e.pop(XS1);
                    e.movq_gx(xd, XS1);
                    e.pinsrq(xd, XS0, 1);
                }
                _ => {
                    let xa = x64_load_v128(val_loc, XFS0, frame, buf);
                    if xd != xa {
                        X64Enc::new(buf).movaps(xd, xa);
                    }
                }
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VCmp(cc, a, b) => {
            let is_unsigned_ord = matches!(
                cc,
                ICmpCond::Ult | ICmpCond::Ule | ICmpCond::Ugt | ICmpCond::Uge
            );
            if let IrType::V256(lane) = func.val_ty(a) {
                let xd = x64_dst_fp(dst_loc, XFS0);
                if lane == V256Lane::I64x4 && is_unsigned_ord {
                    let (a_loc, b_loc) = (locs[a.0 as usize], locs[b.0 as usize]);
                    let (lhs_loc, rhs_loc, invert) = match cc {
                        ICmpCond::Ugt => (a_loc, b_loc, false),
                        ICmpCond::Ule => (a_loc, b_loc, true),
                        ICmpCond::Ult => (b_loc, a_loc, false),
                        ICmpCond::Uge => (b_loc, a_loc, true),
                        _ => unreachable!(),
                    };
                    {
                        let mut e = X64Enc::new(buf);
                        e.vex256_rrr(1, 1, 0x76, XFS0, XFS0, XFS0, "vpcmpeqd");
                        e.vex256_shift_imm(0x73, 6, XFS0, XFS0, 63, "vpsllq");
                    }
                    let xrhs = x64_load_v256(rhs_loc, XFS1, frame, buf);
                    let mut e = X64Enc::new(buf);
                    e.vex256_rrr(1, 1, 0xEF, XFS1, xrhs, XFS0, "vpxor");
                    match lhs_loc {
                        Loc::Reg(r) => e.vex256_rrr(1, 1, 0xEF, XFS0, Xmm(r.0), XFS0, "vpxor"),
                        Loc::Spill(slot) => e.vpxor256_mem(
                            XFS0,
                            XFS0,
                            Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                        ),
                        Loc::Remat(_) | Loc::None => {}
                    }
                    e.vex256_rrr(2, 1, 0x37, xd, XFS0, XFS1, "vpcmpgtq");
                    if invert {
                        let inv = if xd != XFS1 { XFS1 } else { XFS0 };
                        e.vex256_rrr(1, 1, 0x76, inv, inv, inv, "vpcmpeqd");
                        e.vex256_rrr(1, 1, 0xEF, xd, xd, inv, "vpxor");
                    }
                    x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                    return;
                }
                let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                let mut e = X64Enc::new(buf);
                if matches!(lane, V256Lane::F32x8 | V256Lane::F64x4) {
                    let imm = match cc {
                        ICmpCond::Eq => 0,
                        ICmpCond::Slt | ICmpCond::Ult => 1,
                        ICmpCond::Sle | ICmpCond::Ule => 2,
                        ICmpCond::Ne => 4,
                        ICmpCond::Sge | ICmpCond::Uge => 13,
                        ICmpCond::Sgt | ICmpCond::Ugt => 14,
                    };
                    if lane == V256Lane::F32x8 {
                        e.vcmpps256(xd, xa, xb, imm);
                    } else {
                        e.emit_vex3(1, 1, true, false, xd.hi(), false, xb.hi(), xa.0);
                        e.buf.emit_u8(0xC2);
                        e.emit_modrm(0b11, xd.low3(), xb.low3());
                        e.buf.emit_u8(imm);
                        asm!(
                            e,
                            "vcmppd {}, {}, {}, {}",
                            xd.ymm_name(),
                            xa.ymm_name(),
                            xb.ymm_name(),
                            imm
                        );
                    }
                } else if is_unsigned_ord
                    && matches!(
                        lane,
                        V256Lane::I8x32 | V256Lane::I16x16 | V256Lane::I32x8
                    )
                {
                    let use_max = matches!(cc, ICmpCond::Ult | ICmpCond::Uge);
                    let invert = matches!(cc, ICmpCond::Ult | ICmpCond::Ugt);
                    let (mm_map, mm_op, mm_mn, eq_op, eq_mn) = match (lane, use_max) {
                        (V256Lane::I8x32, false) => (1u8, 0xDAu8, "vpminub", 0x74u8, "vpcmpeqb"),
                        (V256Lane::I8x32, true) => (1u8, 0xDEu8, "vpmaxub", 0x74u8, "vpcmpeqb"),
                        (V256Lane::I16x16, false) => (2u8, 0x3Au8, "vpminuw", 0x75u8, "vpcmpeqw"),
                        (V256Lane::I16x16, true) => (2u8, 0x3Eu8, "vpmaxuw", 0x75u8, "vpcmpeqw"),
                        (_, false) => (2u8, 0x3Bu8, "vpminud", 0x76u8, "vpcmpeqd"),
                        (_, true) => (2u8, 0x3Fu8, "vpmaxud", 0x76u8, "vpcmpeqd"),
                    };
                    let tmp = if xd != xa { xd } else { XFS1 };
                    e.vex256_rrr(mm_map, 1, mm_op, tmp, xa, xb, mm_mn);
                    e.vex256_rrr(1, 1, eq_op, xd, tmp, xa, eq_mn);
                    if invert {
                        let inv = if xd != XFS1 { XFS1 } else { XFS0 };
                        e.vex256_rrr(1, 1, 0x76, inv, inv, inv, "vpcmpeqd");
                        e.vex256_rrr(1, 1, 0xEF, xd, xd, inv, "vpxor");
                    }
                } else {
                    let (lhs, rhs, use_eq, invert) = match cc {
                        ICmpCond::Eq => (xa, xb, true, false),
                        ICmpCond::Ne => (xa, xb, true, true),
                        ICmpCond::Sgt | ICmpCond::Ugt => (xa, xb, false, false),
                        ICmpCond::Sle | ICmpCond::Ule => (xa, xb, false, true),
                        ICmpCond::Slt | ICmpCond::Ult => (xb, xa, false, false),
                        ICmpCond::Sge | ICmpCond::Uge => (xb, xa, false, true),
                    };
                    let (eq_map, eq_op, eq_mn, gt_map, gt_op, gt_mn) = match lane {
                        V256Lane::I8x32 => (1u8, 0x74u8, "vpcmpeqb", 1u8, 0x64u8, "vpcmpgtb"),
                        V256Lane::I16x16 => (1u8, 0x75u8, "vpcmpeqw", 1u8, 0x65u8, "vpcmpgtw"),
                        V256Lane::I64x4 => (2u8, 0x29u8, "vpcmpeqq", 2u8, 0x37u8, "vpcmpgtq"),
                        _ => (1u8, 0x76u8, "vpcmpeqd", 1u8, 0x66u8, "vpcmpgtd"),
                    };
                    if use_eq {
                        e.vex256_rrr(eq_map, 1, eq_op, xd, lhs, rhs, eq_mn);
                    } else {
                        e.vex256_rrr(gt_map, 1, gt_op, xd, lhs, rhs, gt_mn);
                    }
                    if invert {
                        let inv = if xd != XFS1 { XFS1 } else { XFS0 };
                        e.vex256_rrr(1, 1, 0x76, inv, inv, inv, "vpcmpeqd");
                        e.vex256_rrr(1, 1, 0xEF, xd, xd, inv, "vpxor");
                    }
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xd = x64_dst_fp(dst_loc, XFS0);
            if func.val_ty(a) == IrType::V128(V128Lane::I64x2) && is_unsigned_ord {
                let (a_loc, b_loc) = (locs[a.0 as usize], locs[b.0 as usize]);
                let (lhs_loc, rhs_loc, invert) = match cc {
                    ICmpCond::Ugt => (a_loc, b_loc, false),
                    ICmpCond::Ule => (a_loc, b_loc, true),
                    ICmpCond::Ult => (b_loc, a_loc, false),
                    ICmpCond::Uge => (b_loc, a_loc, true),
                    _ => unreachable!(),
                };
                let xlhs = x64_load_v128(lhs_loc, XFS0, frame, buf);
                let mut e = X64Enc::new(buf);
                if xlhs != XFS0 {
                    e.movaps(XFS0, xlhs);
                }
                e.pcmpeqd(XFS1, XFS1);
                e.sse_shift_imm(0x73, 6, XFS1, 63, "psllq");
                e.sse_rr(Some(0x66), &[0x0F, 0xEF], XFS0, XFS1, None, "pxor");
                match rhs_loc {
                    Loc::Reg(r) => e.sse_rr(Some(0x66), &[0x0F, 0xEF], XFS1, Xmm(r.0), None, "pxor"),
                    Loc::Remat(_) | Loc::None => {}
                    Loc::Spill(slot) => {
                        let off = x64_spill_off(frame, slot);
                        e.mov_imm64(XS1, 0x8000_0000_0000_0000u64);
                        e.load(true, XS0, Mem::base_disp(Gpr::RSP, off));
                        e.xor(true, XS0, XS1);
                        e.movq_gx(XFS1, XS0);
                        e.load(true, XS0, Mem::base_disp(Gpr::RSP, off + 8));
                        e.xor(true, XS0, XS1);
                        e.pinsrq(XFS1, XS0, 1);
                    }
                }
                e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x37], XFS0, XFS1, None, "pcmpgtq");
                if invert {
                    e.pcmpeqd(XFS1, XFS1);
                    e.xorps(XFS0, XFS1);
                }
                if xd != XFS0 {
                    e.movaps(xd, XFS0);
                }
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(locs[a.0 as usize], XFS0, frame, buf);
            let xb = x64_load_v128(locs[b.0 as usize], XFS1, frame, buf);
            let mut e = X64Enc::new(buf);
            match func.val_ty(a) {
                IrType::V128(V128Lane::F32x4) | IrType::V128(V128Lane::F64x2) => {
                    let is_f64 = matches!(func.val_ty(a), IrType::V128(V128Lane::F64x2));
                    let (lhs, rhs, imm) = match cc {
                        ICmpCond::Eq => (xa, xb, 0u8),
                        ICmpCond::Slt | ICmpCond::Ult => (xa, xb, 1),
                        ICmpCond::Sle | ICmpCond::Ule => (xa, xb, 2),
                        ICmpCond::Ne => (xa, xb, 4),
                        ICmpCond::Sge | ICmpCond::Uge => (xb, xa, 2),
                        ICmpCond::Sgt | ICmpCond::Ugt => (xb, xa, 1),
                    };
                    let work = if xd == rhs && xd != lhs {
                        if rhs != XFS0 { XFS0 } else { XFS1 }
                    } else {
                        xd
                    };
                    if work != lhs {
                        e.movaps(work, lhs);
                    }
                    e.sse_rr(
                        if is_f64 { Some(0x66) } else { None },
                        &[0x0F, 0xC2],
                        work,
                        rhs,
                        Some(imm),
                        if is_f64 { "cmppd" } else { "cmpps" },
                    );
                    if work != xd {
                        e.movaps(xd, work);
                    }
                }
                IrType::V128(lane @ (V128Lane::I8x16 | V128Lane::I16x8 | V128Lane::I32x4))
                    if is_unsigned_ord =>
                {
                    let use_max = matches!(cc, ICmpCond::Ult | ICmpCond::Uge);
                    let invert = matches!(cc, ICmpCond::Ult | ICmpCond::Ugt);
                    let (mm_op, mm_mn, eq_op, eq_mn): (&[u8], &str, &[u8], &str) =
                        match (lane, use_max) {
                            (V128Lane::I8x16, false) => (&[0x0F, 0xDA], "pminub", &[0x0F, 0x74], "pcmpeqb"),
                            (V128Lane::I8x16, true) => (&[0x0F, 0xDE], "pmaxub", &[0x0F, 0x74], "pcmpeqb"),
                            (V128Lane::I16x8, false) => (&[0x0F, 0x38, 0x3A], "pminuw", &[0x0F, 0x75], "pcmpeqw"),
                            (V128Lane::I16x8, true) => (&[0x0F, 0x38, 0x3E], "pmaxuw", &[0x0F, 0x75], "pcmpeqw"),
                            (_, false) => (&[0x0F, 0x38, 0x3B], "pminud", &[0x0F, 0x76], "pcmpeqd"),
                            (_, true) => (&[0x0F, 0x38, 0x3F], "pmaxud", &[0x0F, 0x76], "pcmpeqd"),
                        };
                    let tmp = if xd != xa { xd } else { XFS1 };
                    if tmp != xb {
                        e.movaps(tmp, xb);
                    }
                    e.sse_rr(Some(0x66), mm_op, tmp, xa, None, mm_mn);
                    e.sse_rr(Some(0x66), eq_op, tmp, xa, None, eq_mn);
                    if invert {
                        let inv = if tmp != XFS1 { XFS1 } else { XFS0 };
                        e.pcmpeqd(inv, inv);
                        e.xorps(tmp, inv);
                    }
                    if tmp != xd {
                        e.movaps(xd, tmp);
                    }
                }
                ty => {
                    let (lhs, rhs, use_eq, invert) = match cc {
                        ICmpCond::Eq => (xa, xb, true, false),
                        ICmpCond::Ne => (xa, xb, true, true),
                        ICmpCond::Sgt | ICmpCond::Ugt => (xa, xb, false, false),
                        ICmpCond::Sle | ICmpCond::Ule => (xa, xb, false, true),
                        ICmpCond::Slt | ICmpCond::Ult => (xb, xa, false, false),
                        ICmpCond::Sge | ICmpCond::Uge => (xb, xa, false, true),
                    };
                    let work = if xd == rhs && xd != lhs {
                        if rhs != XFS0 { XFS0 } else { XFS1 }
                    } else {
                        xd
                    };
                    if work != lhs {
                        e.movaps(work, lhs);
                    }
                    let (op_bytes, mn): (&[u8], &str) = match (ty, use_eq) {
                        (IrType::V128(V128Lane::I8x16), true) => (&[0x0F, 0x74], "pcmpeqb"),
                        (IrType::V128(V128Lane::I16x8), true) => (&[0x0F, 0x75], "pcmpeqw"),
                        (IrType::V128(V128Lane::I64x2), true) => (&[0x0F, 0x38, 0x29], "pcmpeqq"),
                        (_, true) => (&[0x0F, 0x76], "pcmpeqd"),
                        (IrType::V128(V128Lane::I8x16), false) => (&[0x0F, 0x64], "pcmpgtb"),
                        (IrType::V128(V128Lane::I16x8), false) => (&[0x0F, 0x65], "pcmpgtw"),
                        (IrType::V128(V128Lane::I64x2), false) => (&[0x0F, 0x38, 0x37], "pcmpgtq"),
                        (_, false) => (&[0x0F, 0x66], "pcmpgtd"),
                    };
                    e.sse_rr(Some(0x66), op_bytes, work, rhs, None, mn);
                    if invert {
                        let inv = if work != XFS1 { XFS1 } else { XFS0 };
                        e.pcmpeqd(inv, inv);
                        e.xorps(work, inv);
                    }
                    if work != xd {
                        e.movaps(xd, work);
                    }
                }
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VSelect { mask, a, b } => {
            if let IrType::V256(lane) = inst.ty {
                let xd = x64_dst_fp(dst_loc, XFS0);
                if matches!(lane, V256Lane::F32x8 | V256Lane::I32x8)
                    && matches!(locs[a.0 as usize], Loc::Reg(_))
                    && matches!(locs[b.0 as usize], Loc::Reg(_))
                    && matches!(locs[mask.0 as usize], Loc::Reg(_))
                {
                    let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                    let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                    let xm = x64_load_v256(locs[mask.0 as usize], XFS0, frame, buf);
                    X64Enc::new(buf).vblendvps256(xd, xb, xa, xm);
                } else {
                    let xa = x64_load_v256(locs[a.0 as usize], XFS0, frame, buf);
                    let xb = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                    X64Enc::new(buf).vex256_rrr(1, 1, 0xEF, XFS0, xa, xb, "vpxor");
                    let xm = x64_load_v256(locs[mask.0 as usize], XFS1, frame, buf);
                    X64Enc::new(buf).vex256_rrr(1, 1, 0xDB, XFS0, XFS0, xm, "vpand");
                    let xb2 = x64_load_v256(locs[b.0 as usize], XFS1, frame, buf);
                    X64Enc::new(buf).vex256_rrr(1, 1, 0xEF, xd, XFS0, xb2, "vpxor");
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            // dst = ((a ^ b) & mask) ^ b  (safe for all reg/spill/aliasing combinations)
            let xa = x64_load_v128(locs[a.0 as usize], XFS0, frame, buf);
            let xb = x64_load_v128(locs[b.0 as usize], XFS1, frame, buf);
            {
                let mut e = X64Enc::new(buf);
                if xa != XFS0 {
                    e.movaps(XFS0, xa);
                }
                e.xorps(XFS0, xb);
            }
            let xm = x64_load_v128(locs[mask.0 as usize], XFS1, frame, buf);
            X64Enc::new(buf).andps(XFS0, xm);
            let xb2 = x64_load_v128(locs[b.0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.xorps(XFS0, xb2);
            if xd != XFS0 {
                e.movaps(xd, XFS0);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VReduce { op, val, unsigned } => {
            let xa = x64_load_v128(locs[val.0 as usize], XFS0, frame, buf);
            let mut e = X64Enc::new(buf);
            e.movaps(XFS0, xa);
            match func.val_ty(val) {
                IrType::V128(V128Lane::F32x4) => {
                    e.movhlps(XFS1, XFS0);
                    match op {
                        VReduceOp::Sum => e.addps(XFS0, XFS1),
                        VReduceOp::Prod => e.mulps(XFS0, XFS1),
                        VReduceOp::Min => e.sse_rr(None, &[0x0F, 0x5D], XFS0, XFS1, None, "minps"),
                        VReduceOp::Max => e.sse_rr(None, &[0x0F, 0x5F], XFS0, XFS1, None, "maxps"),
                        _ => {}
                    }
                    e.movaps(XFS1, XFS0);
                    e.shufps(XFS1, XFS1, 0x55);
                    match op {
                        VReduceOp::Sum => e.addfp(false, XFS0, XFS1),
                        VReduceOp::Prod => e.mulfp(false, XFS0, XFS1),
                        VReduceOp::Min => e.sse_rr(None, &[0x0F, 0x5D], XFS0, XFS1, None, "minps"),
                        VReduceOp::Max => e.sse_rr(None, &[0x0F, 0x5F], XFS0, XFS1, None, "maxps"),
                        _ => {}
                    }
                    let xd = x64_dst_fp(dst_loc, XFS0);
                    if xd != XFS0 {
                        e.movfp(false, xd, XFS0);
                    }
                    x64_store_if_spilled_fp(dst_loc, xd, false, frame, buf);
                }
                IrType::V128(V128Lane::F64x2) => {
                    e.movhlps(XFS1, XFS0);
                    match op {
                        VReduceOp::Sum => e.sse_rr(Some(0x66), &[0x0F, 0x58], XFS0, XFS1, None, "addpd"),
                        VReduceOp::Prod => e.sse_rr(Some(0x66), &[0x0F, 0x59], XFS0, XFS1, None, "mulpd"),
                        VReduceOp::Min => e.sse_rr(Some(0x66), &[0x0F, 0x5D], XFS0, XFS1, None, "minpd"),
                        VReduceOp::Max => e.sse_rr(Some(0x66), &[0x0F, 0x5F], XFS0, XFS1, None, "maxpd"),
                        _ => {}
                    }
                    let xd = x64_dst_fp(dst_loc, XFS0);
                    if xd != XFS0 {
                        e.movfp(true, xd, XFS0);
                    }
                    x64_store_if_spilled_fp(dst_loc, xd, true, frame, buf);
                }
                IrType::V128(V128Lane::I64x2) => {
                    e.movhlps(XFS1, XFS0);
                    match op {
                        VReduceOp::Sum => e.sse_rr(Some(0x66), &[0x0F, 0xD4], XFS0, XFS1, None, "paddq"),
                        VReduceOp::BitOr => e.orps(XFS0, XFS1),
                        VReduceOp::BitAnd => e.andps(XFS0, XFS1),
                        _ => {
                            let rd = x64_dst_gp(dst_loc, XS0);
                            e.movd_xg(true, rd, XFS0);
                            e.movd_xg(true, XS1, XFS1);
                            match op {
                                VReduceOp::Prod => e.imul(true, rd, XS1),
                                VReduceOp::Min => {
                                    e.cmp(true, XS1, rd);
                                    let cc = if unsigned { Cond::B } else { Cond::L };
                                    e.cmovcc(true, cc, rd, XS1);
                                }
                                VReduceOp::Max => {
                                    e.cmp(true, XS1, rd);
                                    let cc = if unsigned { Cond::A } else { Cond::G };
                                    e.cmovcc(true, cc, rd, XS1);
                                }
                                _ => {}
                            }
                            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                            return;
                        }
                    }
                    let rd = x64_dst_gp(dst_loc, XS0);
                    e.movd_xg(true, rd, XFS0);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                IrType::V128(V128Lane::I16x8) => {
                    for shift in [8u8, 4, 2] {
                        e.movaps(XFS1, XFS0);
                        e.sse_shift_imm(0x73, 3, XFS1, shift, "psrldq");
                        match op {
                            VReduceOp::Sum => e.sse_rr(Some(0x66), &[0x0F, 0xFD], XFS0, XFS1, None, "paddw"),
                            VReduceOp::Prod => e.sse_rr(Some(0x66), &[0x0F, 0xD5], XFS0, XFS1, None, "pmullw"),
                            VReduceOp::Min => {
                                if unsigned {
                                    e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x3A], XFS0, XFS1, None, "pminuw");
                                } else {
                                    e.sse_rr(Some(0x66), &[0x0F, 0xEA], XFS0, XFS1, None, "pminsw");
                                }
                            }
                            VReduceOp::Max => {
                                if unsigned {
                                    e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x3E], XFS0, XFS1, None, "pmaxuw");
                                } else {
                                    e.sse_rr(Some(0x66), &[0x0F, 0xEE], XFS0, XFS1, None, "pmaxsw");
                                }
                            }
                            VReduceOp::BitOr => e.orps(XFS0, XFS1),
                            VReduceOp::BitAnd => e.andps(XFS0, XFS1),
                        }
                    }
                    let rd = x64_dst_gp(dst_loc, XS0);
                    e.movd_xg(false, rd, XFS0);
                    e.movzx_r16(rd, rd);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                IrType::V128(V128Lane::I8x16) => {
                    if matches!(op, VReduceOp::Prod) {
                        e.movaps(XFS1, XFS0);
                        e.sse_shift_imm(0x73, 3, XFS1, 8, "psrldq");
                        e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x30], XFS0, XFS0, None, "pmovzxbw");
                        e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x30], XFS1, XFS1, None, "pmovzxbw");
                        e.sse_rr(Some(0x66), &[0x0F, 0xD5], XFS0, XFS1, None, "pmullw");
                        for shift in [8u8, 4, 2] {
                            e.movaps(XFS1, XFS0);
                            e.sse_shift_imm(0x73, 3, XFS1, shift, "psrldq");
                            e.sse_rr(Some(0x66), &[0x0F, 0xD5], XFS0, XFS1, None, "pmullw");
                        }
                    } else {
                        for shift in [8u8, 4, 2, 1] {
                            e.movaps(XFS1, XFS0);
                            e.sse_shift_imm(0x73, 3, XFS1, shift, "psrldq");
                            match op {
                                VReduceOp::Sum => e.sse_rr(Some(0x66), &[0x0F, 0xFC], XFS0, XFS1, None, "paddb"),
                                VReduceOp::Min => {
                                    if unsigned {
                                        e.sse_rr(Some(0x66), &[0x0F, 0xDA], XFS0, XFS1, None, "pminub");
                                    } else {
                                        e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x38], XFS0, XFS1, None, "pminsb");
                                    }
                                }
                                VReduceOp::Max => {
                                    if unsigned {
                                        e.sse_rr(Some(0x66), &[0x0F, 0xDE], XFS0, XFS1, None, "pmaxub");
                                    } else {
                                        e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x3C], XFS0, XFS1, None, "pmaxsb");
                                    }
                                }
                                VReduceOp::BitOr => e.orps(XFS0, XFS1),
                                VReduceOp::BitAnd => e.andps(XFS0, XFS1),
                                VReduceOp::Prod => unreachable!(),
                            }
                        }
                    }
                    let rd = x64_dst_gp(dst_loc, XS0);
                    e.movd_xg(false, rd, XFS0);
                    e.movzx_r8(rd, rd);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                _ => {
                    for step in 0..2 {
                        if step == 0 {
                            e.movhlps(XFS1, XFS0);
                        } else {
                            e.movaps(XFS1, XFS0);
                            e.shufps(XFS1, XFS1, 0x55);
                        }
                        match op {
                            VReduceOp::Sum => e.paddd(XFS0, XFS1),
                            VReduceOp::Prod => e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x40], XFS0, XFS1, None, "pmulld"),
                            VReduceOp::Min => {
                                let (mn, opc) = if unsigned { ("pminud", 0x3Bu8) } else { ("pminsd", 0x39) };
                                e.sse_rr(Some(0x66), &[0x0F, 0x38, opc], XFS0, XFS1, None, mn);
                            }
                            VReduceOp::Max => {
                                let (mn, opc) = if unsigned { ("pmaxud", 0x3Fu8) } else { ("pmaxsd", 0x3D) };
                                e.sse_rr(Some(0x66), &[0x0F, 0x38, opc], XFS0, XFS1, None, mn);
                            }
                            VReduceOp::BitOr => e.orps(XFS0, XFS1),
                            VReduceOp::BitAnd => e.andps(XFS0, XFS1),
                        }
                    }
                    let rd = x64_dst_gp(dst_loc, XS0);
                    e.movd_xg(false, rd, XFS0);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
            }
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments, non_snake_case)]
fn emit_x64_asm_op(
    func: &IrFunc,
    target: &TargetDesc,
    op: crate::asm_verify::AsmIntrinsic,
    args: &[ValueId],
    imm: u8,
    dst_loc: Loc,
    locs: &[Loc],
    frame: &FramePlan,
    XFS0: Xmm,
    XFS1: Xmm,
    buf: &mut CodeBuf,
) {
    use crate::asm_verify::AsmIntrinsic as I;
    let sse_op_bytes = |map: u8, opcode: u8, out: &mut [u8; 3]| -> usize {
        match map {
            1 => {
                out[0] = 0x0F;
                out[1] = opcode;
                2
            }
            2 => {
                out[0] = 0x0F;
                out[1] = 0x38;
                out[2] = opcode;
                3
            }
            _ => {
                out[0] = 0x0F;
                out[1] = 0x3A;
                out[2] = opcode;
                3
            }
        }
    };
    match x64_enc(op) {
        X64EncKind::SseRr { prefix, map, op: opc, has_imm, mn } => {
            let xa = x64_load_v128(locs[args[0].0 as usize], XFS0, frame, buf);
            let xb = x64_load_v128(locs[args[1].0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let work = if xd == xb && xd != xa { XFS0 } else { xd };
            let mut e = X64Enc::new(buf);
            if work != xa {
                e.movaps(work, xa);
            }
            let mut ob = [0u8; 3];
            let len = sse_op_bytes(map, opc, &mut ob);
            let pref = if prefix == 0 { None } else { Some(prefix) };
            e.sse_rr(pref, &ob[..len], work, xb, if has_imm { Some(imm) } else { None }, mn);
            if work != xd {
                e.movaps(xd, work);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        X64EncKind::SseUnary { prefix, map, op: opc, has_imm, mn } => {
            let xa = x64_load_v128(locs[args[0].0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut ob = [0u8; 3];
            let len = sse_op_bytes(map, opc, &mut ob);
            let pref = if prefix == 0 { None } else { Some(prefix) };
            X64Enc::new(buf).sse_rr(pref, &ob[..len], xd, xa, if has_imm { Some(imm) } else { None }, mn);
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        X64EncKind::SseByteShift { ext, mn } => {
            let xa = x64_load_v128(locs[args[0].0 as usize], XFS0, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            if xd != xa {
                e.movaps(xd, xa);
            }
            e.sse_shift_imm(0x73, ext, xd, imm, mn);
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        X64EncKind::SseBlendV { op: opc, mn } => {
            let xa = x64_load_v128(locs[args[0].0 as usize], XFS0, frame, buf);
            if xa != XFS0 {
                X64Enc::new(buf).movaps(XFS0, xa);
            }
            let xm = x64_load_v128(locs[args[2].0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            if xm == Xmm::XMM0 {
                let xb = x64_load_v128(locs[args[1].0 as usize], XFS1, frame, buf);
                let mut e = X64Enc::new(buf);
                e.sse_rr(Some(0x66), &[0x0F, 0x38, opc], XFS0, xb, None, mn);
                if xd != XFS0 {
                    e.movaps(xd, XFS0);
                }
            } else {
                let b_loc = locs[args[1].0 as usize];
                let mut e = X64Enc::new(buf);
                e.sub_imm(true, Gpr::RSP, 16);
                e.movups_store(Mem::base_disp(Gpr::RSP, 0), Xmm::XMM0);
                e.movaps(Xmm::XMM0, xm);
                let xb = match b_loc {
                    Loc::Reg(r) if r.0 == 0 => {
                        e.movups_load(XFS1, Mem::base_disp(Gpr::RSP, 0));
                        XFS1
                    }
                    Loc::Reg(r) => Xmm(r.0),
                    Loc::Spill(slot) => {
                        e.movups_load(XFS1, Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot) + 16));
                        XFS1
                    }
                    Loc::Remat(_) => x64_load_v128(b_loc, XFS1, frame, e.buf),
                    Loc::None => XFS1,
                };
                e.sse_rr(Some(0x66), &[0x0F, 0x38, opc], XFS0, xb, None, mn);
                e.movups_load(Xmm::XMM0, Mem::base_disp(Gpr::RSP, 0));
                e.add_imm(true, Gpr::RSP, 16);
                if xd != XFS0 {
                    e.movaps(xd, XFS0);
                }
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        X64EncKind::VexRrr { map, pp, w, op: opc, has_imm, mn } => {
            let xa = x64_load_v256(locs[args[0].0 as usize], XFS0, frame, buf);
            let xb = x64_load_v256(locs[args[1].0 as usize], XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.emit_vex3(map, pp, true, w, xd.hi(), false, xb.hi(), xa.0);
            e.buf.emit_u8(opc);
            e.emit_modrm(0b11, xd.low3(), xb.low3());
            if has_imm {
                e.buf.emit_u8(imm);
                asm!(e, "{mn} {}, {}, {}, 0x{:x}", xd.ymm_name(), xa.ymm_name(), xb.ymm_name(), imm);
            } else {
                asm!(e, "{mn} {}, {}, {}", xd.ymm_name(), xa.ymm_name(), xb.ymm_name());
            }
            x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
        }
        X64EncKind::VexUnary { map, pp, w, op: opc, has_imm, src_v128, dst_v128, mn } => {
            let xa = if src_v128 {
                x64_load_v128(locs[args[0].0 as usize], XFS1, frame, buf)
            } else {
                x64_load_v256(locs[args[0].0 as usize], XFS1, frame, buf)
            };
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.emit_vex3(map, pp, true, w, xd.hi(), false, xa.hi(), 0);
            e.buf.emit_u8(opc);
            e.emit_modrm(0b11, xd.low3(), xa.low3());
            if has_imm {
                e.buf.emit_u8(imm);
                asm!(
                    e,
                    "{mn} {}, {}, 0x{:x}",
                    if dst_v128 { xd.name() } else { xd.ymm_name() },
                    if src_v128 { xa.name() } else { xa.ymm_name() },
                    imm
                );
            } else {
                asm!(
                    e,
                    "{mn} {}, {}",
                    if dst_v128 { xd.name() } else { xd.ymm_name() },
                    if src_v128 { xa.name() } else { xa.ymm_name() }
                );
            }
            if dst_v128 {
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
            } else {
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
            }
        }
        X64EncKind::VexFma231 { w, op: opc, mn } => {
            let loc0 = locs[args[0].0 as usize];
            let loc1 = locs[args[1].0 as usize];
            let loc2 = locs[args[2].0 as usize];
            let xd = x64_dst_fp(dst_loc, XFS0);
            let xacc = x64_load_v256(loc0, XFS0, frame, buf);
            // If both a and b are spilled/remat, save ymm0 temporarily so all 3 live in registers.
            let need_third = !matches!(loc1, Loc::Reg(_)) && !matches!(loc2, Loc::Reg(_));
            if need_third {
                let mut e = X64Enc::new(buf);
                if xacc != XFS0 {
                    e.vmovaps256(XFS0, xacc);
                }
                e.sub_imm(true, Gpr::RSP, 32);
                e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 0), Xmm::XMM0);
                let xa = match loc1 {
                    Loc::Spill(slot) => {
                        e.vmovdqu256_load(Xmm::XMM0, Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot) + 32));
                        Xmm::XMM0
                    }
                    _ => x64_load_v256(loc1, Xmm::XMM0, frame, e.buf),
                };
                let xb = match loc2 {
                    Loc::Spill(slot) => {
                        e.vmovdqu256_load(XFS1, Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot) + 32));
                        XFS1
                    }
                    _ => x64_load_v256(loc2, XFS1, frame, e.buf),
                };
                e.emit_vex3(2, 1, true, w, XFS0.hi(), false, xb.hi(), xa.0);
                e.buf.emit_u8(opc);
                e.emit_modrm(0b11, XFS0.low3(), xb.low3());
                asm!(e, "{mn} {}, {}, {}", XFS0.ymm_name(), xa.ymm_name(), xb.ymm_name());
                e.vmovdqu256_load(Xmm::XMM0, Mem::base_disp(Gpr::RSP, 0));
                e.add_imm(true, Gpr::RSP, 32);
                if xd != XFS0 {
                    e.vmovaps256(xd, XFS0);
                }
            } else {
                let xa = x64_load_v256(loc1, XFS1, frame, buf);
                let xb = x64_load_v256(loc2, XFS1, frame, buf);
                let work = if xd == xa || xd == xb { XFS0 } else { xd };
                let mut e = X64Enc::new(buf);
                if work != xacc {
                    e.vmovaps256(work, xacc);
                }
                e.emit_vex3(2, 1, true, w, work.hi(), false, xb.hi(), xa.0);
                e.buf.emit_u8(opc);
                e.emit_modrm(0b11, work.low3(), xb.low3());
                asm!(e, "{mn} {}, {}, {}", work.ymm_name(), xa.ymm_name(), xb.ymm_name());
                if work != xd {
                    e.vmovaps256(xd, work);
                }
            }
            x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
        }
        X64EncKind::VexBlendV { op: opc, mn } => {
            let loc0 = locs[args[0].0 as usize];
            let loc1 = locs[args[1].0 as usize];
            let loc2 = locs[args[2].0 as usize];
            let xd = x64_dst_fp(dst_loc, XFS0);
            let spills = (!matches!(loc0, Loc::Reg(_)) as u8)
                + (!matches!(loc1, Loc::Reg(_)) as u8)
                + (!matches!(loc2, Loc::Reg(_)) as u8);
            if spills == 3 {
                let mut e = X64Enc::new(buf);
                e.sub_imm(true, Gpr::RSP, 32);
                e.vmovdqu256_store(Mem::base_disp(Gpr::RSP, 0), Xmm::XMM0);
                let load_adj = |loc: Loc, dst: Xmm, e: &mut X64Enc| match loc {
                    Loc::Spill(slot) => {
                        e.vmovdqu256_load(dst, Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot) + 32));
                        dst
                    }
                    _ => x64_load_v256(loc, dst, frame, e.buf),
                };
                let xa = load_adj(loc0, XFS0, &mut e);
                let xb = load_adj(loc1, XFS1, &mut e);
                let xm = load_adj(loc2, Xmm::XMM0, &mut e);
                e.emit_vex3(3, 1, true, false, XFS0.hi(), false, xb.hi(), xa.0);
                e.buf.emit_u8(opc);
                e.emit_modrm(0b11, XFS0.low3(), xb.low3());
                e.buf.emit_u8(xm.0 << 4);
                asm!(e, "{mn} {}, {}, {}, {}", XFS0.ymm_name(), xa.ymm_name(), xb.ymm_name(), xm.ymm_name());
                e.vmovdqu256_load(Xmm::XMM0, Mem::base_disp(Gpr::RSP, 0));
                e.add_imm(true, Gpr::RSP, 32);
                if xd != XFS0 {
                    e.vmovaps256(xd, XFS0);
                }
            } else {
                let mut next_scratch = XFS0;
                let mut load_one = |loc: Loc| -> Xmm {
                    if let Loc::Reg(r) = loc {
                        Xmm(r.0)
                    } else {
                        let s = next_scratch;
                        next_scratch = XFS1;
                        x64_load_v256(loc, s, frame, buf)
                    }
                };
                let xa = load_one(loc0);
                let xb = load_one(loc1);
                let xm = load_one(loc2);
                let mut e = X64Enc::new(buf);
                e.emit_vex3(3, 1, true, false, xd.hi(), false, xb.hi(), xa.0);
                e.buf.emit_u8(opc);
                e.emit_modrm(0b11, xd.low3(), xb.low3());
                e.buf.emit_u8(xm.0 << 4);
                asm!(e, "{mn} {}, {}, {}, {}", xd.ymm_name(), xa.ymm_name(), xb.ymm_name(), xm.ymm_name());
            }
            x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
        }
        X64EncKind::VexByteShift { ext, mn } => {
            let xa = x64_load_v256(locs[args[0].0 as usize], XFS0, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            X64Enc::new(buf).vex256_shift_imm(0x73, ext, xd, xa, imm, mn);
            x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
        }
        X64EncKind::Custom => match op {
            I::X86PrefetchT0 | I::X86PrefetchNta => {
                let rp = x64_load_gp(locs[args[0].0 as usize], XS0, true, frame, buf);
                let off = const_int_of(func, args[1]).unwrap_or(0) as i32;
                let mem = Mem::base_disp(rp, off);
                let (ext, mn) = if op == I::X86PrefetchT0 {
                    (1u8, "prefetcht0")
                } else {
                    (0u8, "prefetchnta")
                };
                let mut e = X64Enc::new(buf);
                e.emit_mem_op(false, &[0x0F, 0x18], ext, false, mem);
                asm!(e, "{mn} {}", mem);
            }
            I::X86Roundss | I::X86Roundsd => {
                let is_f64 = op == I::X86Roundsd;
                let xa = x64_load_fp(locs[args[0].0 as usize], XFS1, is_f64, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                X64Enc::new(buf).sse_rr(
                    Some(0x66),
                    &[0x0F, 0x3A, if is_f64 { 0x0B } else { 0x0A }],
                    xd,
                    xa,
                    Some(imm),
                    if is_f64 { "roundsd" } else { "roundss" },
                );
                x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
            }
            I::X86BswapU32 | I::X86BswapU64 => {
                let is_64 = op == I::X86BswapU64;
                let ra = x64_load_gp(locs[args[0].0 as usize], XS0, is_64, frame, buf);
                let rd = x64_dst_gp(dst_loc, XS0);
                let mut e = X64Enc::new(buf);
                if rd != ra {
                    e.mov(is_64, rd, ra);
                }
                e.emit_rex(is_64, false, false, rd.hi());
                e.buf.emit_bytes(&[0x0F, 0xC8 + rd.low3()]);
                asm!(e, "bswap {}", rd.name(is_64));
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::SsePtestAllZeros | I::SsePtestAllOnes => {
                let xa = x64_load_v128(locs[args[0].0 as usize], XFS0, frame, buf);
                let xb = x64_load_v128(locs[args[1].0 as usize], XFS1, frame, buf);
                let rd = x64_dst_gp(dst_loc, XS0);
                let mut e = X64Enc::new(buf);
                e.sse_rr(Some(0x66), &[0x0F, 0x38, 0x17], xa, xb, None, "ptest");
                e.setcc(if op == I::SsePtestAllZeros { Cond::E } else { Cond::B }, rd);
                e.movzx_r8(rd, rd);
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::Avx2VptestAllZeros | I::Avx2VptestAllOnes => {
                let xa = x64_load_v256(locs[args[0].0 as usize], XFS0, frame, buf);
                let xb = x64_load_v256(locs[args[1].0 as usize], XFS1, frame, buf);
                let rd = x64_dst_gp(dst_loc, XS0);
                let mut e = X64Enc::new(buf);
                e.emit_vex3(2, 1, true, false, xa.hi(), false, xb.hi(), 0);
                e.buf.emit_u8(0x17);
                e.emit_modrm(0b11, xa.low3(), xb.low3());
                asm!(e, "vptest {}, {}", xa.ymm_name(), xb.ymm_name());
                e.setcc(if op == I::Avx2VptestAllZeros { Cond::E } else { Cond::B }, rd);
                e.movzx_r8(rd, rd);
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::Avx2Vbroadcasti128U8
            | I::Avx2Vbroadcasti128U32
            | I::Avx2Vbroadcastf128F32 => {
                let xa = x64_load_v128(locs[args[0].0 as usize], XFS0, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let (opc, mn) = if op == I::Avx2Vbroadcastf128F32 {
                    (0x18u8, "vinsertf128")
                } else {
                    (0x38u8, "vinserti128")
                };
                let mut e = X64Enc::new(buf);
                e.emit_vex3(3, 1, true, false, xd.hi(), false, xa.hi(), xa.0);
                e.buf.emit_u8(opc);
                e.emit_modrm(0b11, xd.low3(), xa.low3());
                e.buf.emit_u8(1);
                asm!(e, "{mn} {}, {}, {}, 1", xd.ymm_name(), xa.ymm_name(), xa.name());
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
            }
            I::Avx2Vextracti128U8
            | I::Avx2Vextracti128U16
            | I::Avx2Vextracti128U32
            | I::Avx2Vextracti128U64
            | I::Avx2Vextractf128F32
            | I::Avx2Vextractf128F64 => {
                let xa = x64_load_v256(locs[args[0].0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let is_fp = matches!(op, I::Avx2Vextractf128F32 | I::Avx2Vextractf128F64);
                let (opc, mn) = if is_fp {
                    (0x19u8, "vextractf128")
                } else {
                    (0x39u8, "vextracti128")
                };
                let mut e = X64Enc::new(buf);
                // VEXTRACT{I,F}128 xmm/m128, ymm, imm8: reg = src(ymm), rm = dst(xmm)
                e.emit_vex3(3, 1, true, false, xa.hi(), false, xd.hi(), 0);
                e.buf.emit_u8(opc);
                e.emit_modrm(0b11, xa.low3(), xd.low3());
                e.buf.emit_u8(imm & 1);
                asm!(e, "{mn} {}, {}, {}", xd.name(), xa.ymm_name(), imm & 1);
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
            }
            I::Avx2Vinserti128U8
            | I::Avx2Vinserti128U16
            | I::Avx2Vinserti128U32
            | I::Avx2Vinserti128U64
            | I::Avx2Vinsertf128F32
            | I::Avx2Vinsertf128F64 => {
                let xa = x64_load_v256(locs[args[0].0 as usize], XFS0, frame, buf);
                let xb = x64_load_v128(locs[args[1].0 as usize], XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let is_fp = matches!(op, I::Avx2Vinsertf128F32 | I::Avx2Vinsertf128F64);
                let (opc, mn) = if is_fp {
                    (0x18u8, "vinsertf128")
                } else {
                    (0x38u8, "vinserti128")
                };
                let mut e = X64Enc::new(buf);
                e.emit_vex3(3, 1, true, false, xd.hi(), false, xb.hi(), xa.0);
                e.buf.emit_u8(opc);
                e.emit_modrm(0b11, xd.low3(), xb.low3());
                e.buf.emit_u8(imm & 1);
                asm!(e, "{mn} {}, {}, {}, {}", xd.ymm_name(), xa.ymm_name(), xb.name(), imm & 1);
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
            }
            I::X86Inb | I::X86Inw | I::X86Inl => {
                let rp = x64_load_gp(locs[args[0].0 as usize], XS0, false, frame, buf);
                if rp != XS0 {
                    X64Enc::new(buf).mov(false, XS0, rp);
                }
                let rd = x64_dst_gp(dst_loc, XS0);
                let save_rax = rd != Gpr::RAX;
                let save_rdx = rd != Gpr::RDX;
                let mut e = X64Enc::new(buf);
                if save_rax {
                    e.push(Gpr::RAX);
                }
                if save_rdx {
                    e.push(Gpr::RDX);
                }
                e.mov(false, Gpr::RDX, XS0);
                match op {
                    I::X86Inb => {
                        e.buf.emit_u8(0xEC);
                        asm!(e, "in al, dx");
                        e.movzx_r8(XS0, Gpr::RAX);
                    }
                    I::X86Inw => {
                        e.buf.emit_bytes(&[0x66, 0xED]);
                        asm!(e, "in ax, dx");
                        e.movzx_r16(XS0, Gpr::RAX);
                    }
                    _ => {
                        e.buf.emit_u8(0xED);
                        asm!(e, "in eax, dx");
                        e.mov(false, XS0, Gpr::RAX);
                    }
                }
                if save_rdx {
                    e.pop(Gpr::RDX);
                }
                if save_rax {
                    e.pop(Gpr::RAX);
                }
                if rd != XS0 {
                    e.mov(false, rd, XS0);
                }
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::X86Outb | I::X86Outw | I::X86Outl => {
                let rp = x64_load_gp(locs[args[0].0 as usize], XS0, false, frame, buf);
                if rp != XS0 {
                    X64Enc::new(buf).mov(false, XS0, rp);
                }
                let rv = x64_load_gp(locs[args[1].0 as usize], XS1, false, frame, buf);
                if rv != XS1 {
                    X64Enc::new(buf).mov(false, XS1, rv);
                }
                let mut e = X64Enc::new(buf);
                e.push(Gpr::RAX);
                e.push(Gpr::RDX);
                e.mov(false, Gpr::RDX, XS0);
                e.mov(false, Gpr::RAX, XS1);
                match op {
                    I::X86Outb => {
                        e.buf.emit_u8(0xEE);
                        asm!(e, "out dx, al");
                    }
                    I::X86Outw => {
                        e.buf.emit_bytes(&[0x66, 0xEF]);
                        asm!(e, "out dx, ax");
                    }
                    _ => {
                        e.buf.emit_u8(0xEF);
                        asm!(e, "out dx, eax");
                    }
                }
                e.pop(Gpr::RDX);
                e.pop(Gpr::RAX);
            }
            I::X86Cli => {
                let e = X64Enc::new(buf);
                e.buf.emit_u8(0xFA);
                asm!(e, "cli");
            }
            I::X86Sti => {
                let e = X64Enc::new(buf);
                e.buf.emit_u8(0xFB);
                asm!(e, "sti");
            }
            I::X86Hlt => {
                let e = X64Enc::new(buf);
                e.buf.emit_u8(0xF4);
                asm!(e, "hlt");
            }
            I::X86Swapgs => {
                let e = X64Enc::new(buf);
                e.buf.emit_bytes(&[0x0F, 0x01, 0xF8]);
                asm!(e, "swapgs");
            }
            I::X86ReadCr0 | I::X86ReadCr2 | I::X86ReadCr3 | I::X86ReadCr4 => {
                let cr: u8 = match op {
                    I::X86ReadCr0 => 0,
                    I::X86ReadCr2 => 2,
                    I::X86ReadCr3 => 3,
                    _ => 4,
                };
                let rd = x64_dst_gp(dst_loc, XS0);
                let mut e = X64Enc::new(buf);
                if rd.hi() {
                    e.emit_rex_always(false, false, false, true);
                }
                e.buf.emit_bytes(&[0x0F, 0x20]);
                e.emit_modrm(0b11, cr, rd.low3());
                asm!(e, "mov {}, cr{cr}", rd.name(true));
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::X86WriteCr0 | I::X86WriteCr3 | I::X86WriteCr4 => {
                let cr: u8 = match op {
                    I::X86WriteCr0 => 0,
                    I::X86WriteCr3 => 3,
                    _ => 4,
                };
                let ra = x64_load_gp(locs[args[0].0 as usize], XS0, true, frame, buf);
                let mut e = X64Enc::new(buf);
                if ra.hi() {
                    e.emit_rex_always(false, false, false, true);
                }
                e.buf.emit_bytes(&[0x0F, 0x22]);
                e.emit_modrm(0b11, cr, ra.low3());
                asm!(e, "mov cr{cr}, {}", ra.name(true));
            }
            I::X86Lgdt | I::X86Lidt | I::X86Invlpg => {
                let (ext, mn) = match op {
                    I::X86Lgdt => (2u8, "lgdt"),
                    I::X86Lidt => (3u8, "lidt"),
                    _ => (7u8, "invlpg"),
                };
                let ra = x64_load_gp(locs[args[0].0 as usize], XS0, true, frame, buf);
                let mut e = X64Enc::new(buf);
                e.emit_mem_op(false, &[0x0F, 0x01], ext, false, Mem::base_disp(ra, 0));
                asm!(e, "{mn} [{}]", ra.name(true));
            }
            I::X86Ltr => {
                let ra = x64_load_gp(locs[args[0].0 as usize], XS0, false, frame, buf);
                let mut e = X64Enc::new(buf);
                if ra.hi() {
                    e.emit_rex_always(false, false, false, true);
                }
                e.buf.emit_bytes(&[0x0F, 0x00]);
                e.emit_modrm(0b11, 3, ra.low3());
                asm!(e, "ltr {}", ra.name(false));
            }
            I::X86Rdtsc => {
                let rd = x64_dst_gp(dst_loc, XS0);
                let save_rax = rd != Gpr::RAX;
                let save_rdx = rd != Gpr::RDX;
                let mut e = X64Enc::new(buf);
                if save_rax {
                    e.push(Gpr::RAX);
                }
                if save_rdx {
                    e.push(Gpr::RDX);
                }
                e.buf.emit_bytes(&[0x0F, 0x31]);
                asm!(e, "rdtsc");
                e.shl_imm(true, Gpr::RDX, 32);
                e.or(true, Gpr::RAX, Gpr::RDX);
                if save_rax {
                    e.mov(true, XS0, Gpr::RAX);
                }
                if save_rdx {
                    e.pop(Gpr::RDX);
                }
                if save_rax {
                    e.pop(Gpr::RAX);
                    if rd != XS0 {
                        e.mov(true, rd, XS0);
                    }
                }
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::X86Rdmsr => {
                let rm = x64_load_gp(locs[args[0].0 as usize], XS0, false, frame, buf);
                if rm != XS0 {
                    X64Enc::new(buf).mov(false, XS0, rm);
                }
                let rd = x64_dst_gp(dst_loc, XS0);
                let save_rax = rd != Gpr::RAX;
                let save_rcx = rd != Gpr::RCX;
                let save_rdx = rd != Gpr::RDX;
                let mut e = X64Enc::new(buf);
                if save_rax {
                    e.push(Gpr::RAX);
                }
                if save_rcx {
                    e.push(Gpr::RCX);
                }
                if save_rdx {
                    e.push(Gpr::RDX);
                }
                e.mov(false, Gpr::RCX, XS0);
                e.buf.emit_bytes(&[0x0F, 0x32]);
                asm!(e, "rdmsr");
                e.shl_imm(true, Gpr::RDX, 32);
                e.or(true, Gpr::RAX, Gpr::RDX);
                if save_rax {
                    e.mov(true, XS0, Gpr::RAX);
                }
                if save_rdx {
                    e.pop(Gpr::RDX);
                }
                if save_rcx {
                    e.pop(Gpr::RCX);
                }
                if save_rax {
                    e.pop(Gpr::RAX);
                    if rd != XS0 {
                        e.mov(true, rd, XS0);
                    }
                }
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::X86Wrmsr => {
                let rm = x64_load_gp(locs[args[0].0 as usize], XS0, false, frame, buf);
                if rm != XS0 {
                    X64Enc::new(buf).mov(false, XS0, rm);
                }
                let rv = x64_load_gp(locs[args[1].0 as usize], XS1, true, frame, buf);
                if rv != XS1 {
                    X64Enc::new(buf).mov(true, XS1, rv);
                }
                let mut e = X64Enc::new(buf);
                e.push(Gpr::RAX);
                e.push(Gpr::RCX);
                e.push(Gpr::RDX);
                e.mov(false, Gpr::RCX, XS0);
                e.mov(false, Gpr::RAX, XS1);
                e.mov(true, Gpr::RDX, XS1);
                e.shr_imm(true, Gpr::RDX, 32);
                e.buf.emit_bytes(&[0x0F, 0x30]);
                asm!(e, "wrmsr");
                e.pop(Gpr::RDX);
                e.pop(Gpr::RCX);
                e.pop(Gpr::RAX);
            }
            I::X86ContextSwitch => {
                let old_p = x64_load_gp(locs[args[0].0 as usize], XS0, true, frame, buf);
                if old_p != XS0 {
                    X64Enc::new(buf).mov(true, XS0, old_p);
                }
                let new_sp = x64_load_gp(locs[args[1].0 as usize], XS1, true, frame, buf);
                if new_sp != XS1 {
                    X64Enc::new(buf).mov(true, XS1, new_sp);
                }
                let mut e = X64Enc::new(buf);
                let resume = e.buf.new_label();
                // Push resume RIP so `ret` switches directly into the resumed task even if inlined.
                e.emit_rex(true, false, false, false);
                e.buf.emit_bytes(&[0x8D, 0x05]);
                let fix_off = e.buf.len();
                e.buf.emit_u32(0);
                e.buf.add_fixup(fix_off as u32, resume, FixupKind::X86Rel32);
                asm!(e, "lea rax, [rip + .L{}]", resume.0);
                e.push(Gpr::RAX);
                let regs = [
                    Gpr::RBX, Gpr::RBP, Gpr::RDI, Gpr::RSI,
                    Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15,
                ];
                for r in regs {
                    e.push(r);
                }
                e.store(true, Mem::base_disp(XS0, 0), Gpr::RSP);
                e.mov(true, Gpr::RSP, XS1);
                for r in regs.into_iter().rev() {
                    e.pop(r);
                }
                e.ret();
                e.buf.bind_label(resume);
            }
            I::X86Rdfsbase | I::X86Rdgsbase => {
                let rd = x64_dst_gp(dst_loc, XS0);
                let is_gs = op == I::X86Rdgsbase;
                let mut e = X64Enc::new(buf);
                e.buf.emit_u8(0xF3);
                e.emit_rex_always(true, false, false, rd.hi());
                e.buf.emit_bytes(&[0x0F, 0xAE]);
                e.emit_modrm(0b11, if is_gs { 1 } else { 0 }, rd.low3());
                asm!(e, "{} {}", if is_gs { "rdgsbase" } else { "rdfsbase" }, rd.name(true));
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::X86Wrfsbase | I::X86Wrgsbase => {
                let ra = x64_load_gp(locs[args[0].0 as usize], XS0, true, frame, buf);
                let is_gs = op == I::X86Wrgsbase;
                let mut e = X64Enc::new(buf);
                e.buf.emit_u8(0xF3);
                e.emit_rex_always(true, false, false, ra.hi());
                e.buf.emit_bytes(&[0x0F, 0xAE]);
                e.emit_modrm(0b11, if is_gs { 3 } else { 2 }, ra.low3());
                asm!(e, "{} {}", if is_gs { "wrgsbase" } else { "wrfsbase" }, ra.name(true));
            }
            I::X86ReadGsU64 => {
                let rd = x64_dst_gp(dst_loc, XS0);
                let mut e = X64Enc::new(buf);
                if let Some(c) = const_int_of(func, args[0]) {
                    let off = c as u32;
                    e.buf.emit_u8(0x65);
                    e.emit_rex_always(true, rd.hi(), false, false);
                    e.buf.emit_bytes(&[0x8B, (rd.low3() << 3) | 0x04, 0x25]);
                    e.buf.emit_u32(off);
                    asm!(e, "mov {}, qword ptr gs:[{off}]", rd.name(true));
                } else {
                    let roff = x64_load_gp(locs[args[0].0 as usize], XS0, false, frame, e.buf);
                    if roff != XS0 {
                        e.mov(false, XS0, roff);
                    }
                    e.buf.emit_u8(0x65);
                    e.emit_mem_op(true, &[0x8B], rd.low3(), rd.hi(), Mem::base_disp(XS0, 0));
                    asm!(e, "mov {}, qword ptr gs:[{}]", rd.name(true), XS0.name(true));
                }
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::X86WriteGsU64 => {
                let rv = x64_load_gp(locs[args[1].0 as usize], XS1, true, frame, buf);
                if rv != XS1 {
                    X64Enc::new(buf).mov(true, XS1, rv);
                }
                let mut e = X64Enc::new(buf);
                if let Some(c) = const_int_of(func, args[0]) {
                    let off = c as u32;
                    e.buf.emit_u8(0x65);
                    e.emit_rex_always(true, XS1.hi(), false, false);
                    e.buf.emit_bytes(&[0x89, (XS1.low3() << 3) | 0x04, 0x25]);
                    e.buf.emit_u32(off);
                    asm!(e, "mov qword ptr gs:[{off}], {}", XS1.name(true));
                } else {
                    let roff = x64_load_gp(locs[args[0].0 as usize], XS0, false, frame, e.buf);
                    if roff != XS0 {
                        e.mov(false, XS0, roff);
                    }
                    e.buf.emit_u8(0x65);
                    e.emit_mem_op(true, &[0x89], XS1.low3(), XS1.hi(), Mem::base_disp(XS0, 0));
                    asm!(e, "mov qword ptr gs:[{}], {}", XS0.name(true), XS1.name(true));
                }
            }
            I::X86Cpuid => {
                // Stage `out_ptr` in `XS0` and `subleaf` in `XS1` before pushing `RAX..RDX` so
                // register operands never suffer store-to-load stalls off the stack.
                let r_out = x64_load_gp(locs[args[2].0 as usize], XS0, true, frame, buf);
                if r_out != XS0 {
                    X64Enc::new(buf).mov(true, XS0, r_out);
                }
                let r_sub = x64_load_gp(locs[args[1].0 as usize], XS1, false, frame, buf);
                if r_sub != XS1 {
                    X64Enc::new(buf).mov(false, XS1, r_sub);
                }
                let mut e = X64Enc::new(buf);
                e.push(Gpr::RAX);
                e.push(Gpr::RBX);
                e.push(Gpr::RCX);
                e.push(Gpr::RDX);
                match locs[args[0].0 as usize] {
                    Loc::Reg(r) => {
                        if r.0 != Gpr::RAX.0 {
                            e.mov(false, Gpr::RAX, Gpr(r.0));
                        }
                    }
                    Loc::Spill(slot) => {
                        e.load(false, Gpr::RAX, Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot) + 32));
                    }
                    Loc::Remat(ri) => match frame.remats[ri as usize] {
                        RematOp::SlotAddr(s, disp) => {
                            e.lea(Gpr::RAX, Mem::base_disp(Gpr::RSP, frame.slot_offsets[s.0 as usize] as i32 + disp + 32));
                        }
                        other => emit_x64_remat_gp(&mut e, Gpr::RAX, other, frame),
                    },
                    Loc::None => {}
                }
                e.mov(false, Gpr::RCX, XS1);
                e.buf.emit_bytes(&[0x0F, 0xA2]);
                asm!(e, "cpuid");
                e.store(false, Mem::base_disp(XS0, 0), Gpr::RAX);
                e.store(false, Mem::base_disp(XS0, 4), Gpr::RBX);
                e.store(false, Mem::base_disp(XS0, 8), Gpr::RCX);
                e.store(false, Mem::base_disp(XS0, 12), Gpr::RDX);
                e.pop(Gpr::RDX);
                e.pop(Gpr::RCX);
                e.pop(Gpr::RBX);
                e.pop(Gpr::RAX);
            }
            I::X86ReadRflags => {
                let rd = x64_dst_gp(dst_loc, XS0);
                let mut e = X64Enc::new(buf);
                e.buf.emit_u8(0x9C);
                asm!(e, "pushfq");
                e.pop(rd);
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::X86WriteRflags => {
                let ra = x64_load_gp(locs[args[0].0 as usize], XS0, true, frame, buf);
                let mut e = X64Enc::new(buf);
                e.push(ra);
                e.buf.emit_u8(0x9D);
                asm!(e, "popfq");
            }
            I::X86ReadRsp => {
                let rd = x64_dst_gp(dst_loc, XS0);
                X64Enc::new(buf).mov(true, rd, Gpr::RSP);
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::X86Int3 => {
                let e = X64Enc::new(buf);
                e.buf.emit_u8(0xCC);
                asm!(e, "int3");
            }
            I::X86Mfence => {
                let e = X64Enc::new(buf);
                e.buf.emit_bytes(&[0x0F, 0xAE, 0xF0]);
                asm!(e, "mfence");
            }
            I::X86Lfence => {
                let e = X64Enc::new(buf);
                e.buf.emit_bytes(&[0x0F, 0xAE, 0xE8]);
                asm!(e, "lfence");
            }
            I::X86Pause => {
                let e = X64Enc::new(buf);
                e.buf.emit_bytes(&[0xF3, 0x90]);
                asm!(e, "pause");
            }
            I::X86ReloadSegments => {
                let rc = x64_load_gp(locs[args[0].0 as usize], XS0, false, frame, buf);
                if rc != XS0 {
                    X64Enc::new(buf).mov(false, XS0, rc);
                }
                let rd_sel = x64_load_gp(locs[args[1].0 as usize], XS1, false, frame, buf);
                if rd_sel != XS1 {
                    X64Enc::new(buf).mov(false, XS1, rd_sel);
                }
                let mut e = X64Enc::new(buf);
                let l_next = e.buf.new_label();
                e.push(Gpr::RAX);
                e.movzx_r16(XS0, XS0);
                e.push(XS0);
                e.emit_rex(true, false, false, false);
                e.buf.emit_bytes(&[0x8D, 0x05]);
                let fix_off = e.buf.len();
                e.buf.emit_u32(0);
                e.buf.add_fixup(fix_off as u32, l_next, FixupKind::X86Rel32);
                asm!(e, "lea rax, [rip + .L{}]", l_next.0);
                e.push(Gpr::RAX);
                e.buf.emit_bytes(&[0x48, 0xCB]);
                asm!(e, "retfq");
                e.buf.bind_label(l_next);
                e.mov(false, Gpr::RAX, XS1);
                e.buf.emit_bytes(&[0x8E, 0xD8]); // mov ds, ax
                e.buf.emit_bytes(&[0x8E, 0xC0]); // mov es, ax
                e.buf.emit_bytes(&[0x8E, 0xE0]); // mov fs, ax
                e.buf.emit_bytes(&[0x8E, 0xE8]); // mov gs, ax
                e.buf.emit_bytes(&[0x8E, 0xD0]); // mov ss, ax
                asm!(e, "mov ds/es/fs/gs/ss, ax");
                e.pop(Gpr::RAX);
            }
            I::X86SwitchStackAndJump => {
                // Never returns: move new_rsp -> XS0, entry -> XS1, arg0 -> ABI arg0 reg, pivot RSP, jump.
                let arg0_reg = Gpr(target.gp_args[0]);
                let mut e = X64Enc::new(buf);
                let r_sp = x64_load_gp(locs[args[0].0 as usize], XS0, true, frame, e.buf);
                if r_sp != XS0 {
                    e.mov(true, XS0, r_sp);
                }
                let r_ent = x64_load_gp(locs[args[1].0 as usize], XS1, true, frame, e.buf);
                if r_ent != XS1 {
                    e.mov(true, XS1, r_ent);
                }
                let r_a0 = x64_load_gp(locs[args[2].0 as usize], Gpr::RAX, true, frame, e.buf);
                if r_a0 != arg0_reg {
                    e.mov(true, arg0_reg, r_a0);
                }
                e.mov(true, Gpr::RSP, XS0);
                e.and_imm(true, Gpr::RSP, -16);
                e.xor(false, Gpr::RBP, Gpr::RBP);
                e.push(Gpr::RBP);
                e.jmp_reg(XS1);
            }
            I::X86IretqUser => {
                // Never returns: args = (rip, user_rsp, rflags, cs_ss) where cs = cs_ss & 0xFFFF, ss = (cs_ss >> 16) & 0xFFFF.
                // Only touch scratch regs `XS0`/`XS1` so allocated operand regs stay intact while pushing the iretq frame.
                let r_cs_ss = x64_load_gp(locs[args[3].0 as usize], XS1, true, frame, buf);
                let mut e = X64Enc::new(buf);
                e.mov(true, XS0, r_cs_ss);
                e.shr_imm(true, XS0, 16);
                e.movzx_r16(XS0, XS0);
                e.movzx_r16(XS1, r_cs_ss);
                e.push(XS0); // ss (sp_delta = 8)
                for (loc, sp_delta) in [
                    (locs[args[1].0 as usize], 8i32),  // user_rsp
                    (locs[args[2].0 as usize], 16i32), // rflags
                    (Loc::Reg(PReg(XS1.0)), 24i32),    // cs
                    (locs[args[0].0 as usize], 32i32), // rip
                ] {
                    match loc {
                        Loc::Reg(r) => e.push(Gpr(r.0)),
                        Loc::Spill(slot) => {
                            e.load(true, XS0, Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot) + sp_delta));
                            e.push(XS0);
                        }
                        Loc::Remat(ri) => {
                            match frame.remats[ri as usize] {
                                RematOp::SlotAddr(s, disp) => {
                                    e.lea(XS0, Mem::base_disp(Gpr::RSP, frame.slot_offsets[s.0 as usize] as i32 + disp + sp_delta));
                                }
                                other => emit_x64_remat_gp(&mut e, XS0, other, frame),
                            }
                            e.push(XS0);
                        }
                        Loc::None => {
                            e.xor(false, XS0, XS0);
                            e.push(XS0);
                        }
                    }
                }
                e.buf.emit_bytes(&[0x48, 0xCF]);
                asm!(e, "iretq");
            }
            I::X86Sysretq => {
                // Never returns: args = (rip, rflags, user_rsp) -> RCX=rip, R11=rflags, RSP=user_rsp, sysretq.
                let mut e = X64Enc::new(buf);
                let r_rip = x64_load_gp(locs[args[0].0 as usize], XS0, true, frame, e.buf);
                if r_rip != XS0 {
                    e.mov(true, XS0, r_rip);
                }
                let r_flg = x64_load_gp(locs[args[1].0 as usize], XS1, true, frame, e.buf);
                if r_flg != XS1 {
                    e.mov(true, XS1, r_flg);
                }
                let r_sp = x64_load_gp(locs[args[2].0 as usize], Gpr::RAX, true, frame, e.buf);
                e.mov(true, Gpr::RSP, r_sp);
                e.mov(true, Gpr::RCX, XS0);
                e.buf.emit_bytes(&[0x48, 0x0F, 0x07]);
                asm!(e, "sysretq");
            }
            I::X86SyscallTrampoline => {
                // Complete `@naked` Ring 3 syscall trampoline:
                // args = (handler_fn, gs_user_rsp_off, gs_kern_rsp_off).
                let mut fn_v = args[0];
                let mut handler_fid = None;
                for _ in 0..8 {
                    let Some(&idx) = func.val_def.get(fn_v.0 as usize) else {
                        break;
                    };
                    if idx == u32::MAX {
                        break;
                    }
                    match func.insts[idx as usize].op {
                        Op::FnAddr(fid) => {
                            handler_fid = Some(fid);
                            break;
                        }
                        Op::BitCast(inner)
                        | Op::Copy(inner)
                        | Op::ZExt(inner)
                        | Op::SExt(inner)
                        | Op::Trunc(inner) => fn_v = inner,
                        _ => break,
                    }
                }
                let user_off = const_int_of(func, args[1]).unwrap_or(16) as u32;
                let kern_off = const_int_of(func, args[2]).unwrap_or(24) as u32;
                let mut e = X64Enc::new(buf);
                e.buf.emit_bytes(&[0x0F, 0x01, 0xF8]);
                asm!(e, "swapgs");
                // mov qword ptr gs:[user_off], rsp
                e.buf.emit_bytes(&[0x65, 0x48, 0x89, 0x24, 0x25]);
                e.buf.emit_u32(user_off);
                asm!(e, "mov qword ptr gs:[{user_off}], rsp");
                // mov rsp, qword ptr gs:[kern_off]
                e.buf.emit_bytes(&[0x65, 0x48, 0x8B, 0x24, 0x25]);
                e.buf.emit_u32(kern_off);
                asm!(e, "mov rsp, qword ptr gs:[{kern_off}]");
                // push qword ptr gs:[user_off] (SyscallFrame.user_rsp)
                e.buf.emit_bytes(&[0x65, 0xFF, 0x34, 0x25]);
                e.buf.emit_u32(user_off);
                asm!(e, "push qword ptr gs:[{user_off}]");
                let frame_regs = [
                    Gpr::R11, Gpr::RCX, Gpr::RAX, Gpr::RDI, Gpr::RSI, Gpr::RDX,
                    Gpr::R10, Gpr::R8, Gpr::R9, Gpr::RBX, Gpr::RBP,
                    Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15,
                ];
                for r in frame_regs {
                    e.push(r);
                }
                e.buf.emit_u8(0xFC);
                asm!(e, "cld");
                let arg0_reg = Gpr(target.gp_args[0]);
                e.mov(true, arg0_reg, Gpr::RSP);
                if target.is_win64() {
                    e.sub_imm(true, Gpr::RSP, 32);
                }
                if let Some(fid) = handler_fid {
                    e.call_reloc(fid);
                } else {
                    e.ud2();
                }
                if target.is_win64() {
                    e.add_imm(true, Gpr::RSP, 32);
                }
                for r in frame_regs.into_iter().rev() {
                    e.pop(r);
                }
                e.pop(Gpr::RSP);
                e.buf.emit_bytes(&[0x0F, 0x01, 0xF8]);
                asm!(e, "swapgs");
                e.buf.emit_bytes(&[0x48, 0x0F, 0x07]);
                asm!(e, "sysretq");
            }
            I::X86Fxsave | I::X86Fxrstor => {
                let ra = x64_load_gp(locs[args[0].0 as usize], XS0, true, frame, buf);
                let is_save = op == I::X86Fxsave;
                let mut e = X64Enc::new(buf);
                e.emit_mem_op(false, &[0x0F, 0xAE], if is_save { 0 } else { 1 }, false, Mem::base_disp(ra, 0));
                asm!(e, "{} [{}]", if is_save { "fxsave" } else { "fxrstor" }, ra.name(true));
            }
            I::X86Xsave | I::X86Xrstor => {
                let rbuf = x64_load_gp(locs[args[0].0 as usize], XS0, true, frame, buf);
                if rbuf != XS0 {
                    X64Enc::new(buf).mov(true, XS0, rbuf);
                }
                let rmask = x64_load_gp(locs[args[1].0 as usize], XS1, true, frame, buf);
                if rmask != XS1 {
                    X64Enc::new(buf).mov(true, XS1, rmask);
                }
                let is_save = op == I::X86Xsave;
                let mut e = X64Enc::new(buf);
                e.push(Gpr::RAX);
                e.push(Gpr::RDX);
                e.mov(false, Gpr::RAX, XS1);
                e.mov(true, Gpr::RDX, XS1);
                e.shr_imm(true, Gpr::RDX, 32);
                e.emit_mem_op(false, &[0x0F, 0xAE], if is_save { 4 } else { 5 }, false, Mem::base_disp(XS0, 0));
                asm!(e, "{} [{}]", if is_save { "xsave" } else { "xrstor" }, XS0.name(true));
                e.pop(Gpr::RDX);
                e.pop(Gpr::RAX);
            }
            I::X86Xgetbv => {
                let ridx = x64_load_gp(locs[args[0].0 as usize], XS0, false, frame, buf);
                if ridx != XS0 {
                    X64Enc::new(buf).mov(false, XS0, ridx);
                }
                let rd = x64_dst_gp(dst_loc, XS0);
                let save_rax = rd != Gpr::RAX;
                let save_rcx = rd != Gpr::RCX;
                let save_rdx = rd != Gpr::RDX;
                let mut e = X64Enc::new(buf);
                if save_rax { e.push(Gpr::RAX); }
                if save_rcx { e.push(Gpr::RCX); }
                if save_rdx { e.push(Gpr::RDX); }
                e.mov(false, Gpr::RCX, XS0);
                e.buf.emit_bytes(&[0x0F, 0x01, 0xD0]);
                asm!(e, "xgetbv");
                e.shl_imm(true, Gpr::RDX, 32);
                e.or(true, Gpr::RAX, Gpr::RDX);
                if save_rax { e.mov(true, XS0, Gpr::RAX); }
                if save_rdx { e.pop(Gpr::RDX); }
                if save_rcx { e.pop(Gpr::RCX); }
                if save_rax {
                    e.pop(Gpr::RAX);
                    if rd != XS0 { e.mov(true, rd, XS0); }
                }
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
            I::X86Xsetbv => {
                let ridx = x64_load_gp(locs[args[0].0 as usize], XS0, false, frame, buf);
                if ridx != XS0 {
                    X64Enc::new(buf).mov(false, XS0, ridx);
                }
                let rval = x64_load_gp(locs[args[1].0 as usize], XS1, true, frame, buf);
                if rval != XS1 {
                    X64Enc::new(buf).mov(true, XS1, rval);
                }
                let mut e = X64Enc::new(buf);
                e.push(Gpr::RAX);
                e.push(Gpr::RCX);
                e.push(Gpr::RDX);
                e.mov(false, Gpr::RCX, XS0);
                e.mov(false, Gpr::RAX, XS1);
                e.mov(true, Gpr::RDX, XS1);
                e.shr_imm(true, Gpr::RDX, 32);
                e.buf.emit_bytes(&[0x0F, 0x01, 0xD1]);
                asm!(e, "xsetbv");
                e.pop(Gpr::RDX);
                e.pop(Gpr::RCX);
                e.pop(Gpr::RAX);
            }
            _ => unreachable!("unhandled x86-64 AsmOp: {op:?}"),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_x64_call_args(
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
    let mut pos = 0usize;
    let mut stack_off = 0i32;
    let mut win_stack_off = 32i32;
    #[allow(non_snake_case)]
    let XFS0 = Xmm(target.fp_scratch0);
    let (is_win64, gp_args, fp_args) = target.call_conv_args(call_conv);
    for &a in &func.args[args.as_usize()] {
        let ty = func.val_ty(a);
        let src = locs[a.0 as usize];
        let slot_sz: i32 = match ty {
            IrType::V128(_) => 16,
            IrType::V256(_) => 32,
            _ => 8,
        };
        if is_win64 {
            let cls = match TargetDesc::reg_class(ty) {
                Some(c) => c,
                None => continue,
            };
            if pos < gp_args.len() {
                let dst = match cls {
                    RegClass::Gp => Loc::Reg(PReg(gp_args[pos])),
                    RegClass::Fp => Loc::Reg(PReg(fp_args[pos])),
                };
                tmp_copies.push((dst, src, ty));
            } else {
                let mem = Mem::base_disp(Gpr::RSP, win_stack_off);
                if let IrType::V256(lane) = ty {
                    let xv = x64_load_v256(src, XFS0, frame, buf);
                    if lane.is_float() {
                        X64Enc::new(buf).vmovups256_store(mem, xv);
                    } else {
                        X64Enc::new(buf).vmovdqu256_store(mem, xv);
                    }
                } else if matches!(ty, IrType::V128(_)) {
                    let xv = x64_load_v128(src, XFS0, frame, buf);
                    X64Enc::new(buf).movups_store(mem, xv);
                } else if ty.is_float() {
                    let f64 = ty == IrType::F64;
                    let xv = x64_load_fp(src, XFS0, f64, frame, buf);
                    X64Enc::new(buf).store_fp(f64, mem, xv);
                } else {
                    let rv = x64_load_gp(src, XS0, true, frame, buf);
                    X64Enc::new(buf).store(true, mem, rv);
                }
                win_stack_off += slot_sz;
            }
            pos += 1;
        } else {
            match TargetDesc::reg_class(ty) {
                Some(RegClass::Gp) => {
                    if gp_i < gp_args.len() {
                        tmp_copies.push((Loc::Reg(PReg(gp_args[gp_i])), src, ty));
                        gp_i += 1;
                    } else {
                        let mem = Mem::base_disp(Gpr::RSP, stack_off);
                        let rv = x64_load_gp(src, XS0, true, frame, buf);
                        X64Enc::new(buf).store(true, mem, rv);
                        stack_off += slot_sz;
                    }
                }
                Some(RegClass::Fp) => {
                    if fp_i < fp_args.len() {
                        tmp_copies.push((Loc::Reg(PReg(fp_args[fp_i])), src, ty));
                        fp_i += 1;
                    } else {
                        let mem = Mem::base_disp(Gpr::RSP, stack_off);
                        if let IrType::V256(lane) = ty {
                            let xv = x64_load_v256(src, XFS0, frame, buf);
                            if lane.is_float() {
                                X64Enc::new(buf).vmovups256_store(mem, xv);
                            } else {
                                X64Enc::new(buf).vmovdqu256_store(mem, xv);
                            }
                        } else if matches!(ty, IrType::V128(_)) {
                            let xv = x64_load_v128(src, XFS0, frame, buf);
                            X64Enc::new(buf).movups_store(mem, xv);
                        } else {
                            let f64 = ty == IrType::F64;
                            let xv = x64_load_fp(src, XFS0, f64, frame, buf);
                            X64Enc::new(buf).store_fp(f64, mem, xv);
                        }
                        stack_off += slot_sz;
                    }
                }
                None => continue,
            }
        }
    }
    if let Some((cloc, cgpr)) = extra_callee {
        tmp_copies.push((Loc::Reg(PReg(cgpr.0)), cloc, IrType::Ptr));
    }
    let (scratch_fp0, scratch_fp1) = if !is_win64 && target.abi_is_win64 {
        (PReg(14), Xmm(15))
    } else {
        (PReg(XFS0.0), Xmm(target.fp_scratch1))
    };
    resolve_parallel_copies(tmp_copies, PReg(XS0.0), scratch_fp0, resolved);
    for &mv in resolved.iter() {
        emit_x64_move(mv.dst, mv.src, mv.ty, scratch_fp1, frame, cfg, buf);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_x64_edge_copies(
    func: &IrFunc,
    target: &TargetDesc,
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
        tmp_copies.push((locs[param.0 as usize], locs[arg.0 as usize], func.val_ty(param)));
    }
    resolve_parallel_copies(tmp_copies, PReg(XS0.0), PReg(target.fp_scratch0), resolved);
    for &mv in resolved.iter() {
        emit_x64_move(mv.dst, mv.src, mv.ty, Xmm(target.fp_scratch1), frame, cfg, buf);
    }
}

#[inline]
fn x64_spill_off(frame: &FramePlan, slot: u16) -> i32 {
    (frame.spill_base + slot as u32 * frame.spill_stride) as i32
}

fn emit_x64_move(
    dst: Loc,
    src: Loc,
    ty: IrType,
    fp_scratch1: Xmm,
    frame: &FramePlan,
    cfg: &OptConfig,
    buf: &mut CodeBuf,
) {
    #[allow(non_snake_case)]
    let XFS1 = fp_scratch1;
    if dst == Loc::None || src == Loc::None || (cfg.peephole && dst == src) {
        return;
    }
    let mut e = X64Enc::new(buf);
    if matches!(ty, IrType::V256(_)) {
        match (dst, src) {
            (Loc::Reg(d), Loc::Reg(s)) => e.vmovaps256(Xmm(d.0), Xmm(s.0)),
            (Loc::Reg(d), Loc::Spill(slot)) => {
                e.vmovups256_load(
                    Xmm(d.0),
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                );
            }
            (Loc::Spill(slot), Loc::Reg(s)) => {
                e.vmovups256_store(
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                    Xmm(s.0),
                );
            }
            (Loc::Spill(ds), Loc::Spill(ss)) => {
                e.vmovups256_load(XFS1, Mem::base_disp(Gpr::RSP, x64_spill_off(frame, ss)));
                e.vmovups256_store(Mem::base_disp(Gpr::RSP, x64_spill_off(frame, ds)), XFS1);
            }
            (Loc::Reg(d), Loc::Remat(idx)) => {
                if let RematOp::VZero = frame.remats[idx as usize] {
                    let r = Xmm(d.0);
                    e.vex256_rrr(1, 1, 0xEF, r, r, r, "vpxor");
                }
            }
            (Loc::Spill(slot), Loc::Remat(idx)) => {
                if let RematOp::VZero = frame.remats[idx as usize] {
                    e.vex256_rrr(1, 1, 0xEF, XFS1, XFS1, XFS1, "vpxor");
                    e.vmovups256_store(Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)), XFS1);
                }
            }
            _ => {}
        }
        return;
    }
    if matches!(ty, IrType::V128(_)) {
        match (dst, src) {
            (Loc::Reg(d), Loc::Reg(s)) => e.movaps(Xmm(d.0), Xmm(s.0)),
            (Loc::Reg(d), Loc::Spill(slot)) => {
                e.movups_load(
                    Xmm(d.0),
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                );
            }
            (Loc::Spill(slot), Loc::Reg(s)) => {
                e.movups_store(
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                    Xmm(s.0),
                );
            }
            (Loc::Spill(ds), Loc::Spill(ss)) => {
                e.movups_load(XFS1, Mem::base_disp(Gpr::RSP, x64_spill_off(frame, ss)));
                e.movups_store(Mem::base_disp(Gpr::RSP, x64_spill_off(frame, ds)), XFS1);
            }
            (Loc::Reg(d), Loc::Remat(idx)) => {
                if let RematOp::VZero = frame.remats[idx as usize] {
                    e.xorps(Xmm(d.0), Xmm(d.0));
                }
            }
            (Loc::Spill(slot), Loc::Remat(idx)) => {
                if let RematOp::VZero = frame.remats[idx as usize] {
                    e.xorps(XFS1, XFS1);
                    e.movups_store(Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)), XFS1);
                }
            }
            _ => {}
        }
        return;
    }
    if ty.is_float() {
        let f64 = ty == IrType::F64;
        match (dst, src) {
            (Loc::Reg(d), Loc::Reg(s)) => e.movfp(f64, Xmm(d.0), Xmm(s.0)),
            (Loc::Reg(d), Loc::Spill(slot)) => {
                e.load_fp(
                    f64,
                    Xmm(d.0),
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                );
            }
            (Loc::Spill(slot), Loc::Reg(s)) => {
                e.store_fp(
                    f64,
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                    Xmm(s.0),
                );
            }
            (Loc::Spill(ds), Loc::Spill(ss)) => {
                e.load_fp(
                    f64,
                    XFS1,
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, ss)),
                );
                e.store_fp(
                    f64,
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, ds)),
                    XFS1,
                );
            }
            (Loc::Reg(d), Loc::Remat(idx)) => {
                if let RematOp::ConstFloat(bits, _) = frame.remats[idx as usize] {
                    if bits == 0 {
                        e.xorps(Xmm(d.0), Xmm(d.0));
                    } else {
                        e.mov_imm64(XS1, bits);
                        e.movq_gx(Xmm(d.0), XS1);
                    }
                }
            }
            (Loc::Spill(slot), Loc::Remat(idx)) => {
                if let RematOp::ConstFloat(bits, _) = frame.remats[idx as usize] {
                    if bits == 0 {
                        e.xorps(XFS1, XFS1);
                    } else {
                        e.mov_imm64(XS1, bits);
                        e.movq_gx(XFS1, XS1);
                    }
                    e.store_fp(
                        f64,
                        Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                        XFS1,
                    );
                }
            }
            _ => {}
        }
    } else {
        let is_64 = ty.is_64();
        match (dst, src) {
            (Loc::Reg(d), Loc::Reg(s)) => e.mov(is_64, Gpr(d.0), Gpr(s.0)),
            (Loc::Reg(d), Loc::Spill(slot)) => {
                e.load(
                    true,
                    Gpr(d.0),
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                );
            }
            (Loc::Reg(d), Loc::Remat(idx)) => {
                emit_x64_remat_gp(&mut e, Gpr(d.0), frame.remats[idx as usize], frame);
            }
            (Loc::Spill(slot), Loc::Reg(s)) => {
                e.store(
                    true,
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                    Gpr(s.0),
                );
            }
            (Loc::Spill(slot), Loc::Remat(idx)) => {
                emit_x64_remat_gp(&mut e, XS1, frame.remats[idx as usize], frame);
                e.store(
                    true,
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                    XS1,
                );
            }
            (Loc::Spill(ds), Loc::Spill(ss)) => {
                e.load(
                    true,
                    XS1,
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, ss)),
                );
                e.store(
                    true,
                    Mem::base_disp(Gpr::RSP, x64_spill_off(frame, ds)),
                    XS1,
                );
            }
            _ => {}
        }
    }
}

#[inline]
fn emit_x64_remat_gp(e: &mut X64Enc<'_>, rd: Gpr, rop: RematOp, frame: &FramePlan) {
    match rop {
        RematOp::ConstInt(c) => e.mov_imm64(rd, c as u64),
        RematOp::SlotAddr(slot, add_off) => {
            let off = frame.slot_offsets[slot.0 as usize] as i32 + add_off;
            e.lea(rd, Mem::base_disp(Gpr::RSP, off));
        }
        RematOp::DataAddr(did) => e.lea_rip_data(rd, did.0),
        RematOp::ConstFloat(bits, _) => e.mov_imm64(rd, bits),
        RematOp::VZero => e.mov_imm64(rd, 0),
    }
}

#[inline]
fn x64_load_gp(loc: Loc, scratch: Gpr, is_64: bool, frame: &FramePlan, buf: &mut CodeBuf) -> Gpr {
    match loc {
        Loc::Reg(r) => Gpr(r.0),
        Loc::Spill(slot) => {
            let prev = buf.push_origin(crate::link::OriginTag::SpillReload, slot);
            X64Enc::new(buf).load(
                is_64,
                scratch,
                Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
            );
            buf.pop_origin(prev);
            scratch
        }
        Loc::Remat(idx) => {
            emit_x64_remat_gp(&mut X64Enc::new(buf), scratch, frame.remats[idx as usize], frame);
            scratch
        }
        Loc::None => scratch,
    }
}

#[inline]
fn x64_dst_gp(loc: Loc, scratch: Gpr) -> Gpr {
    match loc {
        Loc::Reg(r) => Gpr(r.0),
        _ => scratch,
    }
}

#[inline]
fn x64_store_if_spilled_gp(loc: Loc, r: Gpr, frame: &FramePlan, buf: &mut CodeBuf) {
    if let Loc::Spill(slot) = loc {
        let prev = buf.push_origin(crate::link::OriginTag::SpillStore, slot);
        X64Enc::new(buf).store(
            true,
            Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
            r,
        );
        buf.pop_origin(prev);
    }
}

#[inline]
fn x64_load_fp(loc: Loc, scratch: Xmm, is_f64: bool, frame: &FramePlan, buf: &mut CodeBuf) -> Xmm {
    match loc {
        Loc::Reg(r) => Xmm(r.0),
        Loc::Spill(slot) => {
            let prev = buf.push_origin(crate::link::OriginTag::SpillReload, slot);
            X64Enc::new(buf).load_fp(
                is_f64,
                scratch,
                Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
            );
            buf.pop_origin(prev);
            scratch
        }
        Loc::Remat(idx) => {
            if let RematOp::ConstFloat(bits, _) = frame.remats[idx as usize] {
                let mut e = X64Enc::new(buf);
                if bits == 0 {
                    e.xorps(scratch, scratch);
                } else {
                    e.mov_imm64(XS1, bits);
                    e.movq_gx(scratch, XS1);
                }
            }
            scratch
        }
        Loc::None => scratch,
    }
}

#[inline]
fn x64_load_v128(loc: Loc, scratch: Xmm, frame: &FramePlan, buf: &mut CodeBuf) -> Xmm {
    match loc {
        Loc::Reg(r) => Xmm(r.0),
        Loc::Spill(slot) => {
            let prev = buf.push_origin(crate::link::OriginTag::SpillReload, slot);
            X64Enc::new(buf).movups_load(
                scratch,
                Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
            );
            buf.pop_origin(prev);
            scratch
        }
        Loc::Remat(idx) => {
            if let RematOp::VZero = frame.remats[idx as usize] {
                X64Enc::new(buf).xorps(scratch, scratch);
            }
            scratch
        }
        Loc::None => scratch,
    }
}

#[inline]
fn x64_load_v256(loc: Loc, scratch: Xmm, frame: &FramePlan, buf: &mut CodeBuf) -> Xmm {
    match loc {
        Loc::Reg(r) => Xmm(r.0),
        Loc::Spill(slot) => {
            let prev = buf.push_origin(crate::link::OriginTag::SpillReload, slot);
            X64Enc::new(buf).vmovups256_load(
                scratch,
                Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
            );
            buf.pop_origin(prev);
            scratch
        }
        Loc::Remat(idx) => {
            if let RematOp::VZero = frame.remats[idx as usize] {
                X64Enc::new(buf).vex256_rrr(1, 1, 0xEF, scratch, scratch, scratch, "vpxor");
            }
            scratch
        }
        Loc::None => scratch,
    }
}

#[inline]
fn x64_dst_fp(loc: Loc, scratch: Xmm) -> Xmm {
    match loc {
        Loc::Reg(r) => Xmm(r.0),
        _ => scratch,
    }
}

#[inline]
fn x64_store_if_spilled_fp(loc: Loc, r: Xmm, is_f64: bool, frame: &FramePlan, buf: &mut CodeBuf) {
    if let Loc::Spill(slot) = loc {
        let prev = buf.push_origin(crate::link::OriginTag::SpillStore, slot);
        X64Enc::new(buf).store_fp(
            is_f64,
            Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
            r,
        );
        buf.pop_origin(prev);
    }
}

#[inline]
fn x64_store_if_spilled_v128(loc: Loc, r: Xmm, frame: &FramePlan, buf: &mut CodeBuf) {
    if let Loc::Spill(slot) = loc {
        let prev = buf.push_origin(crate::link::OriginTag::SpillStore, slot);
        X64Enc::new(buf).movups_store(Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)), r);
        buf.pop_origin(prev);
    }
}

#[inline]
fn x64_store_if_spilled_v256(loc: Loc, r: Xmm, frame: &FramePlan, buf: &mut CodeBuf) {
    if let Loc::Spill(slot) = loc {
        let prev = buf.push_origin(crate::link::OriginTag::SpillStore, slot);
        X64Enc::new(buf).vmovups256_store(Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)), r);
        buf.pop_origin(prev);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_x64_cmp_operands(
    func: &IrFunc,
    locs: &[Loc],
    frame: &FramePlan,
    cc: ICmpCond,
    a: ValueId,
    b: ValueId,
    buf: &mut CodeBuf,
) {
    let ty = func.val_ty(a);
    if matches!(ty, IrType::I8 | IrType::I16) {
        let is_signed = matches!(
            cc,
            ICmpCond::Slt | ICmpCond::Sle | ICmpCond::Sgt | ICmpCond::Sge
        );
        let ra_raw = x64_load_gp(locs[a.0 as usize], XS0, false, frame, buf);
        {
            let mut e = X64Enc::new(buf);
            match (ty, is_signed) {
                (IrType::I8, true) => e.movsx_r8(false, XS0, ra_raw),
                (IrType::I8, false) => e.movzx_r8(XS0, ra_raw),
                (IrType::I16, true) => e.movsx_r16(false, XS0, ra_raw),
                (IrType::I16, false) => e.movzx_r16(XS0, ra_raw),
                _ => unreachable!(),
            }
        }
        if let Some(c) = const_int_of(func, b) {
            let cn = match (ty, is_signed) {
                (IrType::I8, true) => (c as i8) as i32,
                (IrType::I8, false) => (c as u8) as i32,
                (IrType::I16, true) => (c as i16) as i32,
                (IrType::I16, false) => (c as u16) as i32,
                _ => c as i32,
            };
            X64Enc::new(buf).cmp_imm(false, XS0, cn);
            return;
        }
        let rb_raw = x64_load_gp(locs[b.0 as usize], XS1, false, frame, buf);
        let mut e = X64Enc::new(buf);
        match (ty, is_signed) {
            (IrType::I8, true) => e.movsx_r8(false, XS1, rb_raw),
            (IrType::I8, false) => e.movzx_r8(XS1, rb_raw),
            (IrType::I16, true) => e.movsx_r16(false, XS1, rb_raw),
            (IrType::I16, false) => e.movzx_r16(XS1, rb_raw),
            _ => unreachable!(),
        }
        e.cmp(false, XS0, XS1);
        return;
    }
    let is_64 = ty.is_64();
    let ra = x64_load_gp(locs[a.0 as usize], XS0, is_64, frame, buf);
    if let Some(c) = const_int_of(func, b).filter(|&c| !is_64 || i32::try_from(c).is_ok()) {
        X64Enc::new(buf).cmp_imm(is_64, ra, c as i32);
    } else {
        let rb = x64_load_gp(locs[b.0 as usize], XS1, is_64, frame, buf);
        X64Enc::new(buf).cmp(is_64, ra, rb);
    }
}

fn icmp_to_x64(c: ICmpCond) -> Cond {
    match c {
        ICmpCond::Eq => Cond::E,
        ICmpCond::Ne => Cond::Ne,
        ICmpCond::Slt => Cond::L,
        ICmpCond::Sle => Cond::Le,
        ICmpCond::Sgt => Cond::G,
        ICmpCond::Sge => Cond::Ge,
        ICmpCond::Ult => Cond::B,
        ICmpCond::Ule => Cond::Be,
        ICmpCond::Ugt => Cond::A,
        ICmpCond::Uge => Cond::Ae,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x64_gp_and_special_reg_edge_cases() {
        let mut buf = CodeBuf::new();
        let mut e = X64Enc::new(&mut buf);
        e.push(Gpr::RBP); // 55
        e.mov(true, Gpr::RBP, Gpr::RSP); // 48 89 E5
        e.sub_imm(true, Gpr::RSP, 32); // 48 83 EC 20
        e.load(true, Gpr::RAX, Mem::base_disp(Gpr::RSP, 0)); // 48 8B 04 24 (mandatory SIB!)
        e.load(true, Gpr::R8, Mem::base_disp(Gpr::RBP, 0)); // 4C 8B 45 00 (mandatory disp8!)
        e.load(true, Gpr::R9, Mem::base_disp(Gpr::R12, 16)); // 4D 8B 4C 24 10
        e.load(true, Gpr::R10, Mem::base_disp(Gpr::R13, 0)); // 4D 8B 55 00
        e.lea(Gpr::RAX, Mem::sib(Gpr::RDI, Gpr::RSI, 4, 8)); // 48 8D 44 B7 08
        e.setcc(Cond::Le, Gpr::RSI); // 40 0F 9E C6 (REX needed for SIL!)
        e.movzx_r8(Gpr::RAX, Gpr::RSI); // 40 0F B6 C6
        e.ret(); // C3

        assert_eq!(
            buf.bytes(),
            &[
                0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0x04, 0x24, 0x4C, 0x8B,
                0x45, 0x00, 0x4D, 0x8B, 0x4C, 0x24, 0x10, 0x4D, 0x8B, 0x55, 0x00, 0x48, 0x8D, 0x44,
                0xB7, 0x08, 0x40, 0x0F, 0x9E, 0xC6, 0x40, 0x0F, 0xB6, 0xC6, 0xC3,
            ]
        );
    }

    #[test]
    fn x64_sse2_and_branch_fixups() {
        let mut buf = CodeBuf::new();
        let l_end = buf.new_label();
        {
            let mut e = X64Enc::new(&mut buf);
            e.addfp(true, Xmm::XMM0, Xmm::XMM1); // F2 0F 58 C1
            e.mulfp(true, Xmm::XMM8, Xmm::XMM15); // F2 45 0F 59 C7
            e.jcc(Cond::E, l_end); // 0F 84 <+1>
            e.ud2(); // 0F 0B (2 bytes -> disp = +2)
        }
        buf.bind_label(l_end);
        {
            let mut e = X64Enc::new(&mut buf);
            e.ret();
        }
        buf.finish_labels().unwrap();

        assert_eq!(
            buf.bytes(),
            &[
                0xF2, 0x0F, 0x58, 0xC1, 0xF2, 0x45, 0x0F, 0x59, 0xC7, 0x0F, 0x84, 0x02, 0x00, 0x00,
                0x00, 0x0F, 0x0B, 0xC3,
            ]
        );
    }

    #[test]
    fn magic_udiv32_exact_for_all_divisors() {
        let mut divisors: Vec<u32> = (3u32..=1024).filter(|d| !d.is_power_of_two()).collect();
        divisors.extend_from_slice(&[44100, 48000, 65535, 65537, 1_000_000, u32::MAX - 1, u32::MAX]);
        for d in divisors {
            let (mult, shift, needs_add) = super::magic_udiv32(d);
            let test_xs = [
                0u32,
                1,
                d - 1,
                d,
                d.saturating_add(1),
                d.saturating_mul(2).saturating_sub(1),
                d.saturating_mul(2),
                u32::MAX / 2,
                u32::MAX - 1,
                u32::MAX,
            ];
            for x in test_xs {
                let x64 = x as u64;
                let prod = x64.wrapping_mul(mult as u64);
                let q = if needs_add {
                    ((prod >> 32).wrapping_add(x64)) >> shift
                } else {
                    prod >> shift
                } as u32;
                assert_eq!(q, x / d, "magic_udiv32 failed for {x} / {d}");
            }
        }
    }
}

/// Exact Granlund-Montgomery multiplier for unsigned 32-bit division by `d >= 3` (non-power-of-2),
/// using 64-bit arithmetic with zero overflow and zero `div` instructions:
/// - `needs_add == false`: `q = ((x as u64) * (mult as u64)) >> shift`
/// - `needs_add == true`:  `q = ((((x as u64) * (mult as u64)) >> 32) + (x as u64)) >> shift`
#[inline]
pub(crate) const fn magic_udiv32(d: u32) -> (u32, u8, bool) {
    let k = 32 - d.leading_zeros();
    let d128 = d as u128;
    let s1 = 31 + k;
    let p1 = 1u128 << s1;
    let rem1 = p1 % d128;
    let r1 = if rem1 == 0 { 0 } else { d128 - rem1 };
    if r1 * (u32::MAX as u128) < p1 {
        let m1 = (p1 + r1) / d128;
        if m1 <= u32::MAX as u128 {
            return (m1 as u32, s1 as u8, false);
        }
    }
    let s2 = 32 + k;
    let p2 = 1u128 << s2;
    let m2 = (p2 + d128 - 1) / d128;
    let m_lo = (m2 - (1u128 << 32)) as u32;
    (m_lo, k as u8, true)
}
