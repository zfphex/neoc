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

    fn sse_rr(&mut self, is_f64: bool, op: u8, dst: Xmm, src: Xmm) {
        self.buf.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, op]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
    }

    pub fn movfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_rr(is_f64, 0x10, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "movsd" } else { "movss" }, dst.name(), src.name());
    }
    pub fn addfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_rr(is_f64, 0x58, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "addsd" } else { "addss" }, dst.name(), src.name());
    }
    pub fn subfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_rr(is_f64, 0x5C, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "subsd" } else { "subss" }, dst.name(), src.name());
    }
    pub fn mulfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_rr(is_f64, 0x59, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "mulsd" } else { "mulss" }, dst.name(), src.name());
    }
    pub fn divfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_rr(is_f64, 0x5E, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "divsd" } else { "divss" }, dst.name(), src.name());
    }
    pub fn minfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_rr(is_f64, 0x5D, dst, src);
        asm!(self, "{} {}, {}", if is_f64 { "minsd" } else { "minss" }, dst.name(), src.name());
    }
    pub fn maxfp(&mut self, is_f64: bool, dst: Xmm, src: Xmm) {
        self.sse_rr(is_f64, 0x5F, dst, src);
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

    pub fn pcmpgtd(&mut self, dst: Xmm, src: Xmm) {
        self.buf.emit_u8(0x66);
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x66]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "pcmpgtd {}, {}", dst.name(), src.name());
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

    pub fn andnps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_rex(false, dst.hi(), false, src.hi());
        self.buf.emit_bytes(&[0x0F, 0x55]);
        self.emit_modrm(0b11, dst.low3(), src.low3());
        asm!(self, "andnps {}, {}", dst.name(), src.name());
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
#[cfg(windows)]
const XFS0: Xmm = Xmm(4);
#[cfg(windows)]
const XFS1: Xmm = Xmm(5);
#[cfg(not(windows))]
const XFS0: Xmm = Xmm(14);
#[cfg(not(windows))]
const XFS1: Xmm = Xmm(15);

pub fn emit_x64(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    frame: &FramePlan,
    cfg: &OptConfig,
    buf: &mut CodeBuf,
) -> Result<(), String> {
    emit_x64_with_mode(func, target, alloc, frame, cfg, false, buf)
}

pub fn emit_x64_with_mode(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    frame: &FramePlan,
    cfg: &OptConfig,
    aot: bool,
    buf: &mut CodeBuf,
) -> Result<(), String> {
    buf.clear();
    let nblocks = func.blocks.len();
    let mut labels = Vec::with_capacity(nblocks);
    for _ in 0..nblocks {
        labels.push(buf.new_label());
    }

    let nvals = func.value_types.len();
    let mut const_ints = vec![None; nvals];
    let mut vsplat_consts = vec![None; nvals];
    for inst in &func.insts {
        if inst.dst != ValueId::NONE {
            match inst.op {
                Op::ConstInt(c) => const_ints[inst.dst.0 as usize] = Some(c),
                Op::VSplat(s) => vsplat_consts[inst.dst.0 as usize] = const_ints[s.0 as usize],
                _ => {}
            }
        }
    }
    let mut use_counts = vec![0u32; nvals];
    let mut folded_uses = vec![0u32; nvals];
    for b in &func.blocks {
        for inst in &func.insts[b.insts_range()] {
            func.for_each_op_use(inst.op, |u| use_counts[u.0 as usize] += 1);
            let is_64 = inst.ty.is_64();
            let fits_i32 = |c: i64| !is_64 || i32::try_from(c).is_ok();
            match inst.op {
                Op::Add(a, b) | Op::And(a, b) | Op::Or(a, b) | Op::Xor(a, b) => {
                    if const_ints[b.0 as usize].is_some_and(fits_i32) {
                        folded_uses[b.0 as usize] += 1;
                    } else if const_ints[a.0 as usize].is_some_and(fits_i32) {
                        folded_uses[a.0 as usize] += 1;
                    }
                }
                Op::Sub(_, b) => {
                    if const_ints[b.0 as usize].is_some_and(fits_i32) {
                        folded_uses[b.0 as usize] += 1;
                    }
                }
                Op::ICmp(_, a, b) => {
                    let a_64 = func.val_ty(a).is_64();
                    if const_ints[b.0 as usize].is_some_and(|c| !a_64 || i32::try_from(c).is_ok()) {
                        folded_uses[b.0 as usize] += 1;
                    }
                }
                Op::Shl(_, b) | Op::LShr(_, b) | Op::AShr(_, b) => {
                    if const_ints[b.0 as usize].is_some() {
                        folded_uses[b.0 as usize] += 1;
                    }
                }
                Op::Mul(a, b) => {
                    let fits_mul_imm = |c: i64| !is_64 || i32::try_from(c).is_ok();
                    if const_ints[b.0 as usize].is_some_and(fits_mul_imm) {
                        folded_uses[b.0 as usize] += 1;
                    } else if const_ints[a.0 as usize].is_some_and(fits_mul_imm) {
                        folded_uses[a.0 as usize] += 1;
                    }
                }
                _ => {}
            }
        }
        func.for_each_term_use(b.term, |u| use_counts[u.0 as usize] += 1);
    }

    // Compute exact 16-byte aligned RSP adjustment:
    // On entry, `call` pushed an 8-byte return address (RSP ≡ 8 mod 16).
    // Pushing `saved_gp.len()` registers changes parity; add 8 if even so RSP ≡ 0 mod 16.
    let pushed = frame.saved_gp.len();
    let align_pad = if pushed % 2 == 0 { 8u32 } else { 0u32 };
    let sp_sub = if frame.omit_frame {
        0
    } else {
        frame.stack_size + align_pad
    };

    let mut order = Vec::with_capacity(nblocks);
    if let Some(sw) = frame.shrink_wrap {
        order.push(0);
        order.push(sw.fast_exit_bb.0 as usize);
        order.push(sw.slow_entry_bb.0 as usize);
        for bi in 1..nblocks {
            if bi != sw.fast_exit_bb.0 as usize && bi != sw.slow_entry_bb.0 as usize {
                order.push(bi);
            }
        }
    } else if cfg.peephole && nblocks > 2 && !alloc.block_order.is_empty() {
        for &b in &alloc.block_order {
            let bi = b as usize;
            if !matches!(func.blocks[bi].term, Term::Unreachable | Term::None) {
                order.push(bi);
            }
        }
        for &b in &alloc.block_order {
            let bi = b as usize;
            if matches!(func.blocks[bi].term, Term::Unreachable | Term::None) {
                order.push(bi);
            }
        }
    } else {
        for bi in 0..nblocks {
            order.push(bi);
        }
    }

    let mut tmp_copies: Vec<(Loc, Loc, IrType)> = Vec::new();
    let mut resolved: Vec<CopyMove> = Vec::new();

    let mut pre_prologue_alloc_locs = Vec::new();
    if frame.shrink_wrap.is_some() {
        pre_prologue_alloc_locs = alloc.locs.clone();
        let entry = &func.blocks[0];
        let mut gp_i = 0usize;
        let mut fp_i = 0usize;
        let mut pos = 0usize;
        for &pv in &func.block_params[entry.params_range()] {
            let ty = func.val_ty(pv);
            if cfg!(windows) {
                match TargetDesc::reg_class(ty) {
                    Some(RegClass::Gp) => {
                        pre_prologue_alloc_locs[pv.0 as usize] =
                            Loc::Reg(PReg(target.gp_args[pos]));
                        pos += 1;
                    }
                    Some(RegClass::Fp) => {
                        pre_prologue_alloc_locs[pv.0 as usize] =
                            Loc::Reg(PReg(target.fp_args[pos]));
                        pos += 1;
                    }
                    None => {}
                }
            } else {
                match TargetDesc::reg_class(ty) {
                    Some(RegClass::Gp) => {
                        pre_prologue_alloc_locs[pv.0 as usize] =
                            Loc::Reg(PReg(target.gp_args[gp_i]));
                        gp_i += 1;
                    }
                    Some(RegClass::Fp) => {
                        pre_prologue_alloc_locs[pv.0 as usize] =
                            Loc::Reg(PReg(target.fp_args[fp_i]));
                        fp_i += 1;
                    }
                    None => {}
                }
            }
        }
    }

    let caller_arg_base = (sp_sub + (frame.saved_gp.len() as u32) * 8 + 8) as i32;
    let emit_entry_moves = |tmp_copies: &mut Vec<(Loc, Loc, IrType)>,
                            resolved: &mut Vec<CopyMove>,
                            buf: &mut CodeBuf| {
        let entry = &func.blocks[0];
        tmp_copies.clear();
        let mut stack_loads: Vec<(Loc, i32, IrType)> = Vec::new();
        let mut gp_i = 0usize;
        let mut fp_i = 0usize;
        let mut pos = 0usize;
        let mut stack_i = 0i32;
        for &pv in &func.block_params[entry.params_range()] {
            let dst = alloc.loc(pv);
            let ty = func.val_ty(pv);
            if cfg!(windows) {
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
                } else if dst != Loc::None {
                    stack_loads.push((dst, caller_arg_base + (pos as i32) * 8, ty));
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
                                stack_loads.push((dst, caller_arg_base + stack_i * 8, ty));
                            }
                            stack_i += 1;
                        }
                    }
                    Some(RegClass::Fp) => {
                        if fp_i < target.fp_args.len() {
                            tmp_copies.push((dst, Loc::Reg(PReg(target.fp_args[fp_i])), ty));
                            fp_i += 1;
                        } else {
                            if dst != Loc::None {
                                stack_loads.push((dst, caller_arg_base + stack_i * 8, ty));
                            }
                            stack_i += 1;
                        }
                    }
                    None => continue,
                }
            }
        }
        resolve_parallel_copies(tmp_copies, PReg(XS0.0), PReg(XFS0.0), resolved);
        for &mv in resolved.iter() {
            emit_x64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
        }
        for (dst, off, ty) in stack_loads {
            let mem = Mem::base_disp(Gpr::RSP, off);
            if matches!(ty, IrType::V128(_)) {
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
    };

    if frame.shrink_wrap.is_none() {
        if !frame.omit_frame {
            emit_x64_prologue(frame, sp_sub, buf);
        }
        emit_entry_moves(&mut tmp_copies, &mut resolved, buf);
    }

    for (ord_idx, &bi) in order.iter().enumerate() {
        let next_bb = order.get(ord_idx + 1).copied();
        buf.bind_label(labels[bi]);

        let is_fast_exit = frame
            .shrink_wrap
            .is_some_and(|sw| sw.fast_exit_bb.0 as usize == bi);
        let is_pre_prologue = frame.shrink_wrap.is_some() && (bi == 0 || is_fast_exit);
        if frame
            .shrink_wrap
            .is_some_and(|sw| sw.slow_entry_bb.0 as usize == bi)
        {
            emit_x64_prologue(frame, sp_sub, buf);
            emit_entry_moves(&mut tmp_copies, &mut resolved, buf);
        }

        let view_alloc = RegAllocation {
            locs: if is_pre_prologue {
                pre_prologue_alloc_locs.clone()
            } else {
                Vec::new()
            },
            remats: Vec::new(),
            intervals: Vec::new(),
            block_order: Vec::new(),
            num_spills: alloc.num_spills,
            used_callee_gp: Vec::new(),
            used_callee_fp: Vec::new(),
            has_calls: alloc.has_calls,
            has_v128: alloc.has_v128,
            has_v256: alloc.has_v256,
            max_out_bytes: alloc.max_out_bytes,
        };
        let cur_alloc = if is_pre_prologue { &view_alloc } else { alloc };

        let b = &func.blocks[bi];
        let range = b.insts_range();
        let mut fused_br: Option<(usize, ICmpCond, ValueId, ValueId)> = None;
        if cfg.addr_folding {
            if let Term::BrIf { cond, .. } = b.term {
                if use_counts[cond.0 as usize] == 1 {
                    for ci in range.clone().rev() {
                        let op = func.insts[ci].op;
                        if !matches!(op, Op::Nop) {
                            if let Op::ICmp(cc, a, b) = op {
                                if func.insts[ci].dst == cond {
                                    fused_br = Some((ci, cc, a, b));
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
        let mut ii = range.start;
        while ii < range.end {
            let cur_ii = ii;
            ii += 1;
            if let Some((ci, ..)) = fused_br {
                if cur_ii == ci {
                    continue;
                }
            }
            let inst = func.insts[cur_ii];
            if matches!(inst.op, Op::ConstInt(_))
                && inst.dst != ValueId::NONE
                && use_counts[inst.dst.0 as usize] > 0
                && folded_uses[inst.dst.0 as usize] == use_counts[inst.dst.0 as usize]
            {
                continue;
            }
            if cfg.addr_folding && ii < range.end {
                if let Op::ICmp(cc, ca, cb) = inst.op {
                    if inst.dst != ValueId::NONE && use_counts[inst.dst.0 as usize] == 1 {
                        let sel = func.insts[ii];
                        if let Op::Select { cond, a: sa, b: sb } = sel.op {
                            if cond == inst.dst
                                && matches!(cur_alloc.loc(sa), Loc::Reg(_))
                                && matches!(cur_alloc.loc(sb), Loc::Reg(_))
                            {
                                if buf.inspect_enabled() {
                                    let (sp, orig) = func.inst_meta.get(ii).copied().unwrap_or((
                                        crate::span::Span::DUMMY,
                                        crate::link::OriginTag::UserWork,
                                    ));
                                    buf.set_inspect_ctx(ii as u32, sp, orig);
                                }
                                ii += 1;
                                let dst_loc = cur_alloc.loc(sel.dst);
                                let sel_64 = matches!(sel.ty, IrType::I64 | IrType::Ptr);
                                emit_x64_cmp_operands(
                                    func,
                                    cur_alloc,
                                    frame,
                                    cc,
                                    ca,
                                    cb,
                                    &const_ints,
                                    buf,
                                );
                                let ra = x64_load_gp(cur_alloc.loc(sa), XS1, sel_64, frame, buf);
                                let rb = x64_load_gp(cur_alloc.loc(sb), XS0, sel_64, frame, buf);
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
            if cfg.addr_folding && cur_ii + 2 < range.end {
                let shl_info = match inst.op {
                    Op::Shl(idx, sh)
                        if inst.dst != ValueId::NONE && use_counts[inst.dst.0 as usize] == 1 =>
                    {
                        match const_ints[sh.0 as usize] {
                            Some(1) => Some((idx, 2u8)),
                            Some(2) => Some((idx, 4u8)),
                            Some(3) => Some((idx, 8u8)),
                            _ => None,
                        }
                    }
                    Op::Mul(a, b)
                        if inst.dst != ValueId::NONE && use_counts[inst.dst.0 as usize] == 1 =>
                    {
                        match (const_ints[a.0 as usize], const_ints[b.0 as usize]) {
                            (_, Some(2)) => Some((a, 2u8)),
                            (_, Some(4)) => Some((a, 4u8)),
                            (_, Some(8)) => Some((a, 8u8)),
                            (Some(2), _) => Some((b, 2u8)),
                            (Some(4), _) => Some((b, 4u8)),
                            (Some(8), _) => Some((b, 8u8)),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some((idx, scale)) = shl_info {
                    let i1 = func.insts[cur_ii + 1];
                    let base_opt = match i1.op {
                        Op::Add(a, b)
                            if i1.dst != ValueId::NONE && use_counts[i1.dst.0 as usize] == 1 =>
                        {
                            if b == inst.dst {
                                Some(a)
                            } else if a == inst.dst {
                                Some(b)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(base) = base_opt {
                        let i2 = func.insts[cur_ii + 2];
                        let ptr_matches = match i2.op {
                            Op::Load { ptr, .. }
                            | Op::Store { ptr, .. }
                            | Op::VLoad { ptr, .. }
                            | Op::VStore { ptr, .. } => ptr == i1.dst,
                            _ => false,
                        };
                        if ptr_matches {
                            if let (Loc::Reg(rb), Loc::Reg(ri)) =
                                (cur_alloc.loc(base), cur_alloc.loc(idx))
                            {
                                let gb = Gpr(rb.0);
                                let gi = Gpr(ri.0);
                                if gi != Gpr::RSP && func.val_ty(idx).is_64() {
                                    let mem_ii = cur_ii + 2;
                                    if buf.inspect_enabled() {
                                        let (sp, orig) =
                                            func.inst_meta.get(mem_ii).copied().unwrap_or((
                                                crate::span::Span::DUMMY,
                                                crate::link::OriginTag::UserWork,
                                            ));
                                        buf.set_inspect_ctx(mem_ii as u32, sp, orig);
                                    }
                                    ii = cur_ii + 3;
                                    emit_x64_inst(
                                        func,
                                        target,
                                        cur_alloc,
                                        frame,
                                        cfg,
                                        aot,
                                        i2,
                                        &const_ints,
                                        &vsplat_consts,
                                        Some((gb, gi, scale)),
                                        &mut tmp_copies,
                                        &mut resolved,
                                        buf,
                                    );
                                    continue;
                                }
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
            if cfg.addr_folding && matches!(inst.op, Op::UDiv(..) | Op::SDiv(..)) {
                let mut scan = ii;
                while scan < range.end {
                    let s = func.insts[scan];
                    let folded_const = matches!(s.op, Op::ConstInt(_))
                        && s.dst != ValueId::NONE
                        && use_counts[s.dst.0 as usize] > 0
                        && folded_uses[s.dst.0 as usize] == use_counts[s.dst.0 as usize];
                    if matches!(s.op, Op::Nop) || folded_const {
                        scan += 1;
                    } else {
                        break;
                    }
                }
                if scan < range.end {
                    let next = func.insts[scan];
                    let pair_match = match (inst.op, next.op) {
                        (Op::UDiv(a1, b1), Op::URem(a2, b2)) => {
                            a1 == a2 && b1 == b2 && inst.ty == next.ty
                        }
                        (Op::SDiv(a1, b1), Op::SRem(a2, b2)) => {
                            a1 == a2 && b1 == b2 && inst.ty == next.ty
                        }
                        _ => false,
                    };
                    if pair_match {
                        let (a, b) = match inst.op {
                            Op::UDiv(a, b) | Op::SDiv(a, b) => (a, b),
                            _ => unreachable!(),
                        };
                        let is_64 = inst.ty.is_64();
                        let ra = x64_load_gp(cur_alloc.loc(a), XS0, is_64, frame, buf);
                        let rb = x64_load_gp(cur_alloc.loc(b), XS1, is_64, frame, buf);
                        {
                            let mut e = X64Enc::new(buf);
                            e.mov(is_64, XS1, rb);
                            e.mov(is_64, XS0, ra);
                            e.push(Gpr::RAX);
                            e.push(Gpr::RDX);
                            e.mov(is_64, Gpr::RAX, XS0);
                            if matches!(inst.op, Op::SDiv(..)) {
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
                        let q_loc = cur_alloc.loc(inst.dst);
                        let r_loc = cur_alloc.loc(next.dst);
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
            if matches!(inst.op, Op::Call { .. } | Op::CallIndirect { .. }) {
                let mut scan = ii;
                while scan < range.end && matches!(func.insts[scan].op, Op::Nop) {
                    scan += 1;
                }
                if scan < range.end && matches!(func.insts[scan].op, Op::CallRet(_)) {
                    let mut call_no_dst = inst;
                    call_no_dst.dst = ValueId::NONE;
                    emit_x64_inst(
                        func,
                        target,
                        cur_alloc,
                        frame,
                        cfg,
                        aot,
                        call_no_dst,
                        &const_ints,
                        &vsplat_consts,
                        None,
                        &mut tmp_copies,
                        &mut resolved,
                        buf,
                    );
                    tmp_copies.clear();
                    let mut gp_i = 0usize;
                    let mut fp_i = 0usize;
                    let ret0_loc = match TargetDesc::reg_class(inst.ty) {
                        Some(RegClass::Gp) => {
                            let r = PReg(target.gp_rets[gp_i]);
                            gp_i += 1;
                            if inst.dst != ValueId::NONE && cur_alloc.loc(inst.dst) != Loc::None {
                                let gr = Gpr(r.0);
                                match inst.ty {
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
                        let dst_loc = cur_alloc.loc(inst.dst);
                        if dst_loc != Loc::None {
                            tmp_copies.push((dst_loc, ret0_loc, inst.ty));
                        }
                    }
                    ii = scan;
                    while ii < range.end {
                        let rinst = func.insts[ii];
                        if matches!(rinst.op, Op::Nop) {
                            ii += 1;
                            continue;
                        }
                        let Op::CallRet(_) = rinst.op else {
                            break;
                        };
                        let rloc = match TargetDesc::reg_class(rinst.ty) {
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
                            let dloc = cur_alloc.loc(rinst.dst);
                            if dloc != Loc::None {
                                tmp_copies.push((dloc, rloc, rinst.ty));
                            }
                        }
                        ii += 1;
                    }
                    resolve_parallel_copies(&tmp_copies, PReg(XS0.0), PReg(XFS0.0), &mut resolved);
                    for &mv in &resolved {
                        emit_x64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
                    }
                    continue;
                }
            }
            emit_x64_inst(
                func,
                target,
                cur_alloc,
                frame,
                cfg,
                aot,
                inst,
                &const_ints,
                &vsplat_consts,
                None,
                &mut tmp_copies,
                &mut resolved,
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
                    tmp_copies.clear();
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
                        tmp_copies.push((ret_loc, cur_alloc.loc(v), ty));
                    }
                    resolve_parallel_copies(&tmp_copies, PReg(XS0.0), PReg(XFS0.0), &mut resolved);
                    for &mv in &resolved {
                        emit_x64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
                    }
                }
                let need_vzeroupper = if alloc.has_v256 {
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
                    emit_x64_epilogue(frame, sp_sub, buf);
                }
                X64Enc::new(buf).ret();
            }
            Term::TailCall {
                target_fn,
                args,
                call_conv,
            } => {
                emit_x64_call_args(
                    func,
                    target,
                    cur_alloc,
                    frame,
                    cfg,
                    args,
                    None,
                    call_conv,
                    &mut tmp_copies,
                    &mut resolved,
                    buf,
                );
                if alloc.has_v256 {
                    X64Enc::new(buf).vzeroupper();
                }
                if !frame.omit_frame && !is_fast_exit {
                    emit_x64_epilogue(frame, sp_sub, buf);
                }
                X64Enc::new(buf).jmp_reloc(target_fn);
            }
            Term::Br { target: tb, args } => {
                emit_x64_edge_copies(
                    func,
                    cur_alloc,
                    frame,
                    cfg,
                    tb,
                    args,
                    &mut tmp_copies,
                    &mut resolved,
                    buf,
                );
                if !(cfg.peephole && next_bb == Some(tb.0 as usize)) {
                    X64Enc::new(buf).jmp(labels[tb.0 as usize]);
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
                        emit_x64_cmp_operands(func, cur_alloc, frame, cc, a, b, &const_ints, buf);
                        X64Enc::new(buf).jcc(cond_x64, target_lbl);
                    } else {
                        let rc = x64_load_gp(cur_alloc.loc(cond), XS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.test(false, rc, rc);
                        e.jcc(if invert { Cond::E } else { Cond::Ne }, target_lbl);
                    }
                };

                if else_args.len == 0 && (then_args.len > 0 || next_bb != Some(else_bb.0 as usize)) {
                    emit_br_cond(buf, true, labels[else_bb.0 as usize]);
                    emit_x64_edge_copies(
                        func,
                        cur_alloc,
                        frame,
                        cfg,
                        then_bb,
                        then_args,
                        &mut tmp_copies,
                        &mut resolved,
                        buf,
                    );
                    if !(cfg.peephole && next_bb == Some(then_bb.0 as usize)) {
                        X64Enc::new(buf).jmp(labels[then_bb.0 as usize]);
                    }
                } else if then_args.len == 0 {
                    emit_br_cond(buf, false, labels[then_bb.0 as usize]);
                    emit_x64_edge_copies(
                        func,
                        cur_alloc,
                        frame,
                        cfg,
                        else_bb,
                        else_args,
                        &mut tmp_copies,
                        &mut resolved,
                        buf,
                    );
                    if !(cfg.peephole && next_bb == Some(else_bb.0 as usize)) {
                        X64Enc::new(buf).jmp(labels[else_bb.0 as usize]);
                    }
                } else {
                    let l_else_edge = buf.new_label();
                    emit_br_cond(buf, true, l_else_edge);
                    emit_x64_edge_copies(
                        func,
                        cur_alloc,
                        frame,
                        cfg,
                        then_bb,
                        then_args,
                        &mut tmp_copies,
                        &mut resolved,
                        buf,
                    );
                    X64Enc::new(buf).jmp(labels[then_bb.0 as usize]);
                    buf.bind_label(l_else_edge);
                    emit_x64_edge_copies(
                        func,
                        cur_alloc,
                        frame,
                        cfg,
                        else_bb,
                        else_args,
                        &mut tmp_copies,
                        &mut resolved,
                        buf,
                    );
                    if !(cfg.peephole && next_bb == Some(else_bb.0 as usize)) {
                        X64Enc::new(buf).jmp(labels[else_bb.0 as usize]);
                    }
                }
            }
        }
    }

    buf.finish_labels()
}

fn emit_x64_prologue(frame: &FramePlan, sp_sub: u32, buf: &mut CodeBuf) {
    let prev = buf.push_origin(crate::link::OriginTag::PrologueEpilogue, u16::MAX);
    let mut e = X64Enc::new(buf);
    for &r in &frame.saved_gp {
        e.push(Gpr(r.0));
    }
    if cfg!(windows) && sp_sub >= 4096 {
        let mut rem = sp_sub;
        while rem >= 4096 {
            e.sub_imm(true, Gpr::RSP, 4096);
            e.store(false, Mem::base_disp(Gpr::RSP, 0), Gpr::RAX);
            rem -= 4096;
        }
        if rem > 0 {
            e.sub_imm(true, Gpr::RSP, rem as i32);
        }
    } else if sp_sub > 0 {
        e.sub_imm(true, Gpr::RSP, sp_sub as i32);
    }
    for (i, &r) in frame.saved_fp.iter().enumerate() {
        e.movups_store(
            Mem::base_disp(Gpr::RSP, (frame.fp_save_base + i as u32 * 16) as i32),
            Xmm(r.0),
        );
    }
    buf.pop_origin(prev);
}

fn emit_x64_epilogue(frame: &FramePlan, sp_sub: u32, buf: &mut CodeBuf) {
    let prev = buf.push_origin(crate::link::OriginTag::PrologueEpilogue, u16::MAX);
    let mut e = X64Enc::new(buf);
    for (i, &r) in frame.saved_fp.iter().enumerate() {
        e.movups_load(
            Xmm(r.0),
            Mem::base_disp(Gpr::RSP, (frame.fp_save_base + i as u32 * 16) as i32),
        );
    }
    if sp_sub > 0 {
        e.add_imm(true, Gpr::RSP, sp_sub as i32);
    }
    for &r in frame.saved_gp.iter().rev() {
        e.pop(Gpr(r.0));
    }
    buf.pop_origin(prev);
}

#[allow(clippy::too_many_arguments)]
fn emit_x64_inst(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    frame: &FramePlan,
    cfg: &OptConfig,
    aot: bool,
    inst: Inst,
    const_ints: &[Option<i64>],
    vsplat_consts: &[Option<i64>],
    sib: Option<(Gpr, Gpr, u8)>,
    tmp_copies: &mut Vec<(Loc, Loc, IrType)>,
    resolved: &mut Vec<CopyMove>,
    buf: &mut CodeBuf,
) {
    let is_64 = inst.ty.is_64();
    let dst_loc = if inst.dst == ValueId::NONE {
        Loc::None
    } else {
        alloc.loc(inst.dst)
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
        Op::Copy(a) => emit_x64_move(dst_loc, alloc.loc(a), inst.ty, frame, cfg, buf),
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::And(a, b)
        | Op::Or(a, b)
        | Op::Xor(a, b) => {
            if let Op::Mul(ma, mb) = inst.op {
                let max_shift = if is_64 { 63u32 } else { 31u32 };
                let pow2 = match (const_ints[ma.0 as usize], const_ints[mb.0 as usize]) {
                    (_, Some(c)) if c > 0 && (c as u64).is_power_of_two() => {
                        let s = (c as u64).trailing_zeros();
                        (s > 0 && s <= max_shift).then_some((ma, s as u8))
                    }
                    (Some(c), _) if c > 0 && (c as u64).is_power_of_two() => {
                        let s = (c as u64).trailing_zeros();
                        (s > 0 && s <= max_shift).then_some((mb, s as u8))
                    }
                    _ => None,
                };
                if let Some((src, shift)) = pow2 {
                    let ra = x64_load_gp(alloc.loc(src), XS0, is_64, frame, buf);
                    let rd = x64_dst_gp(dst_loc, XS0);
                    let mut e = X64Enc::new(buf);
                    if rd != ra {
                        e.mov(is_64, rd, ra);
                    }
                    e.shl_imm(is_64, rd, shift);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                    return;
                }
                let imm_mul = match (const_ints[ma.0 as usize], const_ints[mb.0 as usize]) {
                    (_, Some(c)) if !is_64 || i32::try_from(c).is_ok() => Some((ma, c as i32)),
                    (Some(c), _) if !is_64 || i32::try_from(c).is_ok() => Some((mb, c as i32)),
                    _ => None,
                };
                if let Some((src, imm)) = imm_mul {
                    let ra = x64_load_gp(alloc.loc(src), XS0, is_64, frame, buf);
                    let rd = x64_dst_gp(dst_loc, XS0);
                    X64Enc::new(buf).imul_imm32(is_64, rd, ra, imm);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                    return;
                }
            } else {
                let fits_i32 = |c: i64| !is_64 || i32::try_from(c).is_ok();
                let imm_pair = match inst.op {
                    Op::Sub(sa, sb) => const_ints[sb.0 as usize]
                        .filter(|&c| fits_i32(c))
                        .map(|c| (sa, c as i32)),
                    _ => const_ints[b.0 as usize]
                        .filter(|&c| fits_i32(c))
                        .map(|c| (a, c as i32))
                        .or_else(|| {
                            const_ints[a.0 as usize]
                                .filter(|&c| fits_i32(c))
                                .map(|c| (b, c as i32))
                        }),
                };
                if let Some((src, imm)) = imm_pair {
                    let ra = x64_load_gp(alloc.loc(src), XS0, is_64, frame, buf);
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
            let ra = x64_load_gp(alloc.loc(a), XS0, is_64, frame, buf);
            let rb = x64_load_gp(alloc.loc(b), XS1, is_64, frame, buf);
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
            let ra = x64_load_gp(alloc.loc(a), XS0, is_64, frame, buf);
            let rb = x64_load_gp(alloc.loc(b), XS1, is_64, frame, buf);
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
            let ra = x64_load_gp(alloc.loc(a), XS0, is_64, frame, buf);
            let rb = x64_load_gp(alloc.loc(b), XS1, is_64, frame, buf);
            let mut e = X64Enc::new(buf);
            e.mov(is_64, XS1, rb);
            e.mov(is_64, XS0, ra);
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
            let want_rem = matches!(inst.op, Op::SRem(..) | Op::URem(..));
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
            if let Some(c) = const_ints[b.0 as usize] {
                let ra = x64_load_gp(alloc.loc(a), XS0, is_64, frame, buf);
                let rd = x64_dst_gp(dst_loc, XS0);
                let imm = (c as u64 & if is_64 { 63 } else { 31 }) as u8;
                let mut e = X64Enc::new(buf);
                if rd != ra {
                    e.mov(is_64, rd, ra);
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
            let ra = x64_load_gp(alloc.loc(a), XS0, is_64, frame, buf);
            let rb = x64_load_gp(alloc.loc(b), XS1, false, frame, buf);
            let mut e = X64Enc::new(buf);
            e.mov(is_64, XS0, ra);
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
            let ra = x64_load_gp(alloc.loc(a), XS0, is_64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            if rd != ra {
                e.mov(is_64, rd, ra);
            }
            e.neg(is_64, rd);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Not(a) => {
            let ra = x64_load_gp(alloc.loc(a), XS0, is_64, frame, buf);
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
            let ra = x64_load_gp(alloc.loc(a), XS0, src_64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            e.bsf(src_64, XS1, ra);
            e.mov_imm32(rd, if src_64 { 64 } else { 32 });
            e.cmovne(false, rd, XS1);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::Clz(a) => {
            let src_64 = func.val_ty(a).is_64();
            let ra = x64_load_gp(alloc.loc(a), XS0, src_64, frame, buf);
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
            let ra = x64_load_gp(alloc.loc(a), XS0, src_64, frame, buf);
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
            let xa = x64_load_fp(alloc.loc(a), XFS0, f64, frame, buf);
            let xb = x64_load_fp(alloc.loc(b), XFS1, f64, frame, buf);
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
            emit_x64_cmp_operands(func, alloc, frame, cc, a, b, const_ints, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            e.setcc(icmp_to_x64(cc), rd);
            e.movzx_r8(rd, rd);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::FCmp(cc, a, b) => {
            let f64 = func.val_ty(a) == IrType::F64;
            let xa = x64_load_fp(alloc.loc(a), XFS0, f64, frame, buf);
            let xb = x64_load_fp(alloc.loc(b), XFS1, f64, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            if f64 {
                e.ucomisd(xa, xb);
            } else {
                e.ucomiss(xa, xb);
            }
            e.setcc(fcmp_to_x64(cc), rd);
            e.movzx_r8(rd, rd);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::SExt(a) => {
            let src_ty = func.val_ty(a);
            let ra = x64_load_gp(alloc.loc(a), XS0, src_ty.is_64(), frame, buf);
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
            let ra = x64_load_gp(alloc.loc(a), XS0, src_ty.is_64(), frame, buf);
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
            let ra = x64_load_gp(alloc.loc(a), XS0, is_64, frame, buf);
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
            let ra = x64_load_gp(alloc.loc(src), XS0, src_ty.is_64(), frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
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
            e.cvtsi2fp(use_64, inst.ty == IrType::F64, xd, cvt_reg);
            x64_store_if_spilled_fp(dst_loc, xd, inst.ty == IrType::F64, frame, buf);
        }
        Op::FloatToInt { src, .. } => {
            let xa = x64_load_fp(
                alloc.loc(src),
                XFS0,
                func.val_ty(src) == IrType::F64,
                frame,
                buf,
            );
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).cvttfp2si(is_64, func.val_ty(src) == IrType::F64, rd, xa);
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
        Op::FnAddr(fid) => {
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).lea_rip_fn(rd, fid);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::RuntimeDataAddr(rd_sym) => match rd_sym {},
        Op::Load { ptr, offset } => {
            let mem = if let Some((gb, gi, sc)) = sib {
                Mem::sib(gb, gi, sc, offset)
            } else {
                let rp = x64_load_gp(alloc.loc(ptr), XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            if inst.ty.is_float() {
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
        Op::Store { ptr, offset, val } => {
            let mem = if let Some((gb, gi, sc)) = sib {
                Mem::sib(gb, gi, sc, offset)
            } else {
                let rp = x64_load_gp(alloc.loc(ptr), XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            let vty = func.val_ty(val);
            if vty.is_float() {
                let xv = x64_load_fp(alloc.loc(val), XFS0, vty == IrType::F64, frame, buf);
                X64Enc::new(buf).store_fp(vty == IrType::F64, mem, xv);
            } else {
                let rv = x64_load_gp(alloc.loc(val), XS1, vty.is_64(), frame, buf);
                match vty {
                    IrType::I8 => X64Enc::new(buf).store_u8(mem, rv),
                    IrType::I16 => X64Enc::new(buf).store_u16(mem, rv),
                    _ => X64Enc::new(buf).store(vty.is_64(), mem, rv),
                }
            }
        }
        Op::Memcpy { dst, src, size } => {
            let rd = x64_load_gp(alloc.loc(dst), XS0, true, frame, buf);
            let rs = x64_load_gp(alloc.loc(src), XS1, true, frame, buf);
            let mut e = X64Enc::new(buf);
            if rd != XS0 {
                e.mov(true, XS0, rd);
            }
            if rs != XS1 {
                e.mov(true, XS1, rs);
            }
            if size > 256 {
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
            } else {
                let mut off = 0i32;
                let sz = size as i32;
                while off + 16 <= sz {
                    e.movups_load(XFS0, Mem::base_disp(XS1, off));
                    e.movups_store(Mem::base_disp(XS0, off), XFS0);
                    off += 16;
                }
                if off < sz {
                    e.push(Gpr::RAX);
                    while off + 8 <= sz {
                        e.load(true, Gpr::RAX, Mem::base_disp(XS1, off));
                        e.store(true, Mem::base_disp(XS0, off), Gpr::RAX);
                        off += 8;
                    }
                    if off + 4 <= sz {
                        e.load(false, Gpr::RAX, Mem::base_disp(XS1, off));
                        e.store(false, Mem::base_disp(XS0, off), Gpr::RAX);
                        off += 4;
                    }
                    if off + 2 <= sz {
                        e.load_u16(Gpr::RAX, Mem::base_disp(XS1, off));
                        e.store_u16(Mem::base_disp(XS0, off), Gpr::RAX);
                        off += 2;
                    }
                    if off < sz {
                        e.load_u8(Gpr::RAX, Mem::base_disp(XS1, off));
                        e.store_u8(Mem::base_disp(XS0, off), Gpr::RAX);
                    }
                    e.pop(Gpr::RAX);
                }
            }
        }
        Op::MemZero { dst, size } => {
            let rd = x64_load_gp(alloc.loc(dst), XS0, true, frame, buf);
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
                emit_x64_move(dst_loc, ret_loc, inst.ty, frame, cfg, buf);
            }
        }
        Op::Call {
            target_fn,
            args,
            call_conv,
        } => {
            emit_x64_call_args(
                func, target, alloc, frame, cfg, args, None, call_conv, tmp_copies, resolved, buf,
            );
            if alloc.has_v256 {
                X64Enc::new(buf).vzeroupper();
            }
            X64Enc::new(buf).call_reloc(target_fn);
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
                emit_x64_move(dst_loc, ret_loc, inst.ty, frame, cfg, buf);
            }
        }
        Op::CallIndirect { callee, args } => {
            emit_x64_call_args(
                func,
                target,
                alloc,
                frame,
                cfg,
                args,
                Some((alloc.loc(callee), Gpr::RAX)),
                CallConv::Default,
                tmp_copies,
                resolved,
                buf,
            );
            if alloc.has_v256 {
                X64Enc::new(buf).vzeroupper();
            }
            X64Enc::new(buf).call_reg(Gpr::RAX);
            if inst.dst != ValueId::NONE && dst_loc != Loc::None {
                let ret_loc = match TargetDesc::reg_class(inst.ty) {
                    Some(RegClass::Gp) => {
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
                emit_x64_move(dst_loc, ret_loc, inst.ty, frame, cfg, buf);
            }
        }
        Op::CallRuntime { func: rt, args } => {
            emit_x64_call_args(
                func,
                target,
                alloc,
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
            if alloc.has_v256 {
                e.vzeroupper();
            }
            if aot {
                e.call_runtime_reloc(rt as u32);
            } else {
                e.mov_imm64(XS0, rt.addr() as u64);
                e.call_reg(XS0);
            }
            if inst.dst != ValueId::NONE && dst_loc != Loc::None {
                let ret_loc = match TargetDesc::reg_class(inst.ty) {
                    Some(RegClass::Gp) => {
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
                emit_x64_move(dst_loc, ret_loc, inst.ty, frame, cfg, buf);
            }
        }
        Op::VLoad { ptr, offset } => {
            let mem = if let Some((gb, gi, sc)) = sib {
                Mem::sib(gb, gi, sc, offset)
            } else {
                let rp = x64_load_gp(alloc.loc(ptr), XS0, true, frame, buf);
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
            let mem = if let Some((gb, gi, sc)) = sib {
                Mem::sib(gb, gi, sc, offset)
            } else {
                let rp = x64_load_gp(alloc.loc(ptr), XS0, true, frame, buf);
                Mem::base_disp(rp, offset)
            };
            if let IrType::V256(lane) = func.val_ty(val) {
                let xv = x64_load_v256(alloc.loc(val), XFS0, frame, buf);
                if lane.is_float() {
                    X64Enc::new(buf).vmovups256_store(mem, xv);
                } else {
                    X64Enc::new(buf).vmovdqu256_store(mem, xv);
                }
            } else {
                let xv = x64_load_v128(alloc.loc(val), XFS0, frame, buf);
                X64Enc::new(buf).movups_store(mem, xv);
            }
        }
        Op::VStreamStore {
            ptr,
            offset,
            val,
            aligned,
        } => {
            let rp = x64_load_gp(alloc.loc(ptr), XS0, true, frame, buf);
            if let IrType::V256(lane) = func.val_ty(val) {
                let xv = x64_load_v256(alloc.loc(val), XFS0, frame, buf);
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
            let xv = x64_load_v128(alloc.loc(val), XFS0, frame, buf);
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
        Op::LoadRelaxed64 { ptr, offset } => {
            let rp = x64_load_gp(alloc.loc(ptr), XS0, true, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            X64Enc::new(buf).load(true, rd, Mem::base_disp(rp, offset));
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::StoreRelaxed64 { ptr, offset, val } | Op::StoreRelease64 { ptr, offset, val } => {
            let rp = x64_load_gp(alloc.loc(ptr), XS0, true, frame, buf);
            let rv = x64_load_gp(alloc.loc(val), XS1, true, frame, buf);
            X64Enc::new(buf).store(true, Mem::base_disp(rp, offset), rv);
        }
        Op::AtomicOrRelaxed64 { ptr, offset, val } => {
            let rp = x64_load_gp(alloc.loc(ptr), XS0, true, frame, buf);
            let rv = x64_load_gp(alloc.loc(val), XS1, true, frame, buf);
            let mem = Mem::base_disp(rp, offset);
            let mut e = X64Enc::new(buf);
            e.buf.emit_u8(0xF0);
            e.emit_mem_op(true, &[0x09], rv.low3(), rv.hi(), mem);
            asm!(e, "lock or [{} + {}], {}", rp.name(true), offset, rv.name(true));
        }
        Op::Arm64UmlalLoU8 { .. }
        | Op::Arm64UmlalHiU8 { .. }
        | Op::Arm64ShrnLoU16 { .. }
        | Op::Arm64ShrnHiU16 { .. }
        | Op::Arm64Ld4U8 { .. }
        | Op::Arm64Ld4Lane { .. }
        | Op::Arm64St4U8 { .. } => {
            unreachable!("AArch64-only op reached x86-64 backend")
        }
        Op::VPermuteU8 { lut, idx, bounded } => {
            let xlut = x64_load_v128(alloc.loc(lut), XFS0, frame, buf);
            let xidx = x64_load_v128(alloc.loc(idx), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            // Pick `work` for lut copy (cannot alias xidx) and `tmp` for 0x70 splat (cannot alias work).
            let work = if xd != xidx && xd != XFS1 { xd } else { XFS0 };
            if work != xlut {
                e.movaps(work, xlut);
            }
            let idx_reg = if bounded {
                xidx
            } else {
                // Save xidx in memory-safe scratch: if xidx == XFS1, we can't overwrite XFS1 before paddusb,
                // so splat 0x70 into XFS1 only when xidx != XFS1; if xidx == XFS1, spill-free trick:
                // use Xmm(15) if free? No, xidx can be XFS1 only if idx was spilled, in which case we can
                // reload idx into XFS1 AFTER or just emit paddusb XFS1, [mem]—even simpler:
                // if xidx != XFS1, splat 0x70 into XFS1 and `paddusb XFS1, xidx`.
                // if xidx == XFS1, push 0x7070..70 onto stack (16B) and `paddusb XFS1, [rsp]`!
                e.mov_imm64(XS0, 0x7070_7070_7070_7070u64);
                if xidx != XFS1 {
                    // movq XFS1, XS0 (66 [REX.W] 0F 6E /r)
                    e.buf.emit_u8(0x66);
                    e.emit_rex(true, XFS1.hi(), false, XS0.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x6E);
                    e.emit_modrm(0b11, XFS1.low3(), XS0.low3());
                    // punpcklqdq XFS1, XFS1 (66 [REX] 0F 6C /r)
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, XFS1.hi(), false, XFS1.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x6C);
                    e.emit_modrm(0b11, XFS1.low3(), XFS1.low3());
                    // paddusb XFS1, xidx (66 [REX] 0F DC /r)
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, XFS1.hi(), false, xidx.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0xDC);
                    e.emit_modrm(0b11, XFS1.low3(), xidx.low3());
                } else {
                    // Push 16 bytes of 0x70 onto stack, `paddusb XFS1, [rsp]`, add rsp, 16
                    e.push(XS0);
                    e.push(XS0);
                    // paddusb XFS1, [rsp] (66 [REX] 0F DC /r, mod=00, rm=100, SIB=0x24)
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, XFS1.hi(), false, false);
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0xDC);
                    e.emit_modrm(0b00, XFS1.low3(), 0b100);
                    e.buf.emit_u8(0x24);
                    e.add_imm(true, Gpr::RSP, 16);
                }
                XFS1
            };
            // pshufb work, idx_reg (66 [REX] 0F 38 00 /r)
            e.buf.emit_u8(0x66);
            e.emit_rex(false, work.hi(), false, idx_reg.hi());
            e.buf.emit_u8(0x0F);
            e.buf.emit_u8(0x38);
            e.buf.emit_u8(0x00);
            e.emit_modrm(0b11, work.low3(), idx_reg.low3());
            asm!(e, "pshufb {}, {}", work.name(), idx_reg.name());
            if work != xd {
                e.movaps(xd, work);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VMoveMask(a) => {
            if let IrType::V256(lane) = func.val_ty(a) {
                let xa = x64_load_v256(alloc.loc(a), XFS0, frame, buf);
                let rd = x64_dst_gp(dst_loc, XS0);
                let mut e = X64Enc::new(buf);
                match lane {
                    V256Lane::F64x4 | V256Lane::I64x4 => {
                        e.emit_vex3(1, 1, true, false, rd.hi(), false, xa.hi(), 0);
                        e.buf.emit_u8(0x50);
                        e.emit_modrm(0b11, rd.low3(), xa.low3());
                        asm!(e, "vmovmskpd {}, {}", rd.name(false), xa.ymm_name());
                    }
                    V256Lane::I8x32 | V256Lane::I16x16 => {
                        e.emit_vex3(1, 1, true, false, rd.hi(), false, xa.hi(), 0);
                        e.buf.emit_u8(0xD7);
                        e.emit_modrm(0b11, rd.low3(), xa.low3());
                        asm!(e, "vpmovmskb {}, {}", rd.name(false), xa.ymm_name());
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
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            match func.val_ty(a) {
                IrType::V128(V128Lane::F64x2 | V128Lane::I64x2) => {
                    // movmskpd rd, xa  (66 [REX] 0F 50 /r)
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, rd.hi(), false, xa.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x50);
                    e.emit_modrm(0b11, rd.low3(), xa.low3());
                    asm!(e, "movmskpd {}, {}", rd.name(false), xa.name());
                }
                IrType::V128(V128Lane::I8x16) => {
                    // pmovmskb rd, xa  (66 [REX] 0F D7 /r)
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, rd.hi(), false, xa.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0xD7);
                    e.emit_modrm(0b11, rd.low3(), xa.low3());
                    asm!(e, "pmovmskb {}, {}", rd.name(false), xa.name());
                }
                IrType::V128(V128Lane::I16x8) => {
                    if xa != XFS0 {
                        e.movaps(XFS0, xa);
                    }
                    // psraw XFS0, 15  (66 [REX] 0F 71 /4 0F)
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, false, false, XFS0.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x71);
                    e.emit_modrm(0b11, 4, XFS0.low3());
                    e.buf.emit_u8(15);
                    asm!(e, "psraw {}, 15", XFS0.name());
                    // packsswb XFS0, XFS0  (66 [REX] 0F 63 /r)
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, XFS0.hi(), false, XFS0.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x63);
                    e.emit_modrm(0b11, XFS0.low3(), XFS0.low3());
                    asm!(e, "packsswb {}, {}", XFS0.name(), XFS0.name());
                    // pmovmskb rd, XFS0
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, rd.hi(), false, XFS0.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0xD7);
                    e.emit_modrm(0b11, rd.low3(), XFS0.low3());
                    asm!(e, "pmovmskb {}, {}", rd.name(false), XFS0.name());
                    // and rd, 0xFF
                    e.emit_rex(false, false, false, rd.hi());
                    e.buf.emit_u8(0x81);
                    e.emit_modrm(0b11, 4, rd.low3());
                    e.buf.emit_u32(0xFF);
                    asm!(e, "and {}, 0xff", rd.name(false));
                }
                _ => {
                    // movmskps rd, xa  ([REX] 0F 50 /r)
                    e.emit_rex(false, rd.hi(), false, xa.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x50);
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
                    V256Lane::F32x8 => match alloc.loc(a) {
                        Loc::Reg(r) => X64Enc::new(buf).vbroadcastss256(xd, Xmm(r.0)),
                        Loc::Spill(slot) => X64Enc::new(buf).vbroadcastss256_mem(
                            xd,
                            Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                        ),
                        Loc::Remat(_) => {
                            let xa = x64_load_fp(alloc.loc(a), XFS1, false, frame, buf);
                            X64Enc::new(buf).vbroadcastss256(xd, xa);
                        }
                        Loc::None => {}
                    },
                    V256Lane::F64x4 => match alloc.loc(a) {
                        Loc::Reg(r) => X64Enc::new(buf).vbroadcastsd256(xd, Xmm(r.0)),
                        Loc::Spill(slot) => X64Enc::new(buf).vbroadcastsd256_mem(
                            xd,
                            Mem::base_disp(Gpr::RSP, x64_spill_off(frame, slot)),
                        ),
                        Loc::Remat(_) => {
                            let xa = x64_load_fp(alloc.loc(a), XFS1, true, frame, buf);
                            X64Enc::new(buf).vbroadcastsd256(xd, xa);
                        }
                        Loc::None => {}
                    },
                    V256Lane::I8x32 => {
                        let ra = x64_load_gp(alloc.loc(a), XS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.vmovq_gx(xd, ra);
                        e.vpbroadcast256(0x78, "vpbroadcastb", xd, xd);
                    }
                    V256Lane::I16x16 => {
                        let ra = x64_load_gp(alloc.loc(a), XS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.vmovq_gx(xd, ra);
                        e.vpbroadcast256(0x79, "vpbroadcastw", xd, xd);
                    }
                    V256Lane::I32x8 => {
                        let ra = x64_load_gp(alloc.loc(a), XS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.vmovq_gx(xd, ra);
                        e.vpbroadcast256(0x58, "vpbroadcastd", xd, xd);
                    }
                    V256Lane::I64x4 => {
                        let ra = x64_load_gp(alloc.loc(a), XS0, true, frame, buf);
                        let mut e = X64Enc::new(buf);
                        e.vmovq_gx(xd, ra);
                        e.vpbroadcast256(0x59, "vpbroadcastq", xd, xd);
                    }
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let emit_sse2_imm = |e: &mut X64Enc, mn: &str, opcode: u8, dst: Xmm, src: Xmm, imm: u8| {
                e.buf.emit_u8(0x66);
                e.emit_rex(false, dst.hi(), false, src.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(opcode);
                e.emit_modrm(0b11, dst.low3(), src.low3());
                e.buf.emit_u8(imm);
                asm!(e, "{mn} {}, {}, 0x{:x}", dst.name(), src.name(), imm);
            };
            let emit_sse2_op = |e: &mut X64Enc, mn: &str, opcode: u8, dst: Xmm, src: Xmm| {
                e.buf.emit_u8(0x66);
                e.emit_rex(false, dst.hi(), false, src.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(opcode);
                e.emit_modrm(0b11, dst.low3(), src.low3());
                asm!(e, "{mn} {}, {}", dst.name(), src.name());
            };
            match inst.ty {
                IrType::V128(V128Lane::F64x2) => {
                    let xa = x64_load_fp(alloc.loc(a), XFS0, true, frame, buf);
                    let mut e = X64Enc::new(buf);
                    if xd != xa {
                        e.movaps(xd, xa);
                    }
                    // PUNPCKLQDQ xd, xd
                    emit_sse2_op(&mut e, "punpcklqdq", 0x6C, xd, xd);
                }
                IrType::V128(V128Lane::I64x2) => {
                    let ra = x64_load_gp(alloc.loc(a), XS0, true, frame, buf);
                    let mut e = X64Enc::new(buf);
                    e.movq_gx(xd, ra);
                    emit_sse2_op(&mut e, "punpcklqdq", 0x6C, xd, xd);
                }
                IrType::V128(V128Lane::I16x8) => {
                    let ra = x64_load_gp(alloc.loc(a), XS0, false, frame, buf);
                    let mut e = X64Enc::new(buf);
                    e.movq_gx(xd, ra);
                    // PSHUFLW xd, xd, 0x00 (F2 0F 70) + PSHUFD xd, xd, 0x00 (66 0F 70)
                    e.buf.emit_u8(0xF2);
                    e.emit_rex(false, xd.hi(), false, xd.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x70);
                    e.emit_modrm(0b11, xd.low3(), xd.low3());
                    e.buf.emit_u8(0x00);
                    asm!(e, "pshuflw {}, {}, 0x0", xd.name(), xd.name());
                    emit_sse2_imm(&mut e, "pshufd", 0x70, xd, xd, 0x00);
                }
                IrType::V128(V128Lane::I8x16) => {
                    let ra = x64_load_gp(alloc.loc(a), XS0, false, frame, buf);
                    let mut e = X64Enc::new(buf);
                    e.movq_gx(xd, ra);
                    // PUNPCKLBW xd, xd -> PUNPCKLWD xd, xd -> PSHUFD xd, xd, 0x00
                    emit_sse2_op(&mut e, "punpcklbw", 0x60, xd, xd);
                    emit_sse2_op(&mut e, "punpcklwd", 0x61, xd, xd);
                    emit_sse2_imm(&mut e, "pshufd", 0x70, xd, xd, 0x00);
                }
                _ => {
                    if func.val_ty(a).is_float() {
                        let xa = x64_load_fp(alloc.loc(a), XFS0, false, frame, buf);
                        let mut e = X64Enc::new(buf);
                        if xd != xa {
                            e.movaps(xd, xa);
                        }
                        e.shufps(xd, xd, 0x00);
                    } else {
                        let ra = x64_load_gp(alloc.loc(a), XS0, false, frame, buf);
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
                let xa = x64_load_v256(alloc.loc(a), XFS0, frame, buf);
                let xb = x64_load_v256(alloc.loc(b), XFS1, frame, buf);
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
                    _ => e.ud2(),
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            let xb = x64_load_v128(alloc.loc(b), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let work = if xd == xb && xd != xa { XFS0 } else { xd };
            let mut e = X64Enc::new(buf);
            if work != xa {
                e.movaps(work, xa);
            }
            let emit_sse2_op = |e: &mut X64Enc, mn: &str, opcode: u8, dst: Xmm, src: Xmm| {
                e.buf.emit_u8(0x66);
                e.emit_rex(false, dst.hi(), false, src.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(opcode);
                e.emit_modrm(0b11, dst.low3(), src.low3());
                asm!(e, "{mn} {}, {}", dst.name(), src.name());
            };
            match (inst.op, inst.ty) {
                (Op::VAdd(..), IrType::V128(V128Lane::F32x4)) => e.addps(work, xb),
                (Op::VSub(..), IrType::V128(V128Lane::F32x4)) => e.subps(work, xb),
                (Op::VMul(..), IrType::V128(V128Lane::F32x4)) => e.mulps(work, xb),
                (Op::VDiv(..), IrType::V128(V128Lane::F32x4)) => e.divps(work, xb),
                (Op::VAdd(..), IrType::V128(V128Lane::F64x2)) => emit_sse2_op(&mut e, "addpd", 0x58, work, xb),
                (Op::VSub(..), IrType::V128(V128Lane::F64x2)) => emit_sse2_op(&mut e, "subpd", 0x5C, work, xb),
                (Op::VMul(..), IrType::V128(V128Lane::F64x2)) => emit_sse2_op(&mut e, "mulpd", 0x59, work, xb),
                (Op::VDiv(..), IrType::V128(V128Lane::F64x2)) => emit_sse2_op(&mut e, "divpd", 0x5E, work, xb),
                (Op::VAdd(..), IrType::V128(V128Lane::I64x2)) => emit_sse2_op(&mut e, "paddq", 0xD4, work, xb),
                (Op::VSub(..), IrType::V128(V128Lane::I64x2)) => emit_sse2_op(&mut e, "psubq", 0xFB, work, xb),
                (Op::VAdd(..), IrType::V128(V128Lane::I8x16)) => emit_sse2_op(&mut e, "paddb", 0xFC, work, xb),
                (Op::VSub(..), IrType::V128(V128Lane::I8x16)) => emit_sse2_op(&mut e, "psubb", 0xF8, work, xb),
                (Op::VAdd(..), IrType::V128(V128Lane::I16x8)) => emit_sse2_op(&mut e, "paddw", 0xFD, work, xb),
                (Op::VSub(..), IrType::V128(V128Lane::I16x8)) => emit_sse2_op(&mut e, "psubw", 0xF9, work, xb),
                (Op::VMul(..), IrType::V128(V128Lane::I16x8)) =>
                    emit_sse2_op(&mut e, "pmullw", 0xD5, work, xb),
                (Op::VMul(..), IrType::V128(V128Lane::I32x4)) => {
                    // SSE4.1 PMULLD (66 0F 38 40)
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, work.hi(), false, xb.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x38);
                    e.buf.emit_u8(0x40);
                    e.emit_modrm(0b11, work.low3(), xb.low3());
                    asm!(e, "pmulld {}, {}", work.name(), xb.name());
                }
                (Op::VAdd(..), _) => e.paddd(work, xb),
                (Op::VSub(..), _) => e.psubd(work, xb),
                (Op::VUAddSat(..), IrType::V128(V128Lane::I8x16)) => emit_sse2_op(&mut e, "paddusb", 0xDC, work, xb),
                (Op::VSAddSat(..), IrType::V128(V128Lane::I8x16)) => emit_sse2_op(&mut e, "paddsb", 0xEC, work, xb),
                (Op::VUSubSat(..), IrType::V128(V128Lane::I8x16)) => emit_sse2_op(&mut e, "psubusb", 0xD8, work, xb),
                (Op::VSSubSat(..), IrType::V128(V128Lane::I8x16)) => emit_sse2_op(&mut e, "psubsb", 0xE8, work, xb),
                (Op::VUAddSat(..), IrType::V128(V128Lane::I16x8)) => emit_sse2_op(&mut e, "paddusw", 0xDD, work, xb),
                (Op::VSAddSat(..), IrType::V128(V128Lane::I16x8)) => emit_sse2_op(&mut e, "paddsw", 0xED, work, xb),
                (Op::VUSubSat(..), IrType::V128(V128Lane::I16x8)) => emit_sse2_op(&mut e, "psubusw", 0xD9, work, xb),
                (Op::VSSubSat(..), IrType::V128(V128Lane::I16x8)) => emit_sse2_op(&mut e, "psubsw", 0xE9, work, xb),
                _ => e.ud2(),
            }
            if work != xd {
                e.movaps(xd, work);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VNeg(a) => {
            if let IrType::V256(lane) = inst.ty {
                let xa = x64_load_v256(alloc.loc(a), XFS1, frame, buf);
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
            let xa = x64_load_v128(alloc.loc(a), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            let emit_sse2_op = |e: &mut X64Enc, mn: &str, opcode: u8, dst: Xmm, src: Xmm| {
                e.buf.emit_u8(0x66);
                e.emit_rex(false, dst.hi(), false, src.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(opcode);
                e.emit_modrm(0b11, dst.low3(), src.low3());
                asm!(e, "{mn} {}, {}", dst.name(), src.name());
            };
            e.xorps(XFS0, XFS0);
            match inst.ty {
                IrType::V128(V128Lane::F32x4) => e.subps(XFS0, xa),
                IrType::V128(V128Lane::F64x2) => emit_sse2_op(&mut e, "subpd", 0x5C, XFS0, xa),
                IrType::V128(V128Lane::I64x2) => emit_sse2_op(&mut e, "psubq", 0xFB, XFS0, xa),
                IrType::V128(V128Lane::I16x8) => emit_sse2_op(&mut e, "psubw", 0xF9, XFS0, xa),
                IrType::V128(V128Lane::I8x16) => emit_sse2_op(&mut e, "psubb", 0xF8, XFS0, xa),
                _ => e.psubd(XFS0, xa),
            }
            if xd != XFS0 {
                e.movaps(xd, XFS0);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VAnd(a, b) | Op::VOr(a, b) | Op::VXor(a, b) => {
            if matches!(inst.ty, IrType::V256(_)) {
                let xa = x64_load_v256(alloc.loc(a), XFS0, frame, buf);
                let xb = x64_load_v256(alloc.loc(b), XFS1, frame, buf);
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
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            let xb = x64_load_v128(alloc.loc(b), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let work = if xd == xb && xd != xa { XFS0 } else { xd };
            let mut e = X64Enc::new(buf);
            if work != xa {
                e.movaps(work, xa);
            }
            let is_fp_vec = matches!(inst.ty, IrType::V128(V128Lane::F32x4 | V128Lane::F64x2));
            if is_fp_vec {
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
                e.buf.emit_u8(0x66);
                e.emit_rex(false, work.hi(), false, xb.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(opc);
                e.emit_modrm(0b11, work.low3(), xb.low3());
                asm!(e, "{mn} {}, {}", work.name(), xb.name());
            }
            if work != xd {
                e.movaps(xd, work);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VNot(a) => {
            if matches!(inst.ty, IrType::V256(_)) {
                let xa = x64_load_v256(alloc.loc(a), XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                e.vex256_rrr(1, 1, 0x76, XFS0, XFS0, XFS0, "vpcmpeqd");
                e.vex256_rrr(1, 1, 0xEF, xd, XFS0, xa, "vpxor");
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(alloc.loc(a), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.pcmpeqd(XFS0, XFS0);
            e.xorps(XFS0, xa);
            if xd != XFS0 {
                e.movaps(xd, XFS0);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VShlImm(a, imm) | Op::VLShrImm(a, imm) | Op::VAShrImm(a, imm) => {
            if let IrType::V256(lane) = inst.ty {
                let (opc, mn, ext) = match (lane, inst.op) {
                    (V256Lane::I16x16, Op::VShlImm(..)) => (0x71u8, "vpsllw", 6u8),
                    (V256Lane::I16x16, Op::VLShrImm(..)) => (0x71, "vpsrlw", 2),
                    (V256Lane::I16x16, _) => (0x71, "vpsraw", 4),
                    (V256Lane::I64x4, Op::VShlImm(..)) => (0x73, "vpsllq", 6),
                    (V256Lane::I64x4, _) => (0x73, "vpsrlq", 2),
                    (_, Op::VShlImm(..)) => (0x72, "vpslld", 6),
                    (_, Op::VLShrImm(..)) => (0x72, "vpsrld", 2),
                    _ => (0x72, "vpsrad", 4),
                };
                let xa = x64_load_v256(alloc.loc(a), XFS0, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                X64Enc::new(buf).vex256_shift_imm(opc, ext, xd, xa, imm, mn);
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            if inst.ty == IrType::V128(V128Lane::I8x16) {
                let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                if xd != xa {
                    e.movaps(xd, xa);
                }
                if matches!(inst.op, Op::VAShrImm(..)) {
                    let s = imm.min(7);
                    if s > 0 {
                        // psrlw xd, s
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, false, false, xd.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0x71);
                        e.emit_modrm(0b11, 2, xd.low3());
                        e.buf.emit_u8(s);
                        asm!(e, "psrlw {}, {}", xd.name(), s);
                        // mask = (0xFF >> s) repeated in each byte; pand xd, XFS1
                        let m = 0xFFu8 >> s;
                        e.mov_imm32(XS0, u32::from_ne_bytes([m, m, m, m]));
                        e.movq_gx(XFS1, XS0);
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, XFS1.hi(), false, XFS1.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0x70);
                        e.emit_modrm(0b11, XFS1.low3(), XFS1.low3());
                        e.buf.emit_u8(0x00);
                        asm!(e, "pshufd {}, {}, 0x0", XFS1.name(), XFS1.name());
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, xd.hi(), false, XFS1.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0xDB);
                        e.emit_modrm(0b11, xd.low3(), XFS1.low3());
                        asm!(e, "pand {}, {}", xd.name(), XFS1.name());
                        // sign-extend: (L ^ (0x80 >> s)) - (0x80 >> s)
                        let sb = 0x80u8 >> s;
                        e.mov_imm32(XS0, u32::from_ne_bytes([sb, sb, sb, sb]));
                        e.movq_gx(XFS1, XS0);
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, XFS1.hi(), false, XFS1.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0x70);
                        e.emit_modrm(0b11, XFS1.low3(), XFS1.low3());
                        e.buf.emit_u8(0x00);
                        asm!(e, "pshufd {}, {}, 0x0", XFS1.name(), XFS1.name());
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, xd.hi(), false, XFS1.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0xEF);
                        e.emit_modrm(0b11, xd.low3(), XFS1.low3());
                        asm!(e, "pxor {}, {}", xd.name(), XFS1.name());
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, xd.hi(), false, XFS1.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0xF8);
                        e.emit_modrm(0b11, xd.low3(), XFS1.low3());
                        asm!(e, "psubb {}, {}", xd.name(), XFS1.name());
                    }
                } else if imm >= 8 {
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, xd.hi(), false, xd.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0xEF);
                    e.emit_modrm(0b11, xd.low3(), xd.low3());
                    asm!(e, "pxor {}, {}", xd.name(), xd.name());
                } else if imm > 0 {
                    let is_shl = matches!(inst.op, Op::VShlImm(..));
                    let (mn, ext, m) = if is_shl {
                        ("psllw", 6u8, 0xFFu8 << imm)
                    } else {
                        ("psrlw", 2u8, 0xFFu8 >> imm)
                    };
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, false, false, xd.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x71);
                    e.emit_modrm(0b11, ext, xd.low3());
                    e.buf.emit_u8(imm);
                    asm!(e, "{} {}, {}", mn, xd.name(), imm);
                    e.mov_imm32(XS0, u32::from_ne_bytes([m, m, m, m]));
                    e.movq_gx(XFS1, XS0);
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, XFS1.hi(), false, XFS1.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x70);
                    e.emit_modrm(0b11, XFS1.low3(), XFS1.low3());
                    e.buf.emit_u8(0x00);
                    asm!(e, "pshufd {}, {}, 0x0", XFS1.name(), XFS1.name());
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, xd.hi(), false, XFS1.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0xDB);
                    e.emit_modrm(0b11, xd.low3(), XFS1.low3());
                    asm!(e, "pand {}, {}", xd.name(), XFS1.name());
                }
                x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                return;
            }
            let imm_spec = match (inst.ty, inst.op) {
                (IrType::V128(V128Lane::I16x8), Op::VShlImm(..)) => ("psllw", 0x71u8, 6u8),
                (IrType::V128(V128Lane::I16x8), Op::VLShrImm(..)) => ("psrlw", 0x71, 2),
                (IrType::V128(V128Lane::I16x8), Op::VAShrImm(..)) => ("psraw", 0x71, 4),
                (IrType::V128(V128Lane::I32x4), Op::VShlImm(..)) => ("pslld", 0x72, 6),
                (IrType::V128(V128Lane::I32x4), Op::VLShrImm(..)) => ("psrld", 0x72, 2),
                (IrType::V128(V128Lane::I32x4), Op::VAShrImm(..)) => ("psrad", 0x72, 4),
                (IrType::V128(V128Lane::I64x2), Op::VShlImm(..)) => ("psllq", 0x73, 6),
                _ => ("psrlq", 0x73, 2),
            };
            let (mn, op_b, ext) = imm_spec;
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            if xd != xa {
                e.movaps(xd, xa);
            }
            e.buf.emit_u8(0x66);
            e.emit_rex(false, false, false, xd.hi());
            e.buf.emit_u8(0x0F);
            e.buf.emit_u8(op_b);
            e.emit_modrm(0b11, ext, xd.low3());
            e.buf.emit_u8(imm);
            asm!(e, "{} {}, {}", mn, xd.name(), imm);
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VShl(a, b) | Op::VLShr(a, b) | Op::VAShr(a, b) => {
            if let IrType::V256(lane) = inst.ty {
                let xa = x64_load_v256(alloc.loc(a), XFS0, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                if let Some(c) = vsplat_consts[b.0 as usize] {
                    let (opc, mn, ext) = match (lane, inst.op) {
                        (V256Lane::I16x16, Op::VShl(..)) => (0x71u8, "vpsllw", 6u8),
                        (V256Lane::I16x16, Op::VLShr(..)) => (0x71, "vpsrlw", 2),
                        (V256Lane::I16x16, _) => (0x71, "vpsraw", 4),
                        (V256Lane::I64x4, Op::VShl(..)) => (0x73, "vpsllq", 6),
                        (V256Lane::I64x4, _) => (0x73, "vpsrlq", 2),
                        (_, Op::VShl(..)) => (0x72, "vpslld", 6),
                        (_, Op::VLShr(..)) => (0x72, "vpsrld", 2),
                        _ => (0x72, "vpsrad", 4),
                    };
                    X64Enc::new(buf).vex256_shift_imm(opc, ext, xd, xa, (c as u64).min(255) as u8, mn);
                } else {
                    let xb = x64_load_v256(alloc.loc(b), XFS1, frame, buf);
                    if lane == V256Lane::I64x4 {
                        let (mn, opc) = match inst.op {
                            Op::VShl(..) => ("vpsllvq", 0x47u8),
                            _ => ("vpsrlvq", 0x45u8),
                        };
                        X64Enc::new(buf).vex256_rrr_w1(2, 1, opc, xd, xa, xb, mn);
                    } else {
                        let (mn, opc) = match inst.op {
                            Op::VShl(..) => ("vpsllvd", 0x47u8),
                            Op::VLShr(..) => ("vpsrlvd", 0x45u8),
                            _ => ("vpsravd", 0x46u8),
                        };
                        X64Enc::new(buf).vex256_rrr(2, 1, opc, xd, xa, xb, mn);
                    }
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            if let Some(c) = vsplat_consts[b.0 as usize] {
                if inst.ty == IrType::V128(V128Lane::I8x16) {
                    let imm = (c as u64).min(255) as u8;
                    let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
                    let xd = x64_dst_fp(dst_loc, XFS0);
                    let mut e = X64Enc::new(buf);
                    if xd != xa {
                        e.movaps(xd, xa);
                    }
                    if matches!(inst.op, Op::VAShr(..)) {
                        let s = imm.min(7);
                        if s > 0 {
                            e.buf.emit_u8(0x66);
                            e.emit_rex(false, false, false, xd.hi());
                            e.buf.emit_u8(0x0F);
                            e.buf.emit_u8(0x71);
                            e.emit_modrm(0b11, 2, xd.low3());
                            e.buf.emit_u8(s);
                            asm!(e, "psrlw {}, {}", xd.name(), s);
                            let m = 0xFFu8 >> s;
                            e.mov_imm32(XS0, u32::from_ne_bytes([m, m, m, m]));
                            e.movq_gx(XFS1, XS0);
                            e.buf.emit_u8(0x66);
                            e.emit_rex(false, XFS1.hi(), false, XFS1.hi());
                            e.buf.emit_u8(0x0F);
                            e.buf.emit_u8(0x70);
                            e.emit_modrm(0b11, XFS1.low3(), XFS1.low3());
                            e.buf.emit_u8(0x00);
                            asm!(e, "pshufd {}, {}, 0x0", XFS1.name(), XFS1.name());
                            e.buf.emit_u8(0x66);
                            e.emit_rex(false, xd.hi(), false, XFS1.hi());
                            e.buf.emit_u8(0x0F);
                            e.buf.emit_u8(0xDB);
                            e.emit_modrm(0b11, xd.low3(), XFS1.low3());
                            asm!(e, "pand {}, {}", xd.name(), XFS1.name());
                            let sb = 0x80u8 >> s;
                            e.mov_imm32(XS0, u32::from_ne_bytes([sb, sb, sb, sb]));
                            e.movq_gx(XFS1, XS0);
                            e.buf.emit_u8(0x66);
                            e.emit_rex(false, XFS1.hi(), false, XFS1.hi());
                            e.buf.emit_u8(0x0F);
                            e.buf.emit_u8(0x70);
                            e.emit_modrm(0b11, XFS1.low3(), XFS1.low3());
                            e.buf.emit_u8(0x00);
                            asm!(e, "pshufd {}, {}, 0x0", XFS1.name(), XFS1.name());
                            e.buf.emit_u8(0x66);
                            e.emit_rex(false, xd.hi(), false, XFS1.hi());
                            e.buf.emit_u8(0x0F);
                            e.buf.emit_u8(0xEF);
                            e.emit_modrm(0b11, xd.low3(), XFS1.low3());
                            asm!(e, "pxor {}, {}", xd.name(), XFS1.name());
                            e.buf.emit_u8(0x66);
                            e.emit_rex(false, xd.hi(), false, XFS1.hi());
                            e.buf.emit_u8(0x0F);
                            e.buf.emit_u8(0xF8);
                            e.emit_modrm(0b11, xd.low3(), XFS1.low3());
                            asm!(e, "psubb {}, {}", xd.name(), XFS1.name());
                        }
                    } else if imm >= 8 {
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, xd.hi(), false, xd.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0xEF);
                        e.emit_modrm(0b11, xd.low3(), xd.low3());
                        asm!(e, "pxor {}, {}", xd.name(), xd.name());
                    } else if imm > 0 {
                        let is_shl = matches!(inst.op, Op::VShl(..));
                        let (mn, ext, m) = if is_shl {
                            ("psllw", 6u8, 0xFFu8 << imm)
                        } else {
                            ("psrlw", 2u8, 0xFFu8 >> imm)
                        };
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, false, false, xd.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0x71);
                        e.emit_modrm(0b11, ext, xd.low3());
                        e.buf.emit_u8(imm);
                        asm!(e, "{} {}, {}", mn, xd.name(), imm);
                        e.mov_imm32(XS0, u32::from_ne_bytes([m, m, m, m]));
                        e.movq_gx(XFS1, XS0);
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, XFS1.hi(), false, XFS1.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0x70);
                        e.emit_modrm(0b11, XFS1.low3(), XFS1.low3());
                        e.buf.emit_u8(0x00);
                        asm!(e, "pshufd {}, {}, 0x0", XFS1.name(), XFS1.name());
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, xd.hi(), false, XFS1.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0xDB);
                        e.emit_modrm(0b11, xd.low3(), XFS1.low3());
                        asm!(e, "pand {}, {}", xd.name(), XFS1.name());
                    }
                    x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                    return;
                }
                let imm_spec = match (inst.ty, inst.op) {
                    (IrType::V128(V128Lane::I16x8), Op::VShl(..)) => Some(("psllw", 0x71u8, 6u8)),
                    (IrType::V128(V128Lane::I16x8), Op::VLShr(..)) => Some(("psrlw", 0x71, 2)),
                    (IrType::V128(V128Lane::I16x8), Op::VAShr(..)) => Some(("psraw", 0x71, 4)),
                    (IrType::V128(V128Lane::I32x4), Op::VShl(..)) => Some(("pslld", 0x72, 6)),
                    (IrType::V128(V128Lane::I32x4), Op::VLShr(..)) => Some(("psrld", 0x72, 2)),
                    (IrType::V128(V128Lane::I32x4), Op::VAShr(..)) => Some(("psrad", 0x72, 4)),
                    (IrType::V128(V128Lane::I64x2), Op::VShl(..)) => Some(("psllq", 0x73, 6)),
                    (IrType::V128(V128Lane::I64x2), Op::VLShr(..) | Op::VAShr(..)) => {
                        Some(("psrlq", 0x73, 2))
                    }
                    _ => None,
                };
                if let Some((mn, op_b, ext)) = imm_spec {
                    let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
                    let xd = x64_dst_fp(dst_loc, XFS0);
                    let imm = (c as u64).min(255) as u8;
                    let mut e = X64Enc::new(buf);
                    if xd != xa {
                        e.movaps(xd, xa);
                    }
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, false, false, xd.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(op_b);
                    e.emit_modrm(0b11, ext, xd.low3());
                    e.buf.emit_u8(imm);
                    asm!(e, "{} {}, {}", mn, xd.name(), imm);
                    x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
                    return;
                }
            }
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            let xb = x64_load_v128(alloc.loc(b), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            if xa != XFS0 {
                e.movaps(XFS0, xa);
            }
            // Extract lane 0 shift count cleanly into XFS1 low 64 bits (zero-extended)
            let is_64 = matches!(inst.ty, IrType::V128(V128Lane::I64x2));
            e.movd_xg(is_64, XS0, xb);
            if matches!(inst.ty, IrType::V128(V128Lane::I16x8)) {
                e.and_imm(false, XS0, 0xFFFF);
            } else if matches!(inst.ty, IrType::V128(V128Lane::I8x16)) {
                e.and_imm(false, XS0, 0xFF);
            }
            e.movq_gx(XFS1, XS0);
            let emit_sse2_shift = |e: &mut X64Enc, mn: &str, op: u8, dst: Xmm, cnt: Xmm| {
                e.buf.emit_u8(0x66);
                e.emit_rex(false, dst.hi(), false, cnt.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(op);
                e.emit_modrm(0b11, dst.low3(), cnt.low3());
                asm!(e, "{mn} {}, {}", dst.name(), cnt.name());
            };
            match (inst.ty, inst.op) {
                (IrType::V128(V128Lane::I32x4), Op::VShl(..)) => emit_sse2_shift(&mut e, "pslld", 0xF2, XFS0, XFS1),
                (IrType::V128(V128Lane::I32x4), Op::VLShr(..)) => emit_sse2_shift(&mut e, "psrld", 0xD2, XFS0, XFS1),
                (IrType::V128(V128Lane::I32x4), Op::VAShr(..)) => emit_sse2_shift(&mut e, "psrad", 0xE2, XFS0, XFS1),
                (IrType::V128(V128Lane::I16x8), Op::VShl(..)) => emit_sse2_shift(&mut e, "psllw", 0xF1, XFS0, XFS1),
                (IrType::V128(V128Lane::I16x8), Op::VLShr(..)) => emit_sse2_shift(&mut e, "psrlw", 0xD1, XFS0, XFS1),
                (IrType::V128(V128Lane::I16x8), Op::VAShr(..)) => emit_sse2_shift(&mut e, "psraw", 0xE1, XFS0, XFS1),
                (IrType::V128(V128Lane::I64x2), Op::VShl(..)) => emit_sse2_shift(&mut e, "psllq", 0xF3, XFS0, XFS1),
                (IrType::V128(V128Lane::I64x2), Op::VLShr(..)) => emit_sse2_shift(&mut e, "psrlq", 0xD3, XFS0, XFS1),
                (IrType::V128(V128Lane::I64x2), Op::VAShr(..)) => emit_sse2_shift(&mut e, "psrlq", 0xD3, XFS0, XFS1),
                _ => emit_sse2_shift(&mut e, "psllw", 0xF1, XFS0, XFS1),
            }
            if xd != XFS0 {
                e.movaps(xd, XFS0);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VFma(a, b, c) => {
            if let IrType::V256(lane) = inst.ty {
                let is_f64 = lane == V256Lane::F64x4;
                #[cfg(target_arch = "x86_64")]
                let fma_hw = std::is_x86_feature_detected!("fma");
                #[cfg(not(target_arch = "x86_64"))]
                let fma_hw = true; // Cross-compiling for x86_64-avx2 (Haswell+/Zen+ include FMA3)
                let use_fma = fma_hw
                    && (!matches!(alloc.loc(b), Loc::Spill(_))
                        || !matches!(alloc.loc(c), Loc::Spill(_)));
                let xa = x64_load_v256(alloc.loc(a), XFS0, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                if use_fma {
                    let xb = x64_load_v256(alloc.loc(b), XFS1, frame, buf);
                    let xc = x64_load_v256(alloc.loc(c), XFS1, frame, buf);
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
                    let xb = x64_load_v256(alloc.loc(b), XFS1, frame, buf);
                    if is_f64 {
                        X64Enc::new(buf).vex256_rrr(1, 1, 0x59, XFS0, xa, xb, "vmulpd");
                    } else {
                        X64Enc::new(buf).vex256_rrr(1, 0, 0x59, XFS0, xa, xb, "vmulps");
                    }
                    let xc = x64_load_v256(alloc.loc(c), XFS1, frame, buf);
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
            #[cfg(target_arch = "x86_64")]
            let use_fma = std::is_x86_feature_detected!("fma")
                && (!matches!(alloc.loc(b), Loc::Spill(_) | Loc::Remat(_))
                    || !matches!(alloc.loc(c), Loc::Spill(_) | Loc::Remat(_)));
            #[cfg(not(target_arch = "x86_64"))]
            let use_fma = false;
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            if use_fma {
                let xb = x64_load_v128(alloc.loc(b), XFS1, frame, buf);
                let xc = x64_load_v128(alloc.loc(c), XFS1, frame, buf);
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
                let xb = x64_load_v128(alloc.loc(b), XFS1, frame, buf);
                {
                    let mut e = X64Enc::new(buf);
                    if xa != XFS0 {
                        e.movaps(XFS0, xa);
                    }
                    if is_f64 {
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, XFS0.hi(), false, xb.hi());
                        e.buf.emit_u8(0x0F);
                        e.buf.emit_u8(0x59);
                        e.emit_modrm(0b11, XFS0.low3(), xb.low3());
                        asm!(e, "mulpd {}, {}", XFS0.name(), xb.name());
                    } else {
                        e.mulps(XFS0, xb);
                    }
                }
                let xc = x64_load_v128(alloc.loc(c), XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                if is_f64 {
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, XFS0.hi(), false, xc.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x58);
                    e.emit_modrm(0b11, XFS0.low3(), xc.low3());
                    asm!(e, "addpd {}, {}", XFS0.name(), xc.name());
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
                let xa = x64_load_v256(alloc.loc(a), XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                if lane == V256Lane::F64x4 {
                    X64Enc::new(buf).vsqrtpd256(xd, xa);
                } else {
                    X64Enc::new(buf).vsqrtps256(xd, xa);
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(alloc.loc(a), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            match inst.ty {
                IrType::V128(V128Lane::F32x4) => {
                    e.emit_rex(false, xd.hi(), false, xa.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x51);
                    e.emit_modrm(0b11, xd.low3(), xa.low3());
                    asm!(e, "sqrtps {}, {}", xd.name(), xa.name());
                }
                IrType::V128(V128Lane::F64x2) => {
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, xd.hi(), false, xa.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x51);
                    e.emit_modrm(0b11, xd.low3(), xa.low3());
                    asm!(e, "sqrtpd {}, {}", xd.name(), xa.name());
                }
                _ => {}
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VAbs(a) => {
            if let IrType::V256(lane) = inst.ty {
                let xa = x64_load_v256(alloc.loc(a), XFS1, frame, buf);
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
            let xa = x64_load_v128(alloc.loc(a), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            match inst.ty {
                IrType::V128(V128Lane::F32x4) => {
                    // mask = pcmpeqd; psrld mask, 1 -> 0x7FFFFFFF; andps
                    e.pcmpeqd(XFS0, XFS0);
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, false, false, XFS0.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x72);
                    e.emit_modrm(0b11, 2, XFS0.low3());
                    e.buf.emit_u8(1);
                    e.andps(XFS0, xa);
                }
                IrType::V128(V128Lane::F64x2) => {
                    e.pcmpeqd(XFS0, XFS0);
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, false, false, XFS0.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x73);
                    e.emit_modrm(0b11, 2, XFS0.low3());
                    e.buf.emit_u8(1);
                    e.andps(XFS0, xa);
                }
                IrType::V128(V128Lane::I32x4) => {
                    // SSSE3 pabsd: 66 0F 38 1E
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, XFS0.hi(), false, xa.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x38);
                    e.buf.emit_u8(0x1E);
                    e.emit_modrm(0b11, XFS0.low3(), xa.low3());
                }
                IrType::V128(V128Lane::I16x8) => {
                    // SSSE3 pabsw: 66 0F 38 1D
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, XFS0.hi(), false, xa.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x38);
                    e.buf.emit_u8(0x1D);
                    e.emit_modrm(0b11, XFS0.low3(), xa.low3());
                }
                IrType::V128(V128Lane::I8x16) => {
                    // SSSE3 pabsb: 66 0F 38 1C
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, XFS0.hi(), false, xa.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x38);
                    e.buf.emit_u8(0x1C);
                    e.emit_modrm(0b11, XFS0.low3(), xa.low3());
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
                let xa = x64_load_v256(alloc.loc(a), XFS0, frame, buf);
                let xb = x64_load_v256(alloc.loc(b), XFS1, frame, buf);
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
                    (V256Lane::I64x4, _, _) => e.ud2(),
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            let xb = x64_load_v128(alloc.loc(b), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let work = if xd == xb && xd != xa { XFS0 } else { xd };
            let mut e = X64Enc::new(buf);
            if work != xa {
                e.movaps(work, xa);
            }
            let emit_sse2_op = |e: &mut X64Enc, mn: &str, opcode: u8, dst: Xmm, src: Xmm| {
                e.buf.emit_u8(0x66);
                e.emit_rex(false, dst.hi(), false, src.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(opcode);
                e.emit_modrm(0b11, dst.low3(), src.low3());
                asm!(e, "{mn} {}, {}", dst.name(), src.name());
            };
            let emit_sse41_op = |e: &mut X64Enc, mn: &str, opcode: u8, dst: Xmm, src: Xmm| {
                e.buf.emit_u8(0x66);
                e.emit_rex(false, dst.hi(), false, src.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(0x38);
                e.buf.emit_u8(opcode);
                e.emit_modrm(0b11, dst.low3(), src.low3());
                asm!(e, "{mn} {}, {}", dst.name(), src.name());
            };
            match (inst.ty, is_min, unsigned) {
                (IrType::V128(V128Lane::F32x4), true, _) => {
                    e.emit_rex(false, work.hi(), false, xb.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x5D);
                    e.emit_modrm(0b11, work.low3(), xb.low3());
                    asm!(e, "minps {}, {}", work.name(), xb.name());
                }
                (IrType::V128(V128Lane::F32x4), false, _) => {
                    e.emit_rex(false, work.hi(), false, xb.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x5F);
                    e.emit_modrm(0b11, work.low3(), xb.low3());
                    asm!(e, "maxps {}, {}", work.name(), xb.name());
                }
                (IrType::V128(V128Lane::F64x2), true, _) => emit_sse2_op(&mut e, "minpd", 0x5D, work, xb),
                (IrType::V128(V128Lane::F64x2), false, _) => emit_sse2_op(&mut e, "maxpd", 0x5F, work, xb),
                (IrType::V128(V128Lane::I8x16), true, true) => emit_sse2_op(&mut e, "pminub", 0xDA, work, xb),
                (IrType::V128(V128Lane::I8x16), false, true) => emit_sse2_op(&mut e, "pmaxub", 0xDE, work, xb),
                (IrType::V128(V128Lane::I8x16), true, false) => emit_sse41_op(&mut e, "pminsb", 0x38, work, xb),
                (IrType::V128(V128Lane::I8x16), false, false) => emit_sse41_op(&mut e, "pmaxsb", 0x3C, work, xb),
                (IrType::V128(V128Lane::I16x8), true, false) => emit_sse2_op(&mut e, "pminsw", 0xEA, work, xb),
                (IrType::V128(V128Lane::I16x8), false, false) => emit_sse2_op(&mut e, "pmaxsw", 0xEE, work, xb),
                (IrType::V128(V128Lane::I16x8), true, true) => emit_sse41_op(&mut e, "pminuw", 0x3A, work, xb),
                (IrType::V128(V128Lane::I16x8), false, true) => emit_sse41_op(&mut e, "pmaxuw", 0x3E, work, xb),
                (IrType::V128(V128Lane::I32x4), true, false) => emit_sse41_op(&mut e, "pminsd", 0x39, work, xb),
                (IrType::V128(V128Lane::I32x4), false, false) => emit_sse41_op(&mut e, "pmaxsd", 0x3D, work, xb),
                (IrType::V128(V128Lane::I32x4), true, true) => emit_sse41_op(&mut e, "pminud", 0x3B, work, xb),
                (IrType::V128(V128Lane::I32x4), false, true) => emit_sse41_op(&mut e, "pmaxud", 0x3F, work, xb),
                _ => e.ud2(),
            }
            if work != xd {
                e.movaps(xd, work);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VStep(base) => {
            let rb = x64_load_gp(alloc.loc(base), XS0, func.val_ty(base).is_64(), frame, buf);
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
            // Build on stack or via pinsrd/movq; use pinsrw/movq/shufps for SSE2 portability
            match inst.ty {
                IrType::V128(V128Lane::I64x2) => {
                    e.movq_gx(xd, rb);
                    e.mov(true, XS1, rb);
                    e.add_imm(true, XS1, 1);
                    e.movq_gx(XFS1, XS1);
                    // PUNPCKLQDQ xd, XFS1
                    e.buf.emit_u8(0x66);
                    e.emit_rex(false, xd.hi(), false, XFS1.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x6C);
                    e.emit_modrm(0b11, xd.low3(), XFS1.low3());
                    asm!(e, "punpcklqdq {}, {}", xd.name(), XFS1.name());
                }
                _ => {
                    // Default I32x4: splat base, then add [0, 1, 2, 3]
                    e.movq_gx(xd, rb);
                    e.shufps(xd, xd, 0x00);
                    e.mov_imm64(XS1, 0x0000_0001_0000_0000u64);
                    e.movq_gx(XFS1, XS1);
                    e.mov_imm64(XS1, 0x0000_0003_0000_0002u64);
                    // Put high qword into XFS0 if xd != XFS0 else use stack
                    e.buf.emit_u8(0x66);
                    e.emit_rex(true, XFS1.hi(), false, XS1.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x3A);
                    e.buf.emit_u8(0x22); // PINSRQ XFS1, XS1, 1 (SSE4.1)
                    e.emit_modrm(0b11, XFS1.low3(), XS1.low3());
                    e.buf.emit_u8(1);
                    asm!(e, "pinsrq {}, {}, 1", XFS1.name(), XS1.r64());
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
            let rp = x64_load_gp(alloc.loc(ptr), XS0, true, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            let emit_sse41_load = |e: &mut X64Enc, mn: &str, op: u8, dst: Xmm, mem: Mem| {
                e.buf.emit_u8(0x66);
                e.emit_rex(false, dst.hi(), false, mem.base.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(0x38);
                e.buf.emit_u8(op);
                e.emit_mem_modrm(dst.low3(), mem);
                asm!(e, "{mn} {}, {}", dst.name(), mem);
            };
            let mem = Mem::base_disp(rp, offset);
            match (inst.ty, src_bytes, signed) {
                (IrType::V128(V128Lane::I16x8), 1, false) => emit_sse41_load(&mut e, "pmovzxbw", 0x30, xd, mem),
                (IrType::V128(V128Lane::I16x8), 1, true) => emit_sse41_load(&mut e, "pmovsxbw", 0x20, xd, mem),
                (IrType::V128(V128Lane::I32x4), 1, false) => emit_sse41_load(&mut e, "pmovzxbd", 0x31, xd, mem),
                (IrType::V128(V128Lane::I32x4), 1, true) => emit_sse41_load(&mut e, "pmovsxbd", 0x21, xd, mem),
                (IrType::V128(V128Lane::I64x2), 1, false) => emit_sse41_load(&mut e, "pmovzxbq", 0x32, xd, mem),
                (IrType::V128(V128Lane::I64x2), 1, true) => emit_sse41_load(&mut e, "pmovsxbq", 0x22, xd, mem),
                (IrType::V128(V128Lane::I32x4), 2, false) => emit_sse41_load(&mut e, "pmovzxwd", 0x33, xd, mem),
                (IrType::V128(V128Lane::I32x4), 2, true) => emit_sse41_load(&mut e, "pmovsxwd", 0x23, xd, mem),
                (IrType::V128(V128Lane::I64x2), 2, false) => emit_sse41_load(&mut e, "pmovzxwq", 0x34, xd, mem),
                (IrType::V128(V128Lane::I64x2), 2, true) => emit_sse41_load(&mut e, "pmovsxwq", 0x24, xd, mem),
                (IrType::V128(V128Lane::I64x2), 4, false) => emit_sse41_load(&mut e, "pmovzxdq", 0x35, xd, mem),
                (IrType::V128(V128Lane::I64x2), 4, true) => emit_sse41_load(&mut e, "pmovsxdq", 0x25, xd, mem),
                _ => e.ud2(),
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VTruncStore {
            ptr,
            offset,
            val,
            dst_bytes,
        } => {
            let rp = x64_load_gp(alloc.loc(ptr), XS0, true, frame, buf);
            let xv = x64_load_v128(alloc.loc(val), XFS0, frame, buf);
            let mut e = X64Enc::new(buf);
            if let IrType::V128(lane) = func.val_ty(val) {
                let n = lane.lanes();
                let db = dst_bytes as i32;
                for k in 0..n {
                    // Extract lane k via PEXTRD/PEXTRQ (SSE4.1) and store
                    e.buf.emit_u8(0x66);
                    let is_64 = matches!(lane, V128Lane::I64x2 | V128Lane::F64x2);
                    e.emit_rex(is_64, xv.hi(), false, XS1.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x3A);
                    e.buf.emit_u8(0x16); // PEXTRD / PEXTRQ r/m, xmm, imm8
                    e.emit_modrm(0b11, xv.low3(), XS1.low3());
                    e.buf.emit_u8(k as u8);
                    asm!(e, "{} {}, {}, {}", if is_64 { "pextrq" } else { "pextrd" }, XS1.name(is_64), xv.name(), k);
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
            if matches!(inst.ty, IrType::V256(_)) {
                let xa = x64_load_v256(alloc.loc(val), XFS0, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                match (func.val_ty(val), inst.ty) {
                    (IrType::V256(V256Lane::I32x8), IrType::V256(V256Lane::F32x8)) => {
                        e.vcvtdq2ps256(xd, xa);
                    }
                    (IrType::V256(V256Lane::F32x8), IrType::V256(V256Lane::I32x8)) => {
                        e.vcvttps2dq256(xd, xa);
                    }
                    _ => {
                        if xd != xa {
                            e.vmovaps256(xd, xa);
                        }
                    }
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            let xa = x64_load_v128(alloc.loc(val), XFS0, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            match (func.val_ty(val), inst.ty, signed) {
                (IrType::V128(V128Lane::I32x4), IrType::V128(V128Lane::F32x4), _) => {
                    // CVTDQ2PS xd, xa (0F 5B)
                    e.emit_rex(false, xd.hi(), false, xa.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x5B);
                    e.emit_modrm(0b11, xd.low3(), xa.low3());
                    asm!(e, "cvtdq2ps {}, {}", xd.name(), xa.name());
                }
                (IrType::V128(V128Lane::F32x4), IrType::V128(V128Lane::I32x4), _) => {
                    // CVTTPS2DQ xd, xa (F3 0F 5B)
                    e.buf.emit_u8(0xF3);
                    e.emit_rex(false, xd.hi(), false, xa.hi());
                    e.buf.emit_u8(0x0F);
                    e.buf.emit_u8(0x5B);
                    e.emit_modrm(0b11, xd.low3(), xa.low3());
                    asm!(e, "cvttps2dq {}, {}", xd.name(), xa.name());
                }
                _ => {
                    if xd != xa {
                        e.movaps(xd, xa);
                    }
                }
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VEq(a, b) => {
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            let xb = x64_load_v128(alloc.loc(b), XFS1, frame, buf);
            let rd = x64_dst_gp(dst_loc, XS0);
            let mut e = X64Enc::new(buf);
            e.movaps(XFS0, xa);
            e.pcmpeqd(XFS0, xb);
            e.pmovmskb(rd, XFS0);
            e.cmp_imm(false, rd, 0xFFFF);
            e.setcc(Cond::E, rd);
            e.movzx_r8(rd, rd);
            x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
        }
        Op::VCmp(cc, a, b) => {
            if let IrType::V256(lane) = func.val_ty(a) {
                let xa = x64_load_v256(alloc.loc(a), XFS0, frame, buf);
                let xb = x64_load_v256(alloc.loc(b), XFS1, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                if matches!(lane, V256Lane::F32x8 | V256Lane::F64x4) {
                    let imm = match cc {
                        ICmpCond::Eq => 0,
                        ICmpCond::Slt | ICmpCond::Ult => 1,
                        ICmpCond::Sle | ICmpCond::Ule => 2,
                        ICmpCond::Ne => 4,
                        ICmpCond::Sge | ICmpCond::Uge => 5,
                        ICmpCond::Sgt | ICmpCond::Ugt => 6,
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
                } else if matches!(
                    cc,
                    ICmpCond::Ult | ICmpCond::Ule | ICmpCond::Ugt | ICmpCond::Uge
                ) && matches!(
                    lane,
                    V256Lane::I8x32 | V256Lane::I16x16 | V256Lane::I32x8
                ) {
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
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            let xb = x64_load_v128(alloc.loc(b), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            match func.val_ty(a) {
                IrType::V128(V128Lane::F32x4) | IrType::V128(V128Lane::F64x2) => {
                    let is_f64 = matches!(func.val_ty(a), IrType::V128(V128Lane::F64x2));
                    let imm = match cc {
                        ICmpCond::Eq => 0,
                        ICmpCond::Slt | ICmpCond::Ult => 1,
                        ICmpCond::Sle | ICmpCond::Ule => 2,
                        ICmpCond::Ne => 4,
                        ICmpCond::Sge | ICmpCond::Uge => 5,
                        ICmpCond::Sgt | ICmpCond::Ugt => 6,
                    };
                    let work = if xd == xb && xd != xa { XFS0 } else { xd };
                    if work != xa {
                        e.movaps(work, xa);
                    }
                    if is_f64 {
                        e.buf.emit_u8(0x66);
                    }
                    e.cmpps(work, xb, imm);
                    if work != xd {
                        e.movaps(xd, work);
                    }
                }
                ty => {
                    let emit_eq = |e: &mut X64Enc, dst: Xmm, src: Xmm| {
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, dst.hi(), false, src.hi());
                        let mn = match ty {
                            IrType::V128(V128Lane::I8x16) => {
                                e.buf.emit_bytes(&[0x0F, 0x74]);
                                "pcmpeqb"
                            }
                            IrType::V128(V128Lane::I16x8) => {
                                e.buf.emit_bytes(&[0x0F, 0x75]);
                                "pcmpeqw"
                            }
                            IrType::V128(V128Lane::I64x2) => {
                                e.buf.emit_bytes(&[0x0F, 0x38, 0x29]);
                                "pcmpeqq"
                            }
                            _ => {
                                e.buf.emit_bytes(&[0x0F, 0x76]);
                                "pcmpeqd"
                            }
                        };
                        e.emit_modrm(0b11, dst.low3(), src.low3());
                        asm!(e, "{mn} {}, {}", dst.name(), src.name());
                    };
                    let emit_gt = |e: &mut X64Enc, dst: Xmm, src: Xmm| {
                        e.buf.emit_u8(0x66);
                        e.emit_rex(false, dst.hi(), false, src.hi());
                        let mn = match ty {
                            IrType::V128(V128Lane::I8x16) => {
                                e.buf.emit_bytes(&[0x0F, 0x64]);
                                "pcmpgtb"
                            }
                            IrType::V128(V128Lane::I16x8) => {
                                e.buf.emit_bytes(&[0x0F, 0x65]);
                                "pcmpgtw"
                            }
                            IrType::V128(V128Lane::I64x2) => {
                                e.buf.emit_bytes(&[0x0F, 0x38, 0x37]);
                                "pcmpgtq"
                            }
                            _ => {
                                e.buf.emit_bytes(&[0x0F, 0x66]);
                                "pcmpgtd"
                            }
                        };
                        e.emit_modrm(0b11, dst.low3(), src.low3());
                        asm!(e, "{mn} {}, {}", dst.name(), src.name());
                    };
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
                    if use_eq {
                        emit_eq(&mut e, work, rhs);
                    } else {
                        emit_gt(&mut e, work, rhs);
                    }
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
        Op::Select { cond, a, b } => {
            let is_64 = matches!(inst.ty, IrType::I64 | IrType::Ptr);
            // `x64_load_gp` can emit `xor r, r` for rematerialized 0, which clobbers ZF.
            // When `cond` is in a register, load `b` and `a` BEFORE `test` so `xor` is safe;
            // otherwise load `b`/`a` using `mov_imm32(scratch, 0)` to preserve flags after `test`.
            let (rb, ra) = if let Loc::Reg(rc_r) = alloc.loc(cond) {
                let rb = x64_load_gp(alloc.loc(b), XS0, is_64, frame, buf);
                let ra = x64_load_gp(alloc.loc(a), XS1, is_64, frame, buf);
                X64Enc::new(buf).test(false, Gpr(rc_r.0), Gpr(rc_r.0));
                (rb, ra)
            } else {
                let rc = x64_load_gp(alloc.loc(cond), XS0, false, frame, buf);
                X64Enc::new(buf).test(false, rc, rc);
                let rb = match alloc.loc(b) {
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
                let ra = match alloc.loc(a) {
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
        Op::VSelect { mask, a, b } => {
            if matches!(inst.ty, IrType::V256(_)) {
                let xd = x64_dst_fp(dst_loc, XFS0);
                if matches!(alloc.loc(a), Loc::Reg(_))
                    && matches!(alloc.loc(b), Loc::Reg(_))
                    && matches!(alloc.loc(mask), Loc::Reg(_))
                {
                    let xa = x64_load_v256(alloc.loc(a), XFS0, frame, buf);
                    let xb = x64_load_v256(alloc.loc(b), XFS1, frame, buf);
                    let xm = x64_load_v256(alloc.loc(mask), XFS0, frame, buf);
                    X64Enc::new(buf).vblendvps256(xd, xb, xa, xm);
                } else {
                    let xa = x64_load_v256(alloc.loc(a), XFS0, frame, buf);
                    let xb = x64_load_v256(alloc.loc(b), XFS1, frame, buf);
                    X64Enc::new(buf).vex256_rrr(1, 1, 0xEF, XFS0, xa, xb, "vpxor");
                    let xm = x64_load_v256(alloc.loc(mask), XFS1, frame, buf);
                    X64Enc::new(buf).vex256_rrr(1, 1, 0xDB, XFS0, XFS0, xm, "vpand");
                    let xb2 = x64_load_v256(alloc.loc(b), XFS1, frame, buf);
                    X64Enc::new(buf).vex256_rrr(1, 1, 0xEF, xd, XFS0, xb2, "vpxor");
                }
                x64_store_if_spilled_v256(dst_loc, xd, frame, buf);
                return;
            }
            // dst = ((a ^ b) & mask) ^ b  (safe for all reg/spill/aliasing combinations)
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            let xb = x64_load_v128(alloc.loc(b), XFS1, frame, buf);
            {
                let mut e = X64Enc::new(buf);
                if xa != XFS0 {
                    e.movaps(XFS0, xa);
                }
                e.xorps(XFS0, xb);
            }
            let xm = x64_load_v128(alloc.loc(mask), XFS1, frame, buf);
            {
                let mut e = X64Enc::new(buf);
                e.andps(XFS0, xm);
            }
            let xb2 = x64_load_v128(alloc.loc(b), XFS1, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.xorps(XFS0, xb2);
            if xd != XFS0 {
                e.movaps(xd, XFS0);
            }
            x64_store_if_spilled_v128(dst_loc, xd, frame, buf);
        }
        Op::VReduceAdd(a) => {
            // Deterministic tree reduction: ((x0 + x2) + (x1 + x3)) in f32x4 or i32x4!
            let xa = x64_load_v128(alloc.loc(a), XFS0, frame, buf);
            let is_f32 = matches!(func.val_ty(a), IrType::V128(V128Lane::F32x4));
            let mut e = X64Enc::new(buf);
            e.movaps(XFS0, xa);
            e.movhlps(XFS1, XFS0);
            if is_f32 {
                e.addps(XFS0, XFS1);
                e.movaps(XFS1, XFS0);
                e.shufps(XFS1, XFS1, 0x55);
                e.addfp(false, XFS0, XFS1);
                let xd = x64_dst_fp(dst_loc, XFS0);
                if xd != XFS0 {
                    e.movfp(false, xd, XFS0);
                }
                x64_store_if_spilled_fp(dst_loc, xd, false, frame, buf);
            } else {
                e.paddd(XFS0, XFS1);
                e.movaps(XFS1, XFS0);
                e.shufps(XFS1, XFS1, 0x55);
                e.paddd(XFS0, XFS1);
                let rd = x64_dst_gp(dst_loc, XS0);
                e.movd_xg(false, rd, XFS0);
                x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
            }
        }
        Op::VReduce { op, val, unsigned } => {
            let xa = x64_load_v128(alloc.loc(val), XFS0, frame, buf);
            let mut e = X64Enc::new(buf);
            let emit_sse2_op = |e: &mut X64Enc, mn: &str, opcode: u8, dst: Xmm, src: Xmm| {
                e.buf.emit_u8(0x66);
                e.emit_rex(false, dst.hi(), false, src.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(opcode);
                e.emit_modrm(0b11, dst.low3(), src.low3());
                asm!(e, "{mn} {}, {}", dst.name(), src.name());
            };
            let emit_sse41_op = |e: &mut X64Enc, mn: &str, opcode: u8, dst: Xmm, src: Xmm| {
                e.buf.emit_u8(0x66);
                e.emit_rex(false, dst.hi(), false, src.hi());
                e.buf.emit_u8(0x0F);
                e.buf.emit_u8(0x38);
                e.buf.emit_u8(opcode);
                e.emit_modrm(0b11, dst.low3(), src.low3());
                asm!(e, "{mn} {}, {}", dst.name(), src.name());
            };
            e.movaps(XFS0, xa);
            match func.val_ty(val) {
                IrType::V128(V128Lane::F32x4) => {
                    e.movhlps(XFS1, XFS0);
                    match op {
                        VReduceOp::Sum => e.addps(XFS0, XFS1),
                        VReduceOp::Prod => e.mulps(XFS0, XFS1),
                        VReduceOp::Min => {
                            e.emit_rex(false, XFS0.hi(), false, XFS1.hi());
                            e.buf.emit_u8(0x0F);
                            e.buf.emit_u8(0x5D);
                            e.emit_modrm(0b11, XFS0.low3(), XFS1.low3());
                            asm!(e, "minps {}, {}", XFS0.name(), XFS1.name());
                        }
                        VReduceOp::Max => {
                            e.emit_rex(false, XFS0.hi(), false, XFS1.hi());
                            e.buf.emit_u8(0x0F);
                            e.buf.emit_u8(0x5F);
                            e.emit_modrm(0b11, XFS0.low3(), XFS1.low3());
                            asm!(e, "maxps {}, {}", XFS0.name(), XFS1.name());
                        }
                        _ => {}
                    }
                    e.movaps(XFS1, XFS0);
                    e.shufps(XFS1, XFS1, 0x55);
                    match op {
                        VReduceOp::Sum => e.addfp(false, XFS0, XFS1),
                        VReduceOp::Prod => e.mulfp(false, XFS0, XFS1),
                        VReduceOp::Min => {
                            e.emit_rex(false, XFS0.hi(), false, XFS1.hi());
                            e.buf.emit_u8(0x0F);
                            e.buf.emit_u8(0x5D);
                            e.emit_modrm(0b11, XFS0.low3(), XFS1.low3());
                            asm!(e, "minps {}, {}", XFS0.name(), XFS1.name());
                        }
                        VReduceOp::Max => {
                            e.emit_rex(false, XFS0.hi(), false, XFS1.hi());
                            e.buf.emit_u8(0x0F);
                            e.buf.emit_u8(0x5F);
                            e.emit_modrm(0b11, XFS0.low3(), XFS1.low3());
                            asm!(e, "maxps {}, {}", XFS0.name(), XFS1.name());
                        }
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
                        VReduceOp::Sum => emit_sse2_op(&mut e, "addpd", 0x58, XFS0, XFS1),
                        VReduceOp::Prod => emit_sse2_op(&mut e, "mulpd", 0x59, XFS0, XFS1),
                        VReduceOp::Min => emit_sse2_op(&mut e, "minpd", 0x5D, XFS0, XFS1),
                        VReduceOp::Max => emit_sse2_op(&mut e, "maxpd", 0x5F, XFS0, XFS1),
                        _ => {}
                    }
                    let xd = x64_dst_fp(dst_loc, XFS0);
                    if xd != XFS0 {
                        e.movfp(true, xd, XFS0);
                    }
                    x64_store_if_spilled_fp(dst_loc, xd, true, frame, buf);
                }
                _ => {
                    let combine_i32 = |e: &mut X64Enc| match op {
                        VReduceOp::Sum => e.paddd(XFS0, XFS1),
                        VReduceOp::Prod => emit_sse41_op(e, "pmulld", 0x40, XFS0, XFS1),
                        VReduceOp::Min => emit_sse41_op(
                            e,
                            if unsigned { "pminud" } else { "pminsd" },
                            if unsigned { 0x3B } else { 0x39 },
                            XFS0,
                            XFS1,
                        ),
                        VReduceOp::Max => emit_sse41_op(
                            e,
                            if unsigned { "pmaxud" } else { "pmaxsd" },
                            if unsigned { 0x3F } else { 0x3D },
                            XFS0,
                            XFS1,
                        ),
                        VReduceOp::BitOr => e.orps(XFS0, XFS1),
                        VReduceOp::BitAnd => e.andps(XFS0, XFS1),
                    };
                    e.movhlps(XFS1, XFS0);
                    combine_i32(&mut e);
                    e.movaps(XFS1, XFS0);
                    e.shufps(XFS1, XFS1, 0x55);
                    combine_i32(&mut e);
                    let rd = x64_dst_gp(dst_loc, XS0);
                    e.movd_xg(false, rd, XFS0);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
            }
        }
        Op::FNeg(a) => {
            let is_f64 = inst.ty == IrType::F64;
            let xa = x64_load_fp(alloc.loc(a), XFS1, is_f64, frame, buf);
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
            let xa = x64_load_fp(alloc.loc(a), XFS1, is_f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mask = if xd == xa { XFS0 } else { xd };
            let mut e = X64Enc::new(buf);
            // mask = all-1s >> 1 (0x7FFF_FFFF per lane or 0x7FFF_FFFF_FFFF_FFFF)
            e.pcmpeqd(mask, mask);
            e.buf.emit_u8(0x66);
            e.emit_rex(false, false, false, mask.hi());
            e.buf.emit_bytes(&[0x0F, if is_f64 { 0x73 } else { 0x72 }]);
            e.emit_modrm(0b11, 2, mask.low3());
            e.buf.emit_u8(1);
            asm!(
                e,
                "{} {}, 1",
                if is_f64 { "psrlq" } else { "psrld" },
                mask.name()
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
            let xa = x64_load_fp(alloc.loc(a), XFS1, is_f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            e.buf.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
            e.emit_rex(false, xd.hi(), false, xa.hi());
            e.buf.emit_u8(0x0F);
            e.buf.emit_u8(0x51);
            e.emit_modrm(0b11, xd.low3(), xa.low3());
            asm!(
                e,
                "{} {}, {}",
                if is_f64 { "sqrtsd" } else { "sqrtss" },
                xd.name(),
                xa.name()
            );
            x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
        }
        Op::FFloor(a) | Op::FCeil(a) | Op::FTrunc(a) => {
            let is_f64 = inst.ty == IrType::F64;
            let xa = x64_load_fp(alloc.loc(a), XFS1, is_f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let imm8: u8 = match inst.op {
                Op::FFloor(_) => 0x09,
                Op::FCeil(_) => 0x0A,
                Op::FTrunc(_) => 0x0B,
                _ => unreachable!(),
            };
            let mut e = X64Enc::new(buf);
            e.buf.emit_u8(0x66);
            e.emit_rex(false, xd.hi(), false, xa.hi());
            e.buf.emit_u8(0x0F);
            e.buf.emit_u8(0x3A);
            e.buf.emit_u8(if is_f64 { 0x0B } else { 0x0A });
            e.emit_modrm(0b11, xd.low3(), xa.low3());
            e.buf.emit_u8(imm8);
            asm!(
                e,
                "{} {}, {}, {}",
                if is_f64 { "roundsd" } else { "roundss" },
                xd.name(),
                xa.name(),
                imm8
            );
            x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
        }
        Op::FRound(a) => {
            // Ties away from zero: trunc(x + copysign(prev_half, x))
            // prev_half = 0.5 - 1 ulp so ±0.49999997 stays 0 and ±0.5 rounds to ±1.
            let is_f64 = inst.ty == IrType::F64;
            let xa = x64_load_fp(alloc.loc(a), XFS1, is_f64, frame, buf);
            let xd = x64_dst_fp(dst_loc, XFS0);
            let mut e = X64Enc::new(buf);
            // movq XS0, xa  (66 REX.W 0F 7E /r : r/m64 = XS0, reg = xa)
            e.buf.emit_u8(0x66);
            e.emit_rex(true, xa.hi(), false, XS0.hi());
            e.buf.emit_bytes(&[0x0F, 0x7E]);
            e.emit_modrm(0b11, xa.low3(), XS0.low3());
            let (sign_mask, prev_half) = if is_f64 {
                (0x8000_0000_0000_0000u64, 0x3FDF_FFFF_FFFF_FFFFu64)
            } else {
                (0x8000_0000u64, 0x3EFF_FFFFu64)
            };
            e.mov_imm64(XS1, sign_mask);
            // and XS0, XS1 (48 21 /r: r/m64=XS0, reg=XS1)
            e.emit_rex(true, XS1.hi(), false, XS0.hi());
            e.buf.emit_u8(0x21);
            e.emit_modrm(0b11, XS1.low3(), XS0.low3());
            e.mov_imm64(XS1, prev_half);
            // or XS0, XS1 (48 09 /r: r/m64=XS0, reg=XS1)
            e.emit_rex(true, XS1.hi(), false, XS0.hi());
            e.buf.emit_u8(0x09);
            e.emit_modrm(0b11, XS1.low3(), XS0.low3());
            e.movq_gx(XFS0, XS0);
            e.addfp(is_f64, XFS0, xa);
            e.buf.emit_u8(0x66);
            e.emit_rex(false, xd.hi(), false, XFS0.hi());
            e.buf.emit_bytes(&[0x0F, 0x3A, if is_f64 { 0x0B } else { 0x0A }]);
            e.emit_modrm(0b11, xd.low3(), XFS0.low3());
            e.buf.emit_u8(0x0B);
            x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
        }
        Op::FFma(a, b, c) => {
            let is_f64 = inst.ty == IrType::F64;
            #[cfg(target_arch = "x86_64")]
            let use_fma = std::is_x86_feature_detected!("fma")
                && (!matches!(alloc.loc(b), Loc::Spill(_) | Loc::Remat(_))
                    || !matches!(alloc.loc(c), Loc::Spill(_) | Loc::Remat(_)));
            #[cfg(not(target_arch = "x86_64"))]
            let use_fma = false;
            let xa = x64_load_fp(alloc.loc(a), XFS0, is_f64, frame, buf);
            if use_fma {
                if xa != XFS0 {
                    X64Enc::new(buf).movfp(is_f64, XFS0, xa);
                }
                let xb = x64_load_fp(alloc.loc(b), XFS1, is_f64, frame, buf);
                let xc = x64_load_fp(alloc.loc(c), XFS1, is_f64, frame, buf);
                let xd = x64_dst_fp(dst_loc, XFS0);
                let mut e = X64Enc::new(buf);
                e.vfmadd213(true, is_f64, XFS0, xb, xc);
                if xd != XFS0 {
                    e.movfp(is_f64, xd, XFS0);
                }
                x64_store_if_spilled_fp(dst_loc, xd, is_f64, frame, buf);
            } else {
                let xb = x64_load_fp(alloc.loc(b), XFS1, is_f64, frame, buf);
                {
                    let mut e = X64Enc::new(buf);
                    if xa != XFS0 {
                        e.movfp(is_f64, XFS0, xa);
                    }
                    e.mulfp(is_f64, XFS0, xb);
                }
                let xc = x64_load_fp(alloc.loc(c), XFS1, is_f64, frame, buf);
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
            let xa = x64_load_fp(alloc.loc(a), XFS1, src_f64, frame, buf);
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
                    let ra = x64_load_gp(alloc.loc(a), XS0, is_64, frame, buf);
                    let xd = x64_dst_fp(dst_loc, XFS0);
                    X64Enc::new(buf).movq_gx(xd, ra);
                    x64_store_if_spilled_fp(dst_loc, xd, is_64, frame, buf);
                }
                (IrType::F32, IrType::I32) | (IrType::F64, IrType::I64) => {
                    let is_64 = src_ty == IrType::F64;
                    let xa = x64_load_fp(alloc.loc(a), XFS0, is_64, frame, buf);
                    let rd = x64_dst_gp(dst_loc, XS0);
                    X64Enc::new(buf).movd_xg(is_64, rd, xa);
                    x64_store_if_spilled_gp(dst_loc, rd, frame, buf);
                }
                _ => emit_x64_move(dst_loc, alloc.loc(a), inst.ty, frame, cfg, buf),
            }
        }
        Op::Trap => {
            X64Enc::new(buf).ud2();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_x64_call_args(
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    frame: &FramePlan,
    cfg: &OptConfig,
    args: ArgRange,
    extra_callee: Option<(Loc, Gpr)>,
    _call_conv: CallConv,
    tmp_copies: &mut Vec<(Loc, Loc, IrType)>,
    resolved: &mut Vec<CopyMove>,
    buf: &mut CodeBuf,
) {
    tmp_copies.clear();
    let mut gp_i = 0usize;
    let mut fp_i = 0usize;
    let mut pos = 0usize;
    let mut stack_i = 0i32;
    for &a in &func.args[args.as_usize()] {
        let ty = func.val_ty(a);
        let src = alloc.loc(a);
        if cfg!(windows) {
            let cls = match TargetDesc::reg_class(ty) {
                Some(c) => c,
                None => continue,
            };
            if pos < target.gp_args.len() {
                let dst = match cls {
                    RegClass::Gp => Loc::Reg(PReg(target.gp_args[pos])),
                    RegClass::Fp => Loc::Reg(PReg(target.fp_args[pos])),
                };
                tmp_copies.push((dst, src, ty));
            } else {
                let mem = Mem::base_disp(Gpr::RSP, (pos as i32) * 8);
                if matches!(ty, IrType::V128(_)) {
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
            }
            pos += 1;
        } else {
            match TargetDesc::reg_class(ty) {
                Some(RegClass::Gp) => {
                    if gp_i < target.gp_args.len() {
                        tmp_copies.push((Loc::Reg(PReg(target.gp_args[gp_i])), src, ty));
                        gp_i += 1;
                    } else {
                        let mem = Mem::base_disp(Gpr::RSP, stack_i * 8);
                        let rv = x64_load_gp(src, XS0, true, frame, buf);
                        X64Enc::new(buf).store(true, mem, rv);
                        stack_i += 1;
                    }
                }
                Some(RegClass::Fp) => {
                    if fp_i < target.fp_args.len() {
                        tmp_copies.push((Loc::Reg(PReg(target.fp_args[fp_i])), src, ty));
                        fp_i += 1;
                    } else {
                        let mem = Mem::base_disp(Gpr::RSP, stack_i * 8);
                        if matches!(ty, IrType::V128(_)) {
                            let xv = x64_load_v128(src, XFS0, frame, buf);
                            X64Enc::new(buf).movups_store(mem, xv);
                        } else {
                            let f64 = ty == IrType::F64;
                            let xv = x64_load_fp(src, XFS0, f64, frame, buf);
                            X64Enc::new(buf).store_fp(f64, mem, xv);
                        }
                        stack_i += 1;
                    }
                }
                None => continue,
            }
        }
    }
    if let Some((cloc, cgpr)) = extra_callee {
        tmp_copies.push((Loc::Reg(PReg(cgpr.0)), cloc, IrType::Ptr));
    }
    resolve_parallel_copies(tmp_copies, PReg(XS0.0), PReg(XFS0.0), resolved);
    for &mv in resolved.iter() {
        emit_x64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_x64_edge_copies(
    func: &IrFunc,
    alloc: &RegAllocation,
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
        tmp_copies.push((alloc.loc(param), alloc.loc(arg), func.val_ty(param)));
    }
    resolve_parallel_copies(tmp_copies, PReg(XS0.0), PReg(XFS0.0), resolved);
    for &mv in resolved.iter() {
        emit_x64_move(mv.dst, mv.src, mv.ty, frame, cfg, buf);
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
    frame: &FramePlan,
    cfg: &OptConfig,
    buf: &mut CodeBuf,
) {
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
fn x64_load_gp(loc: Loc, scratch: Gpr, _is_64: bool, frame: &FramePlan, buf: &mut CodeBuf) -> Gpr {
    match loc {
        Loc::Reg(r) => Gpr(r.0),
        Loc::Spill(slot) => {
            let prev = buf.push_origin(crate::link::OriginTag::SpillReload, slot);
            X64Enc::new(buf).load(
                true,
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
    alloc: &RegAllocation,
    frame: &FramePlan,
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
        let ra_raw = x64_load_gp(alloc.loc(a), XS0, false, frame, buf);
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
        if let Some(c) = const_ints[b.0 as usize] {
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
        let rb_raw = x64_load_gp(alloc.loc(b), XS1, false, frame, buf);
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
    let ra = x64_load_gp(alloc.loc(a), XS0, is_64, frame, buf);
    if let Some(c) = const_ints[b.0 as usize].filter(|&c| !is_64 || i32::try_from(c).is_ok()) {
        X64Enc::new(buf).cmp_imm(is_64, ra, c as i32);
    } else {
        let rb = x64_load_gp(alloc.loc(b), XS1, is_64, frame, buf);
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

#[inline]
fn fcmp_to_x64(c: FCmpCond) -> Cond {
    match c {
        FCmpCond::Eq => Cond::E,
        FCmpCond::Ne => Cond::Ne,
        FCmpCond::Lt => Cond::B,
        FCmpCond::Le => Cond::Be,
        FCmpCond::Gt => Cond::A,
        FCmpCond::Ge => Cond::Ae,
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
}
