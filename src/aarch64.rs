#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum AReg {
    X0 = 0,
    X1 = 1,
    X2 = 2,
    X3 = 3,
    X4 = 4,
    X5 = 5,
    X6 = 6,
    X7 = 7,
    X8 = 8,
    X9 = 9,
    X10 = 10,
    X11 = 11,
    X12 = 12,
    X13 = 13,
    X14 = 14,
    X15 = 15,
    X16 = 16,
    X17 = 17,
    X18 = 18,
    X19 = 19,
    X20 = 20,
    X21 = 21,
    X22 = 22,
    X23 = 23,
    X24 = 24,
    X25 = 25,
    X26 = 26,
    X27 = 27,
    X28 = 28,
    X29 = 29, // Frame Pointer (FP)
    X30 = 30, // Link Register (LR)
    Sp = 31,  // Stack Pointer
    Xzr = 32, // Zero Register
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArmCond {
    Eq = 0,
    Ne = 1,
    Hs = 2,
    Lo = 3,
    Mi = 4,
    Pl = 5,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
}

impl ArmCond {
    #[inline(always)]
    pub fn invert(self) -> Self {
        match self {
            ArmCond::Eq => ArmCond::Ne,
            ArmCond::Ne => ArmCond::Eq,
            ArmCond::Hs => ArmCond::Lo,
            ArmCond::Lo => ArmCond::Hs,
            ArmCond::Mi => ArmCond::Pl,
            ArmCond::Pl => ArmCond::Mi,
            ArmCond::Hi => ArmCond::Ls,
            ArmCond::Ls => ArmCond::Hi,
            ArmCond::Ge => ArmCond::Lt,
            ArmCond::Lt => ArmCond::Ge,
            ArmCond::Gt => ArmCond::Le,
            ArmCond::Le => ArmCond::Gt,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArmLabelId(pub u32);

#[derive(Default, Debug, Clone)]
pub struct ArmLabelData {
    pub offset: Option<usize>,
    pub b_cond_patches: Vec<(usize, ArmCond)>,
    pub b_patches: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmBranchTarget {
    Fallthrough,
    Jump(ArmLabelId),
}

#[derive(Clone, Copy, Debug)]
pub struct ArmReloc {
    pub symbol_id: u32,
    pub patch_offset: usize,
}

pub struct Arm64Assembler {
    pub code: Vec<u8>,
    pub relocs: Vec<ArmReloc>,
    pub sys_relocs: Vec<ArmReloc>,
    pub labels: Vec<ArmLabelData>,
}

impl Default for Arm64Assembler {
    fn default() -> Self {
        Self::new()
    }
}

impl Arm64Assembler {
    pub fn new() -> Self {
        Self::with_capacity(4096, 64)
    }

    pub fn with_capacity(code_cap: usize, reloc_cap: usize) -> Self {
        Self {
            code: Vec::with_capacity(code_cap),
            relocs: Vec::with_capacity(reloc_cap),
            sys_relocs: Vec::with_capacity(reloc_cap),
            labels: Vec::with_capacity(64),
        }
    }

    #[inline(always)]
    pub fn emit_u32(&mut self, val: u32) {
        let len = self.code.len();
        if len + 4 <= self.code.capacity() {
            unsafe {
                let ptr = self.code.as_mut_ptr().add(len) as *mut u32;
                std::ptr::write_unaligned(ptr, val.to_le());
                self.code.set_len(len + 4);
            }
        } else {
            self.code.extend_from_slice(&val.to_le_bytes());
        }
    }

    #[inline(always)]
    fn reg_num(reg: AReg) -> u32 {
        match reg {
            AReg::Xzr => 31,
            _ => reg as u32,
        }
    }

    pub fn prologue(&mut self, stack_size: u32) {
        // stp x29, x30, [sp, -16]!
        self.emit_u32(0xA9BF7BFD);
        // mov x29, sp -> add x29, sp, #0
        self.emit_u32(0x910003FD);
        // Save callee-saved registers x19-x24 (6 registers = 3 pairs)
        // stp x19, x20, [sp, -16]!
        self.emit_u32(0xA9BF53F3);
        // stp x21, x22, [sp, -16]!
        self.emit_u32(0xA9BF5BF5);
        // stp x23, x24, [sp, -16]!
        self.emit_u32(0xA9BF63F7);

        if stack_size > 0 {
            let aligned = (stack_size + 15) & !15;
            self.sub_sp_imm(aligned);
        }
    }

    pub fn epilogue(&mut self, stack_size: u32) {
        if stack_size > 0 {
            let aligned = (stack_size + 15) & !15;
            self.add_sp_imm(aligned);
        }
        // ldp x23, x24, [sp], #16
        self.emit_u32(0xA8C163F7);
        // ldp x21, x22, [sp], #16
        self.emit_u32(0xA8C15BF5);
        // ldp x19, x20, [sp], #16
        self.emit_u32(0xA8C153F3);
        // ldp x29, x30, [sp], #16
        self.emit_u32(0xA8C17BFD);
        // ret
        self.emit_u32(0xD65F03C0);
    }

    #[inline(always)]
    pub fn isb(&mut self) {
        // isb sy -> 0xD5033FDF
        self.emit_u32(0xD5033FDF);
    }

    #[inline(always)]
    pub fn mrs_cntvct(&mut self, reg: AReg) {
        let r = Self::reg_num(reg);
        // mrs Xt, CNTVCT_EL0 -> 0xD53BE040 | (r & 0x1F)
        self.emit_u32(0xD53BE040 | (r & 0x1F));
    }

    #[inline(always)]
    pub fn mrs_cntfrq(&mut self, reg: AReg) {
        let r = Self::reg_num(reg);
        // mrs Xt, CNTFRQ_EL0 -> 0xD53BE000 | (r & 0x1F)
        self.emit_u32(0xD53BE000 | (r & 0x1F));
    }

    pub fn sub_sp_imm(&mut self, mut imm: u32) {
        while imm > 4080 {
            self.emit_u32(0xD1000000 | (4080 << 10) | (31 << 5) | 31);
            imm -= 4080;
        }
        if imm > 0 {
            let aligned = (imm + 15) & !15;
            self.emit_u32(0xD1000000 | ((aligned & 0xFFF) << 10) | (31 << 5) | 31);
        }
    }

    pub fn add_sp_imm(&mut self, mut imm: u32) {
        while imm > 4080 {
            self.emit_u32(0x91000000 | (4080 << 10) | (31 << 5) | 31);
            imm -= 4080;
        }
        if imm > 0 {
            let aligned = (imm + 15) & !15;
            self.emit_u32(0x91000000 | ((aligned & 0xFFF) << 10) | (31 << 5) | 31);
        }
    }

    pub fn push_reg(&mut self, reg: AReg) {
        let r = Self::reg_num(reg);
        // str Xt, [sp, -16]!
        // 0xF8000000 | (0x1F0 << 12) | (0b11 << 10) | (31 << 5) | r
        self.emit_u32(0xF81F0FE0 | r);
    }

    pub fn pop_reg(&mut self, reg: AReg) {
        let r = Self::reg_num(reg);
        // ldr Xt, [sp], 16
        // 0xF8400000 | (0x010 << 12) | (0b01 << 10) | (31 << 5) | r
        self.emit_u32(0xF84107E0 | r);
    }

    pub fn mov_reg_imm64(&mut self, reg: AReg, imm: u64) {
        let rd = Self::reg_num(reg);
        if imm == 0 {
            // movz Xd, #0, lsl 0
            self.emit_u32(0xD2800000 | rd);
            return;
        }

        let mut first = true;
        for i in 0..4 {
            let chunk = ((imm >> (i * 16)) & 0xFFFF) as u32;
            if chunk != 0 || (first && i == 3) {
                if first {
                    // movz Xd, #chunk, lsl (i * 16)
                    self.emit_u32(0xD2800000 | (i << 21) | (chunk << 5) | rd);
                    first = false;
                } else {
                    // movk Xd, #chunk, lsl (i * 16)
                    self.emit_u32(0xF2800000 | (i << 21) | (chunk << 5) | rd);
                }
            }
        }
    }

    pub fn mov_reg_reg(&mut self, dst: AReg, src: AReg) {
        if dst == src {
            return;
        }
        let rd = Self::reg_num(dst);
        let rm = Self::reg_num(src);
        // orr Xd, XZR, Xm
        self.emit_u32(0xAA0003E0 | (rm << 16) | rd);
    }

    pub fn add_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.add_reg_reg_3(dst, dst, src);
    }

    pub fn add_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // add Xd, Xn, Xm
        self.emit_u32(0x8B000000 | (rm << 16) | (rn << 5) | rd);
    }

    pub fn sub_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.sub_reg_reg_3(dst, dst, src);
    }

    pub fn sub_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // sub Xd, Xn, Xm
        self.emit_u32(0xCB000000 | (rm << 16) | (rn << 5) | rd);
    }

    pub fn add_reg_imm(&mut self, dst: AReg, src: AReg, imm: u32) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(src);
        if imm <= 4095 {
            self.emit_u32(0x91000000 | ((imm & 0xFFF) << 10) | (rn << 5) | rd);
        } else {
            self.mov_reg_imm64(AReg::X11, imm as u64);
            self.add_reg_reg_3(dst, src, AReg::X11);
        }
    }

    pub fn sub_reg_imm(&mut self, dst: AReg, src: AReg, imm: u32) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(src);
        if imm <= 4095 {
            self.emit_u32(0xD1000000 | ((imm & 0xFFF) << 10) | (rn << 5) | rd);
        } else {
            self.mov_reg_imm64(AReg::X11, imm as u64);
            self.sub_reg_reg_3(dst, src, AReg::X11);
        }
    }

    pub fn imul_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.mul_reg_reg_3(dst, dst, src);
    }

    pub fn mul_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // mul Xd, Xn, Xm -> madd Xd, Xn, Xm, XZR
        self.emit_u32(0x9B007C00 | (rm << 16) | (rn << 5) | rd);
    }

    pub fn sdiv_reg_reg(&mut self, dst: AReg, a: AReg, b: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // sdiv Xd, Xn, Xm
        self.emit_u32(0x9AC00C00 | (rm << 16) | (rn << 5) | rd);
    }

    pub fn udiv_reg_reg(&mut self, dst: AReg, a: AReg, b: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // udiv Xd, Xn, Xm
        self.emit_u32(0x9AC00800 | (rm << 16) | (rn << 5) | rd);
    }

    pub fn msub_reg_reg(&mut self, dst: AReg, a: AReg, b: AReg, c: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        let ra = Self::reg_num(c);
        // msub Xd, Xn, Xm, Xa -> Xa - (Xn * Xm)
        self.emit_u32(0x9B008000 | (rm << 16) | (ra << 10) | (rn << 5) | rd);
    }

    pub fn and_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // and Xd, Xn, Xm
        self.emit_u32(0x8A000000 | (rm << 16) | (rn << 5) | rd);
    }

    pub fn and_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.and_reg_reg_3(dst, dst, src);
    }

    pub fn orr_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // orr Xd, Xn, Xm
        self.emit_u32(0xAA000000 | (rm << 16) | (rn << 5) | rd);
    }

    pub fn orr_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.orr_reg_reg_3(dst, dst, src);
    }

    pub fn eor_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // eor Xd, Xn, Xm
        self.emit_u32(0xCA000000 | (rm << 16) | (rn << 5) | rd);
    }

    pub fn eor_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.eor_reg_reg_3(dst, dst, src);
    }

    pub fn mvn_reg_reg(&mut self, dst: AReg, src: AReg) {
        let rd = Self::reg_num(dst);
        let rm = Self::reg_num(src);
        // mvn Xd, Xm -> orn Xd, XZR, Xm
        self.emit_u32(0xAA2003E0 | (rm << 16) | rd);
    }

    pub fn lslv_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // lslv Xd, Xn, Xm
        self.emit_u32(0x9AC02000 | (rm << 16) | (rn << 5) | rd);
    }

    pub fn lsrv_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // lsrv Xd, Xn, Xm
        self.emit_u32(0x9AC02400 | (rm << 16) | (rn << 5) | rd);
    }

    pub fn cmp_reg_reg(&mut self, a: AReg, b: AReg) {
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // cmp Xn, Xm -> subs XZR, Xn, Xm
        self.emit_u32(0xEB00001F | (rm << 16) | (rn << 5));
    }

    pub fn cmp_reg_imm32(&mut self, a: AReg, imm: i32) {
        let rn = Self::reg_num(a);
        if imm >= 0 && imm <= 4095 {
            // cmp Xn, #imm -> subs XZR, Xn, #imm
            self.emit_u32(0xF100001F | ((imm as u32) << 10) | (rn << 5));
        } else {
            self.mov_reg_imm64(AReg::X9, imm as u64);
            self.cmp_reg_reg(a, AReg::X9);
        }
    }

    pub fn cmp_reg_imm64(&mut self, a: AReg, imm: u64) {
        let rn = Self::reg_num(a);
        if imm <= 4095 {
            // cmp Xn, #imm -> subs XZR, Xn, #imm
            self.emit_u32(0xF100001F | ((imm as u32) << 10) | (rn << 5));
        } else {
            self.mov_reg_imm64(AReg::X9, imm);
            self.cmp_reg_reg(a, AReg::X9);
        }
    }

    pub fn test_reg_reg(&mut self, a: AReg, b: AReg) {
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        // tst Xn, Xm -> ands XZR, Xn, Xm
        self.emit_u32(0xEA00001F | (rm << 16) | (rn << 5));
    }

    pub fn cset_reg(&mut self, dst: AReg, cond: ArmCond) {
        let rd = Self::reg_num(dst);
        // cset Xd, cond -> csinc Xd, XZR, XZR, invert(cond)
        let inv = (cond as u32) ^ 1;
        self.emit_u32(0x9A9F07E0 | (inv << 12) | rd);
    }

    pub fn csel_reg(&mut self, dst: AReg, src1: AReg, src2: AReg, cond: ArmCond) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(src1);
        let rm = Self::reg_num(src2);
        // csel Xd, Xn, Xm, cond
        self.emit_u32(0x9A800000 | (rm << 16) | ((cond as u32) << 12) | (rn << 5) | rd);
    }

    pub fn neg_reg(&mut self, reg: AReg) {
        let rd = Self::reg_num(reg);
        // neg Xd, Xd -> sub Xd, XZR, Xd
        self.emit_u32(0xCB0003E0 | (rd << 16) | rd);
    }

    pub fn not_reg(&mut self, reg: AReg) {
        let rd = Self::reg_num(reg);
        // mvn Xd, Xd -> orn Xd, XZR, Xd
        self.emit_u32(0xAA2003E0 | (rd << 16) | rd);
    }

    pub fn shr_reg_imm8(&mut self, reg: AReg, imm: u8) {
        let rd = Self::reg_num(reg);
        let shift = (imm & 63) as u32;
        // lsr Xd, Xd, #shift -> ubfm Xd, Xd, #shift, #63
        self.emit_u32(0xD3400000 | (shift << 16) | (63 << 10) | (rd << 5) | rd);
    }

    pub fn and_reg_imm32(&mut self, reg: AReg, imm: u32) {
        self.mov_reg_imm64(AReg::X9, imm as u64);
        let rd = Self::reg_num(reg);
        // and Xd, Xd, X9
        self.emit_u32(0x8A000000 | (9 << 16) | (rd << 5) | rd);
    }

    pub fn lea_reg_mem(&mut self, dst: AReg, base: AReg, offset: i32) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(base);
        if offset >= 0 && offset <= 4095 {
            // add Xd, Xn, #offset
            self.emit_u32(0x91000000 | ((offset as u32) << 10) | (rn << 5) | rd);
        } else if offset < 0 && (-offset) <= 4095 {
            // sub Xd, Xn, #(-offset)
            let abs_off = (-offset) as u32;
            self.emit_u32(0xD1000000 | (abs_off << 10) | (rn << 5) | rd);
        } else {
            let scratch = if base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            self.mov_reg_imm64(scratch, offset.unsigned_abs() as u64);
            if offset >= 0 {
                self.add_reg_reg_3(dst, base, scratch);
            } else {
                self.sub_reg_reg_3(dst, base, scratch);
            }
        }
    }

    pub fn mov_reg_mem(&mut self, dst: AReg, base: AReg, offset: i32) {
        let rt = Self::reg_num(dst);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 8 == 0) && (offset / 8) < 4096 {
            // ldr Xt, [Xn, #pimm]
            let pimm = (offset / 8) as u32;
            self.emit_u32(0xF9400000 | (pimm << 10) | (rn << 5) | rt);
        } else if offset >= -256 && offset <= 255 {
            // ldur Xt, [Xn, #simm9]
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0xF8400000 | (simm << 12) | (rn << 5) | rt);
        } else {
            let scratch = if dst == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            self.emit_u32(0xF9400000 | (s_num << 5) | rt);
        }
    }

    pub fn mov_reg_mem32(&mut self, dst: AReg, base: AReg, offset: i32) {
        let rt = Self::reg_num(dst);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 4 == 0) && (offset / 4) < 4096 {
            // ldr Wt, [Xn, #pimm]
            let pimm = (offset / 4) as u32;
            self.emit_u32(0xB9400000 | (pimm << 10) | (rn << 5) | rt);
        } else if offset >= -256 && offset <= 255 {
            // ldur Wt, [Xn, #simm9]
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0xB8400000 | (simm << 12) | (rn << 5) | rt);
        } else {
            let scratch = if dst == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            self.emit_u32(0xB9400000 | (s_num << 5) | rt);
        }
    }

    pub fn mov_reg_mem16(&mut self, dst: AReg, base: AReg, offset: i32) {
        let rt = Self::reg_num(dst);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 2 == 0) && (offset / 2) < 4096 {
            // ldrh Wt, [Xn, #pimm]
            let pimm = (offset / 2) as u32;
            self.emit_u32(0x79400000 | (pimm << 10) | (rn << 5) | rt);
        } else if offset >= -256 && offset <= 255 {
            // ldurh Wt, [Xn, #simm9]
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0x78400000 | (simm << 12) | (rn << 5) | rt);
        } else {
            let scratch = if dst == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            self.emit_u32(0x79400000 | (s_num << 5) | rt);
        }
    }

    pub fn mov_reg_mem8(&mut self, dst: AReg, base: AReg, offset: i32) {
        let rt = Self::reg_num(dst);
        let rn = Self::reg_num(base);
        if offset >= 0 && offset < 4096 {
            // ldrb Wt, [Xn, #pimm]
            self.emit_u32(0x39400000 | ((offset as u32) << 10) | (rn << 5) | rt);
        } else if offset >= -256 && offset <= 255 {
            // ldurb Wt, [Xn, #simm9]
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0x38400000 | (simm << 12) | (rn << 5) | rt);
        } else {
            let scratch = if dst == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            self.emit_u32(0x39400000 | (s_num << 5) | rt);
        }
    }

    pub fn mov_mem_reg(&mut self, base: AReg, offset: i32, src: AReg) {
        let rt = Self::reg_num(src);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 8 == 0) && (offset / 8) < 4096 {
            // str Xt, [Xn, #pimm]
            let pimm = (offset / 8) as u32;
            self.emit_u32(0xF9000000 | (pimm << 10) | (rn << 5) | rt);
        } else if offset >= -256 && offset <= 255 {
            // stur Xt, [Xn, #simm9]
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0xF8000000 | (simm << 12) | (rn << 5) | rt);
        } else {
            let scratch = if src == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            self.emit_u32(0xF9000000 | (s_num << 5) | rt);
        }
    }

    pub fn mov_mem_reg32(&mut self, base: AReg, offset: i32, src: AReg) {
        let rt = Self::reg_num(src);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 4 == 0) && (offset / 4) < 4096 {
            // str Wt, [Xn, #pimm]
            let pimm = (offset / 4) as u32;
            self.emit_u32(0xB9000000 | (pimm << 10) | (rn << 5) | rt);
        } else if offset >= -256 && offset <= 255 {
            // stur Wt, [Xn, #simm9]
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0xB8000000 | (simm << 12) | (rn << 5) | rt);
        } else {
            let scratch = if src == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            self.emit_u32(0xB9000000 | (s_num << 5) | rt);
        }
    }

    pub fn mov_mem_reg16(&mut self, base: AReg, offset: i32, src: AReg) {
        let rt = Self::reg_num(src);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 2 == 0) && (offset / 2) < 4096 {
            // strh Wt, [Xn, #pimm]
            let pimm = (offset / 2) as u32;
            self.emit_u32(0x79000000 | (pimm << 10) | (rn << 5) | rt);
        } else if offset >= -256 && offset <= 255 {
            // sturh Wt, [Xn, #simm9]
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0x78000000 | (simm << 12) | (rn << 5) | rt);
        } else {
            let scratch = if src == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            self.emit_u32(0x79000000 | (s_num << 5) | rt);
        }
    }

    pub fn mov_mem_reg8(&mut self, base: AReg, offset: i32, src: AReg) {
        let rt = Self::reg_num(src);
        let rn = Self::reg_num(base);
        if offset >= 0 && offset < 4096 {
            // strb Wt, [Xn, #pimm]
            self.emit_u32(0x39000000 | ((offset as u32) << 10) | (rn << 5) | rt);
        } else if offset >= -256 && offset <= 255 {
            // sturb Wt, [Xn, #simm9]
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0x38000000 | (simm << 12) | (rn << 5) | rt);
        } else {
            let scratch = if src == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            self.emit_u32(0x39000000 | (s_num << 5) | rt);
        }
    }

    pub fn jmp_rel32(&mut self, rel_bytes: i32) {
        let imm26 = ((rel_bytes / 4) as u32) & 0x03FFFFFF;
        // b <rel>
        self.emit_u32(0x14000000 | imm26);
    }

    pub fn jcc_rel32(&mut self, cond: ArmCond, rel_bytes: i32) {
        let imm19 = ((rel_bytes / 4) as u32) & 0x7FFFF;
        let c = cond as u32;
        // b.cond <rel>
        self.emit_u32(0x54000000 | (imm19 << 5) | c);
    }

    pub fn call_rel32(&mut self, symbol_id: u32) {
        let patch_offset = self.code.len();
        // bl 0 (to be backpatched)
        self.emit_u32(0x94000000);
        self.relocs.push(ArmReloc {
            symbol_id,
            patch_offset,
        });
    }

    pub fn call_rel32_sys(&mut self, sys_id: u32) {
        let patch_offset = self.code.len();
        // bl 0 (to be backpatched)
        self.emit_u32(0x94000000);
        self.sys_relocs.push(ArmReloc {
            symbol_id: sys_id,
            patch_offset,
        });
    }

    pub fn adr_reg_rel21(&mut self, reg: AReg, symbol_id: u32) {
        let rd = Self::reg_num(reg);
        let patch_offset = self.code.len();
        // adr Xd, 0 (to be backpatched)
        self.emit_u32(0x10000000 | rd);
        self.relocs.push(ArmReloc {
            symbol_id,
            patch_offset,
        });
    }

    pub fn adr_reg_rel21_sys(&mut self, reg: AReg, symbol_id: u32) {
        let rd = Self::reg_num(reg);
        let patch_offset = self.code.len();
        // adr Xd, 0 (to be backpatched)
        self.emit_u32(0x10000000 | rd);
        self.sys_relocs.push(ArmReloc {
            symbol_id,
            patch_offset,
        });
    }

    pub fn call_reg(&mut self, reg: AReg) {
        let rn = Self::reg_num(reg);
        // blr Xn
        self.emit_u32(0xD63F0000 | (rn << 5));
    }

    pub fn patch_b(&mut self, offset: usize, target: usize) {
        let diff = (target as i64) - (offset as i64);
        let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
        let insn = 0x14000000 | imm26;
        self.code[offset..offset + 4].copy_from_slice(&insn.to_le_bytes());
    }

    pub fn patch_b_cond(&mut self, offset: usize, target: usize, cond: ArmCond) {
        let diff = (target as i64) - (offset as i64);
        let imm19 = ((diff / 4) as u32) & 0x7FFFF;
        let c = cond as u32;
        let insn = 0x54000000 | (imm19 << 5) | c;
        self.code[offset..offset + 4].copy_from_slice(&insn.to_le_bytes());
    }

    pub fn patch_bl(&mut self, offset: usize, target: usize) {
        let diff = (target as i64) - (offset as i64);
        let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
        let insn = 0x94000000 | imm26;
        self.code[offset..offset + 4].copy_from_slice(&insn.to_le_bytes());
    }

    #[inline(always)]
    pub fn new_label(&mut self) -> ArmLabelId {
        let id = ArmLabelId(self.labels.len() as u32);
        self.labels.push(ArmLabelData::default());
        id
    }

    pub fn bind_label(&mut self, label: ArmLabelId) {
        let target = self.code.len();
        let idx = label.0 as usize;
        if idx >= self.labels.len() {
            return;
        }
        self.labels[idx].offset = Some(target);
        let b_cond_patches = std::mem::take(&mut self.labels[idx].b_cond_patches);
        for (p, cond) in b_cond_patches {
            self.patch_b_cond(p, target, cond);
        }
        let b_patches = std::mem::take(&mut self.labels[idx].b_patches);
        for p in b_patches {
            self.patch_b(p, target);
        }
    }

    pub fn emit_b_cond_to(&mut self, cond: ArmCond, target: ArmBranchTarget) {
        match target {
            ArmBranchTarget::Fallthrough => {}
            ArmBranchTarget::Jump(label) => {
                let idx = label.0 as usize;
                if idx < self.labels.len() {
                    if let Some(target_offset) = self.labels[idx].offset {
                        let diff = (target_offset as i64) - (self.code.len() as i64);
                        let word_offset = (diff / 4) as i32;
                        self.b_cond(cond, word_offset);
                        return;
                    }
                }
                let patch = self.code.len();
                self.b_cond(cond, 0);
                if idx < self.labels.len() {
                    self.labels[idx].b_cond_patches.push((patch, cond));
                }
            }
        }
    }

    pub fn emit_b_to(&mut self, target: ArmBranchTarget) {
        match target {
            ArmBranchTarget::Fallthrough => {}
            ArmBranchTarget::Jump(label) => {
                let idx = label.0 as usize;
                if idx < self.labels.len() {
                    if let Some(target_offset) = self.labels[idx].offset {
                        let diff = (target_offset as i64) - (self.code.len() as i64);
                        self.jmp_rel32(diff as i32);
                        return;
                    }
                }
                let patch = self.code.len();
                self.jmp_rel32(0);
                if idx < self.labels.len() {
                    self.labels[idx].b_patches.push(patch);
                }
            }
        }
    }

    pub fn b_cond(&mut self, cond: ArmCond, word_offset: i32) {
        let imm19 = (word_offset as u32) & 0x7FFFF;
        let c = cond as u32;
        self.emit_u32(0x54000000 | (imm19 << 5) | c);
    }

    pub fn brk(&mut self, imm16: u16) {
        self.emit_u32(0xD4200000 | ((imm16 as u32) << 5));
    }

    pub fn backpatch(&mut self, symbol_offsets: &[Option<usize>]) {
        for reloc in &self.relocs {
            if let Some(Some(target_off)) = symbol_offsets.get(reloc.symbol_id as usize) {
                let diff = (*target_off as i64) - (reloc.patch_offset as i64);
                let current_insn = u32::from_le_bytes(
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .try_into()
                        .unwrap(),
                );
                if (current_insn & 0x1F000000) == 0x10000000 {
                    // adr Xd, <diff>
                    let rd = current_insn & 0x1F;
                    let imm21 = (diff as u32) & 0x1FFFFF;
                    let insn =
                        0x10000000 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7FFFF) << 5) | rd;
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .copy_from_slice(&insn.to_le_bytes());
                } else {
                    // bl <diff>
                    let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
                    let insn = 0x94000000 | imm26;
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .copy_from_slice(&insn.to_le_bytes());
                }
            }
        }
    }

    pub fn backpatch_sys(&mut self, sys_offsets: &[Option<usize>]) {
        for reloc in &self.sys_relocs {
            if let Some(Some(target_off)) = sys_offsets.get(reloc.symbol_id as usize) {
                let diff = (*target_off as i64) - (reloc.patch_offset as i64);
                let current_insn = u32::from_le_bytes(
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .try_into()
                        .unwrap(),
                );
                if (current_insn & 0x1F000000) == 0x10000000 {
                    // adr Xd, <diff>
                    let rd = current_insn & 0x1F;
                    let imm21 = (diff as u32) & 0x1FFFFF;
                    let insn =
                        0x10000000 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7FFFF) << 5) | rd;
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .copy_from_slice(&insn.to_le_bytes());
                } else {
                    let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
                    let insn = 0x94000000 | imm26;
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .copy_from_slice(&insn.to_le_bytes());
                }
            }
        }
    }

    pub fn emit_rt_print_newline(&mut self) {
        // stp fp, lr, [sp, #-16]!
        self.emit_u32(0xA9BF7BFD);
        // mov fp, sp
        self.emit_u32(0x910003FD);

        // Store '\n' at [sp, #-16]!
        self.mov_reg_imm64(AReg::X14, 10);
        self.mov_mem_reg8(AReg::X29, -1, AReg::X14);

        self.lea_reg_mem(AReg::X1, AReg::X29, -1); // buffer
        self.mov_reg_imm64(AReg::X2, 1);           // len = 1
        self.mov_reg_imm64(AReg::X0, 1);           // stdout

        // macOS write syscall: 0x2000004
        self.emit_u32(0xD2800090); // movz x16, #4
        self.emit_u32(0xF2A04010); // movk x16, #0x200, lsl #16
        self.emit_u32(0xD4001001); // svc #0x80

        // ldp fp, lr, [sp], #16; ret
        self.emit_u32(0xA8C17BFD);
        self.emit_u32(0xD65F03C0);
    }

    pub fn emit_rt_print_i64(&mut self) {
        // Input in x0: i64 to format and print with trailing newline
        // stp fp, lr, [sp, #-48]!
        self.emit_u32(0xA9BD7BFD);
        // mov fp, sp
        self.emit_u32(0x910003FD);

        // Store '\n' (10) at [fp + 47]
        self.mov_reg_imm64(AReg::X14, 10);
        self.mov_mem_reg8(AReg::X29, 47, AReg::X14);
        // x10 = fp + 47
        self.lea_reg_mem(AReg::X10, AReg::X29, 47);

        // If x0 == 0, print '0'
        self.cmp_reg_imm32(AReg::X0, 0);
        let jump_not_zero = self.code.len();
        self.jcc_rel32(ArmCond::Ne, 0);

        // Zero case: store '0' (48) at [x10 - 1]
        self.lea_reg_mem(AReg::X10, AReg::X10, -1);
        self.mov_reg_imm64(AReg::X14, 48);
        self.mov_mem_reg8(AReg::X10, 0, AReg::X14);
        let jump_do_write = self.code.len();
        self.jmp_rel32(0);

        // Non-zero:
        let not_zero_target = self.code.len();
        self.patch_b_cond(jump_not_zero, not_zero_target, ArmCond::Ne);

        self.mov_reg_reg(AReg::X9, AReg::X0);
        self.mov_reg_imm64(AReg::X12, 0); // is_negative = 0
        self.cmp_reg_imm32(AReg::X9, 0);
        let jump_not_neg = self.code.len();
        self.jcc_rel32(ArmCond::Ge, 0);
        self.mov_reg_imm64(AReg::X12, 1);
        self.neg_reg(AReg::X9);

        let not_neg_target = self.code.len();
        self.patch_b_cond(jump_not_neg, not_neg_target, ArmCond::Ge);

        // Div loop:
        let div_loop_target = self.code.len();
        self.mov_reg_imm64(AReg::X11, 10);
        self.udiv_reg_reg(AReg::X13, AReg::X9, AReg::X11);
        self.msub_reg_reg(AReg::X14, AReg::X13, AReg::X11, AReg::X9);
        self.lea_reg_mem(AReg::X14, AReg::X14, 48); // + '0'
        self.lea_reg_mem(AReg::X10, AReg::X10, -1);
        self.mov_mem_reg8(AReg::X10, 0, AReg::X14);
        self.mov_reg_reg(AReg::X9, AReg::X13);
        self.cmp_reg_imm32(AReg::X9, 0);
        let jump_loop_again = self.code.len();
        self.jcc_rel32(ArmCond::Ne, 0);
        self.patch_b_cond(jump_loop_again, div_loop_target, ArmCond::Ne);

        // Check if was negative:
        self.cmp_reg_imm32(AReg::X12, 0);
        let jump_skip_minus = self.code.len();
        self.jcc_rel32(ArmCond::Eq, 0);
        self.mov_reg_imm64(AReg::X14, 45); // '-'
        self.lea_reg_mem(AReg::X10, AReg::X10, -1);
        self.mov_mem_reg8(AReg::X10, 0, AReg::X14);
        let skip_minus_target = self.code.len();
        self.patch_b_cond(jump_skip_minus, skip_minus_target, ArmCond::Eq);

        // .Ldo_write:
        let do_write_target = self.code.len();
        self.patch_b(jump_do_write, do_write_target);

        // x2 = len = (fp + 48) - x10
        self.lea_reg_mem(AReg::X1, AReg::X29, 48);
        self.sub_reg_reg_3(AReg::X2, AReg::X1, AReg::X10);
        self.mov_reg_reg(AReg::X1, AReg::X10); // buffer
        self.mov_reg_imm64(AReg::X0, 1);       // stdout

        // macOS write syscall: 0x2000004
        self.emit_u32(0xD2800090); // movz x16, #4
        self.emit_u32(0xF2A04010); // movk x16, #0x200, lsl #16
        self.emit_u32(0xD4001001); // svc #0x80

        // epilogue: ldp fp, lr, [sp], #48; ret
        self.emit_u32(0xA8C37BFD);
        self.emit_u32(0xD65F03C0);
    }

    // --- Scalar Floating-Point Instructions ---

    pub fn fmov_s_w(&mut self, dst_fp: u8, src_gp: AReg) {
        // fmov Sd, Wn
        let vd = (dst_fp & 31) as u32;
        let wn = Self::reg_num(src_gp);
        self.emit_u32(0x1E270000 | (wn << 5) | vd);
    }

    pub fn fmov_w_s(&mut self, dst_gp: AReg, src_fp: u8) {
        // fmov Wd, Sn
        let wn = Self::reg_num(dst_gp);
        let vd = (src_fp & 31) as u32;
        self.emit_u32(0x1E260000 | (vd << 5) | wn);
    }

    pub fn fmov_d_x(&mut self, dst_fp: u8, src_gp: AReg) {
        // fmov Dd, Xn
        let vd = (dst_fp & 31) as u32;
        let xn = Self::reg_num(src_gp);
        self.emit_u32(0x9E670000 | (xn << 5) | vd);
    }

    pub fn fmov_x_d(&mut self, dst_gp: AReg, src_fp: u8) {
        // fmov Xd, Dn
        let xn = Self::reg_num(dst_gp);
        let vd = (src_fp & 31) as u32;
        self.emit_u32(0x9E660000 | (vd << 5) | xn);
    }

    pub fn fadd_s(&mut self, dst: u8, src1: u8, src2: u8) {
        // fadd Sd, Sn, Sm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E202800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fsub_s(&mut self, dst: u8, src1: u8, src2: u8) {
        // fsub Sd, Sn, Sm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E203800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fmul_s(&mut self, dst: u8, src1: u8, src2: u8) {
        // fmul Sd, Sn, Sm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E200800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fdiv_s(&mut self, dst: u8, src1: u8, src2: u8) {
        // fdiv Sd, Sn, Sm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E201800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fneg_s(&mut self, dst: u8, src: u8) {
        // fneg Sd, Sn
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E214000 | (vn << 5) | vd);
    }

    pub fn fcmp_s(&mut self, src1: u8, src2: u8) {
        // fcmp Sn, Sm
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E202000 | (vm << 16) | (vn << 5));
    }

    pub fn fadd_d(&mut self, dst: u8, src1: u8, src2: u8) {
        // fadd Dd, Dn, Dm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E602800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fsub_d(&mut self, dst: u8, src1: u8, src2: u8) {
        // fsub Dd, Dn, Dm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E603800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fmul_d(&mut self, dst: u8, src1: u8, src2: u8) {
        // fmul Dd, Dn, Dm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E600800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fdiv_d(&mut self, dst: u8, src1: u8, src2: u8) {
        // fdiv Dd, Dn, Dm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E601800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fneg_d(&mut self, dst: u8, src: u8) {
        // fneg Dd, Dn
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E614000 | (vn << 5) | vd);
    }

    pub fn fcmp_d(&mut self, src1: u8, src2: u8) {
        // fcmp Dn, Dm
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E602000 | (vm << 16) | (vn << 5));
    }

    pub fn fsqrt_s(&mut self, dst: u8, src: u8) {
        // fsqrt Sd, Sn
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E21C000 | (vn << 5) | vd);
    }

    pub fn fsqrt_d(&mut self, dst: u8, src: u8) {
        // fsqrt Dd, Dn
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E61C000 | (vn << 5) | vd);
    }

    pub fn fmin_s(&mut self, dst: u8, src1: u8, src2: u8) {
        // fmin Sd, Sn, Sm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E205800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fmin_d(&mut self, dst: u8, src1: u8, src2: u8) {
        // fmin Dd, Dn, Dm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E605800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fmax_s(&mut self, dst: u8, src1: u8, src2: u8) {
        // fmax Sd, Sn, Sm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E204800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fmax_d(&mut self, dst: u8, src1: u8, src2: u8) {
        // fmax Dd, Dn, Dm
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E604800 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn fabs_s(&mut self, dst: u8, src: u8) {
        // fabs Sd, Sn
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E20C000 | (vn << 5) | vd);
    }

    pub fn fabs_d(&mut self, dst: u8, src: u8) {
        // fabs Dd, Dn
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E60C000 | (vn << 5) | vd);
    }

    pub fn fcvt_d_s(&mut self, dst_d: u8, src_s: u8) {
        // fcvt Dd, Sn
        let vd = (dst_d & 31) as u32;
        let vn = (src_s & 31) as u32;
        self.emit_u32(0x1E22C000 | (vn << 5) | vd);
    }

    pub fn fcvt_s_d(&mut self, dst_s: u8, src_d: u8) {
        // fcvt Sd, Dn
        let vd = (dst_s & 31) as u32;
        let vn = (src_d & 31) as u32;
        self.emit_u32(0x1E624000 | (vn << 5) | vd);
    }

    pub fn scvtf_s_w(&mut self, dst_s: u8, src_w: AReg) {
        let vd = (dst_s & 31) as u32;
        let wn = Self::reg_num(src_w);
        self.emit_u32(0x1E220000 | (wn << 5) | vd);
    }

    pub fn scvtf_s_x(&mut self, dst_s: u8, src_x: AReg) {
        let vd = (dst_s & 31) as u32;
        let xn = Self::reg_num(src_x);
        self.emit_u32(0x9E220000 | (xn << 5) | vd);
    }

    pub fn scvtf_d_w(&mut self, dst_d: u8, src_w: AReg) {
        let vd = (dst_d & 31) as u32;
        let wn = Self::reg_num(src_w);
        self.emit_u32(0x1E620000 | (wn << 5) | vd);
    }

    pub fn scvtf_d_x(&mut self, dst_d: u8, src_x: AReg) {
        let vd = (dst_d & 31) as u32;
        let xn = Self::reg_num(src_x);
        self.emit_u32(0x9E620000 | (xn << 5) | vd);
    }

    pub fn ucvtf_s_w(&mut self, dst_s: u8, src_w: AReg) {
        let vd = (dst_s & 31) as u32;
        let wn = Self::reg_num(src_w);
        self.emit_u32(0x1E230000 | (wn << 5) | vd);
    }

    pub fn ucvtf_s_x(&mut self, dst_s: u8, src_x: AReg) {
        let vd = (dst_s & 31) as u32;
        let xn = Self::reg_num(src_x);
        self.emit_u32(0x9E230000 | (xn << 5) | vd);
    }

    pub fn ucvtf_d_w(&mut self, dst_d: u8, src_w: AReg) {
        let vd = (dst_d & 31) as u32;
        let wn = Self::reg_num(src_w);
        self.emit_u32(0x1E630000 | (wn << 5) | vd);
    }

    pub fn ucvtf_d_x(&mut self, dst_d: u8, src_x: AReg) {
        let vd = (dst_d & 31) as u32;
        let xn = Self::reg_num(src_x);
        self.emit_u32(0x9E630000 | (xn << 5) | vd);
    }

    pub fn fcvtzs_w_s(&mut self, dst_w: AReg, src_s: u8) {
        let wd = Self::reg_num(dst_w);
        let vn = (src_s & 31) as u32;
        self.emit_u32(0x1E380000 | (vn << 5) | wd);
    }

    pub fn fcvtzs_x_s(&mut self, dst_x: AReg, src_s: u8) {
        let xd = Self::reg_num(dst_x);
        let vn = (src_s & 31) as u32;
        self.emit_u32(0x9E380000 | (vn << 5) | xd);
    }

    pub fn fcvtzs_w_d(&mut self, dst_w: AReg, src_d: u8) {
        let wd = Self::reg_num(dst_w);
        let vn = (src_d & 31) as u32;
        self.emit_u32(0x1E780000 | (vn << 5) | wd);
    }

    pub fn fcvtzs_x_d(&mut self, dst_x: AReg, src_d: u8) {
        let xd = Self::reg_num(dst_x);
        let vn = (src_d & 31) as u32;
        self.emit_u32(0x9E780000 | (vn << 5) | xd);
    }

    pub fn fcvtzu_w_s(&mut self, dst_w: AReg, src_s: u8) {
        let wd = Self::reg_num(dst_w);
        let vn = (src_s & 31) as u32;
        self.emit_u32(0x1E390000 | (vn << 5) | wd);
    }

    pub fn fcvtzu_x_s(&mut self, dst_x: AReg, src_s: u8) {
        let xd = Self::reg_num(dst_x);
        let vn = (src_s & 31) as u32;
        self.emit_u32(0x9E390000 | (vn << 5) | xd);
    }

    pub fn fcvtzu_w_d(&mut self, dst_w: AReg, src_d: u8) {
        let wd = Self::reg_num(dst_w);
        let vn = (src_d & 31) as u32;
        self.emit_u32(0x1E790000 | (vn << 5) | wd);
    }

    pub fn fcvtzu_x_d(&mut self, dst_x: AReg, src_d: u8) {
        let xd = Self::reg_num(dst_x);
        let vn = (src_d & 31) as u32;
        self.emit_u32(0x9E790000 | (vn << 5) | xd);
    }

    pub fn sxtb(&mut self, dst: AReg, src: AReg) {
        let xd = Self::reg_num(dst);
        let wn = Self::reg_num(src);
        self.emit_u32(0x93401C00 | (wn << 5) | xd);
    }

    pub fn sxth(&mut self, dst: AReg, src: AReg) {
        let xd = Self::reg_num(dst);
        let wn = Self::reg_num(src);
        self.emit_u32(0x93403C00 | (wn << 5) | xd);
    }

    pub fn sxtw(&mut self, dst: AReg, src: AReg) {
        let xd = Self::reg_num(dst);
        let wn = Self::reg_num(src);
        self.emit_u32(0x93407C00 | (wn << 5) | xd);
    }

    pub fn uxtw(&mut self, dst: AReg, src: AReg) {
        let xd = Self::reg_num(dst);
        let wn = Self::reg_num(src);
        self.emit_u32(0xD3407C00 | (wn << 5) | xd);
    }

    // --- NEON Vector Instructions (128-bit) ---

    pub fn neon_fadd(&mut self, dst: u8, src1: u8, src2: u8) {
        // fadd Vd.4s, Vn.4s, Vm.4s
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4E20D400 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn neon_fsub(&mut self, dst: u8, src1: u8, src2: u8) {
        // fsub Vd.4s, Vn.4s, Vm.4s
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4EA0D400 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn neon_fmul(&mut self, dst: u8, src1: u8, src2: u8) {
        // fmul Vd.4s, Vn.4s, Vm.4s
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4E20DC00 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn neon_fdiv(&mut self, dst: u8, src1: u8, src2: u8) {
        // fdiv Vd.4s, Vn.4s, Vm.4s
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4E20FC00 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn neon_mov(&mut self, dst: u8, src: u8) {
        // orr Vd.16b, Vn.16b, Vn.16b (mov)
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x4EA01C00 | (vn << 16) | (vn << 5) | vd);
    }

    pub fn neon_dup_scalar(&mut self, dst: u8, src_gp: AReg) {
        // dup Vd.4s, Wn
        let vd = (dst & 31) as u32;
        let wn = Self::reg_num(src_gp);
        self.emit_u32(0x4E040C00 | (wn << 5) | vd);
    }

    pub fn neon_bsl(&mut self, dst: u8, src_true: u8, src_false: u8) {
        // bsl Vd.16b, Vn.16b, Vm.16b (Vd = (Vd & Vn) | (~Vd & Vm))
        let vd = (dst & 31) as u32;
        let vn = (src_true & 31) as u32;
        let vm = (src_false & 31) as u32;
        self.emit_u32(0x6E601C00 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn neon_zero(&mut self, dst: u8) {
        // eor Vd.16b, Vd.16b, Vd.16b
        let vd = (dst & 31) as u32;
        self.emit_u32(0x6E201C00 | (vd << 16) | (vd << 5) | vd);
    }

    pub fn neon_add_i32(&mut self, dst: u8, src1: u8, src2: u8) {
        // add Vd.4s, Vn.4s, Vm.4s
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4EA08400 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn neon_smin_i32(&mut self, dst: u8, src1: u8, src2: u8) {
        // smin Vd.4s, Vn.4s, Vm.4s
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4EA06C00 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn neon_smax_i32(&mut self, dst: u8, src1: u8, src2: u8) {
        // smax Vd.4s, Vn.4s, Vm.4s
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4EA06400 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn neon_addv_i32(&mut self, dst_s: u8, src: u8) {
        // addv Sd, Vn.4s
        let vd = (dst_s & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x4EB1B800 | (vn << 5) | vd);
    }

    pub fn neon_sminv_i32(&mut self, dst_s: u8, src: u8) {
        // sminv Sd, Vn.4s
        let vd = (dst_s & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x4EB1A800 | (vn << 5) | vd);
    }

    pub fn neon_smaxv_i32(&mut self, dst_s: u8, src: u8) {
        // smaxv Sd, Vn.4s
        let vd = (dst_s & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x4EB0A800 | (vn << 5) | vd);
    }

    pub fn neon_umov_w(&mut self, dst_w: AReg, src: u8, lane: u8) {
        // umov Wd, Vn.s[lane]
        let wd = Self::reg_num(dst_w);
        let vn = (src & 31) as u32;
        let l = (lane & 3) as u32;
        self.emit_u32(0x0E043C00 | (l << 19) | (vn << 5) | wd);
    }

    pub fn neon_fcmeq(&mut self, dst: u8, src1: u8, src2: u8) {
        // fcmeq Vd.4s, Vn.4s, Vm.4s
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4E20E400 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn neon_fcmgt(&mut self, dst: u8, src1: u8, src2: u8) {
        // fcmgt Vd.4s, Vn.4s, Vm.4s
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x6EA0E400 | (vm << 16) | (vn << 5) | vd);
    }

    pub fn neon_load_128_offset(&mut self, vt: u8, base: AReg, offset: i32) {
        let vd = (vt & 31) as u32;
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 16 == 0) && (offset / 16) < 4096 {
            // ldr Qt, [Xn, #pimm]
            let pimm = (offset / 16) as u32;
            self.emit_u32(0x3DC00000 | (pimm << 10) | (rn << 5) | vd);
        } else {
            let scratch = if base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            self.emit_u32(0x3DC00000 | (s_num << 5) | vd);
        }
    }

    pub fn neon_store_128_offset(&mut self, vt: u8, base: AReg, offset: i32) {
        let vd = (vt & 31) as u32;
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 16 == 0) && (offset / 16) < 4096 {
            // str Qt, [Xn, #pimm]
            let pimm = (offset / 16) as u32;
            self.emit_u32(0x3D800000 | (pimm << 10) | (rn << 5) | vd);
        } else {
            let scratch = if base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            self.emit_u32(0x3D800000 | (s_num << 5) | vd);
        }
    }

    pub fn neon_load_128_indexed(&mut self, vt: u8, base: AReg, idx: AReg) {
        let vd = (vt & 31) as u32;
        let rn = Self::reg_num(base);
        let rm = Self::reg_num(idx);
        // ldr Qt, [Xn, Xm]
        self.emit_u32(0x3CE06800 | (rm << 16) | (rn << 5) | vd);
    }

    pub fn neon_store_128_indexed(&mut self, vt: u8, base: AReg, idx: AReg) {
        let vd = (vt & 31) as u32;
        let rn = Self::reg_num(base);
        let rm = Self::reg_num(idx);
        // str Qt, [Xn, Xm]
        self.emit_u32(0x3CA06800 | (rm << 16) | (rn << 5) | vd);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmVarLoc {
    Register(AReg),
    Stack(i32),
}

const ARM64_GP_REGISTER_POOL: [AReg; 6] = [
    AReg::X19,
    AReg::X20,
    AReg::X21,
    AReg::X22,
    AReg::X23,
    AReg::X24,
];

pub struct Arm64RegAlloc {
    var_locations: Vec<ArmVarLoc>,
    next_stack_offset: i32,
}

impl Default for Arm64RegAlloc {
    fn default() -> Self {
        Self::new()
    }
}

impl Arm64RegAlloc {
    pub fn new() -> Self {
        Self {
            var_locations: Vec::with_capacity(32),
            next_stack_offset: 48,
        }
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.var_locations.clear();
        self.next_stack_offset = 48;
    }

    #[inline(always)]
    pub fn checkpoint(&self) -> (usize, i32) {
        (self.var_locations.len(), self.next_stack_offset)
    }

    #[inline(always)]
    pub fn restore(&mut self, cp: (usize, i32)) {
        self.var_locations.truncate(cp.0);
        self.next_stack_offset = cp.1;
    }

    pub fn alloc_var(&mut self) -> ArmVarLoc {
        let idx = self.var_locations.len();
        let loc = if idx < ARM64_GP_REGISTER_POOL.len() {
            ArmVarLoc::Register(ARM64_GP_REGISTER_POOL[idx])
        } else {
            self.next_stack_offset += 16;
            ArmVarLoc::Stack(self.next_stack_offset)
        };
        self.var_locations.push(loc);
        loc
    }

    pub fn alloc_stack_bytes(&mut self, bytes: u32) -> i32 {
        let aligned = ((bytes + 15) & !15) as i32;
        self.next_stack_offset += aligned;
        self.next_stack_offset
    }

    pub fn total_stack_bytes(&self) -> u32 {
        self.next_stack_offset as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arm64_instructions_and_jit() {
        let mut asm = Arm64Assembler::new();
        // Return 42 from a function:
        // prologue(0)
        asm.prologue(0);
        // mov x0, #40
        asm.mov_reg_imm64(AReg::X0, 40);
        // mov x1, #2
        asm.mov_reg_imm64(AReg::X1, 2);
        // add x0, x0, x1
        asm.add_reg_reg(AReg::X0, AReg::X1);
        // epilogue(0)
        asm.epilogue(0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = crate::jit::JitEngine::new(&asm.code).expect("JIT engine allocation");
            let result = jit.exec_fn();
            assert_eq!(result, 42);
        }
    }

    #[test]
    fn test_arm64_scalar_float_instructions_and_jit() {
        let mut asm = Arm64Assembler::new();
        // Compute (1.5f32 + 2.5f32) * 2.0f32 = 8.0f32
        asm.prologue(0);
        asm.mov_reg_imm64(AReg::X0, (1.5f32).to_bits() as u64);
        asm.mov_reg_imm64(AReg::X1, (2.5f32).to_bits() as u64);
        asm.fmov_s_w(0, AReg::X0);
        asm.fmov_s_w(1, AReg::X1);
        asm.fadd_s(0, 0, 1); // s0 = 4.0
        asm.mov_reg_imm64(AReg::X2, (2.0f32).to_bits() as u64);
        asm.fmov_s_w(2, AReg::X2);
        asm.fmul_s(0, 0, 2); // s0 = 8.0
        asm.fmov_w_s(AReg::X0, 0);
        asm.epilogue(0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = crate::jit::JitEngine::new(&asm.code).expect("JIT engine allocation");
            let result = jit.exec_fn();
            let f = f32::from_bits(result as u32);
            assert_eq!(f, 8.0);
        }

        // Test f64 operations: (10.5f64 - 2.5f64) / 4.0f64 = 2.0f64
        let mut asm64 = Arm64Assembler::new();
        asm64.prologue(0);
        asm64.mov_reg_imm64(AReg::X0, (10.5f64).to_bits());
        asm64.mov_reg_imm64(AReg::X1, (2.5f64).to_bits());
        asm64.fmov_d_x(0, AReg::X0);
        asm64.fmov_d_x(1, AReg::X1);
        asm64.fsub_d(0, 0, 1); // d0 = 8.0
        asm64.mov_reg_imm64(AReg::X2, (4.0f64).to_bits());
        asm64.fmov_d_x(2, AReg::X2);
        asm64.fdiv_d(0, 0, 2); // d0 = 2.0
        asm64.fmov_x_d(AReg::X0, 0);
        asm64.epilogue(0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = crate::jit::JitEngine::new(&asm64.code).expect("JIT engine allocation");
            let result = jit.exec_fn();
            let f = f64::from_bits(result as u64);
            assert_eq!(f, 2.0);
        }

        // Test fsqrt, fmin, fmax, fabs, csel
        let mut asm_math = Arm64Assembler::new();
        asm_math.prologue(0);
        asm_math.mov_reg_imm64(AReg::X0, (64.0f64).to_bits());
        asm_math.fmov_d_x(0, AReg::X0);
        asm_math.fsqrt_d(0, 0); // d0 = 8.0
        asm_math.fmov_x_d(AReg::X0, 0);
        asm_math.epilogue(0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = crate::jit::JitEngine::new(&asm_math.code).expect("JIT engine allocation");
            let result = jit.exec_fn();
            let f = f64::from_bits(result as u64);
            assert_eq!(f, 8.0);
        }

        let mut asm_csel = Arm64Assembler::new();
        asm_csel.prologue(0);
        asm_csel.mov_reg_imm64(AReg::X0, 10);
        asm_csel.mov_reg_imm64(AReg::X1, 25);
        asm_csel.cmp_reg_reg(AReg::X0, AReg::X1);
        // if X0 <= X1 pick X0 else X1 -> min(10, 25) = 10
        asm_csel.csel_reg(AReg::X0, AReg::X0, AReg::X1, ArmCond::Le);
        asm_csel.epilogue(0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = crate::jit::JitEngine::new(&asm_csel.code).expect("JIT engine allocation");
            assert_eq!(jit.exec_fn(), 10);
        }
    }

    #[test]
    fn test_arm64_conversion_instructions_and_jit() {
        let mut asm = Arm64Assembler::new();
        asm.prologue(0);
        // i32 42 to f32
        asm.mov_reg_imm64(AReg::X0, 42);
        asm.scvtf_s_w(0, AReg::X0);
        asm.fmov_w_s(AReg::X0, 0);
        asm.epilogue(0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = crate::jit::JitEngine::new(&asm.code).expect("JIT engine allocation");
            let result = jit.exec_fn();
            assert_eq!(f32::from_bits(result as u32), 42.0);
        }

        let mut asm2 = Arm64Assembler::new();
        asm2.prologue(0);
        // f32 42.75 to i32
        asm2.mov_reg_imm64(AReg::X0, (42.75f32).to_bits() as u64);
        asm2.fmov_s_w(0, AReg::X0);
        asm2.fcvtzs_w_s(AReg::X0, 0);
        asm2.epilogue(0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = crate::jit::JitEngine::new(&asm2.code).expect("JIT engine allocation");
            let result = jit.exec_fn();
            assert_eq!(result as i32, 42);
        }

        let mut asm3 = Arm64Assembler::new();
        asm3.prologue(0);
        // sxtb -5
        asm3.mov_reg_imm64(AReg::X0, (-5i8 as u8) as u64);
        asm3.sxtb(AReg::X0, AReg::X0);
        asm3.epilogue(0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = crate::jit::JitEngine::new(&asm3.code).expect("JIT engine allocation");
            let result = jit.exec_fn();
            assert_eq!(result as i64, -5);
        }
    }

    #[test]
    fn test_arm64_timer_instructions_and_jit() {
        let mut asm = Arm64Assembler::new();
        asm.prologue(0);
        asm.isb();
        asm.mrs_cntvct(AReg::X0);
        asm.epilogue(0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = crate::jit::JitEngine::new(&asm.code).expect("JIT engine allocation");
            let count1 = jit.exec_fn() as u64;
            let count2 = jit.exec_fn() as u64;
            assert!(count1 > 0, "Counter should be non-zero");
            assert!(count2 >= count1, "Counter must be monotonically non-decreasing");
        }

        let mut asm_frq = Arm64Assembler::new();
        asm_frq.prologue(0);
        asm_frq.mrs_cntfrq(AReg::X0);
        asm_frq.epilogue(0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = crate::jit::JitEngine::new(&asm_frq.code).expect("JIT engine allocation");
            let freq = jit.exec_fn() as u64;
            assert!(freq > 0, "Timer frequency must be positive");
        }
    }
}
