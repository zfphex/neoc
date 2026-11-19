#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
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

impl AReg {
    pub fn name(self) -> &'static str {
        match self {
            AReg::X0 => "x0",
            AReg::X1 => "x1",
            AReg::X2 => "x2",
            AReg::X3 => "x3",
            AReg::X4 => "x4",
            AReg::X5 => "x5",
            AReg::X6 => "x6",
            AReg::X7 => "x7",
            AReg::X8 => "x8",
            AReg::X9 => "x9",
            AReg::X10 => "x10",
            AReg::X11 => "x11",
            AReg::X12 => "x12",
            AReg::X13 => "x13",
            AReg::X14 => "x14",
            AReg::X15 => "x15",
            AReg::X16 => "x16",
            AReg::X17 => "x17",
            AReg::X18 => "x18",
            AReg::X19 => "x19",
            AReg::X20 => "x20",
            AReg::X21 => "x21",
            AReg::X22 => "x22",
            AReg::X23 => "x23",
            AReg::X24 => "x24",
            AReg::X25 => "x25",
            AReg::X26 => "x26",
            AReg::X27 => "x27",
            AReg::X28 => "x28",
            AReg::X29 => "fp",
            AReg::X30 => "lr",
            AReg::Sp => "sp",
            AReg::Xzr => "xzr",
        }
    }

    pub fn name_w(self) -> &'static str {
        match self {
            AReg::X0 => "w0",
            AReg::X1 => "w1",
            AReg::X2 => "w2",
            AReg::X3 => "w3",
            AReg::X4 => "w4",
            AReg::X5 => "w5",
            AReg::X6 => "w6",
            AReg::X7 => "w7",
            AReg::X8 => "w8",
            AReg::X9 => "w9",
            AReg::X10 => "w10",
            AReg::X11 => "w11",
            AReg::X12 => "w12",
            AReg::X13 => "w13",
            AReg::X14 => "w14",
            AReg::X15 => "w15",
            AReg::X16 => "w16",
            AReg::X17 => "w17",
            AReg::X18 => "w18",
            AReg::X19 => "w19",
            AReg::X20 => "w20",
            AReg::X21 => "w21",
            AReg::X22 => "w22",
            AReg::X23 => "w23",
            AReg::X24 => "w24",
            AReg::X25 => "w25",
            AReg::X26 => "w26",
            AReg::X27 => "w27",
            AReg::X28 => "w28",
            AReg::X29 => "w29",
            AReg::X30 => "w30",
            AReg::Sp => "wsp",
            AReg::Xzr => "wzr",
        }
    }

    pub fn from_num(n: u8) -> Option<Self> {
        match n {
            0 => Some(AReg::X0),
            1 => Some(AReg::X1),
            2 => Some(AReg::X2),
            3 => Some(AReg::X3),
            4 => Some(AReg::X4),
            5 => Some(AReg::X5),
            6 => Some(AReg::X6),
            7 => Some(AReg::X7),
            8 => Some(AReg::X8),
            9 => Some(AReg::X9),
            10 => Some(AReg::X10),
            11 => Some(AReg::X11),
            12 => Some(AReg::X12),
            13 => Some(AReg::X13),
            14 => Some(AReg::X14),
            15 => Some(AReg::X15),
            16 => Some(AReg::X16),
            17 => Some(AReg::X17),
            18 => Some(AReg::X18),
            19 => Some(AReg::X19),
            20 => Some(AReg::X20),
            21 => Some(AReg::X21),
            22 => Some(AReg::X22),
            23 => Some(AReg::X23),
            24 => Some(AReg::X24),
            25 => Some(AReg::X25),
            26 => Some(AReg::X26),
            27 => Some(AReg::X27),
            28 => Some(AReg::X28),
            29 => Some(AReg::X29),
            30 => Some(AReg::X30),
            31 => Some(AReg::Sp),
            32 => Some(AReg::Xzr),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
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
    pub fn name(self) -> &'static str {
        match self {
            ArmCond::Eq => "eq",
            ArmCond::Ne => "ne",
            ArmCond::Hs => "hs",
            ArmCond::Lo => "lo",
            ArmCond::Mi => "mi",
            ArmCond::Pl => "pl",
            ArmCond::Hi => "hi",
            ArmCond::Ls => "ls",
            ArmCond::Ge => "ge",
            ArmCond::Lt => "lt",
            ArmCond::Gt => "gt",
            ArmCond::Le => "le",
        }
    }

    #[inline(always)]
    pub fn b_cond_name(self) -> &'static str {
        match self {
            ArmCond::Eq => "b.eq",
            ArmCond::Ne => "b.ne",
            ArmCond::Hs => "b.hs",
            ArmCond::Lo => "b.lo",
            ArmCond::Mi => "b.mi",
            ArmCond::Pl => "b.pl",
            ArmCond::Hi => "b.hi",
            ArmCond::Ls => "b.ls",
            ArmCond::Ge => "b.ge",
            ArmCond::Lt => "b.lt",
            ArmCond::Gt => "b.gt",
            ArmCond::Le => "b.le",
        }
    }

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
    pub asm_entries: Vec<crate::disasm::AsmEntry>,
    pub asm_text: String,
    pub record_asm: bool,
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
            asm_entries: Vec::new(),
            asm_text: String::new(),
            record_asm: false,
        }
    }

    #[inline(always)]
    pub fn record(&mut self, start: usize, mnemonic: &'static str, operands: impl core::fmt::Display) {
        let len = self.code.len() - start;
        let operands_start = self.asm_text.len() as u32;
        use std::fmt::Write;
        let _ = write!(&mut self.asm_text, "{}", operands);
        let operands_len = self.asm_text.len() as u32 - operands_start;
        self.asm_entries.push(crate::disasm::AsmEntry {
            offset: start,
            len,
            mnemonic,
            operands_offset: operands_start,
            operands_len,
            comment_offset: 0,
            comment_len: 0,
        });
    }

    #[inline(always)]
    pub fn record_with_comment(
        &mut self,
        start: usize,
        mnemonic: &'static str,
        operands: impl core::fmt::Display,
        comment: impl core::fmt::Display,
    ) {
        let len = self.code.len() - start;
        let operands_start = self.asm_text.len() as u32;
        use std::fmt::Write;
        let _ = write!(&mut self.asm_text, "{}", operands);
        let operands_len = self.asm_text.len() as u32 - operands_start;

        let comment_start = self.asm_text.len() as u32;
        let _ = write!(&mut self.asm_text, "{}", comment);
        let comment_len = self.asm_text.len() as u32 - comment_start;

        self.asm_entries.push(crate::disasm::AsmEntry {
            offset: start,
            len,
            mnemonic,
            operands_offset: operands_start,
            operands_len,
            comment_offset: comment_start,
            comment_len,
        });
    }

    #[inline(always)]
    pub fn update_entry_operands(&mut self, offset: usize, operands: impl core::fmt::Display) {
        if let Some(entry) = self.asm_entries.iter_mut().find(|e| e.offset == offset) {
            use std::fmt::Write;
            let op_start = self.asm_text.len() as u32;
            let _ = write!(&mut self.asm_text, "{}", operands);
            entry.operands_offset = op_start;
            entry.operands_len = self.asm_text.len() as u32 - op_start;
        }
    }

    #[inline(always)]
    pub fn update_last_entry_comment(&mut self, comment: impl core::fmt::Display) {
        if let Some(entry) = self.asm_entries.last_mut() {
            use std::fmt::Write;
            let c_start = self.asm_text.len() as u32;
            let _ = write!(&mut self.asm_text, "{}", comment);
            entry.comment_offset = c_start;
            entry.comment_len = self.asm_text.len() as u32 - c_start;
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
        let s = self.code.len();
        self.emit_u32(0xA9BF7BFD);
        if self.record_asm { self.record(s, "stp", "fp, lr, [sp, #-16]!"); }
        let s = self.code.len();
        self.emit_u32(0x910003FD);
        if self.record_asm { self.record(s, "mov", "fp, sp"); }
        let s = self.code.len();
        self.emit_u32(0xA9BF53F3);
        if self.record_asm { self.record(s, "stp", "x19, x20, [sp, #-16]!"); }
        let s = self.code.len();
        self.emit_u32(0xA9BF5BF5);
        if self.record_asm { self.record(s, "stp", "x21, x22, [sp, #-16]!"); }
        let s = self.code.len();
        self.emit_u32(0xA9BF63F7);
        if self.record_asm { self.record(s, "stp", "x23, x24, [sp, #-16]!"); }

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
        let s = self.code.len();
        self.emit_u32(0xA8C163F7);
        if self.record_asm { self.record(s, "ldp", "x23, x24, [sp], #16"); }
        let s = self.code.len();
        self.emit_u32(0xA8C15BF5);
        if self.record_asm { self.record(s, "ldp", "x21, x22, [sp], #16"); }
        let s = self.code.len();
        self.emit_u32(0xA8C153F3);
        if self.record_asm { self.record(s, "ldp", "x19, x20, [sp], #16"); }
        let s = self.code.len();
        self.emit_u32(0xA8C17BFD);
        if self.record_asm { self.record(s, "ldp", "fp, lr, [sp], #16"); }
        let s = self.code.len();
        self.emit_u32(0xD65F03C0);
        if self.record_asm { self.record(s, "ret", ""); }
    }

    pub fn prologue_shrink_wrapped(&mut self, num_pairs: u8) -> usize {
        let s = self.code.len();
        self.emit_u32(0xA9BF7BFD);
        if self.record_asm { self.record(s, "stp", "fp, lr, [sp, #-16]!"); }

        let s = self.code.len();
        self.emit_u32(0x910003FD);
        if self.record_asm { self.record(s, "mov", "fp, sp"); }

        if num_pairs >= 1 {
            let s = self.code.len();
            self.emit_u32(0xA9BF53F3);
            if self.record_asm { self.record(s, "stp", "x19, x20, [sp, #-16]!"); }
        }
        if num_pairs >= 2 {
            let s = self.code.len();
            self.emit_u32(0xA9BF5BF5);
            if self.record_asm { self.record(s, "stp", "x21, x22, [sp, #-16]!"); }
        }
        if num_pairs >= 3 {
            let s = self.code.len();
            self.emit_u32(0xA9BF63F7);
            if self.record_asm { self.record(s, "stp", "x23, x24, [sp, #-16]!"); }
        }
        if num_pairs >= 4 {
            let s = self.code.len();
            self.emit_u32(0xA9BF6BF9);
            if self.record_asm { self.record(s, "stp", "x25, x26, [sp, #-16]!"); }
        }
        if num_pairs >= 5 {
            let s = self.code.len();
            self.emit_u32(0xA9BF73FB);
            if self.record_asm { self.record(s, "stp", "x27, x28, [sp, #-16]!"); }
        }

        // Placeholder for stack adjustment (two instructions up to 16MB):
        // 1. sub sp, sp, #0, lsl #12
        // 2. sub sp, sp, #0
        let patch_offset = self.code.len();
        self.emit_u32(0xD14003FF);
        if self.record_asm { self.record(patch_offset, "sub", "sp, sp, #0, lsl #12"); }
        let s2 = self.code.len();
        self.emit_u32(0xD10003FF);
        if self.record_asm { self.record(s2, "sub", "sp, sp, #0"); }

        patch_offset
    }

    pub fn patch_stack_size(&mut self, patch_offset: usize, aligned: u32) {
        if patch_offset + 8 <= self.code.len() {
            let high = ((aligned >> 12) & 0xFFF) as u32;
            let low = (aligned & 0xFFF) as u32;
            let insn_high = 0xD1400000 | (high << 10) | (31 << 5) | 31;
            let insn_low = 0xD1000000 | (low << 10) | (31 << 5) | 31;
            self.code[patch_offset..patch_offset + 4].copy_from_slice(&insn_high.to_le_bytes());
            self.code[patch_offset + 4..patch_offset + 8].copy_from_slice(&insn_low.to_le_bytes());
        }
    }

    pub fn epilogue_shrink_wrapped(&mut self, num_pairs: u8) {
        if num_pairs == 0 {
            let s = self.code.len();
            self.emit_u32(0x910003BF); // add sp, fp, #0 (mov sp, fp)
            if self.record_asm { self.record(s, "mov", "sp, fp"); }
        } else {
            let s = self.code.len();
            let imm = (num_pairs as u32) * 16;
            self.emit_u32(0xD1000000 | ((imm & 0xFFF) << 10) | (29 << 5) | 31); // sub sp, fp, #(16 * num_pairs)
            if self.record_asm { self.record(s, "sub", format_args!("sp, fp, #{}", imm)); }

            if num_pairs >= 5 {
                let s = self.code.len();
                self.emit_u32(0xA8C173FB);
                if self.record_asm { self.record(s, "ldp", "x27, x28, [sp], #16"); }
            }
            if num_pairs >= 4 {
                let s = self.code.len();
                self.emit_u32(0xA8C16BF9);
                if self.record_asm { self.record(s, "ldp", "x25, x26, [sp], #16"); }
            }
            if num_pairs >= 3 {
                let s = self.code.len();
                self.emit_u32(0xA8C163F7);
                if self.record_asm { self.record(s, "ldp", "x23, x24, [sp], #16"); }
            }
            if num_pairs >= 2 {
                let s = self.code.len();
                self.emit_u32(0xA8C15BF5);
                if self.record_asm { self.record(s, "ldp", "x21, x22, [sp], #16"); }
            }
            if num_pairs >= 1 {
                let s = self.code.len();
                self.emit_u32(0xA8C153F3);
                if self.record_asm { self.record(s, "ldp", "x19, x20, [sp], #16"); }
            }
        }

        let s = self.code.len();
        self.emit_u32(0xA8C17BFD);
        if self.record_asm { self.record(s, "ldp", "fp, lr, [sp], #16"); }

        let s = self.code.len();
        self.emit_u32(0xD65F03C0);
        if self.record_asm { self.record(s, "ret", ""); }
    }

    #[inline(always)]
    pub fn ret(&mut self) {
        let s = self.code.len();
        self.emit_u32(0xD65F03C0);
        if self.record_asm { self.record(s, "ret", ""); }
    }

    #[inline(always)]
    pub fn isb(&mut self) {
        let s = self.code.len();
        self.emit_u32(0xD5033FDF);
        if self.record_asm { self.record(s, "isb", "sy"); }
    }

    #[inline(always)]
    pub fn mrs_cntvct(&mut self, reg: AReg) {
        let s = self.code.len();
        let r = Self::reg_num(reg);
        self.emit_u32(0xD53BE040 | (r & 0x1F));
        if self.record_asm { self.record(s, "mrs", format_args!("{}, cntvct_el0", reg.name())); }
    }

    #[inline(always)]
    pub fn mrs_cntfrq(&mut self, reg: AReg) {
        let s = self.code.len();
        let r = Self::reg_num(reg);
        self.emit_u32(0xD53BE000 | (r & 0x1F));
        if self.record_asm { self.record(s, "mrs", format_args!("{}, cntfrq_el0", reg.name())); }
    }

    pub fn sub_sp_imm(&mut self, mut imm: u32) {
        while imm > 4080 {
            let s = self.code.len();
            self.emit_u32(0xD1000000 | (4080 << 10) | (31 << 5) | 31);
            if self.record_asm { self.record(s, "sub", "sp, sp, #4080"); }
            imm -= 4080;
        }
        if imm > 0 {
            let aligned = (imm + 15) & !15;
            let s = self.code.len();
            self.emit_u32(0xD1000000 | ((aligned & 0xFFF) << 10) | (31 << 5) | 31);
            if self.record_asm { self.record(s, "sub", format_args!("sp, sp, #{}", aligned)); }
        }
    }

    pub fn add_sp_imm(&mut self, mut imm: u32) {
        while imm > 4080 {
            let s = self.code.len();
            self.emit_u32(0x91000000 | (4080 << 10) | (31 << 5) | 31);
            if self.record_asm { self.record(s, "add", "sp, sp, #4080"); }
            imm -= 4080;
        }
        if imm > 0 {
            let aligned = (imm + 15) & !15;
            let s = self.code.len();
            self.emit_u32(0x91000000 | ((aligned & 0xFFF) << 10) | (31 << 5) | 31);
            if self.record_asm { self.record(s, "add", format_args!("sp, sp, #{}", aligned)); }
        }
    }

    pub fn push_reg(&mut self, reg: AReg) {
        let s = self.code.len();
        let r = Self::reg_num(reg);
        self.emit_u32(0xF81F0FE0 | r);
        if self.record_asm { self.record(s, "str", format_args!("{}, [sp, #-16]!", reg.name())); }
    }

    pub fn pop_reg(&mut self, reg: AReg) {
        let s = self.code.len();
        let r = Self::reg_num(reg);
        self.emit_u32(0xF84107E0 | r);
        if self.record_asm { self.record(s, "ldr", format_args!("{}, [sp], #16", reg.name())); }
    }

    pub fn mov_reg_imm64(&mut self, reg: AReg, imm: u64) {
        let rd = Self::reg_num(reg);
        if imm == 0 {
            let s = self.code.len();
            self.emit_u32(0xD2800000 | rd);
            if self.record_asm { self.record(s, "mov", format_args!("{}, #0", reg.name())); }
            return;
        }

        let mut first = true;
        for i in 0..4 {
            let chunk = ((imm >> (i * 16)) & 0xFFFF) as u32;
            if chunk != 0 || (first && i == 3) {
                let s = self.code.len();
                if first {
                    self.emit_u32(0xD2800000 | (i << 21) | (chunk << 5) | rd);
                    if self.record_asm { self.record(s, "movz", format_args!("{}, #0x{:x}, lsl #{}", reg.name(), chunk, i * 16)); }
                    first = false;
                } else {
                    self.emit_u32(0xF2800000 | (i << 21) | (chunk << 5) | rd);
                    if self.record_asm { self.record(s, "movk", format_args!("{}, #0x{:x}, lsl #{}", reg.name(), chunk, i * 16)); }
                }
            }
        }
    }

    pub fn mov_reg_reg(&mut self, dst: AReg, src: AReg) {
        if dst == src {
            return;
        }
        if src == AReg::Sp || dst == AReg::Sp {
            self.add_reg_imm(dst, src, 0);
            return;
        }
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rm = Self::reg_num(src);
        self.emit_u32(0xAA0003E0 | (rm << 16) | rd);
        if self.record_asm { self.record(s, "mov", format_args!("{}, {}", dst.name(), src.name())); }
    }

    pub fn add_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.add_reg_reg_3(dst, dst, src);
    }

    pub fn add_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0x8B000000 | (rm << 16) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "add", format_args!("{}, {}, {}", dst.name(), a.name(), b.name())); }
    }

    pub fn sub_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.sub_reg_reg_3(dst, dst, src);
    }

    pub fn sub_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0xCB000000 | (rm << 16) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "sub", format_args!("{}, {}, {}", dst.name(), a.name(), b.name())); }
    }

    pub fn add_reg_imm(&mut self, dst: AReg, src: AReg, imm: u32) {
        if imm <= 4095 {
            let s = self.code.len();
            let rd = Self::reg_num(dst);
            let rn = Self::reg_num(src);
            self.emit_u32(0x91000000 | ((imm & 0xFFF) << 10) | (rn << 5) | rd);
            if self.record_asm { self.record(s, "add", format_args!("{}, {}, #{}", dst.name(), src.name(), imm)); }
        } else {
            self.mov_reg_imm64(AReg::X11, imm as u64);
            self.add_reg_reg_3(dst, src, AReg::X11);
        }
    }

    pub fn sub_reg_imm(&mut self, dst: AReg, src: AReg, imm: u32) {
        if imm <= 4095 {
            let s = self.code.len();
            let rd = Self::reg_num(dst);
            let rn = Self::reg_num(src);
            self.emit_u32(0xD1000000 | ((imm & 0xFFF) << 10) | (rn << 5) | rd);
            if self.record_asm { self.record(s, "sub", format_args!("{}, {}, #{}", dst.name(), src.name(), imm)); }
        } else {
            self.mov_reg_imm64(AReg::X11, imm as u64);
            self.sub_reg_reg_3(dst, src, AReg::X11);
        }
    }

    pub fn imul_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.mul_reg_reg_3(dst, dst, src);
    }

    pub fn mul_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0x9B007C00 | (rm << 16) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "mul", format_args!("{}, {}, {}", dst.name(), a.name(), b.name())); }
    }

    pub fn sdiv_reg_reg(&mut self, dst: AReg, a: AReg, b: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0x9AC00C00 | (rm << 16) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "sdiv", format_args!("{}, {}, {}", dst.name(), a.name(), b.name())); }
    }

    pub fn udiv_reg_reg(&mut self, dst: AReg, a: AReg, b: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0x9AC00800 | (rm << 16) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "udiv", format_args!("{}, {}, {}", dst.name(), a.name(), b.name())); }
    }

    pub fn msub_reg_reg(&mut self, dst: AReg, a: AReg, b: AReg, c: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        let ra = Self::reg_num(c);
        self.emit_u32(0x9B008000 | (rm << 16) | (ra << 10) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "msub", format_args!("{}, {}, {}, {}", dst.name(), a.name(), b.name(), c.name())); }
    }

    pub fn and_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0x8A000000 | (rm << 16) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "and", format_args!("{}, {}, {}", dst.name(), a.name(), b.name())); }
    }

    pub fn and_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.and_reg_reg_3(dst, dst, src);
    }

    pub fn orr_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0xAA000000 | (rm << 16) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "orr", format_args!("{}, {}, {}", dst.name(), a.name(), b.name())); }
    }

    pub fn orr_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.orr_reg_reg_3(dst, dst, src);
    }

    pub fn eor_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0xCA000000 | (rm << 16) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "eor", format_args!("{}, {}, {}", dst.name(), a.name(), b.name())); }
    }

    pub fn eor_reg_reg(&mut self, dst: AReg, src: AReg) {
        self.eor_reg_reg_3(dst, dst, src);
    }

    pub fn mvn_reg_reg(&mut self, dst: AReg, src: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rm = Self::reg_num(src);
        self.emit_u32(0xAA2003E0 | (rm << 16) | rd);
        if self.record_asm { self.record(s, "mvn", format_args!("{}, {}", dst.name(), src.name())); }
    }

    pub fn lslv_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0x9AC02000 | (rm << 16) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "lsl", format_args!("{}, {}, {}", dst.name(), a.name(), b.name())); }
    }

    pub fn lsrv_reg_reg_3(&mut self, dst: AReg, a: AReg, b: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0x9AC02400 | (rm << 16) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "lsr", format_args!("{}, {}, {}", dst.name(), a.name(), b.name())); }
    }

    pub fn cmp_reg_reg(&mut self, a: AReg, b: AReg) {
        let s = self.code.len();
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0xEB00001F | (rm << 16) | (rn << 5));
        if self.record_asm { self.record(s, "cmp", format_args!("{}, {}", a.name(), b.name())); }
    }

    pub fn cmp_reg_imm32(&mut self, a: AReg, imm: i32) {
        if imm >= 0 && imm <= 4095 {
            let s = self.code.len();
            let rn = Self::reg_num(a);
            self.emit_u32(0xF100001F | ((imm as u32) << 10) | (rn << 5));
            if self.record_asm { self.record(s, "cmp", format_args!("{}, #{}", a.name(), imm)); }
        } else {
            self.mov_reg_imm64(AReg::X9, imm as u64);
            self.cmp_reg_reg(a, AReg::X9);
        }
    }

    pub fn cmp_reg_imm64(&mut self, a: AReg, imm: u64) {
        if imm <= 4095 {
            let s = self.code.len();
            let rn = Self::reg_num(a);
            self.emit_u32(0xF100001F | ((imm as u32) << 10) | (rn << 5));
            if self.record_asm { self.record(s, "cmp", format_args!("{}, #{}", a.name(), imm)); }
        } else {
            self.mov_reg_imm64(AReg::X9, imm);
            self.cmp_reg_reg(a, AReg::X9);
        }
    }

    pub fn test_reg_reg(&mut self, a: AReg, b: AReg) {
        let s = self.code.len();
        let rn = Self::reg_num(a);
        let rm = Self::reg_num(b);
        self.emit_u32(0xEA00001F | (rm << 16) | (rn << 5));
        if self.record_asm { self.record(s, "tst", format_args!("{}, {}", a.name(), b.name())); }
    }

    pub fn cset_reg(&mut self, dst: AReg, cond: ArmCond) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let inv = (cond as u32) ^ 1;
        self.emit_u32(0x9A9F07E0 | (inv << 12) | rd);
        if self.record_asm { self.record(s, "cset", format_args!("{}, {}", dst.name(), cond.name())); }
    }

    pub fn csel_reg(&mut self, dst: AReg, src1: AReg, src2: AReg, cond: ArmCond) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(src1);
        let rm = Self::reg_num(src2);
        self.emit_u32(0x9A800000 | (rm << 16) | ((cond as u32) << 12) | (rn << 5) | rd);
        if self.record_asm { self.record(s, "csel", format_args!("{}, {}, {}, {}", dst.name(), src1.name(), src2.name(), cond.name())); }
    }

    pub fn neg_reg(&mut self, reg: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(reg);
        self.emit_u32(0xCB0003E0 | (rd << 16) | rd);
        if self.record_asm { self.record(s, "neg", format_args!("{}, {}", reg.name(), reg.name())); }
    }

    pub fn not_reg(&mut self, reg: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(reg);
        self.emit_u32(0xAA2003E0 | (rd << 16) | rd);
        if self.record_asm { self.record(s, "mvn", format_args!("{}, {}", reg.name(), reg.name())); }
    }

    pub fn shr_reg_imm8(&mut self, reg: AReg, imm: u8) {
        let s = self.code.len();
        let rd = Self::reg_num(reg);
        let shift = (imm & 63) as u32;
        self.emit_u32(0xD3400000 | (shift << 16) | (63 << 10) | (rd << 5) | rd);
        if self.record_asm { self.record(s, "lsr", format_args!("{}, {}, #{}", reg.name(), reg.name(), shift)); }
    }

    pub fn and_reg_imm32(&mut self, reg: AReg, imm: u32) {
        self.mov_reg_imm64(AReg::X9, imm as u64);
        let rd = Self::reg_num(reg);
        let s = self.code.len();
        self.emit_u32(0x8A000000 | (9 << 16) | (rd << 5) | rd);
        if self.record_asm { self.record(s, "and", format_args!("{}, {}, x9", reg.name(), reg.name())); }
    }

    pub fn lea_reg_mem(&mut self, dst: AReg, base: AReg, offset: i32) {
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(base);
        if offset >= 0 && offset <= 4095 {
            let s = self.code.len();
            self.emit_u32(0x91000000 | ((offset as u32) << 10) | (rn << 5) | rd);
            if self.record_asm { self.record(s, "add", format_args!("{}, {}, #{}", dst.name(), base.name(), offset)); }
        } else if offset < 0 && (-offset) <= 4095 {
            let s = self.code.len();
            let abs_off = (-offset) as u32;
            self.emit_u32(0xD1000000 | (abs_off << 10) | (rn << 5) | rd);
            if self.record_asm { self.record(s, "sub", format_args!("{}, {}, #{}", dst.name(), base.name(), abs_off)); }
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
            let s = self.code.len();
            let pimm = (offset / 8) as u32;
            self.emit_u32(0xF9400000 | (pimm << 10) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "ldr", format_args!("{}, [{}, #{}]", dst.name(), base.name(), offset)); }
        } else if offset >= -256 && offset <= 255 {
            let s = self.code.len();
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0xF8400000 | (simm << 12) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "ldur", format_args!("{}, [{}, #{}]", dst.name(), base.name(), offset)); }
        } else {
            let scratch = if dst == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            let s = self.code.len();
            self.emit_u32(0xF9400000 | (s_num << 5) | rt);
            if self.record_asm { self.record(s, "ldr", format_args!("{}, [{}]", dst.name(), scratch.name())); }
        }
    }

    pub fn mov_reg_mem32(&mut self, dst: AReg, base: AReg, offset: i32) {
        let rt = Self::reg_num(dst);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 4 == 0) && (offset / 4) < 4096 {
            let s = self.code.len();
            let pimm = (offset / 4) as u32;
            self.emit_u32(0xB9400000 | (pimm << 10) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "ldr", format_args!("{}, [{}, #{}]", dst.name_w(), base.name(), offset)); }
        } else if offset >= -256 && offset <= 255 {
            let s = self.code.len();
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0xB8400000 | (simm << 12) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "ldur", format_args!("{}, [{}, #{}]", dst.name_w(), base.name(), offset)); }
        } else {
            let scratch = if dst == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            let s = self.code.len();
            self.emit_u32(0xB9400000 | (s_num << 5) | rt);
            if self.record_asm { self.record(s, "ldr", format_args!("{}, [{}]", dst.name_w(), scratch.name())); }
        }
    }

    pub fn mov_reg_mem16(&mut self, dst: AReg, base: AReg, offset: i32) {
        let rt = Self::reg_num(dst);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 2 == 0) && (offset / 2) < 4096 {
            let s = self.code.len();
            let pimm = (offset / 2) as u32;
            self.emit_u32(0x79400000 | (pimm << 10) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "ldrh", format_args!("{}, [{}, #{}]", dst.name_w(), base.name(), offset)); }
        } else if offset >= -256 && offset <= 255 {
            let s = self.code.len();
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0x78400000 | (simm << 12) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "ldurh", format_args!("{}, [{}, #{}]", dst.name_w(), base.name(), offset)); }
        } else {
            let scratch = if dst == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            let s = self.code.len();
            self.emit_u32(0x79400000 | (s_num << 5) | rt);
            if self.record_asm { self.record(s, "ldrh", format_args!("{}, [{}]", dst.name_w(), scratch.name())); }
        }
    }

    pub fn mov_reg_mem8(&mut self, dst: AReg, base: AReg, offset: i32) {
        let rt = Self::reg_num(dst);
        let rn = Self::reg_num(base);
        if offset >= 0 && offset < 4096 {
            let s = self.code.len();
            self.emit_u32(0x39400000 | ((offset as u32) << 10) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "ldrb", format_args!("{}, [{}, #{}]", dst.name_w(), base.name(), offset)); }
        } else if offset >= -256 && offset <= 255 {
            let s = self.code.len();
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0x38400000 | (simm << 12) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "ldurb", format_args!("{}, [{}, #{}]", dst.name_w(), base.name(), offset)); }
        } else {
            let scratch = if dst == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            let s = self.code.len();
            self.emit_u32(0x39400000 | (s_num << 5) | rt);
            if self.record_asm { self.record(s, "ldrb", format_args!("{}, [{}]", dst.name_w(), scratch.name())); }
        }
    }

    pub fn mov_mem_reg(&mut self, base: AReg, offset: i32, src: AReg) {
        let rt = Self::reg_num(src);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 8 == 0) && (offset / 8) < 4096 {
            let s = self.code.len();
            let pimm = (offset / 8) as u32;
            self.emit_u32(0xF9000000 | (pimm << 10) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "str", format_args!("{}, [{}, #{}]", src.name(), base.name(), offset)); }
        } else if offset >= -256 && offset <= 255 {
            let s = self.code.len();
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0xF8000000 | (simm << 12) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "stur", format_args!("{}, [{}, #{}]", src.name(), base.name(), offset)); }
        } else {
            let scratch = if src == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            let s = self.code.len();
            self.emit_u32(0xF9000000 | (s_num << 5) | rt);
            if self.record_asm { self.record(s, "str", format_args!("{}, [{}]", src.name(), scratch.name())); }
        }
    }

    pub fn mov_mem_reg32(&mut self, base: AReg, offset: i32, src: AReg) {
        let rt = Self::reg_num(src);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 4 == 0) && (offset / 4) < 4096 {
            let s = self.code.len();
            let pimm = (offset / 4) as u32;
            self.emit_u32(0xB9000000 | (pimm << 10) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "str", format_args!("{}, [{}, #{}]", src.name_w(), base.name(), offset)); }
        } else if offset >= -256 && offset <= 255 {
            let s = self.code.len();
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0xB8000000 | (simm << 12) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "stur", format_args!("{}, [{}, #{}]", src.name_w(), base.name(), offset)); }
        } else {
            let scratch = if src == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            let s = self.code.len();
            self.emit_u32(0xB9000000 | (s_num << 5) | rt);
            if self.record_asm { self.record(s, "str", format_args!("{}, [{}]", src.name_w(), scratch.name())); }
        }
    }

    pub fn mov_mem_reg16(&mut self, base: AReg, offset: i32, src: AReg) {
        let rt = Self::reg_num(src);
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 2 == 0) && (offset / 2) < 4096 {
            let s = self.code.len();
            let pimm = (offset / 2) as u32;
            self.emit_u32(0x79000000 | (pimm << 10) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "strh", format_args!("{}, [{}, #{}]", src.name_w(), base.name(), offset)); }
        } else if offset >= -256 && offset <= 255 {
            let s = self.code.len();
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0x78000000 | (simm << 12) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "sturh", format_args!("{}, [{}, #{}]", src.name_w(), base.name(), offset)); }
        } else {
            let scratch = if src == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            let s = self.code.len();
            self.emit_u32(0x79000000 | (s_num << 5) | rt);
            if self.record_asm { self.record(s, "strh", format_args!("{}, [{}]", src.name_w(), scratch.name())); }
        }
    }

    pub fn mov_mem_reg8(&mut self, base: AReg, offset: i32, src: AReg) {
        let rt = Self::reg_num(src);
        let rn = Self::reg_num(base);
        if offset >= 0 && offset < 4096 {
            let s = self.code.len();
            self.emit_u32(0x39000000 | ((offset as u32) << 10) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "strb", format_args!("{}, [{}, #{}]", src.name_w(), base.name(), offset)); }
        } else if offset >= -256 && offset <= 255 {
            let s = self.code.len();
            let simm = (offset as u32) & 0x1FF;
            self.emit_u32(0x38000000 | (simm << 12) | (rn << 5) | rt);
            if self.record_asm { self.record(s, "sturb", format_args!("{}, [{}, #{}]", src.name_w(), base.name(), offset)); }
        } else {
            let scratch = if src == AReg::X9 || base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            let s = self.code.len();
            self.emit_u32(0x39000000 | (s_num << 5) | rt);
            if self.record_asm { self.record(s, "strb", format_args!("{}, [{}]", src.name_w(), scratch.name())); }
        }
    }

    pub fn jmp_rel32(&mut self, rel_bytes: i32) {
        let s = self.code.len();
        let imm26 = ((rel_bytes / 4) as u32) & 0x03FFFFFF;
        self.emit_u32(0x14000000 | imm26);
        if self.record_asm { self.record(s, "b", format_args!(". + {}", rel_bytes)); }
    }

    pub fn jcc_rel32(&mut self, cond: ArmCond, rel_bytes: i32) {
        let s = self.code.len();
        let imm19 = ((rel_bytes / 4) as u32) & 0x7FFFF;
        let c = cond as u32;
        self.emit_u32(0x54000000 | (imm19 << 5) | c);
        if self.record_asm { self.record(s, cond.b_cond_name(), format_args!(". + {}", rel_bytes)); }
    }

    pub fn call_rel32(&mut self, symbol_id: u32) {
        let s = self.code.len();
        let patch_offset = self.code.len();
        self.emit_u32(0x94000000);
        self.relocs.push(ArmReloc {
            symbol_id,
            patch_offset,
        });
        if self.record_asm { self.record(s, "bl", "0x0"); }
    }

    pub fn call_rel32_sys(&mut self, sys_id: u32) {
        let s = self.code.len();
        let patch_offset = self.code.len();
        self.emit_u32(0x94000000);
        self.sys_relocs.push(ArmReloc {
            symbol_id: sys_id,
            patch_offset,
        });
        if self.record_asm { self.record(s, "bl", "0x0"); }
    }

    pub fn adr_reg_rel21(&mut self, reg: AReg, symbol_id: u32) {
        let s = self.code.len();
        let rd = Self::reg_num(reg);
        let patch_offset = self.code.len();
        self.emit_u32(0x10000000 | rd);
        self.relocs.push(ArmReloc {
            symbol_id,
            patch_offset,
        });
        if self.record_asm { self.record(s, "adr", format_args!("{}, 0x0", reg.name())); }
    }

    pub fn adr_reg_rel21_sys(&mut self, reg: AReg, symbol_id: u32) {
        let s = self.code.len();
        let rd = Self::reg_num(reg);
        let patch_offset = self.code.len();
        self.emit_u32(0x10000000 | rd);
        self.sys_relocs.push(ArmReloc {
            symbol_id,
            patch_offset,
        });
        if self.record_asm { self.record(s, "adr", format_args!("{}, 0x0", reg.name())); }
    }

    pub fn adr_reg_rel21_named(&mut self, reg: AReg, symbol_id: u32, sym_name: &str) {
        self.adr_reg_rel21(reg, symbol_id);
        self.update_last_entry_comment(format_args!("target: {}", sym_name));
    }

    pub fn adr_reg_rel21_sys_named(&mut self, reg: AReg, sys_id: u32, sym_name: &str) {
        self.adr_reg_rel21_sys(reg, sys_id);
        self.update_last_entry_comment(format_args!("target: {}", sym_name));
    }

    pub fn call_reg(&mut self, reg: AReg) {
        let s = self.code.len();
        let rn = Self::reg_num(reg);
        self.emit_u32(0xD63F0000 | (rn << 5));
        if self.record_asm { self.record(s, "blr", reg.name()); }
    }

    pub fn patch_b(&mut self, offset: usize, target: usize) {
        let diff = (target as i64) - (offset as i64);
        let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
        let insn = 0x14000000 | imm26;
        self.code[offset..offset + 4].copy_from_slice(&insn.to_le_bytes());
        self.update_entry_operands(offset, format_args!("0x{:x}", target));
    }

    pub fn patch_b_cond(&mut self, offset: usize, target: usize, cond: ArmCond) {
        let diff = (target as i64) - (offset as i64);
        let imm19 = ((diff / 4) as u32) & 0x7FFFF;
        let c = cond as u32;
        let insn = 0x54000000 | (imm19 << 5) | c;
        self.code[offset..offset + 4].copy_from_slice(&insn.to_le_bytes());
        self.update_entry_operands(offset, format_args!("0x{:x}", target));
    }

    pub fn patch_bl(&mut self, offset: usize, target: usize) {
        let diff = (target as i64) - (offset as i64);
        let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
        let insn = 0x94000000 | imm26;
        self.code[offset..offset + 4].copy_from_slice(&insn.to_le_bytes());
        self.update_entry_operands(offset, format_args!("0x{:x}", target));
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
        let s = self.code.len();
        let imm19 = (word_offset as u32) & 0x7FFFF;
        let c = cond as u32;
        self.emit_u32(0x54000000 | (imm19 << 5) | c);
        if self.record_asm { self.record(s, cond.b_cond_name(), format_args!(". + {}", word_offset * 4)); }
    }

    pub fn brk(&mut self, imm16: u16) {
        let s = self.code.len();
        self.emit_u32(0xD4200000 | ((imm16 as u32) << 5));
        if self.record_asm { self.record(s, "brk", format_args!("#{}", imm16)); }
    }

    pub fn backpatch(&mut self, symbol_offsets: &[Option<usize>]) {
        for i in 0..self.relocs.len() {
            let reloc = self.relocs[i];
            if let Some(Some(target_off)) = symbol_offsets.get(reloc.symbol_id as usize) {
                let diff = (*target_off as i64) - (reloc.patch_offset as i64);
                let current_insn = u32::from_le_bytes(
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .try_into()
                        .unwrap(),
                );
                if (current_insn & 0x1F000000) == 0x10000000 {
                    let rd = current_insn & 0x1F;
                    let imm21 = (diff as u32) & 0x1FFFFF;
                    let insn =
                        0x10000000 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7FFFF) << 5) | rd;
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .copy_from_slice(&insn.to_le_bytes());
                    self.update_entry_operands(
                        reloc.patch_offset,
                        format_args!("{}, 0x{:x}", AReg::from_num(rd as u8).map_or("x0", |r| r.name()), *target_off),
                    );
                } else {
                    let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
                    let insn = 0x94000000 | imm26;
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .copy_from_slice(&insn.to_le_bytes());
                    self.update_entry_operands(
                        reloc.patch_offset,
                        format_args!("0x{:x}", *target_off),
                    );
                }
            }
        }
    }

    pub fn backpatch_sys(&mut self, sys_offsets: &[Option<usize>]) {
        for i in 0..self.sys_relocs.len() {
            let reloc = self.sys_relocs[i];
            if let Some(Some(target_off)) = sys_offsets.get(reloc.symbol_id as usize) {
                let diff = (*target_off as i64) - (reloc.patch_offset as i64);
                let current_insn = u32::from_le_bytes(
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .try_into()
                        .unwrap(),
                );
                if (current_insn & 0x1F000000) == 0x10000000 {
                    let rd = current_insn & 0x1F;
                    let imm21 = (diff as u32) & 0x1FFFFF;
                    let insn =
                        0x10000000 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7FFFF) << 5) | rd;
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .copy_from_slice(&insn.to_le_bytes());
                    self.update_entry_operands(
                        reloc.patch_offset,
                        format_args!("{}, 0x{:x}", AReg::from_num(rd as u8).map_or("x0", |r| r.name()), *target_off),
                    );
                } else {
                    let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
                    let insn = 0x94000000 | imm26;
                    self.code[reloc.patch_offset..reloc.patch_offset + 4]
                        .copy_from_slice(&insn.to_le_bytes());
                    self.update_entry_operands(
                        reloc.patch_offset,
                        format_args!("0x{:x}", *target_off),
                    );
                }
            }
        }
    }

    pub fn emit_rt_print_newline(&mut self) {
        let s = self.code.len();
        self.emit_u32(0xA9BF7BFD);
        if self.record_asm { self.record(s, "stp", "fp, lr, [sp, #-16]!"); }
        let s = self.code.len();
        self.emit_u32(0x910003FD);
        if self.record_asm { self.record(s, "mov", "fp, sp"); }

        self.mov_reg_imm64(AReg::X14, 10);
        self.mov_mem_reg8(AReg::X29, -1, AReg::X14);

        self.lea_reg_mem(AReg::X1, AReg::X29, -1);
        self.mov_reg_imm64(AReg::X2, 1);
        self.mov_reg_imm64(AReg::X0, 1);

        let s = self.code.len();
        self.emit_u32(0xD2800090);
        if self.record_asm { self.record(s, "movz", "x16, #4"); }
        let s = self.code.len();
        self.emit_u32(0xF2A04010);
        if self.record_asm { self.record(s, "movk", "x16, #0x200, lsl #16"); }
        let s = self.code.len();
        self.emit_u32(0xD4001001);
        if self.record_asm { self.record(s, "svc", "#0x80"); }

        let s = self.code.len();
        self.emit_u32(0xA8C17BFD);
        if self.record_asm { self.record(s, "ldp", "fp, lr, [sp], #16"); }
        let s = self.code.len();
        self.emit_u32(0xD65F03C0);
        if self.record_asm { self.record(s, "ret", ""); }
    }

    pub fn emit_rt_print_i64(&mut self) {
        let s = self.code.len();
        self.emit_u32(0xA9BD7BFD);
        if self.record_asm { self.record(s, "stp", "fp, lr, [sp, #-48]!"); }
        let s = self.code.len();
        self.emit_u32(0x910003FD);
        if self.record_asm { self.record(s, "mov", "fp, sp"); }

        self.mov_reg_imm64(AReg::X14, 10);
        self.mov_mem_reg8(AReg::X29, 47, AReg::X14);
        self.lea_reg_mem(AReg::X10, AReg::X29, 47);

        self.cmp_reg_imm32(AReg::X0, 0);
        let jump_not_zero = self.code.len();
        self.jcc_rel32(ArmCond::Ne, 0);

        self.lea_reg_mem(AReg::X10, AReg::X10, -1);
        self.mov_reg_imm64(AReg::X14, 48);
        self.mov_mem_reg8(AReg::X10, 0, AReg::X14);
        let jump_do_write = self.code.len();
        self.jmp_rel32(0);

        let not_zero_target = self.code.len();
        self.patch_b_cond(jump_not_zero, not_zero_target, ArmCond::Ne);

        self.mov_reg_reg(AReg::X9, AReg::X0);
        self.mov_reg_imm64(AReg::X12, 0);
        self.cmp_reg_imm32(AReg::X9, 0);
        let jump_not_neg = self.code.len();
        self.jcc_rel32(ArmCond::Ge, 0);
        self.mov_reg_imm64(AReg::X12, 1);
        self.neg_reg(AReg::X9);

        let not_neg_target = self.code.len();
        self.patch_b_cond(jump_not_neg, not_neg_target, ArmCond::Ge);

        let div_loop_target = self.code.len();
        self.mov_reg_imm64(AReg::X11, 10);
        self.udiv_reg_reg(AReg::X13, AReg::X9, AReg::X11);
        self.msub_reg_reg(AReg::X14, AReg::X13, AReg::X11, AReg::X9);
        self.lea_reg_mem(AReg::X14, AReg::X14, 48);
        self.lea_reg_mem(AReg::X10, AReg::X10, -1);
        self.mov_mem_reg8(AReg::X10, 0, AReg::X14);
        self.mov_reg_reg(AReg::X9, AReg::X13);
        self.cmp_reg_imm32(AReg::X9, 0);
        let jump_loop_again = self.code.len();
        self.jcc_rel32(ArmCond::Ne, 0);
        self.patch_b_cond(jump_loop_again, div_loop_target, ArmCond::Ne);

        self.cmp_reg_imm32(AReg::X12, 0);
        let jump_skip_minus = self.code.len();
        self.jcc_rel32(ArmCond::Eq, 0);
        self.mov_reg_imm64(AReg::X14, 45);
        self.lea_reg_mem(AReg::X10, AReg::X10, -1);
        self.mov_mem_reg8(AReg::X10, 0, AReg::X14);
        let skip_minus_target = self.code.len();
        self.patch_b_cond(jump_skip_minus, skip_minus_target, ArmCond::Eq);

        let do_write_target = self.code.len();
        self.patch_b(jump_do_write, do_write_target);

        self.lea_reg_mem(AReg::X1, AReg::X29, 48);
        self.sub_reg_reg_3(AReg::X2, AReg::X1, AReg::X10);
        self.mov_reg_reg(AReg::X1, AReg::X10);
        self.mov_reg_imm64(AReg::X0, 1);

        let s = self.code.len();
        self.emit_u32(0xD2800090);
        if self.record_asm { self.record(s, "movz", "x16, #4"); }
        let s = self.code.len();
        self.emit_u32(0xF2A04010);
        if self.record_asm { self.record(s, "movk", "x16, #0x200, lsl #16"); }
        let s = self.code.len();
        self.emit_u32(0xD4001001);
        if self.record_asm { self.record(s, "svc", "#0x80"); }

        let s = self.code.len();
        self.emit_u32(0xA8C37BFD);
        if self.record_asm { self.record(s, "ldp", "fp, lr, [sp], #48"); }
        let s = self.code.len();
        self.emit_u32(0xD65F03C0);
        if self.record_asm { self.record(s, "ret", ""); }
    }

    // --- Scalar Floating-Point Instructions ---

    pub fn fmov_s_w(&mut self, dst_fp: u8, src_gp: AReg) {
        let s = self.code.len();
        let vd = (dst_fp & 31) as u32;
        let wn = Self::reg_num(src_gp);
        self.emit_u32(0x1E270000 | (wn << 5) | vd);
        if self.record_asm { self.record(s, "fmov", format_args!("s{}, {}", dst_fp, src_gp.name_w())); }
    }

    pub fn fmov_w_s(&mut self, dst_gp: AReg, src_fp: u8) {
        let s = self.code.len();
        let wn = Self::reg_num(dst_gp);
        let vd = (src_fp & 31) as u32;
        self.emit_u32(0x1E260000 | (vd << 5) | wn);
        if self.record_asm { self.record(s, "fmov", format_args!("{}, s{}", dst_gp.name_w(), src_fp)); }
    }

    pub fn fmov_d_x(&mut self, dst_fp: u8, src_gp: AReg) {
        let s = self.code.len();
        let vd = (dst_fp & 31) as u32;
        let xn = Self::reg_num(src_gp);
        self.emit_u32(0x9E670000 | (xn << 5) | vd);
        if self.record_asm { self.record(s, "fmov", format_args!("d{}, {}", dst_fp, src_gp.name())); }
    }

    pub fn fmov_x_d(&mut self, dst_gp: AReg, src_fp: u8) {
        let s = self.code.len();
        let xn = Self::reg_num(dst_gp);
        let vd = (src_fp & 31) as u32;
        self.emit_u32(0x9E660000 | (vd << 5) | xn);
        if self.record_asm { self.record(s, "fmov", format_args!("{}, d{}", dst_gp.name(), src_fp)); }
    }

    pub fn fadd_s(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E202800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fadd", format_args!("s{}, s{}, s{}", dst, src1, src2)); }
    }

    pub fn fsub_s(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E203800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fsub", format_args!("s{}, s{}, s{}", dst, src1, src2)); }
    }

    pub fn fmul_s(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E200800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fmul", format_args!("s{}, s{}, s{}", dst, src1, src2)); }
    }

    pub fn fdiv_s(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E201800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fdiv", format_args!("s{}, s{}, s{}", dst, src1, src2)); }
    }

    pub fn fneg_s(&mut self, dst: u8, src: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E214000 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fneg", format_args!("s{}, s{}", dst, src)); }
    }

    pub fn fcmp_s(&mut self, src1: u8, src2: u8) {
        let s = self.code.len();
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E202000 | (vm << 16) | (vn << 5));
        if self.record_asm { self.record(s, "fcmp", format_args!("s{}, s{}", src1, src2)); }
    }

    pub fn fadd_d(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E602800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fadd", format_args!("d{}, d{}, d{}", dst, src1, src2)); }
    }

    pub fn fsub_d(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E603800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fsub", format_args!("d{}, d{}, d{}", dst, src1, src2)); }
    }

    pub fn fmul_d(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E600800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fmul", format_args!("d{}, d{}, d{}", dst, src1, src2)); }
    }

    pub fn fdiv_d(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E601800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fdiv", format_args!("d{}, d{}, d{}", dst, src1, src2)); }
    }

    pub fn fneg_d(&mut self, dst: u8, src: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E614000 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fneg", format_args!("d{}, d{}", dst, src)); }
    }

    pub fn fcmp_d(&mut self, src1: u8, src2: u8) {
        let s = self.code.len();
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E602000 | (vm << 16) | (vn << 5));
        if self.record_asm { self.record(s, "fcmp", format_args!("d{}, d{}", src1, src2)); }
    }

    pub fn fsqrt_s(&mut self, dst: u8, src: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E21C000 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fsqrt", format_args!("s{}, s{}", dst, src)); }
    }

    pub fn fsqrt_d(&mut self, dst: u8, src: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E61C000 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fsqrt", format_args!("d{}, d{}", dst, src)); }
    }

    pub fn fmin_s(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E205800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fmin", format_args!("s{}, s{}, s{}", dst, src1, src2)); }
    }

    pub fn fmin_d(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E605800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fmin", format_args!("d{}, d{}, d{}", dst, src1, src2)); }
    }

    pub fn fmax_s(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E204800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fmax", format_args!("s{}, s{}, s{}", dst, src1, src2)); }
    }

    pub fn fmax_d(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x1E604800 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fmax", format_args!("d{}, d{}, d{}", dst, src1, src2)); }
    }

    pub fn fabs_s(&mut self, dst: u8, src: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E20C000 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fabs", format_args!("s{}, s{}", dst, src)); }
    }

    pub fn fabs_d(&mut self, dst: u8, src: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x1E60C000 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fabs", format_args!("d{}, d{}", dst, src)); }
    }

    pub fn fcvt_d_s(&mut self, dst_d: u8, src_s: u8) {
        let s = self.code.len();
        let vd = (dst_d & 31) as u32;
        let vn = (src_s & 31) as u32;
        self.emit_u32(0x1E22C000 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fcvt", format_args!("d{}, s{}", dst_d, src_s)); }
    }

    pub fn fcvt_s_d(&mut self, dst_s: u8, src_d: u8) {
        let s = self.code.len();
        let vd = (dst_s & 31) as u32;
        let vn = (src_d & 31) as u32;
        self.emit_u32(0x1E624000 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fcvt", format_args!("s{}, d{}", dst_s, src_d)); }
    }

    pub fn scvtf_s_w(&mut self, dst_s: u8, src_w: AReg) {
        let s = self.code.len();
        let vd = (dst_s & 31) as u32;
        let wn = Self::reg_num(src_w);
        self.emit_u32(0x1E220000 | (wn << 5) | vd);
        if self.record_asm { self.record(s, "scvtf", format_args!("s{}, {}", dst_s, src_w.name_w())); }
    }

    pub fn scvtf_s_x(&mut self, dst_s: u8, src_x: AReg) {
        let s = self.code.len();
        let vd = (dst_s & 31) as u32;
        let xn = Self::reg_num(src_x);
        self.emit_u32(0x9E220000 | (xn << 5) | vd);
        if self.record_asm { self.record(s, "scvtf", format_args!("s{}, {}", dst_s, src_x.name())); }
    }

    pub fn scvtf_d_w(&mut self, dst_d: u8, src_w: AReg) {
        let s = self.code.len();
        let vd = (dst_d & 31) as u32;
        let wn = Self::reg_num(src_w);
        self.emit_u32(0x1E620000 | (wn << 5) | vd);
        if self.record_asm { self.record(s, "scvtf", format_args!("d{}, {}", dst_d, src_w.name_w())); }
    }

    pub fn scvtf_d_x(&mut self, dst_d: u8, src_x: AReg) {
        let s = self.code.len();
        let vd = (dst_d & 31) as u32;
        let xn = Self::reg_num(src_x);
        self.emit_u32(0x9E620000 | (xn << 5) | vd);
        if self.record_asm { self.record(s, "scvtf", format_args!("d{}, {}", dst_d, src_x.name())); }
    }

    pub fn ucvtf_s_w(&mut self, dst_s: u8, src_w: AReg) {
        let s = self.code.len();
        let vd = (dst_s & 31) as u32;
        let wn = Self::reg_num(src_w);
        self.emit_u32(0x1E230000 | (wn << 5) | vd);
        if self.record_asm { self.record(s, "ucvtf", format_args!("s{}, {}", dst_s, src_w.name_w())); }
    }

    pub fn ucvtf_s_x(&mut self, dst_s: u8, src_x: AReg) {
        let s = self.code.len();
        let vd = (dst_s & 31) as u32;
        let xn = Self::reg_num(src_x);
        self.emit_u32(0x9E230000 | (xn << 5) | vd);
        if self.record_asm { self.record(s, "ucvtf", format_args!("s{}, {}", dst_s, src_x.name())); }
    }

    pub fn ucvtf_d_w(&mut self, dst_d: u8, src_w: AReg) {
        let s = self.code.len();
        let vd = (dst_d & 31) as u32;
        let wn = Self::reg_num(src_w);
        self.emit_u32(0x1E630000 | (wn << 5) | vd);
        if self.record_asm { self.record(s, "ucvtf", format_args!("d{}, {}", dst_d, src_w.name_w())); }
    }

    pub fn ucvtf_d_x(&mut self, dst_d: u8, src_x: AReg) {
        let s = self.code.len();
        let vd = (dst_d & 31) as u32;
        let xn = Self::reg_num(src_x);
        self.emit_u32(0x9E630000 | (xn << 5) | vd);
        if self.record_asm { self.record(s, "ucvtf", format_args!("d{}, {}", dst_d, src_x.name())); }
    }

    pub fn fcvtzs_w_s(&mut self, dst_w: AReg, src_s: u8) {
        let s = self.code.len();
        let wd = Self::reg_num(dst_w);
        let vn = (src_s & 31) as u32;
        self.emit_u32(0x1E380000 | (vn << 5) | wd);
        if self.record_asm { self.record(s, "fcvtzs", format_args!("{}, s{}", dst_w.name_w(), src_s)); }
    }

    pub fn fcvtzs_x_s(&mut self, dst_x: AReg, src_s: u8) {
        let s = self.code.len();
        let xd = Self::reg_num(dst_x);
        let vn = (src_s & 31) as u32;
        self.emit_u32(0x9E380000 | (vn << 5) | xd);
        if self.record_asm { self.record(s, "fcvtzs", format_args!("{}, s{}", dst_x.name(), src_s)); }
    }

    pub fn fcvtzs_w_d(&mut self, dst_w: AReg, src_d: u8) {
        let s = self.code.len();
        let wd = Self::reg_num(dst_w);
        let vn = (src_d & 31) as u32;
        self.emit_u32(0x1E780000 | (vn << 5) | wd);
        if self.record_asm { self.record(s, "fcvtzs", format_args!("{}, d{}", dst_w.name_w(), src_d)); }
    }

    pub fn fcvtzs_x_d(&mut self, dst_x: AReg, src_d: u8) {
        let s = self.code.len();
        let xd = Self::reg_num(dst_x);
        let vn = (src_d & 31) as u32;
        self.emit_u32(0x9E780000 | (vn << 5) | xd);
        if self.record_asm { self.record(s, "fcvtzs", format_args!("{}, d{}", dst_x.name(), src_d)); }
    }

    pub fn fcvtzu_w_s(&mut self, dst_w: AReg, src_s: u8) {
        let s = self.code.len();
        let wd = Self::reg_num(dst_w);
        let vn = (src_s & 31) as u32;
        self.emit_u32(0x1E390000 | (vn << 5) | wd);
        if self.record_asm { self.record(s, "fcvtzu", format_args!("{}, s{}", dst_w.name_w(), src_s)); }
    }

    pub fn fcvtzu_x_s(&mut self, dst_x: AReg, src_s: u8) {
        let s = self.code.len();
        let xd = Self::reg_num(dst_x);
        let vn = (src_s & 31) as u32;
        self.emit_u32(0x9E390000 | (vn << 5) | xd);
        if self.record_asm { self.record(s, "fcvtzu", format_args!("{}, s{}", dst_x.name(), src_s)); }
    }

    pub fn fcvtzu_w_d(&mut self, dst_w: AReg, src_d: u8) {
        let s = self.code.len();
        let wd = Self::reg_num(dst_w);
        let vn = (src_d & 31) as u32;
        self.emit_u32(0x1E790000 | (vn << 5) | wd);
        if self.record_asm { self.record(s, "fcvtzu", format_args!("{}, d{}", dst_w.name_w(), src_d)); }
    }

    pub fn fcvtzu_x_d(&mut self, dst_x: AReg, src_d: u8) {
        let s = self.code.len();
        let xd = Self::reg_num(dst_x);
        let vn = (src_d & 31) as u32;
        self.emit_u32(0x9E790000 | (vn << 5) | xd);
        if self.record_asm { self.record(s, "fcvtzu", format_args!("{}, d{}", dst_x.name(), src_d)); }
    }

    pub fn sxtb(&mut self, dst: AReg, src: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(src);
        self.emit_u32(0x93401C00 | (rn << 5) | rd);
        if self.record_asm { self.record(s, "sxtb", format_args!("{}, {}", dst.name(), src.name_w())); }
    }

    pub fn sxth(&mut self, dst: AReg, src: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(src);
        self.emit_u32(0x93403C00 | (rn << 5) | rd);
        if self.record_asm { self.record(s, "sxth", format_args!("{}, {}", dst.name(), src.name_w())); }
    }

    pub fn sxtw(&mut self, dst: AReg, src: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(src);
        self.emit_u32(0x93407C00 | (rn << 5) | rd);
        if self.record_asm { self.record(s, "sxtw", format_args!("{}, {}", dst.name(), src.name_w())); }
    }

    pub fn uxtw(&mut self, dst: AReg, src: AReg) {
        let s = self.code.len();
        let rd = Self::reg_num(dst);
        let rn = Self::reg_num(src);
        self.emit_u32(0xD3407C00 | (rn << 5) | rd);
        if self.record_asm { self.record(s, "uxtw", format_args!("{}, {}", dst.name_w(), src.name_w())); }
    }

    // --- NEON Vector Instructions (128-bit) ---

    pub fn neon_fadd(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4E20D400 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fadd", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_fsub(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4EA0D400 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fsub", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_fmul(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x6E20DC00 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fmul", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_fdiv(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x6E20FC00 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fdiv", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_fmin(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4EA0F400 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fmin", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_fmax(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4E20F400 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fmax", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_mov(&mut self, dst: u8, src: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x4EA01C00 | (vn << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "mov", format_args!("v{}.16b, v{}.16b", dst, src)); }
    }

    pub fn neon_dup_scalar(&mut self, dst: u8, src_gp: AReg) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let wn = Self::reg_num(src_gp);
        self.emit_u32(0x4E040C00 | (wn << 5) | vd);
        if self.record_asm { self.record(s, "dup", format_args!("v{}.4s, {}", dst, src_gp.name_w())); }
    }

    pub fn neon_bsl(&mut self, dst: u8, src_true: u8, src_false: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src_true & 31) as u32;
        let vm = (src_false & 31) as u32;
        self.emit_u32(0x6E601C00 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "bsl", format_args!("v{}.16b, v{}.16b, v{}.16b", dst, src_true, src_false)); }
    }

    pub fn neon_zero(&mut self, dst: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        self.emit_u32(0x6E201C00 | (vd << 16) | (vd << 5) | vd);
        if self.record_asm { self.record(s, "eor", format_args!("v{}.16b, v{}.16b, v{}.16b", dst, dst, dst)); }
    }

    pub fn neon_add_i32(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4EA08400 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "add", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_smin_i32(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4EA06C00 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "smin", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_smax_i32(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4EA06400 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "smax", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_addv_i32(&mut self, dst_s: u8, src: u8) {
        let s = self.code.len();
        let vd = (dst_s & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x4EB1B800 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "addv", format_args!("s{}, v{}.4s", dst_s, src)); }
    }

    pub fn neon_sminv_i32(&mut self, dst_s: u8, src: u8) {
        let s = self.code.len();
        let vd = (dst_s & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x4EB1A800 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "sminv", format_args!("s{}, v{}.4s", dst_s, src)); }
    }

    pub fn neon_smaxv_i32(&mut self, dst_s: u8, src: u8) {
        let s = self.code.len();
        let vd = (dst_s & 31) as u32;
        let vn = (src & 31) as u32;
        self.emit_u32(0x4EB0A800 | (vn << 5) | vd);
        if self.record_asm { self.record(s, "smaxv", format_args!("s{}, v{}.4s", dst_s, src)); }
    }

    pub fn neon_umov_w(&mut self, dst_w: AReg, src: u8, lane: u8) {
        let s = self.code.len();
        let wd = Self::reg_num(dst_w);
        let vn = (src & 31) as u32;
        let l = (lane & 3) as u32;
        self.emit_u32(0x0E043C00 | (l << 19) | (vn << 5) | wd);
        if self.record_asm { self.record(s, "umov", format_args!("{}, v{}.s[{}]", dst_w.name_w(), src, lane)); }
    }

    pub fn neon_fcmeq(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4E20E400 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fcmeq", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_fcmgt(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x6EA0E400 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "fcmgt", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_load_128_offset(&mut self, vt: u8, base: AReg, offset: i32) {
        let vd = (vt & 31) as u32;
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 16 == 0) && (offset / 16) < 4096 {
            let s = self.code.len();
            let pimm = (offset / 16) as u32;
            self.emit_u32(0x3DC00000 | (pimm << 10) | (rn << 5) | vd);
            if self.record_asm { self.record(s, "ldr", format_args!("q{}, [{}, #{}]", vt, base.name(), offset)); }
        } else {
            let scratch = if base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            let s = self.code.len();
            self.emit_u32(0x3DC00000 | (s_num << 5) | vd);
            if self.record_asm { self.record(s, "ldr", format_args!("q{}, [{}]", vt, scratch.name())); }
        }
    }

    pub fn neon_store_128_offset(&mut self, vt: u8, base: AReg, offset: i32) {
        let vd = (vt & 31) as u32;
        let rn = Self::reg_num(base);
        if offset >= 0 && (offset % 16 == 0) && (offset / 16) < 4096 {
            let s = self.code.len();
            let pimm = (offset / 16) as u32;
            self.emit_u32(0x3D800000 | (pimm << 10) | (rn << 5) | vd);
            if self.record_asm { self.record(s, "str", format_args!("q{}, [{}, #{}]", vt, base.name(), offset)); }
        } else {
            let scratch = if base == AReg::X9 { AReg::X10 } else { AReg::X9 };
            let s_num = Self::reg_num(scratch);
            self.lea_reg_mem(scratch, base, offset);
            let s = self.code.len();
            self.emit_u32(0x3D800000 | (s_num << 5) | vd);
            if self.record_asm { self.record(s, "str", format_args!("q{}, [{}]", vt, scratch.name())); }
        }
    }

    pub fn neon_load_128_indexed(&mut self, vt: u8, base: AReg, idx: AReg) {
        let s = self.code.len();
        let vd = (vt & 31) as u32;
        let rn = Self::reg_num(base);
        let rm = Self::reg_num(idx);
        self.emit_u32(0x3CE06800 | (rm << 16) | (rn << 5) | vd);
        if self.record_asm { self.record(s, "ldr", format_args!("q{}, [{}, {}]", vt, base.name(), idx.name())); }
    }

    pub fn neon_store_128_indexed(&mut self, vt: u8, base: AReg, idx: AReg) {
        let s = self.code.len();
        let vd = (vt & 31) as u32;
        let rn = Self::reg_num(base);
        let rm = Self::reg_num(idx);
        self.emit_u32(0x3CA06800 | (rm << 16) | (rn << 5) | vd);
        if self.record_asm { self.record(s, "str", format_args!("q{}, [{}, {}]", vt, base.name(), idx.name())); }
    }

    pub fn neon_sub_i32(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x6EA08400 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "sub", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_mul_i32(&mut self, dst: u8, src1: u8, src2: u8) {
        let s = self.code.len();
        let vd = (dst & 31) as u32;
        let vn = (src1 & 31) as u32;
        let vm = (src2 & 31) as u32;
        self.emit_u32(0x4EA09C00 | (vm << 16) | (vn << 5) | vd);
        if self.record_asm { self.record(s, "mul", format_args!("v{}.4s, v{}.4s, v{}.4s", dst, src1, src2)); }
    }

    pub fn neon_load_32_indexed(&mut self, vt: u8, base: AReg, idx: AReg) {
        let s = self.code.len();
        let vd = (vt & 31) as u32;
        let rn = Self::reg_num(base);
        let rm = Self::reg_num(idx);
        self.emit_u32(0xBC606800 | (rm << 16) | (rn << 5) | vd);
        if self.record_asm { self.record(s, "ldr", format_args!("s{}, [{}, {}]", vt, base.name(), idx.name())); }
    }

    pub fn neon_store_32_indexed(&mut self, vt: u8, base: AReg, idx: AReg) {
        let s = self.code.len();
        let vd = (vt & 31) as u32;
        let rn = Self::reg_num(base);
        let rm = Self::reg_num(idx);
        self.emit_u32(0xBC206800 | (rm << 16) | (rn << 5) | vd);
        if self.record_asm { self.record(s, "str", format_args!("s{}, [{}, {}]", vt, base.name(), idx.name())); }
    }

    pub fn mov_reg_mem32_indexed(&mut self, dst: AReg, base: AReg, idx: AReg) {
        let s = self.code.len();
        let rt = Self::reg_num(dst);
        let rn = Self::reg_num(base);
        let rm = Self::reg_num(idx);
        self.emit_u32(0xB8606800 | (rm << 16) | (rn << 5) | rt);
        if self.record_asm { self.record(s, "ldr", format_args!("{}, [{}, {}]", dst.name_w(), base.name(), idx.name())); }
    }

    pub fn mov_mem32_reg_indexed(&mut self, base: AReg, idx: AReg, src: AReg) {
        let s = self.code.len();
        let rt = Self::reg_num(src);
        let rn = Self::reg_num(base);
        let rm = Self::reg_num(idx);
        self.emit_u32(0xB8206800 | (rm << 16) | (rn << 5) | rt);
        if self.record_asm { self.record(s, "str", format_args!("{}, [{}, {}]", src.name_w(), base.name(), idx.name())); }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmVarLoc {
    Register(AReg),
    Stack(i32),
}

pub const ARM64_GP_REGISTER_POOL: [AReg; 10] = [
    AReg::X19,
    AReg::X20,
    AReg::X21,
    AReg::X22,
    AReg::X23,
    AReg::X24,
    AReg::X25,
    AReg::X26,
    AReg::X27,
    AReg::X28,
];

pub struct Arm64RegAlloc {
    var_locations: Vec<ArmVarLoc>,
    next_stack_offset: i32,
    free_mask: u16,
    highest_reg_used: usize,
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
            next_stack_offset: 96,
            free_mask: (1 << ARM64_GP_REGISTER_POOL.len()) - 1,
            highest_reg_used: 0,
        }
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.var_locations.clear();
        self.next_stack_offset = 96;
        self.free_mask = (1 << ARM64_GP_REGISTER_POOL.len()) - 1;
        self.highest_reg_used = 0;
    }

    #[inline(always)]
    pub fn checkpoint(&self) -> (usize, i32, u16, usize) {
        (self.var_locations.len(), self.next_stack_offset, self.free_mask, self.highest_reg_used)
    }

    #[inline(always)]
    pub fn restore(&mut self, cp: (usize, i32, u16, usize)) {
        self.var_locations.truncate(cp.0);
        self.next_stack_offset = cp.1;
        self.free_mask = cp.2;
        self.highest_reg_used = cp.3;
    }

    pub fn var_count(&self) -> usize {
        self.var_locations.len()
    }

    #[inline(always)]
    pub fn alloc_var(&mut self) -> ArmVarLoc {
        self.alloc_var_bounded(ARM64_GP_REGISTER_POOL.len())
    }

    pub fn alloc_var_bounded(&mut self, max_regs: usize) -> ArmVarLoc {
        let mask = self.free_mask & ((1 << max_regs) - 1);
        let loc = if mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            self.free_mask &= !(1 << bit);
            self.highest_reg_used = self.highest_reg_used.max(bit + 1);
            ArmVarLoc::Register(ARM64_GP_REGISTER_POOL[bit])
        } else {
            self.next_stack_offset += 16;
            ArmVarLoc::Stack(self.next_stack_offset)
        };
        self.var_locations.push(loc);
        loc
    }

    pub fn free_var(&mut self, loc: ArmVarLoc) {
        if let ArmVarLoc::Register(reg) = loc {
            if let Some(pos) = ARM64_GP_REGISTER_POOL.iter().position(|&r| r == reg) {
                self.free_mask |= 1 << pos;
            }
        }
    }

    pub fn highest_callee_pairs(&self) -> u8 {
        ((self.highest_reg_used + 1) / 2).min(5) as u8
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
