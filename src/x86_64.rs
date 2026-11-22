#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    pub fn name(self) -> &'static str {
        match self {
            Reg::Rax => "rax",
            Reg::Rcx => "rcx",
            Reg::Rdx => "rdx",
            Reg::Rbx => "rbx",
            Reg::Rsp => "rsp",
            Reg::Rbp => "rbp",
            Reg::Rsi => "rsi",
            Reg::Rdi => "rdi",
            Reg::R8 => "r8",
            Reg::R9 => "r9",
            Reg::R10 => "r10",
            Reg::R11 => "r11",
            Reg::R12 => "r12",
            Reg::R13 => "r13",
            Reg::R14 => "r14",
            Reg::R15 => "r15",
        }
    }

    pub fn name32(self) -> &'static str {
        match self {
            Reg::Rax => "eax",
            Reg::Rcx => "ecx",
            Reg::Rdx => "edx",
            Reg::Rbx => "ebx",
            Reg::Rsp => "esp",
            Reg::Rbp => "ebp",
            Reg::Rsi => "esi",
            Reg::Rdi => "edi",
            Reg::R8 => "r8d",
            Reg::R9 => "r9d",
            Reg::R10 => "r10d",
            Reg::R11 => "r11d",
            Reg::R12 => "r12d",
            Reg::R13 => "r13d",
            Reg::R14 => "r14d",
            Reg::R15 => "r15d",
        }
    }

    pub fn name16(self) -> &'static str {
        match self {
            Reg::Rax => "ax",
            Reg::Rcx => "cx",
            Reg::Rdx => "dx",
            Reg::Rbx => "bx",
            Reg::Rsp => "sp",
            Reg::Rbp => "bp",
            Reg::Rsi => "si",
            Reg::Rdi => "di",
            Reg::R8 => "r8w",
            Reg::R9 => "r9w",
            Reg::R10 => "r10w",
            Reg::R11 => "r11w",
            Reg::R12 => "r12w",
            Reg::R13 => "r13w",
            Reg::R14 => "r14w",
            Reg::R15 => "r15w",
        }
    }

    pub fn name8(self) -> &'static str {
        match self {
            Reg::Rax => "al",
            Reg::Rcx => "cl",
            Reg::Rdx => "dl",
            Reg::Rbx => "bl",
            Reg::Rsp => "spl",
            Reg::Rbp => "bpl",
            Reg::Rsi => "sil",
            Reg::Rdi => "dil",
            Reg::R8 => "r8b",
            Reg::R9 => "r9b",
            Reg::R10 => "r10b",
            Reg::R11 => "r11b",
            Reg::R12 => "r12b",
            Reg::R13 => "r13b",
            Reg::R14 => "r14b",
            Reg::R15 => "r15b",
        }
    }
}

pub enum Cond {
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Below,
    BelowEq,
    Above,
    AboveEq,
}

impl Cond {
    #[inline(always)]
    pub fn invert(self) -> Self {
        match self {
            Cond::Eq => Cond::NotEq,
            Cond::NotEq => Cond::Eq,
            Cond::Lt => Cond::GtEq,
            Cond::LtEq => Cond::Gt,
            Cond::Gt => Cond::LtEq,
            Cond::GtEq => Cond::Lt,
            Cond::Below => Cond::AboveEq,
            Cond::BelowEq => Cond::Above,
            Cond::Above => Cond::BelowEq,
            Cond::AboveEq => Cond::Below,
        }
    }
    pub fn jcc_name(self) -> &'static str {
        match self {
            Cond::Eq => "je",
            Cond::NotEq => "jne",
            Cond::Lt => "jl",
            Cond::LtEq => "jle",
            Cond::Gt => "jg",
            Cond::GtEq => "jge",
            Cond::Below => "jb",
            Cond::BelowEq => "jbe",
            Cond::Above => "ja",
            Cond::AboveEq => "jae",
        }
    }

    pub fn cmov_name(self) -> &'static str {
        match self {
            Cond::Eq => "cmove",
            Cond::NotEq => "cmovne",
            Cond::Lt => "cmovl",
            Cond::LtEq => "cmovle",
            Cond::Gt => "cmovg",
            Cond::GtEq => "cmovge",
            Cond::Below => "cmovb",
            Cond::BelowEq => "cmovbe",
            Cond::Above => "cmova",
            Cond::AboveEq => "cmovae",
        }
    }

    pub fn setcc_name(self) -> &'static str {
        match self {
            Cond::Eq => "sete",
            Cond::NotEq => "setne",
            Cond::Lt => "setl",
            Cond::LtEq => "setle",
            Cond::Gt => "setg",
            Cond::GtEq => "setge",
            Cond::Below => "setb",
            Cond::BelowEq => "setbe",
            Cond::Above => "seta",
            Cond::AboveEq => "setae",
        }
    }

}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LabelId(pub u32);

#[derive(Default, Debug, Clone)]
pub struct LabelData {
    pub offset: Option<usize>,
    pub jcc_patches: Vec<usize>,
    pub jmp_patches: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchTarget {
    Fallthrough,
    Jump(LabelId),
}

#[derive(Clone, Copy, Debug)]
pub struct Reloc {
    pub symbol_id: u32,
    pub patch_offset: usize,
}

pub struct Assembler {
    pub code: Vec<u8>,
    pub relocs: Vec<Reloc>,
    pub sys_relocs: Vec<Reloc>,
    pub labels: Vec<LabelData>,
    pub asm_entries: Vec<crate::disasm::AsmEntry>,
    pub asm_text: String,
    pub record_asm: bool,
}

impl Default for Assembler {
    fn default() -> Self {
        Self::new()
    }
}

impl Assembler {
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
    pub fn emit_u8(&mut self, b: u8) {
        let len = self.code.len();
        if len < self.code.capacity() {
            unsafe {
                *self.code.as_mut_ptr().add(len) = b;
                self.code.set_len(len + 1);
            }
        } else {
            self.code.push(b);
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
    pub fn emit_u64(&mut self, val: u64) {
        self.code.extend_from_slice(&val.to_le_bytes());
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
    pub fn update_entry_operands_and_comment(
        &mut self,
        offset: usize,
        operands: impl core::fmt::Display,
        comment: impl core::fmt::Display,
    ) {
        if let Some(entry) = self.asm_entries.iter_mut().find(|e| e.offset == offset) {
            use std::fmt::Write;
            let op_start = self.asm_text.len() as u32;
            let _ = write!(&mut self.asm_text, "{}", operands);
            entry.operands_offset = op_start;
            entry.operands_len = self.asm_text.len() as u32 - op_start;

            let c_start = self.asm_text.len() as u32;
            let _ = write!(&mut self.asm_text, "{}", comment);
            entry.comment_offset = c_start;
            entry.comment_len = self.asm_text.len() as u32 - c_start;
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

    pub fn push_reg(&mut self, reg: Reg) {
        let start = self.code.len();
        let r = reg as u8;
        if r >= 8 {
            self.emit_u8(0x41);
            self.emit_u8(0x50 + (r - 8));
        } else {
            self.emit_u8(0x50 + r);
        }
        if self.record_asm { self.record(start, "push", reg.name()); }
    }

    pub fn pop_reg(&mut self, reg: Reg) {
        let start = self.code.len();
        let r = reg as u8;
        if r >= 8 {
            self.emit_u8(0x41);
            self.emit_u8(0x58 + (r - 8));
        } else {
            self.emit_u8(0x58 + r);
        }
        if self.record_asm { self.record(start, "pop", reg.name()); }
    }

    pub fn prologue(&mut self, stack_size: u32) {
        self.push_reg(Reg::Rbp);
        let start = self.code.len();
        self.emit_u8(0x48);
        self.emit_u8(0x89);
        self.emit_u8(0xE5);
        if self.record_asm { self.record(start, "mov", "rbp, rsp"); }
        if stack_size > 0 {
            let aligned = (stack_size + 15) & !15;
            self.sub_rsp_imm(aligned);
        }
    }

    pub fn sub_rsp_imm(&mut self, imm: u32) {
        if imm > 0 {
            let aligned = (imm + 15) & !15;
            let start = self.code.len();
            self.emit_u8(0x48);
            self.emit_u8(0x81);
            self.emit_u8(0xEC);
            self.emit_u32(aligned);
            if self.record_asm { self.record(start, "sub", format_args!("rsp, {}", aligned)); }
        }
    }

    pub fn add_rsp_imm(&mut self, imm: u32) {
        if imm > 0 {
            let aligned = (imm + 15) & !15;
            let start = self.code.len();
            self.emit_u8(0x48);
            self.emit_u8(0x81);
            self.emit_u8(0xC4);
            self.emit_u32(aligned);
            if self.record_asm { self.record(start, "add", format_args!("rsp, {}", aligned)); }
        }
    }

    pub fn epilogue(&mut self) {
        let start1 = self.code.len();
        self.emit_u8(0xC9);
        if self.record_asm { self.record(start1, "leave", ""); }
        let start2 = self.code.len();
        self.emit_u8(0xC3);
        if self.record_asm { self.record(start2, "ret", ""); }
    }

    pub fn prologue_shrink_wrapped(&mut self, num_callee_regs: u8) -> usize {
        self.push_reg(Reg::Rbp);
        let start = self.code.len();
        self.emit_u8(0x48);
        self.emit_u8(0x89);
        self.emit_u8(0xE5);
        if self.record_asm { self.record(start, "mov", "rbp, rsp"); }

        let count = (num_callee_regs as usize).min(GP_REGISTER_POOL.len());
        for i in 0..count {
            self.push_reg(GP_REGISTER_POOL[i]);
        }

        let sub_start = self.code.len();
        self.emit_u8(0x48);
        self.emit_u8(0x81);
        self.emit_u8(0xEC);
        let patch_offset = self.code.len();
        self.emit_u32(0);
        if self.record_asm { self.record(sub_start, "sub", "rsp, 0"); }

        patch_offset
    }

    pub fn patch_stack_size(&mut self, patch_offset: usize, locals_bytes: u32, num_callee_regs: u8) {
        let count = (num_callee_regs as usize).min(GP_REGISTER_POOL.len());
        let total_frame = (count * 8 + locals_bytes as usize + 15) & !15;
        let sub_rsp_val = (total_frame - count * 8) as u32;
        if patch_offset + 4 <= self.code.len() {
            self.code[patch_offset..patch_offset + 4].copy_from_slice(&sub_rsp_val.to_le_bytes());
        }
    }

    pub fn epilogue_shrink_wrapped(&mut self, num_callee_regs: u8) {
        let count = (num_callee_regs as usize).min(GP_REGISTER_POOL.len());
        if count > 0 {
            self.lea_reg_mem(Reg::Rsp, Reg::Rbp, -((count * 8) as i32));
            for i in (0..count).rev() {
                self.pop_reg(GP_REGISTER_POOL[i]);
            }
        }
        self.epilogue();
    }

    #[inline(always)]
    pub fn ret(&mut self) {
        let start = self.code.len();
        self.emit_u8(0xC3);
        if self.record_asm { self.record(start, "ret", ""); }
    }

    #[inline(always)]
    pub fn rdtsc(&mut self) {
        let start = self.code.len();
        self.emit_u8(0x0F);
        self.emit_u8(0x31);
        if self.record_asm { self.record(start, "rdtsc", ""); }
    }

    #[inline(always)]
    pub fn rdtscp(&mut self) {
        let start = self.code.len();
        self.emit_u8(0x0F);
        self.emit_u8(0x01);
        self.emit_u8(0xF9);
        if self.record_asm { self.record(start, "rdtscp", ""); }
    }

    #[inline(always)]
    pub fn lfence(&mut self) {
        let start = self.code.len();
        self.emit_u8(0x0F);
        self.emit_u8(0xAE);
        self.emit_u8(0xE8);
        if self.record_asm { self.record(start, "lfence", ""); }
    }

    pub fn mov_reg_imm64(&mut self, reg: Reg, imm: u64) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 1 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0xB8 + (r & 7));
        self.emit_u64(imm);
        if self.record_asm { self.record(start, "mov", format_args!("{}, {}", reg.name(), imm)); }
    }

    pub fn mov_reg_reg(&mut self, dst: Reg, src: Reg) {
        if dst == src {
            return;
        }
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (if s >= 8 { 4 } else { 0 }) | (if d >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x89);
        self.emit_u8(0xC0 | ((s & 7) << 3) | (d & 7));
        if self.record_asm { self.record(start, "mov", format_args!("{}, {}", dst.name(), src.name())); }
    }

    pub fn mov_mem_reg(&mut self, base: Reg, offset: i32, src: Reg) {
        let start = self.code.len();
        let b = base as u8;
        let s = src as u8;
        let rex = 0x48 | (if s >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x89);
        self.emit_modrm_disp(s & 7, b & 7, offset);
        if self.record_asm { self.record(start, "mov", format_args!("[{}{:+}], {}", base.name(), offset, src.name())); }
    }

    pub fn mov_mem_reg32(&mut self, base: Reg, offset: i32, src: Reg) {
        let start = self.code.len();
        let b = base as u8;
        let s = src as u8;
        let rex = (if s >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x89);
        self.emit_modrm_disp(s & 7, b & 7, offset);
        if self.record_asm { self.record(start, "mov", format_args!("[{}{:+}], {}", base.name(), offset, src.name32())); }
    }

    pub fn mov_mem_reg16(&mut self, base: Reg, offset: i32, src: Reg) {
        let start = self.code.len();
        self.emit_u8(0x66);
        let b = base as u8;
        let s = src as u8;
        let rex = (if s >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x89);
        self.emit_modrm_disp(s & 7, b & 7, offset);
        if self.record_asm { self.record(start, "mov", format_args!("[{}{:+}], {}", base.name(), offset, src.name16())); }
    }

    pub fn mov_mem_reg8(&mut self, base: Reg, offset: i32, src: Reg) {
        let start = self.code.len();
        let b = base as u8;
        let s = src as u8;
        let rex = (if s >= 4 { 0x40 } else { 0 }) | (if s >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | (rex & 0x0F));
        }
        self.emit_u8(0x88);
        self.emit_modrm_disp(s & 7, b & 7, offset);
        if self.record_asm { self.record(start, "mov", format_args!("[{}{:+}], {}", base.name(), offset, src.name8())); }
    }

    pub fn mov_reg_mem(&mut self, dst: Reg, base: Reg, offset: i32) {
        let start = self.code.len();
        let d = dst as u8;
        let b = base as u8;
        let rex = 0x48 | (if d >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x8B);
        self.emit_modrm_disp(d & 7, b & 7, offset);
        if self.record_asm { self.record(start, "mov", format_args!("{}, [{}{:+}]", dst.name(), base.name(), offset)); }
    }

    pub fn mov_reg_mem32(&mut self, dst: Reg, base: Reg, offset: i32) {
        let start = self.code.len();
        let d = dst as u8;
        let b = base as u8;
        let rex = (if d >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x8B);
        self.emit_modrm_disp(d & 7, b & 7, offset);
        if self.record_asm { self.record(start, "mov", format_args!("{}, [{}{:+}]", dst.name32(), base.name(), offset)); }
    }

    pub fn mov_reg_mem16(&mut self, dst: Reg, base: Reg, offset: i32) {
        let start = self.code.len();
        let d = dst as u8;
        let b = base as u8;
        let rex = (if d >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_disp(d & 7, b & 7, offset);
        if self.record_asm { self.record(start, "movzx", format_args!("{}, [{}{:+}]", dst.name(), base.name(), offset)); }
    }

    pub fn mov_reg_mem8(&mut self, dst: Reg, base: Reg, offset: i32) {
        let start = self.code.len();
        let d = dst as u8;
        let b = base as u8;
        let rex = (if d >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_disp(d & 7, b & 7, offset);
        if self.record_asm { self.record(start, "movzx", format_args!("{}, [{}{:+}]", dst.name(), base.name(), offset)); }
    }

    pub fn add_reg_reg(&mut self, dst: Reg, src: Reg) {
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (if s >= 8 { 4 } else { 0 }) | (if d >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x01);
        self.emit_u8(0xC0 | ((s & 7) << 3) | (d & 7));
        if self.record_asm { self.record(start, "add", format_args!("{}, {}", dst.name(), src.name())); }
    }

    pub fn sub_reg_reg(&mut self, dst: Reg, src: Reg) {
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (if s >= 8 { 4 } else { 0 }) | (if d >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x29);
        self.emit_u8(0xC0 | ((s & 7) << 3) | (d & 7));
        if self.record_asm { self.record(start, "sub", format_args!("{}, {}", dst.name(), src.name())); }
    }

    pub fn imul_reg_reg(&mut self, dst: Reg, src: Reg) {
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (if d >= 8 { 4 } else { 0 }) | (if s >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_u8(0xC0 | ((d & 7) << 3) | (s & 7));
        if self.record_asm { self.record(start, "imul", format_args!("{}, {}", dst.name(), src.name())); }
    }

    pub fn cmp_reg_reg(&mut self, a: Reg, b: Reg) {
        let start = self.code.len();
        let ra = a as u8;
        let rb = b as u8;
        let rex = 0x48 | (if rb >= 8 { 4 } else { 0 }) | (if ra >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x39);
        self.emit_u8(0xC0 | ((rb & 7) << 3) | (ra & 7));
        if self.record_asm { self.record(start, "cmp", format_args!("{}, {}", a.name(), b.name())); }
    }

    pub fn jmp_rel32(&mut self, rel32: i32) {
        let start = self.code.len();
        self.emit_u8(0xE9);
        self.emit_u32(rel32 as u32);
        if self.record_asm { self.record(start, "jmp", format_args!("0x{:x}", (self.code.len() as i32 + rel32) as usize)); }
    }

    pub fn jcc_rel32(&mut self, cond: Cond, rel32: i32) {
        let start = self.code.len();
        self.emit_u8(0x0F);
        let op = match cond {
            Cond::Eq => 0x84,
            Cond::NotEq => 0x85,
            Cond::Lt => 0x8C,
            Cond::LtEq => 0x8E,
            Cond::Gt => 0x8F,
            Cond::GtEq => 0x8D,
            Cond::Below => 0x82,
            Cond::BelowEq => 0x86,
            Cond::Above => 0x87,
            Cond::AboveEq => 0x83,
        };
        self.emit_u8(op);
        self.emit_u32(rel32 as u32);
        if self.record_asm { self.record(start, cond.jcc_name(), format_args!("0x{:x}", (self.code.len() as i32 + rel32) as usize)); }
    }

    pub fn cmov_reg_reg(&mut self, cond: Cond, dst: Reg, src: Reg) {
        let start = self.code.len();
        let rd = dst as u8;
        let rs = src as u8;
        let rex = 0x48 | (if rd >= 8 { 4 } else { 0 }) | (if rs >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x0F);
        let op = match cond {
            Cond::Eq => 0x44,
            Cond::NotEq => 0x45,
            Cond::Lt => 0x4C,
            Cond::LtEq => 0x4E,
            Cond::Gt => 0x4F,
            Cond::GtEq => 0x4D,
            Cond::Below => 0x42,
            Cond::BelowEq => 0x46,
            Cond::Above => 0x47,
            Cond::AboveEq => 0x43,
        };
        self.emit_u8(op);
        self.emit_u8(0xC0 | ((rd & 7) << 3) | (rs & 7));
        if self.record_asm { self.record(start, cond.cmov_name(), format_args!("{}, {}", dst.name(), src.name())); }
    }

    pub fn patch_jcc(&mut self, offset: usize, target: usize) {
        let rel = (target as i64 - (offset as i64 + 6)) as i32;
        self.code[offset + 2..offset + 6].copy_from_slice(&rel.to_le_bytes());
        self.update_entry_operands_and_comment(
            offset,
            format_args!("0x{:x}", target),
            format_args!("target: 0x{:x}", target),
        );
    }

    pub fn patch_jmp(&mut self, offset: usize, target: usize) {
        let rel = (target as i64 - (offset as i64 + 5)) as i32;
        self.code[offset + 1..offset + 5].copy_from_slice(&rel.to_le_bytes());
        self.update_entry_operands_and_comment(
            offset,
            format_args!("0x{:x}", target),
            format_args!("target: 0x{:x}", target),
        );
    }

    #[inline(always)]
    pub fn new_label(&mut self) -> LabelId {
        let id = LabelId(self.labels.len() as u32);
        self.labels.push(LabelData::default());
        id
    }

    pub fn bind_label(&mut self, label: LabelId) {
        let target = self.code.len();
        let idx = label.0 as usize;
        if idx >= self.labels.len() {
            return;
        }
        self.labels[idx].offset = Some(target);
        let jcc_patches = std::mem::take(&mut self.labels[idx].jcc_patches);
        for p in jcc_patches {
            self.patch_jcc(p, target);
        }
        let jmp_patches = std::mem::take(&mut self.labels[idx].jmp_patches);
        for p in jmp_patches {
            self.patch_jmp(p, target);
        }
    }

    pub fn emit_jcc_to(&mut self, cond: Cond, target: BranchTarget) {
        match target {
            BranchTarget::Fallthrough => {}
            BranchTarget::Jump(label) => {
                let idx = label.0 as usize;
                if idx < self.labels.len() {
                    if let Some(target_offset) = self.labels[idx].offset {
                        let rel = (target_offset as i64 - (self.code.len() as i64 + 6)) as i32;
                        self.jcc_rel32(cond, rel);
                        return;
                    }
                }
                let patch = self.code.len();
                self.jcc_rel32(cond, 0);
                if idx < self.labels.len() {
                    self.labels[idx].jcc_patches.push(patch);
                }
            }
        }
    }

    pub fn emit_jmp_to(&mut self, target: BranchTarget) {
        match target {
            BranchTarget::Fallthrough => {}
            BranchTarget::Jump(label) => {
                let idx = label.0 as usize;
                if idx < self.labels.len() {
                    if let Some(target_offset) = self.labels[idx].offset {
                        let rel = (target_offset as i64 - (self.code.len() as i64 + 5)) as i32;
                        self.jmp_rel32(rel);
                        return;
                    }
                }
                let patch = self.code.len();
                self.jmp_rel32(0);
                if idx < self.labels.len() {
                    self.labels[idx].jmp_patches.push(patch);
                }
            }
        }
    }

    pub fn ud2(&mut self) {
        let start = self.code.len();
        self.emit_u8(0x0F);
        self.emit_u8(0x0B);
        if self.record_asm { self.record(start, "ud2", ""); }
    }

    pub fn call_rel32(&mut self, symbol_id: u32) {
        let start = self.code.len();
        self.emit_u8(0xE8);
        let patch_offset = self.code.len();
        self.emit_u32(0);
        self.relocs.push(Reloc {
            symbol_id,
            patch_offset,
        });
        if self.record_asm { self.record(start, "call", "0x0"); }
    }

    pub fn call_rel32_sys(&mut self, sys_id: u32) {
        let start = self.code.len();
        self.emit_u8(0xE8);
        let patch_offset = self.code.len();
        self.emit_u32(0);
        self.sys_relocs.push(Reloc {
            symbol_id: sys_id,
            patch_offset,
        });
        if self.record_asm { self.record(start, "call", "0x0"); }
    }

    pub fn lea_reg_rip_rel32(&mut self, reg: Reg, symbol_id: u32) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 4 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0x8D);
        self.emit_u8(((r & 7) << 3) | 5);
        let patch_offset = self.code.len();
        self.emit_u32(0);
        self.relocs.push(Reloc {
            symbol_id,
            patch_offset,
        });
        if self.record_asm { self.record(start, "lea", format_args!("{}, [rip + 0x0]", reg.name())); }
    }

    pub fn lea_reg_rip_rel32_sys(&mut self, reg: Reg, sys_id: u32) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 4 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0x8D);
        self.emit_u8(((r & 7) << 3) | 5);
        let patch_offset = self.code.len();
        self.emit_u32(0);
        self.sys_relocs.push(Reloc {
            symbol_id: sys_id,
            patch_offset,
        });
        if self.record_asm { self.record(start, "lea", format_args!("{}, [rip + 0x0]", reg.name())); }
    }

    pub fn call_reg(&mut self, reg: Reg) {
        let start = self.code.len();
        let r = reg as u8;
        if r >= 8 {
            self.emit_u8(0x41);
            self.emit_u8(0xFF);
            self.emit_u8(0xD0 + (r - 8));
        } else {
            self.emit_u8(0xFF);
            self.emit_u8(0xD0 + r);
        }
        if self.record_asm { self.record(start, "call", reg.name()); }
    }

    pub fn test_reg_reg(&mut self, r1: Reg, r2: Reg) {
        let start = self.code.len();
        let a = r1 as u8;
        let b = r2 as u8;
        let rex = 0x48 | (if b >= 8 { 4 } else { 0 }) | (if a >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x85);
        self.emit_u8(0xC0 | ((b & 7) << 3) | (a & 7));
        if self.record_asm { self.record(start, "test", format_args!("{}, {}", r1.name(), r2.name())); }
    }

    pub fn cmp_reg_imm32(&mut self, reg: Reg, imm: i32) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 1 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0x81);
        self.emit_u8(0xF8 | (r & 7));
        self.emit_u32(imm as u32);
        if self.record_asm { self.record(start, "cmp", format_args!("{}, {}", reg.name(), imm)); }
    }

    pub fn add_reg_imm32(&mut self, reg: Reg, imm: i32) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 1 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0x81);
        self.emit_u8(0xC0 | (r & 7));
        self.emit_u32(imm as u32);
        if self.record_asm { self.record(start, "add", format_args!("{}, {}", reg.name(), imm)); }
    }

    pub fn sub_reg_imm32(&mut self, reg: Reg, imm: i32) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 1 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0x81);
        self.emit_u8(0xE8 | (r & 7));
        self.emit_u32(imm as u32);
        if self.record_asm { self.record(start, "sub", format_args!("{}, {}", reg.name(), imm)); }
    }

    pub fn setcc_al(&mut self, cond: Cond) {
        let start = self.code.len();
        self.emit_u8(0x0F);
        let op = match cond {
            Cond::Eq => 0x94,
            Cond::NotEq => 0x95,
            Cond::Lt => 0x9C,
            Cond::LtEq => 0x9E,
            Cond::Gt => 0x9F,
            Cond::GtEq => 0x9D,
            Cond::Below => 0x92,
            Cond::BelowEq => 0x96,
            Cond::Above => 0x97,
            Cond::AboveEq => 0x93,
        };
        self.emit_u8(op);
        self.emit_u8(0xC0);
        if self.record_asm { self.record(start, cond.setcc_name(), "al"); }
    }

    pub fn movzx_rax_al(&mut self) {
        let start = self.code.len();
        self.emit_u8(0x48);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_u8(0xC0);
        if self.record_asm { self.record(start, "movzx", "rax, al"); }
    }

    pub fn cqo(&mut self) {
        let start = self.code.len();
        self.emit_u8(0x48);
        self.emit_u8(0x99);
        if self.record_asm { self.record(start, "cqo", ""); }
    }

    pub fn idiv_reg(&mut self, reg: Reg) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 1 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0xF7);
        self.emit_u8(0xF8 | (r & 7));
        if self.record_asm { self.record(start, "idiv", reg.name()); }
    }

    pub fn neg_reg(&mut self, reg: Reg) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 1 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0xF7);
        self.emit_u8(0xD8 | (r & 7));
        if self.record_asm { self.record(start, "neg", reg.name()); }
    }

    pub fn not_reg(&mut self, reg: Reg) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 1 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0xF7);
        self.emit_u8(0xD0 | (r & 7));
        if self.record_asm { self.record(start, "not", reg.name()); }
    }

    pub fn lea_reg_mem(&mut self, dst: Reg, base: Reg, offset: i32) {
        let start = self.code.len();
        let d = dst as u8;
        let b = base as u8;
        let rex = 0x48 | (if d >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x8D);
        self.emit_modrm_disp(d & 7, b & 7, offset);
        if self.record_asm { self.record(start, "lea", format_args!("{}, [{}{:+}]", dst.name(), base.name(), offset)); }
    }

    pub fn lock_add_mem_reg(&mut self, base: Reg, offset: i32, src: Reg) {
        let start = self.code.len();
        let b = base as u8;
        let s = src as u8;
        self.emit_u8(0xF0);
        self.emit_u8(0x48 | (if s >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 }));
        self.emit_u8(0x01);
        self.emit_modrm_disp(s & 7, b & 7, offset);
        if self.record_asm { self.record(start, "lock add", format_args!("[{}{:+}], {}", base.name(), offset, src.name())); }
    }

    pub fn lock_xadd_mem_reg(&mut self, base: Reg, offset: i32, reg: Reg) {
        let start = self.code.len();
        let b = base as u8;
        let r = reg as u8;
        self.emit_u8(0xF0);
        self.emit_u8(0x48 | (if r >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 }));
        self.emit_u8(0x0F);
        self.emit_u8(0xC1);
        self.emit_modrm_disp(r & 7, b & 7, offset);
        if self.record_asm { self.record(start, "lock xadd", format_args!("[{}{:+}], {}", base.name(), offset, reg.name())); }
    }

    pub fn lock_cmpxchg_mem_reg(&mut self, base: Reg, offset: i32, src: Reg) {
        let start = self.code.len();
        let b = base as u8;
        let s = src as u8;
        self.emit_u8(0xF0);
        self.emit_u8(0x48 | (if s >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 }));
        self.emit_u8(0x0F);
        self.emit_u8(0xB1);
        self.emit_modrm_disp(s & 7, b & 7, offset);
        if self.record_asm { self.record(start, "lock cmpxchg", format_args!("[{}{:+}], {}", base.name(), offset, src.name())); }
    }

    pub fn rep_movsq(&mut self) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        self.emit_u8(0x48);
        self.emit_u8(0xA5);
        if self.record_asm { self.record(start, "rep movsq", ""); }
    }

    pub fn and_reg_imm8(&mut self, reg: Reg, imm: i8) {
        let start = self.code.len();
        let r = reg as u8;
        self.emit_u8(0x48 | if r >= 8 { 1 } else { 0 });
        self.emit_u8(0x83);
        self.emit_u8(0xE0 | (r & 7));
        self.emit_u8(imm as u8);
        if self.record_asm { self.record(start, "and", format_args!("{}, {}", reg.name(), imm)); }
    }

    pub fn add_reg_imm8(&mut self, reg: Reg, imm: i8) {
        let start = self.code.len();
        let r = reg as u8;
        self.emit_u8(0x48 | if r >= 8 { 1 } else { 0 });
        self.emit_u8(0x83);
        self.emit_u8(0xC0 | (r & 7));
        self.emit_u8(imm as u8);
        if self.record_asm { self.record(start, "add", format_args!("{}, {}", reg.name(), imm)); }
    }

    pub fn shr_reg_imm8(&mut self, reg: Reg, imm: u8) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 1 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0xC1);
        self.emit_u8(0xE8 | (r & 7));
        self.emit_u8(imm);
        if self.record_asm { self.record(start, "shr", format_args!("{}, {}", reg.name(), imm)); }
    }

    pub fn shl_reg_imm8(&mut self, reg: Reg, imm: u8) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 1 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0xC1);
        self.emit_u8(0xE0 | (r & 7));
        self.emit_u8(imm);
        if self.record_asm { self.record(start, "shl", format_args!("{}, {}", reg.name(), imm)); }
    }

    pub fn and_reg_imm32(&mut self, reg: Reg, imm: u32) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | if r >= 8 { 1 } else { 0 };
        self.emit_u8(rex);
        self.emit_u8(0x81);
        self.emit_u8(0xE0 | (r & 7));
        self.emit_u32(imm);
        if self.record_asm { self.record(start, "and", format_args!("{}, {}", reg.name(), imm)); }
    }

    pub fn vcmpps_ymm(&mut self, dst: u8, src1: u8, src2: u8, imm: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x04);
        self.emit_u8(0xC2);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        self.emit_u8(imm);
        if self.record_asm { self.record(start, "vcmpps", format_args!("ymm{}, ymm{}, ymm{}", dst, src1, src2)); }
    }

    pub fn vxorps_ymm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x04);
        self.emit_u8(0x57);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vxorps", format_args!("ymm{}, ymm{}, ymm{}", dst, src1, src2)); }
    }

    pub fn vmovups_ymm_mem(&mut self, ymm: u8, base: Reg, offset: i32) {
        let start = self.code.len();
        let b = base as u8;
        let r_bit = if ymm >= 8 { 0 } else { 0x80 };
        let b_bit = if b >= 8 { 0 } else { 0x20 };
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(0x7C);
        self.emit_u8(0x10);
        self.emit_modrm_disp(ymm & 7, b & 7, offset);
        if self.record_asm { self.record(start, "vmovups", format_args!("ymm{}, [{}{:+}]", ymm, base.name(), offset)); }
    }

    pub fn vmovups_mem_ymm(&mut self, base: Reg, offset: i32, ymm: u8) {
        let start = self.code.len();
        let b = base as u8;
        let r_bit = if ymm >= 8 { 0 } else { 0x80 };
        let b_bit = if b >= 8 { 0 } else { 0x20 };
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(0x7C);
        self.emit_u8(0x11);
        self.emit_modrm_disp(ymm & 7, b & 7, offset);
        if self.record_asm { self.record(start, "vmovups", format_args!("[{}{:+}], ymm{}", base.name(), offset, ymm)); }
    }

    pub fn vaddps_ymm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x04);
        self.emit_u8(0x58);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vaddps", format_args!("ymm{}, ymm{}, ymm{}", dst, src1, src2)); }
    }

    pub fn vmulps_ymm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x04);
        self.emit_u8(0x59);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vmulps", format_args!("ymm{}, ymm{}, ymm{}", dst, src1, src2)); }
    }

    pub fn vsubps_ymm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x04);
        self.emit_u8(0x5C);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vsubps", format_args!("ymm{}, ymm{}, ymm{}", dst, src1, src2)); }
    }

    pub fn vdivps_ymm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x04);
        self.emit_u8(0x5E);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vdivps", format_args!("ymm{}, ymm{}, ymm{}", dst, src1, src2)); }
    }

    pub fn vmovups_ymm_sib(&mut self, ymm: u8, base: Reg, index: Reg, scale_pow: u8, disp: i32) {
        let start = self.code.len();
        let b = base as u8;
        let idx = index as u8;
        let r_bit = if ymm >= 8 { 0 } else { 0x80 };
        let x_bit = if idx >= 8 { 0 } else { 0x40 };
        let b_bit = if b >= 8 { 0 } else { 0x20 };
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | x_bit | b_bit | 0x01);
        self.emit_u8(0x7C);
        self.emit_u8(0x10);
        self.emit_u8(0x84 | ((ymm & 7) << 3));
        self.emit_u8(((scale_pow & 3) << 6) | ((idx & 7) << 3) | (b & 7));
        self.emit_u32(disp as u32);
        if self.record_asm { self.record(start, "vmovups", format_args!("ymm{}, [{} + {}*{}{:+}]", ymm, base.name(), index.name(), 1 << scale_pow, disp)); }
    }

    pub fn vmovups_sib_ymm(&mut self, base: Reg, index: Reg, scale_pow: u8, disp: i32, ymm: u8) {
        let start = self.code.len();
        let b = base as u8;
        let idx = index as u8;
        let r_bit = if ymm >= 8 { 0 } else { 0x80 };
        let x_bit = if idx >= 8 { 0 } else { 0x40 };
        let b_bit = if b >= 8 { 0 } else { 0x20 };
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | x_bit | b_bit | 0x01);
        self.emit_u8(0x7C);
        self.emit_u8(0x11);
        self.emit_u8(0x84 | ((ymm & 7) << 3));
        self.emit_u8(((scale_pow & 3) << 6) | ((idx & 7) << 3) | (b & 7));
        self.emit_u32(disp as u32);
        if self.record_asm { self.record(start, "vmovups", format_args!("[{} + {}*{}{:+}], ymm{}", base.name(), index.name(), 1 << scale_pow, disp, ymm)); }
    }

    pub fn vbroadcastss_ymm_mem(&mut self, ymm: u8, base: Reg, disp: i32) {
        let start = self.code.len();
        let b = base as u8;
        let r_bit = if ymm >= 8 { 0 } else { 0x80 };
        let b_bit = if b >= 8 { 0 } else { 0x20 };
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x02);
        self.emit_u8(0x7D);
        self.emit_u8(0x18);
        self.emit_modrm_disp(ymm & 7, b & 7, disp);
        if self.record_asm { self.record(start, "vbroadcastss", format_args!("ymm{}, [{}{:+}]", ymm, base.name(), disp)); }
    }

    pub fn vblendvps_ymm(&mut self, dst: u8, src1: u8, src2: u8, mask: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x03);
        self.emit_u8(vvvv | 0x04 | 0x01);
        self.emit_u8(0x4A);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        self.emit_u8((mask & 0x0F) << 4);
        if self.record_asm { self.record(start, "vblendvps", format_args!("ymm{}, ymm{}, ymm{}, mask:{}", dst, src1, src2, mask)); }
    }

    pub fn vpaddd_ymm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x04 | 0x01);
        self.emit_u8(0xFE);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vpaddd", format_args!("ymm{}, ymm{}, ymm{}", dst, src1, src2)); }
    }

    pub fn vpsubd_ymm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x04 | 0x01);
        self.emit_u8(0xFA);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vpsubd", format_args!("ymm{}, ymm{}, ymm{}", dst, src1, src2)); }
    }

    pub fn vpmulld_ymm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x02);
        self.emit_u8(vvvv | 0x04 | 0x01);
        self.emit_u8(0x40);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vpmulld", format_args!("ymm{}, ymm{}, ymm{}", dst, src1, src2)); }
    }

    pub fn vpbroadcastd_ymm_mem(&mut self, ymm: u8, base: Reg, disp: i32) {
        let start = self.code.len();
        let b = base as u8;
        let r_bit = if ymm >= 8 { 0 } else { 0x80 };
        let b_bit = if b >= 8 { 0 } else { 0x20 };
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x02);
        self.emit_u8(0x7D);
        self.emit_u8(0x58);
        self.emit_modrm_disp(ymm & 7, b & 7, disp);
        if self.record_asm { self.record(start, "vpbroadcastd", format_args!("ymm{}, [{}{:+}]", ymm, base.name(), disp)); }
    }

    pub fn vmovss_xmm_sib(&mut self, xmm: u8, base: Reg, index: Reg, scale_pow: u8, disp: i32) {
        let start = self.code.len();
        let b = base as u8;
        let idx = index as u8;
        let r_bit = if xmm >= 8 { 0 } else { 0x80 };
        let x_bit = if idx >= 8 { 0 } else { 0x40 };
        let b_bit = if b >= 8 { 0 } else { 0x20 };
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | x_bit | b_bit | 0x01);
        self.emit_u8(0x7A);
        self.emit_u8(0x10);
        self.emit_u8(0x84 | ((xmm & 7) << 3));
        self.emit_u8(((scale_pow & 3) << 6) | ((idx & 7) << 3) | (b & 7));
        self.emit_u32(disp as u32);
        if self.record_asm { self.record(start, "vmovss", format_args!("xmm{}, [{} + {}*{}{:+}]", xmm, base.name(), index.name(), 1 << scale_pow, disp)); }
    }

    pub fn vmovss_sib_xmm(&mut self, base: Reg, index: Reg, scale_pow: u8, disp: i32, xmm: u8) {
        let start = self.code.len();
        let b = base as u8;
        let idx = index as u8;
        let r_bit = if xmm >= 8 { 0 } else { 0x80 };
        let x_bit = if idx >= 8 { 0 } else { 0x40 };
        let b_bit = if b >= 8 { 0 } else { 0x20 };
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | x_bit | b_bit | 0x01);
        self.emit_u8(0x7A);
        self.emit_u8(0x11);
        self.emit_u8(0x84 | ((xmm & 7) << 3));
        self.emit_u8(((scale_pow & 3) << 6) | ((idx & 7) << 3) | (b & 7));
        self.emit_u32(disp as u32);
        if self.record_asm { self.record(start, "vmovss", format_args!("[{} + {}*{}{:+}, xmm{}]", base.name(), index.name(), 1 << scale_pow, disp, xmm)); }
    }

    pub fn vaddss_xmm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x02);
        self.emit_u8(0x58);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vaddss", format_args!("xmm{}, xmm{}, xmm{}", dst, src1, src2)); }
    }

    pub fn vsubss_xmm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x02);
        self.emit_u8(0x5C);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vsubss", format_args!("xmm{}, xmm{}, xmm{}", dst, src1, src2)); }
    }

    pub fn vmulss_xmm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x02);
        self.emit_u8(0x59);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vmulss", format_args!("xmm{}, xmm{}, xmm{}", dst, src1, src2)); }
    }

    pub fn vdivss_xmm(&mut self, dst: u8, src1: u8, src2: u8) {
        let start = self.code.len();
        let r_bit = if dst >= 8 { 0 } else { 0x80 };
        let b_bit = if src2 >= 8 { 0 } else { 0x20 };
        let vvvv = (!src1 & 0x0F) << 3;
        self.emit_u8(0xC4);
        self.emit_u8(r_bit | 0x40 | b_bit | 0x01);
        self.emit_u8(vvvv | 0x02);
        self.emit_u8(0x5E);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if self.record_asm { self.record(start, "vdivss", format_args!("xmm{}, xmm{}, xmm{}", dst, src1, src2)); }
    }

    pub fn mov_reg_sib32(&mut self, dst: Reg, base: Reg, index: Reg, scale_pow: u8, disp: i32) {
        let start = self.code.len();
        let d = dst as u8;
        let b = base as u8;
        let idx = index as u8;
        let rex = (if d >= 8 { 4 } else { 0 }) | (if idx >= 8 { 2 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        if rex != 0 { self.emit_u8(0x40 | rex); }
        self.emit_u8(0x8B);
        self.emit_u8(0x84 | ((d & 7) << 3));
        self.emit_u8(((scale_pow & 3) << 6) | ((idx & 7) << 3) | (b & 7));
        self.emit_u32(disp as u32);
        if self.record_asm { self.record(start, "mov", format_args!("{}, [{} + {}*{}{:+}]", dst.name32(), base.name(), index.name(), 1 << scale_pow, disp)); }
    }

    pub fn mov_sib_reg32(&mut self, base: Reg, index: Reg, scale_pow: u8, disp: i32, src: Reg) {
        let start = self.code.len();
        let s = src as u8;
        let b = base as u8;
        let idx = index as u8;
        let rex = (if s >= 8 { 4 } else { 0 }) | (if idx >= 8 { 2 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        if rex != 0 { self.emit_u8(0x40 | rex); }
        self.emit_u8(0x89);
        self.emit_u8(0x84 | ((s & 7) << 3));
        self.emit_u8(((scale_pow & 3) << 6) | ((idx & 7) << 3) | (b & 7));
        self.emit_u32(disp as u32);
        if self.record_asm { self.record(start, "mov", format_args!("[{} + {}*{}{:+}, {}]", base.name(), index.name(), 1 << scale_pow, disp, src.name32())); }
    }

    pub fn xor_reg_reg(&mut self, dst: Reg, src: Reg) {
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (if s >= 8 { 4 } else { 0 }) | (if d >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x31);
        self.emit_u8(0xC0 | ((s & 7) << 3) | (d & 7));
        if self.record_asm { self.record(start, "xor", format_args!("{}, {}", dst.name(), src.name())); }
    }

    pub fn or_reg_reg(&mut self, dst: Reg, src: Reg) {
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (if s >= 8 { 4 } else { 0 }) | (if d >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x09);
        self.emit_u8(0xC0 | ((s & 7) << 3) | (d & 7));
        if self.record_asm { self.record(start, "or", format_args!("{}, {}", dst.name(), src.name())); }
    }

    pub fn and_reg_reg(&mut self, dst: Reg, src: Reg) {
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (if s >= 8 { 4 } else { 0 }) | (if d >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x21);
        self.emit_u8(0xC0 | ((s & 7) << 3) | (d & 7));
        if self.record_asm { self.record(start, "and", format_args!("{}, {}", dst.name(), src.name())); }
    }

    pub fn shl_reg_cl(&mut self, reg: Reg) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | (if r >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0xD3);
        self.emit_u8(0xE0 | (r & 7));
        if self.record_asm { self.record(start, "shl", format_args!("{}, cl", reg.name())); }
    }

    pub fn shr_reg_cl(&mut self, reg: Reg) {
        let start = self.code.len();
        let r = reg as u8;
        let rex = 0x48 | (if r >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0xD3);
        self.emit_u8(0xE8 | (r & 7));
        if self.record_asm { self.record(start, "shr", format_args!("{}, cl", reg.name())); }
    }

    // --- Scalar Floating-Point Instructions ---

    pub fn movd_xmm_reg(&mut self, xmm: u8, reg: Reg) {
        let start = self.code.len();
        self.emit_u8(0x66);
        let r = reg as u8;
        let rex = (if xmm >= 8 { 4 } else { 0 }) | (if r >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_u8(0xC0 | ((xmm & 7) << 3) | (r & 7));
        if self.record_asm { self.record(start, "movd", format_args!("xmm{}, {}", xmm, reg.name32())); }
    }

    pub fn movd_reg_xmm(&mut self, reg: Reg, xmm: u8) {
        let start = self.code.len();
        self.emit_u8(0x66);
        let r = reg as u8;
        let rex = (if xmm >= 8 { 4 } else { 0 }) | (if r >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_u8(0xC0 | ((xmm & 7) << 3) | (r & 7));
        if self.record_asm { self.record(start, "movd", format_args!("{}, xmm{}", reg.name32(), xmm)); }
    }

    pub fn movq_xmm_reg(&mut self, xmm: u8, reg: Reg) {
        let start = self.code.len();
        self.emit_u8(0x66);
        let r = reg as u8;
        let rex = 0x48 | (if xmm >= 8 { 4 } else { 0 }) | (if r >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_u8(0xC0 | ((xmm & 7) << 3) | (r & 7));
        if self.record_asm { self.record(start, "movq", format_args!("xmm{}, {}", xmm, reg.name())); }
    }

    pub fn movq_reg_xmm(&mut self, reg: Reg, xmm: u8) {
        let start = self.code.len();
        self.emit_u8(0x66);
        let r = reg as u8;
        let rex = 0x48 | (if xmm >= 8 { 4 } else { 0 }) | (if r >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_u8(0xC0 | ((xmm & 7) << 3) | (r & 7));
        if self.record_asm { self.record(start, "movq", format_args!("{}, xmm{}", reg.name(), xmm)); }
    }

    pub fn addss(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x58);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "addss", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn subss(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x5C);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "subss", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn mulss(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x59);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "mulss", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn divss(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x5E);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "divss", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn ucomiss(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x2E);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "ucomiss", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn addsd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x58);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "addsd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn subsd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x5C);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "subsd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn mulsd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x59);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "mulsd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn divsd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x5E);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "divsd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn ucomisd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0x66);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x2E);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "ucomisd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn cvtss2sd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x5A);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "cvtss2sd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn sqrtss(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x51);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "sqrtss", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn sqrtsd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x51);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "sqrtsd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn minss(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x5D);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "minss", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn minsd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x5D);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "minsd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn maxss(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x5F);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "maxss", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn maxsd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x5F);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "maxsd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn cvtsd2ss(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x5A);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "cvtsd2ss", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn cvtsi2ss(&mut self, dst_xmm: u8, src_reg: Reg) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let r = src_reg as u8;
        let rex = (if dst_xmm >= 8 { 4 } else { 0 }) | (if r >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_u8(0xC0 | ((dst_xmm & 7) << 3) | (r & 7));
        if self.record_asm { self.record(start, "cvtsi2ss", format_args!("xmm{}, {}", dst_xmm, src_reg.name32())); }
    }

    pub fn cvtsi2ss_64(&mut self, dst_xmm: u8, src_reg: Reg) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let r = src_reg as u8;
        let rex = 0x48 | (if dst_xmm >= 8 { 4 } else { 0 }) | (if r >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_u8(0xC0 | ((dst_xmm & 7) << 3) | (r & 7));
        if self.record_asm { self.record(start, "cvtsi2ss", format_args!("xmm{}, {}", dst_xmm, src_reg.name())); }
    }

    pub fn cvtsi2sd(&mut self, dst_xmm: u8, src_reg: Reg) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let r = src_reg as u8;
        let rex = (if dst_xmm >= 8 { 4 } else { 0 }) | (if r >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_u8(0xC0 | ((dst_xmm & 7) << 3) | (r & 7));
        if self.record_asm { self.record(start, "cvtsi2sd", format_args!("xmm{}, {}", dst_xmm, src_reg.name32())); }
    }

    pub fn cvtsi2sd_64(&mut self, dst_xmm: u8, src_reg: Reg) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let r = src_reg as u8;
        let rex = 0x48 | (if dst_xmm >= 8 { 4 } else { 0 }) | (if r >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_u8(0xC0 | ((dst_xmm & 7) << 3) | (r & 7));
        if self.record_asm { self.record(start, "cvtsi2sd", format_args!("xmm{}, {}", dst_xmm, src_reg.name())); }
    }

    pub fn cvttss2si(&mut self, dst_reg: Reg, src_xmm: u8) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let r = dst_reg as u8;
        let rex = (if r >= 8 { 4 } else { 0 }) | (if src_xmm >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_u8(0xC0 | ((r & 7) << 3) | (src_xmm & 7));
        if self.record_asm { self.record(start, "cvttss2si", format_args!("{}, xmm{}", dst_reg.name32(), src_xmm)); }
    }

    pub fn cvttss2si_64(&mut self, dst_reg: Reg, src_xmm: u8) {
        let start = self.code.len();
        self.emit_u8(0xF3);
        let r = dst_reg as u8;
        let rex = 0x48 | (if r >= 8 { 4 } else { 0 }) | (if src_xmm >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_u8(0xC0 | ((r & 7) << 3) | (src_xmm & 7));
        if self.record_asm { self.record(start, "cvttss2si", format_args!("{}, xmm{}", dst_reg.name(), src_xmm)); }
    }

    pub fn cvttsd2si(&mut self, dst_reg: Reg, src_xmm: u8) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let r = dst_reg as u8;
        let rex = (if r >= 8 { 4 } else { 0 }) | (if src_xmm >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_u8(0xC0 | ((r & 7) << 3) | (src_xmm & 7));
        if self.record_asm { self.record(start, "cvttsd2si", format_args!("{}, xmm{}", dst_reg.name32(), src_xmm)); }
    }

    pub fn cvttsd2si_64(&mut self, dst_reg: Reg, src_xmm: u8) {
        let start = self.code.len();
        self.emit_u8(0xF2);
        let r = dst_reg as u8;
        let rex = 0x48 | (if r >= 8 { 4 } else { 0 }) | (if src_xmm >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_u8(0xC0 | ((r & 7) << 3) | (src_xmm & 7));
        if self.record_asm { self.record(start, "cvttsd2si", format_args!("{}, xmm{}", dst_reg.name(), src_xmm)); }
    }

    pub fn movsxd(&mut self, dst: Reg, src: Reg) {
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (if d >= 8 { 4 } else { 0 }) | (if s >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x63);
        self.emit_u8(0xC0 | ((d & 7) << 3) | (s & 7));
        if self.record_asm { self.record(start, "movsxd", format_args!("{}, {}", dst.name(), src.name32())); }
    }

    pub fn movsx_8(&mut self, dst: Reg, src: Reg) {
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (if d >= 8 { 4 } else { 0 }) | (if s >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_u8(0xC0 | ((d & 7) << 3) | (s & 7));
        if self.record_asm { self.record(start, "movsx", format_args!("{}, {}", dst.name(), src.name8())); }
    }

    pub fn movsx_16(&mut self, dst: Reg, src: Reg) {
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (if d >= 8 { 4 } else { 0 }) | (if s >= 8 { 1 } else { 0 });
        self.emit_u8(rex);
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_u8(0xC0 | ((d & 7) << 3) | (s & 7));
        if self.record_asm { self.record(start, "movsx", format_args!("{}, {}", dst.name(), src.name16())); }
    }

    pub fn mov_reg32_reg32(&mut self, dst: Reg, src: Reg) {
        let start = self.code.len();
        let d = dst as u8;
        let s = src as u8;
        let rex = (if s >= 8 { 4 } else { 0 }) | (if d >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x89);
        self.emit_u8(0xC0 | ((s & 7) << 3) | (d & 7));
        if self.record_asm { self.record(start, "mov", format_args!("{}, {}", dst.name32(), src.name32())); }
    }

    pub fn xorps(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x57);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "xorps", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn xorpd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0x66);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x57);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "xorpd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn movups_xmm_mem(&mut self, xmm: u8, base: Reg, offset: i32) {
        let start = self.code.len();
        let b = base as u8;
        let rex = (if xmm >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_modrm_disp(xmm & 7, b & 7, offset);
        if self.record_asm { self.record(start, "movups", format_args!("xmm{}, [{}{:+}]", xmm, base.name(), offset)); }
    }

    pub fn movups_mem_xmm(&mut self, base: Reg, offset: i32, xmm: u8) {
        let start = self.code.len();
        let b = base as u8;
        let rex = (if xmm >= 8 { 4 } else { 0 }) | (if b >= 8 { 1 } else { 0 });
        if rex != 0 {
            self.emit_u8(0x40 | rex);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_modrm_disp(xmm & 7, b & 7, offset);
        if self.record_asm { self.record(start, "movups", format_args!("[{}{:+}], xmm{}", base.name(), offset, xmm)); }
    }

    pub fn addps(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 { self.emit_u8(0x40 | rex); }
        self.emit_u8(0x0F);
        self.emit_u8(0x58);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "addps", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn subps(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 { self.emit_u8(0x40 | rex); }
        self.emit_u8(0x0F);
        self.emit_u8(0x5C);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "subps", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn mulps(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 { self.emit_u8(0x40 | rex); }
        self.emit_u8(0x0F);
        self.emit_u8(0x59);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "mulps", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn divps(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 { self.emit_u8(0x40 | rex); }
        self.emit_u8(0x0F);
        self.emit_u8(0x5E);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "divps", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn shufps(&mut self, dst: u8, src: u8, imm: u8) {
        let start = self.code.len();
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 { self.emit_u8(0x40 | rex); }
        self.emit_u8(0x0F);
        self.emit_u8(0xC6);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emit_u8(imm);
        if self.record_asm { self.record(start, "shufps", format_args!("xmm{}, xmm{}, {}", dst, src, imm)); }
    }

    pub fn paddd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0x66);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 { self.emit_u8(0x40 | rex); }
        self.emit_u8(0x0F);
        self.emit_u8(0xFE);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "paddd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn psubd(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0x66);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 { self.emit_u8(0x40 | rex); }
        self.emit_u8(0x0F);
        self.emit_u8(0xFA);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "psubd", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn pmulld(&mut self, dst: u8, src: u8) {
        let start = self.code.len();
        self.emit_u8(0x66);
        let rex = (if dst >= 8 { 4 } else { 0 }) | (if src >= 8 { 1 } else { 0 });
        if rex != 0 { self.emit_u8(0x40 | rex); }
        self.emit_u8(0x0F);
        self.emit_u8(0x38);
        self.emit_u8(0x40);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        if self.record_asm { self.record(start, "pmulld", format_args!("xmm{}, xmm{}", dst, src)); }
    }

    pub fn setcc_al_float_lt(&mut self) {
        let start = self.code.len();
        self.emit_u8(0x0F);
        self.emit_u8(0x92); // setb (CF=1)
        self.emit_u8(0xC0);
        if self.record_asm { self.record(start, "setb", "al"); }
    }

    pub fn setcc_al_float_le(&mut self) {
        let start = self.code.len();
        self.emit_u8(0x0F);
        self.emit_u8(0x96); // setbe (CF=1 or ZF=1)
        self.emit_u8(0xC0);
        if self.record_asm { self.record(start, "setbe", "al"); }
    }

    pub fn setcc_al_float_gt(&mut self) {
        let start = self.code.len();
        self.emit_u8(0x0F);
        self.emit_u8(0x97); // seta (CF=0 and ZF=0)
        self.emit_u8(0xC0);
        if self.record_asm { self.record(start, "seta", "al"); }
    }

    pub fn setcc_al_float_ge(&mut self) {
        let start = self.code.len();
        self.emit_u8(0x0F);
        self.emit_u8(0x93); // setae (CF=0)
        self.emit_u8(0xC0);
        if self.record_asm { self.record(start, "setae", "al"); }
    }

    fn emit_modrm_disp(&mut self, reg: u8, base: u8, offset: i32) {
        if offset >= -128 && offset <= 127 {
            self.emit_u8(0x40 | (reg << 3) | base);
            if base == 4 {
                self.emit_u8(0x24);
            }
            self.emit_u8(offset as u8);
        } else {
            self.emit_u8(0x80 | (reg << 3) | base);
            if base == 4 {
                self.emit_u8(0x24);
            }
            self.emit_u32(offset as u32);
        }
    }

    pub fn lea_reg_rip_rel32_named(&mut self, reg: Reg, symbol_id: u32, sym_name: &str) {
        self.lea_reg_rip_rel32(reg, symbol_id);
        self.update_last_entry_comment(format_args!("target: {}", sym_name));
    }

    pub fn lea_reg_rip_rel32_sys_named(&mut self, reg: Reg, sys_id: u32, sym_name: &str) {
        self.lea_reg_rip_rel32_sys(reg, sys_id);
        self.update_last_entry_comment(format_args!("target: {}", sym_name));
    }
    pub fn backpatch(&mut self, symbol_offsets: &[Option<usize>]) {
        for r in &self.relocs {
            if let Some(target_offset) = symbol_offsets.get(r.symbol_id as usize).copied().flatten() {
                let next_ip = r.patch_offset + 4;
                let rel32 = (target_offset as i64 - next_ip as i64) as i32;
                let bytes = rel32.to_le_bytes();
                self.code[r.patch_offset..r.patch_offset + 4].copy_from_slice(&bytes);
            }
        }
    }

    pub fn backpatch_sys(&mut self, sys_offsets: &[Option<usize>]) {
        for r in &self.sys_relocs {
            if let Some(target_offset) = sys_offsets.get(r.symbol_id as usize).copied().flatten() {
                let next_ip = r.patch_offset + 4;
                let rel32 = (target_offset as i64 - next_ip as i64) as i32;
                let bytes = rel32.to_le_bytes();
                self.code[r.patch_offset..r.patch_offset + 4].copy_from_slice(&bytes);
            }
        }
    }
}

pub struct RegAlloc {
    var_locations: Vec<VarLoc>,
    next_stack_offset: i32,
    free_mask: u16,
    highest_reg_used: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarLoc {
    Register(Reg),
    Stack(i32),
}

pub const GP_REGISTER_POOL: [Reg; 6] = [
    Reg::Rbx,
    Reg::R12,
    Reg::R13,
    Reg::R14,
    Reg::R15,
    Reg::Rsi,
];

impl RegAlloc {
    pub fn new() -> Self {
        Self {
            var_locations: Vec::with_capacity(32),
            next_stack_offset: 0,
            free_mask: (1 << GP_REGISTER_POOL.len()) - 1,
            highest_reg_used: 0,
        }
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.var_locations.clear();
        self.next_stack_offset = 0;
        self.free_mask = (1 << GP_REGISTER_POOL.len()) - 1;
        self.highest_reg_used = 0;
    }

    #[inline(always)]
    pub fn reset_with_callee_saved(&mut self, callee_count: usize) {
        self.var_locations.clear();
        self.next_stack_offset = (callee_count * 8) as i32;
        self.free_mask = (1 << GP_REGISTER_POOL.len()) - 1;
        self.highest_reg_used = 0;
    }

    pub fn alloc_var(&mut self) -> VarLoc {
        let trailing = self.free_mask.trailing_zeros() as usize;
        let loc = if trailing < GP_REGISTER_POOL.len() {
            self.free_mask &= !(1 << trailing);
            if trailing + 1 > self.highest_reg_used {
                self.highest_reg_used = trailing + 1;
            }
            VarLoc::Register(GP_REGISTER_POOL[trailing])
        } else {
            self.next_stack_offset += 8;
            VarLoc::Stack(self.next_stack_offset)
        };
        self.var_locations.push(loc);
        loc
    }

    #[inline(always)]
    pub fn free_var(&mut self, loc: VarLoc) {
        if let VarLoc::Register(reg) = loc {
            if let Some(pos) = GP_REGISTER_POOL.iter().position(|&r| r == reg) {
                self.free_mask |= 1 << pos;
            }
        }
    }

    #[inline(always)]
    pub fn highest_callee_saved_used(&self) -> usize {
        self.highest_reg_used
    }

    pub fn alloc_stack_bytes(&mut self, bytes: u32) -> i32 {
        let aligned = ((bytes + 7) & !7) as i32;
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
    fn test_x86_64_scalar_float_encodings() {
        let mut asm = Assembler::new();
        asm.movd_xmm_reg(0, Reg::Rax);
        asm.movd_reg_xmm(Reg::Rax, 0);
        asm.movq_xmm_reg(0, Reg::Rax);
        asm.movq_reg_xmm(Reg::Rax, 0);
        asm.addss(0, 1);
        asm.subss(0, 1);
        asm.mulss(0, 1);
        asm.divss(0, 1);
        asm.ucomiss(0, 1);
        asm.addsd(0, 1);
        asm.subsd(0, 1);
        asm.mulsd(0, 1);
        asm.divsd(0, 1);
        asm.ucomisd(0, 1);

        assert_eq!(&asm.code[0..4], &[0x66, 0x0F, 0x6E, 0xC0]); // movd %eax, %xmm0
        assert_eq!(&asm.code[4..8], &[0x66, 0x0F, 0x7E, 0xC0]); // movd %xmm0, %eax
        assert_eq!(&asm.code[8..13], &[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq %rax, %xmm0
        assert_eq!(&asm.code[13..18], &[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq %xmm0, %rax
        assert_eq!(&asm.code[18..22], &[0xF3, 0x0F, 0x58, 0xC1]); // addss %xmm1, %xmm0
        assert_eq!(&asm.code[22..26], &[0xF3, 0x0F, 0x5C, 0xC1]); // subss %xmm1, %xmm0
        assert_eq!(&asm.code[26..30], &[0xF3, 0x0F, 0x59, 0xC1]); // mulss %xmm1, %xmm0
        assert_eq!(&asm.code[30..34], &[0xF3, 0x0F, 0x5E, 0xC1]); // divss %xmm1, %xmm0
        assert_eq!(&asm.code[34..37], &[0x0F, 0x2E, 0xC1]); // ucomiss %xmm1, %xmm0
        assert_eq!(&asm.code[37..41], &[0xF2, 0x0F, 0x58, 0xC1]); // addsd %xmm1, %xmm0
        assert_eq!(&asm.code[41..45], &[0xF2, 0x0F, 0x5C, 0xC1]); // subsd %xmm1, %xmm0
        assert_eq!(&asm.code[45..49], &[0xF2, 0x0F, 0x59, 0xC1]); // mulsd %xmm1, %xmm0
        assert_eq!(&asm.code[49..53], &[0xF2, 0x0F, 0x5E, 0xC1]); // divsd %xmm1, %xmm0
        assert_eq!(&asm.code[53..57], &[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd %xmm1, %xmm0

        let mut asm2 = Assembler::new();
        asm2.sqrtss(0, 1);
        asm2.sqrtsd(0, 1);
        asm2.minss(0, 1);
        asm2.minsd(0, 1);
        asm2.maxss(0, 1);
        asm2.maxsd(0, 1);
        asm2.cmov_reg_reg(Cond::Gt, Reg::Rax, Reg::Rcx);
        assert_eq!(&asm2.code[0..4], &[0xF3, 0x0F, 0x51, 0xC1]); // sqrtss %xmm1, %xmm0
        assert_eq!(&asm2.code[4..8], &[0xF2, 0x0F, 0x51, 0xC1]); // sqrtsd %xmm1, %xmm0
        assert_eq!(&asm2.code[8..12], &[0xF3, 0x0F, 0x5D, 0xC1]); // minss %xmm1, %xmm0
        assert_eq!(&asm2.code[12..16], &[0xF2, 0x0F, 0x5D, 0xC1]); // minsd %xmm1, %xmm0
        assert_eq!(&asm2.code[16..20], &[0xF3, 0x0F, 0x5F, 0xC1]); // maxss %xmm1, %xmm0
        assert_eq!(&asm2.code[20..24], &[0xF2, 0x0F, 0x5F, 0xC1]); // maxsd %xmm1, %xmm0
        assert_eq!(&asm2.code[24..28], &[0x48, 0x0F, 0x4F, 0xC1]); // cmovg %rcx, %rax
    }

    #[test]
    fn test_x86_64_conversion_encodings() {
        let mut asm = Assembler::new();
        asm.cvtsi2ss(0, Reg::Rax);
        asm.cvtsi2ss_64(0, Reg::Rax);
        asm.cvtsi2sd(0, Reg::Rax);
        asm.cvtsi2sd_64(0, Reg::Rax);
        asm.cvttss2si(Reg::Rax, 0);
        asm.cvttss2si_64(Reg::Rax, 0);
        asm.cvttsd2si(Reg::Rax, 0);
        asm.cvttsd2si_64(Reg::Rax, 0);
        asm.movsxd(Reg::Rax, Reg::Rcx);
        asm.movsx_8(Reg::Rax, Reg::Rcx);
        asm.movsx_16(Reg::Rax, Reg::Rcx);
        asm.mov_reg32_reg32(Reg::Rax, Reg::Rcx);

        assert_eq!(&asm.code[0..4], &[0xF3, 0x0F, 0x2A, 0xC0]); // cvtsi2ss %eax, %xmm0
        assert_eq!(&asm.code[4..9], &[0xF3, 0x48, 0x0F, 0x2A, 0xC0]); // cvtsi2ss %rax, %xmm0
        assert_eq!(&asm.code[9..13], &[0xF2, 0x0F, 0x2A, 0xC0]); // cvtsi2sd %eax, %xmm0
        assert_eq!(&asm.code[13..18], &[0xF2, 0x48, 0x0F, 0x2A, 0xC0]); // cvtsi2sd %rax, %xmm0
        assert_eq!(&asm.code[18..22], &[0xF3, 0x0F, 0x2C, 0xC0]); // cvttss2si %xmm0, %eax
        assert_eq!(&asm.code[22..27], &[0xF3, 0x48, 0x0F, 0x2C, 0xC0]); // cvttss2si %xmm0, %rax
        assert_eq!(&asm.code[27..31], &[0xF2, 0x0F, 0x2C, 0xC0]); // cvttsd2si %xmm0, %eax
        assert_eq!(&asm.code[31..36], &[0xF2, 0x48, 0x0F, 0x2C, 0xC0]); // cvttsd2si %xmm0, %rax
        assert_eq!(&asm.code[36..39], &[0x48, 0x63, 0xC1]); // movsxd %ecx, %rax
        assert_eq!(&asm.code[39..43], &[0x48, 0x0F, 0xBE, 0xC1]); // movsbq %cl, %rax
        assert_eq!(&asm.code[43..47], &[0x48, 0x0F, 0xBF, 0xC1]); // movswq %cx, %rax
        assert_eq!(&asm.code[47..49], &[0x89, 0xC8]); // mov %ecx, %eax
    }

    #[test]
    fn test_x86_64_timer_encodings() {
        let mut asm = Assembler::new();
        asm.lfence();
        asm.rdtsc();
        asm.rdtscp();

        assert_eq!(&asm.code[0..3], &[0x0F, 0xAE, 0xE8]); // lfence
        assert_eq!(&asm.code[3..5], &[0x0F, 0x31]);       // rdtsc
        assert_eq!(&asm.code[5..8], &[0x0F, 0x01, 0xF9]); // rdtscp
    }

    #[test]
    fn test_x86_label_patching() {
        let mut asm = Assembler::new();
        let target = asm.new_label();
        asm.emit_jcc_to(Cond::Eq, BranchTarget::Jump(target));
        asm.emit_jmp_to(BranchTarget::Jump(target));
        asm.mov_reg_imm64(Reg::Rax, 42);
        asm.bind_label(target);
        asm.ret();

        // Target is at offset of ret
        let ret_offset = asm.code.len() - 1;
        // Verify jcc rel32 points to ret_offset
        let jcc_rel = i32::from_le_bytes(asm.code[2..6].try_into().unwrap());
        assert_eq!(2 + 4 + jcc_rel as usize, ret_offset);
        // Verify jmp rel32 points to ret_offset
        let jmp_rel = i32::from_le_bytes(asm.code[7..11].try_into().unwrap());
        assert_eq!(6 + 5 + jmp_rel as usize, ret_offset);
    }
}
