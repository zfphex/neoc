use crate::aarch64::{AReg, Arm64Assembler, ArmCond};
use crate::x86_64::{Assembler, Cond, Reg};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VReg {
    Virt(u16),
    Phys(AReg),
    PhysX86(Reg),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicroCond {
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
}

impl MicroCond {
    #[inline(always)]
    pub fn invert(self) -> Self {
        match self {
            MicroCond::Eq => MicroCond::NotEq,
            MicroCond::NotEq => MicroCond::Eq,
            MicroCond::Lt => MicroCond::GtEq,
            MicroCond::LtEq => MicroCond::Gt,
            MicroCond::Gt => MicroCond::LtEq,
            MicroCond::GtEq => MicroCond::Lt,
        }
    }

    #[inline(always)]
    pub fn to_arm64(self) -> ArmCond {
        match self {
            MicroCond::Eq => ArmCond::Eq,
            MicroCond::NotEq => ArmCond::Ne,
            MicroCond::Lt => ArmCond::Lt,
            MicroCond::LtEq => ArmCond::Le,
            MicroCond::Gt => ArmCond::Gt,
            MicroCond::GtEq => ArmCond::Ge,
        }
    }

    #[inline(always)]
    pub fn to_x86_64(self) -> Cond {
        match self {
            MicroCond::Eq => Cond::Eq,
            MicroCond::NotEq => Cond::NotEq,
            MicroCond::Lt => Cond::Lt,
            MicroCond::LtEq => Cond::LtEq,
            MicroCond::Gt => Cond::Gt,
            MicroCond::GtEq => Cond::GtEq,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MicroCallPayload {
    pub func_id: u32,
    pub args: [VReg; 6],
    pub num_args: u8,
    pub dst: Option<VReg>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MicroOpKind {
    Nop,

    // Moves and Constants
    MovImm(VReg, i64),
    Mov(VReg, VReg), // dst, src

    // Binary Arithmetic / Logic
    Add(VReg, VReg, VReg), // dst, lhs, rhs
    Sub(VReg, VReg, VReg),
    Mul(VReg, VReg, VReg),
    SDiv(VReg, VReg, VReg),
    BitAnd(VReg, VReg, VReg),
    BitOr(VReg, VReg, VReg),
    BitXor(VReg, VReg, VReg),
    Lsl(VReg, VReg, VReg),
    Lsr(VReg, VReg, VReg),

    // Immediate operations
    AddImm(VReg, VReg, i64),
    SubImm(VReg, VReg, i64),
    BitAndImm(VReg, VReg, u64),
    LsrImm(VReg, VReg, u32),

    // Comparisons and Branches
    Cmp(VReg, VReg),
    CmpImm(VReg, i64),
    Jcc(MicroCond, u32), // cond, label_id
    Jmp(u32),            // label_id
    Label(u32),

    // Calls and Returns
    Call(Box<MicroCallPayload>),
    Ret(Option<VReg>),
}

#[derive(Clone, Debug)]
pub struct MicroFunction {
    pub ops: Vec<MicroOpKind>,
    pub num_vregs: usize,
    pub is_temp_vreg: Vec<bool>,
    pub is_leaf: bool,
    pub next_label: u32,
}

impl MicroFunction {
    pub fn new(is_leaf: bool) -> Self {
        Self {
            ops: Vec::with_capacity(128),
            num_vregs: 0,
            is_temp_vreg: Vec::with_capacity(128),
            is_leaf,
            next_label: 1,
        }
    }

    #[inline(always)]
    pub fn alloc_vreg(&mut self, is_temp: bool) -> VReg {
        let id = self.num_vregs as u16;
        self.num_vregs += 1;
        self.is_temp_vreg.push(is_temp);
        VReg::Virt(id)
    }

    #[inline(always)]
    pub fn alloc_label(&mut self) -> u32 {
        let l = self.next_label;
        self.next_label += 1;
        l
    }

    #[inline(always)]
    pub fn emit(&mut self, op: MicroOpKind) {
        self.ops.push(op);
    }
}

/// Reverse-Sweep Register Allocator for Micro-IR
/// Uses a backward scan to determine variable lifetimes and allocate registers.
pub struct MicroReverseRegAlloc {
    /// Maps VReg id -> Assigned physical register or stack slot
    pub virt_to_phys: Vec<Option<AReg>>,
    pub virt_to_phys_x86: Vec<Option<Reg>>,
    pub virt_to_stack: Vec<Option<i32>>,
    pub max_callee_pairs: u8,
    pub max_callee_regs: u8,
    pub total_stack_bytes: u32,
}

impl MicroReverseRegAlloc {
    pub fn new(num_vregs: usize) -> Self {
        Self {
            virt_to_phys: vec![None; num_vregs],
            virt_to_phys_x86: vec![None; num_vregs],
            virt_to_stack: vec![None; num_vregs],
            max_callee_pairs: 0,
            max_callee_regs: 0,
            total_stack_bytes: 96,
        }
    }

    #[inline(always)]
    pub fn has_spills(&self) -> bool {
        self.virt_to_stack.iter().any(|s| s.is_some())
    }

    /// Perform a reverse sweep over the micro ops to allocate ARM64 registers.
    pub fn run(&mut self, mfunc: &MicroFunction) {
        // Callee-saved pool: X19..X28 (up to 10 registers / 5 pairs)
        let gp_pool: &[AReg] = &[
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

        let mut free_mask: u16 = (1 << gp_pool.len()) - 1;
        let mut active_vregs: Vec<Option<u8>> = vec![None; mfunc.num_vregs];
        let mut highest_reg_idx_used: usize = 0;

        // Backward scan over micro ops
        for op in mfunc.ops.iter().rev() {
            // Defs: in reverse sweep, definition frees the register
            if let Some(dst) = self.get_def(op) {
                if let VReg::Virt(vid) = dst {
                    let is_temp = mfunc
                        .is_temp_vreg
                        .get(vid as usize)
                        .copied()
                        .unwrap_or(false);
                    if is_temp {
                        if let Some(reg_idx) = active_vregs[vid as usize].take() {
                            free_mask |= 1u16 << reg_idx;
                        }
                    }
                }
            }

            // Uses: in reverse sweep, uses claim available registers
            Self::for_each_op_use(op, |src| {
                if let VReg::Virt(vid) = src {
                    if active_vregs[vid as usize].is_none()
                        && self.virt_to_phys[vid as usize].is_none()
                        && self.virt_to_stack[vid as usize].is_none()
                    {
                        if free_mask != 0 {
                            let reg_idx = free_mask.trailing_zeros() as usize;
                            free_mask &= !(1u16 << reg_idx);
                            active_vregs[vid as usize] = Some(reg_idx as u8);
                            self.virt_to_phys[vid as usize] = Some(gp_pool[reg_idx]);
                            highest_reg_idx_used = highest_reg_idx_used.max(reg_idx + 1);
                        } else {
                            // Register pressure exceeded: spill to stack
                            let off = self.total_stack_bytes as i32;
                            self.total_stack_bytes += 16;
                            self.virt_to_stack[vid as usize] = Some(off);
                        }
                    }
                }
            });
        }

        self.max_callee_pairs = ((highest_reg_idx_used + 1) / 2).min(5) as u8;
    }

    /// Perform a reverse sweep over the micro ops to allocate x86_64 registers.
    pub fn run_x86_64(&mut self, mfunc: &MicroFunction) {
        let gp_pool = crate::x86_64::GP_REGISTER_POOL;

        let mut free_mask: u16 = (1 << gp_pool.len()) - 1;
        let mut active_vregs: Vec<Option<u8>> = vec![None; mfunc.num_vregs];
        let mut highest_reg_idx_used: usize = 0;

        for op in mfunc.ops.iter().rev() {
            if let Some(dst) = self.get_def(op) {
                if let VReg::Virt(vid) = dst {
                    let is_temp = mfunc
                        .is_temp_vreg
                        .get(vid as usize)
                        .copied()
                        .unwrap_or(false);
                    if is_temp {
                        if let Some(reg_idx) = active_vregs[vid as usize].take() {
                            free_mask |= 1u16 << reg_idx;
                        }
                    }
                }
            }

            Self::for_each_op_use(op, |src| {
                if let VReg::Virt(vid) = src {
                    if active_vregs[vid as usize].is_none()
                        && self.virt_to_phys_x86[vid as usize].is_none()
                        && self.virt_to_stack[vid as usize].is_none()
                    {
                        if free_mask != 0 {
                            let reg_idx = free_mask.trailing_zeros() as usize;
                            free_mask &= !(1u16 << reg_idx);
                            active_vregs[vid as usize] = Some(reg_idx as u8);
                            self.virt_to_phys_x86[vid as usize] = Some(gp_pool[reg_idx]);
                            highest_reg_idx_used = highest_reg_idx_used.max(reg_idx + 1);
                        }
                    }
                }
            });
        }

        let mut next_spill_offset = (highest_reg_idx_used * 8) as i32 + 8;
        for vid in 0..mfunc.num_vregs {
            if active_vregs[vid].is_none()
                && self.virt_to_phys_x86[vid].is_none()
                && self.virt_to_stack[vid].is_none()
            {
                self.virt_to_stack[vid] = Some(next_spill_offset);
                next_spill_offset += 8;
            }
        }

        self.max_callee_regs = highest_reg_idx_used as u8;
        let total_locals = next_spill_offset.saturating_sub((highest_reg_idx_used * 8) as i32);
        self.total_stack_bytes = (total_locals as u32 + 15) & !15;
    }

    #[inline(always)]
    fn get_def(&self, op: &MicroOpKind) -> Option<VReg> {
        match *op {
            MicroOpKind::MovImm(dst, _)
            | MicroOpKind::Mov(dst, _)
            | MicroOpKind::Add(dst, _, _)
            | MicroOpKind::Sub(dst, _, _)
            | MicroOpKind::Mul(dst, _, _)
            | MicroOpKind::SDiv(dst, _, _)
            | MicroOpKind::BitAnd(dst, _, _)
            | MicroOpKind::BitOr(dst, _, _)
            | MicroOpKind::BitXor(dst, _, _)
            | MicroOpKind::Lsl(dst, _, _)
            | MicroOpKind::Lsr(dst, _, _)
            | MicroOpKind::AddImm(dst, _, _)
            | MicroOpKind::SubImm(dst, _, _)
            | MicroOpKind::BitAndImm(dst, _, _)
            | MicroOpKind::LsrImm(dst, _, _) => Some(dst),
            MicroOpKind::Call(ref payload) => payload.dst,
            _ => None,
        }
    }

    #[inline(always)]
    pub fn for_each_op_use<F: FnMut(VReg)>(op: &MicroOpKind, mut f: F) {
        match *op {
            MicroOpKind::Mov(_, src)
            | MicroOpKind::AddImm(_, src, _)
            | MicroOpKind::SubImm(_, src, _)
            | MicroOpKind::BitAndImm(_, src, _)
            | MicroOpKind::LsrImm(_, src, _)
            | MicroOpKind::CmpImm(src, _) => {
                f(src);
            }
            MicroOpKind::Add(_, lhs, rhs)
            | MicroOpKind::Sub(_, lhs, rhs)
            | MicroOpKind::Mul(_, lhs, rhs)
            | MicroOpKind::SDiv(_, lhs, rhs)
            | MicroOpKind::BitAnd(_, lhs, rhs)
            | MicroOpKind::BitOr(_, lhs, rhs)
            | MicroOpKind::BitXor(_, lhs, rhs)
            | MicroOpKind::Lsl(_, lhs, rhs)
            | MicroOpKind::Lsr(_, lhs, rhs)
            | MicroOpKind::Cmp(lhs, rhs) => {
                f(lhs);
                f(rhs);
            }
            MicroOpKind::Call(ref payload) => {
                let count = (payload.num_args as usize).min(6);
                for i in 0..count {
                    f(payload.args[i]);
                }
            }
            MicroOpKind::Ret(Some(src)) => {
                f(src);
            }
            _ => {}
        }
    }

    /// Machine code emission from MicroFunction to Arm64Assembler
    pub fn emit_arm64(&self, mfunc: &MicroFunction, asm: &mut Arm64Assembler) {
        let mut label_map: Vec<Option<crate::aarch64::ArmLabelId>> =
            vec![None; mfunc.next_label as usize + 1];

        for op in &mfunc.ops {
            match *op {
                MicroOpKind::Nop => {}
                MicroOpKind::Label(id) => {
                    let lbl = *label_map[id as usize].get_or_insert_with(|| asm.new_label());
                    asm.bind_label(lbl);
                }
                MicroOpKind::MovImm(dst, imm) => {
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.mov_reg_imm64(d_reg, imm as u64);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::Mov(dst, src) => {
                    let (s_reg, _) = self.get_src_reg(src, asm, AReg::X1);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    if d_reg != s_reg {
                        asm.mov_reg_reg(d_reg, s_reg);
                    }
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::Add(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg(lhs, asm, AReg::X1);
                    let (r_reg, _) = self.get_src_reg(rhs, asm, AReg::X2);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.add_reg_reg_3(d_reg, l_reg, r_reg);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::Sub(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg(lhs, asm, AReg::X1);
                    let (r_reg, _) = self.get_src_reg(rhs, asm, AReg::X2);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.sub_reg_reg_3(d_reg, l_reg, r_reg);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::Mul(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg(lhs, asm, AReg::X1);
                    let (r_reg, _) = self.get_src_reg(rhs, asm, AReg::X2);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.mul_reg_reg_3(d_reg, l_reg, r_reg);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::SDiv(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg(lhs, asm, AReg::X1);
                    let (r_reg, _) = self.get_src_reg(rhs, asm, AReg::X2);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.sdiv_reg_reg(d_reg, l_reg, r_reg);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::BitAnd(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg(lhs, asm, AReg::X1);
                    let (r_reg, _) = self.get_src_reg(rhs, asm, AReg::X2);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.and_reg_reg_3(d_reg, l_reg, r_reg);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::BitOr(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg(lhs, asm, AReg::X1);
                    let (r_reg, _) = self.get_src_reg(rhs, asm, AReg::X2);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.orr_reg_reg_3(d_reg, l_reg, r_reg);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::BitXor(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg(lhs, asm, AReg::X1);
                    let (r_reg, _) = self.get_src_reg(rhs, asm, AReg::X2);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.eor_reg_reg_3(d_reg, l_reg, r_reg);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::Lsl(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg(lhs, asm, AReg::X1);
                    let (r_reg, _) = self.get_src_reg(rhs, asm, AReg::X2);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.lslv_reg_reg_3(d_reg, l_reg, r_reg);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::Lsr(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg(lhs, asm, AReg::X1);
                    let (r_reg, _) = self.get_src_reg(rhs, asm, AReg::X2);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.lsrv_reg_reg_3(d_reg, l_reg, r_reg);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::AddImm(dst, src, imm) => {
                    let (s_reg, _) = self.get_src_reg(src, asm, AReg::X1);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    if imm >= 0 && imm <= 4095 {
                        asm.add_reg_imm(d_reg, s_reg, imm as u32);
                    } else {
                        asm.mov_reg_imm64(AReg::X11, imm as u64);
                        asm.add_reg_reg_3(d_reg, s_reg, AReg::X11);
                    }
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::SubImm(dst, src, imm) => {
                    let (s_reg, _) = self.get_src_reg(src, asm, AReg::X1);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    if imm >= 0 && imm <= 4095 {
                        asm.sub_reg_imm(d_reg, s_reg, imm as u32);
                    } else {
                        asm.mov_reg_imm64(AReg::X11, imm as u64);
                        asm.sub_reg_reg_3(d_reg, s_reg, AReg::X11);
                    }
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::BitAndImm(dst, src, imm) => {
                    let (s_reg, _) = self.get_src_reg(src, asm, AReg::X1);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    asm.mov_reg_imm64(AReg::X11, imm);
                    asm.and_reg_reg_3(d_reg, s_reg, AReg::X11);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::LsrImm(dst, src, shift) => {
                    let (s_reg, _) = self.get_src_reg(src, asm, AReg::X1);
                    let d_reg = self.get_dst_reg(dst, asm, AReg::X0);
                    if d_reg != s_reg {
                        asm.mov_reg_reg(d_reg, s_reg);
                    }
                    asm.shr_reg_imm8(d_reg, shift as u8);
                    self.store_if_spilled(dst, d_reg, asm);
                }
                MicroOpKind::Cmp(lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg(lhs, asm, AReg::X1);
                    let (r_reg, _) = self.get_src_reg(rhs, asm, AReg::X2);
                    asm.cmp_reg_reg(l_reg, r_reg);
                }
                MicroOpKind::CmpImm(src, imm) => {
                    let (s_reg, _) = self.get_src_reg(src, asm, AReg::X1);
                    asm.cmp_reg_imm32(s_reg, imm as i32);
                }
                MicroOpKind::Jcc(cond, id) => {
                    let lbl = *label_map[id as usize].get_or_insert_with(|| asm.new_label());
                    asm.emit_b_cond_to(cond.to_arm64(), crate::aarch64::ArmBranchTarget::Jump(lbl));
                }
                MicroOpKind::Jmp(id) => {
                    let lbl = *label_map[id as usize].get_or_insert_with(|| asm.new_label());
                    asm.emit_b_to(crate::aarch64::ArmBranchTarget::Jump(lbl));
                }
                MicroOpKind::Call(ref payload) => {
                    let param_regs = [
                        AReg::X0,
                        AReg::X1,
                        AReg::X2,
                        AReg::X3,
                        AReg::X4,
                        AReg::X5,
                        AReg::X6,
                        AReg::X7,
                    ];
                    let count = (payload.num_args as usize).min(6).min(param_regs.len());
                    for i in 0..count {
                        let (s_reg, _) = self.get_src_reg(payload.args[i], asm, param_regs[i]);
                        if s_reg != param_regs[i] {
                            asm.mov_reg_reg(param_regs[i], s_reg);
                        }
                    }
                    asm.call_rel32(payload.func_id);
                    if let Some(d) = payload.dst {
                        let d_reg = self.get_dst_reg(d, asm, AReg::X0);
                        if d_reg != AReg::X0 {
                            asm.mov_reg_reg(d_reg, AReg::X0);
                        }
                        self.store_if_spilled(d, d_reg, asm);
                    }
                }
                MicroOpKind::Ret(val) => {
                    if let Some(src) = val {
                        let (s_reg, _) = self.get_src_reg(src, asm, AReg::X0);
                        if s_reg != AReg::X0 {
                            asm.mov_reg_reg(AReg::X0, s_reg);
                        }
                    }
                    if mfunc.is_leaf && self.max_callee_pairs == 0 && !self.has_spills() {
                        asm.ret();
                    } else {
                        asm.epilogue_shrink_wrapped(self.max_callee_pairs);
                    }
                }
            }
        }
    }

    /// Machine code emission from MicroFunction to x86_64 Assembler
    pub fn emit_x86_64(&self, mfunc: &MicroFunction, asm: &mut Assembler) {
        let mut label_map: Vec<Option<crate::x86_64::LabelId>> =
            vec![None; mfunc.next_label as usize + 1];

        for op in &mfunc.ops {
            match *op {
                MicroOpKind::Nop => {}
                MicroOpKind::Label(id) => {
                    let lbl = *label_map[id as usize].get_or_insert_with(|| asm.new_label());
                    asm.bind_label(lbl);
                }
                MicroOpKind::MovImm(dst, imm) => {
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    asm.mov_reg_imm64(d_reg, imm as u64);
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::Mov(dst, src) => {
                    let (s_reg, _) = self.get_src_reg_x86(src, asm, Reg::R11);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg != s_reg {
                        asm.mov_reg_reg(d_reg, s_reg);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::Add(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg_x86(lhs, asm, Reg::R10);
                    let (r_reg, _) = self.get_src_reg_x86(rhs, asm, Reg::R11);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg == l_reg {
                        asm.add_reg_reg(d_reg, r_reg);
                    } else if d_reg == r_reg {
                        asm.add_reg_reg(d_reg, l_reg);
                    } else {
                        asm.mov_reg_reg(d_reg, l_reg);
                        asm.add_reg_reg(d_reg, r_reg);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::Sub(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg_x86(lhs, asm, Reg::R10);
                    let (r_reg, _) = self.get_src_reg_x86(rhs, asm, Reg::R11);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg == l_reg {
                        asm.sub_reg_reg(d_reg, r_reg);
                    } else if d_reg == r_reg {
                        asm.mov_reg_reg(Reg::R10, l_reg);
                        asm.sub_reg_reg(Reg::R10, d_reg);
                        asm.mov_reg_reg(d_reg, Reg::R10);
                    } else {
                        asm.mov_reg_reg(d_reg, l_reg);
                        asm.sub_reg_reg(d_reg, r_reg);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::Mul(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg_x86(lhs, asm, Reg::R10);
                    let (r_reg, _) = self.get_src_reg_x86(rhs, asm, Reg::R11);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg == l_reg {
                        asm.imul_reg_reg(d_reg, r_reg);
                    } else if d_reg == r_reg {
                        asm.imul_reg_reg(d_reg, l_reg);
                    } else {
                        asm.mov_reg_reg(d_reg, l_reg);
                        asm.imul_reg_reg(d_reg, r_reg);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::SDiv(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg_x86(lhs, asm, Reg::R10);
                    let (r_reg, _) = self.get_src_reg_x86(rhs, asm, Reg::R11);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    let divisor = if r_reg == Reg::Rax || r_reg == Reg::Rdx {
                        asm.mov_reg_reg(Reg::R11, r_reg);
                        Reg::R11
                    } else {
                        r_reg
                    };
                    if l_reg != Reg::Rax {
                        asm.mov_reg_reg(Reg::Rax, l_reg);
                    }
                    asm.cqo();
                    asm.idiv_reg(divisor);
                    if d_reg != Reg::Rax {
                        asm.mov_reg_reg(d_reg, Reg::Rax);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::BitAnd(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg_x86(lhs, asm, Reg::R10);
                    let (r_reg, _) = self.get_src_reg_x86(rhs, asm, Reg::R11);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg == l_reg {
                        asm.and_reg_reg(d_reg, r_reg);
                    } else if d_reg == r_reg {
                        asm.and_reg_reg(d_reg, l_reg);
                    } else {
                        asm.mov_reg_reg(d_reg, l_reg);
                        asm.and_reg_reg(d_reg, r_reg);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::BitOr(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg_x86(lhs, asm, Reg::R10);
                    let (r_reg, _) = self.get_src_reg_x86(rhs, asm, Reg::R11);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg == l_reg {
                        asm.or_reg_reg(d_reg, r_reg);
                    } else if d_reg == r_reg {
                        asm.or_reg_reg(d_reg, l_reg);
                    } else {
                        asm.mov_reg_reg(d_reg, l_reg);
                        asm.or_reg_reg(d_reg, r_reg);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::BitXor(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg_x86(lhs, asm, Reg::R10);
                    let (r_reg, _) = self.get_src_reg_x86(rhs, asm, Reg::R11);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg == l_reg {
                        asm.xor_reg_reg(d_reg, r_reg);
                    } else if d_reg == r_reg {
                        asm.xor_reg_reg(d_reg, l_reg);
                    } else {
                        asm.mov_reg_reg(d_reg, l_reg);
                        asm.xor_reg_reg(d_reg, r_reg);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::Lsl(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg_x86(lhs, asm, Reg::R10);
                    let (r_reg, _) = self.get_src_reg_x86(rhs, asm, Reg::R11);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if r_reg != Reg::Rcx {
                        asm.mov_reg_reg(Reg::Rcx, r_reg);
                    }
                    if d_reg != l_reg {
                        asm.mov_reg_reg(d_reg, l_reg);
                    }
                    asm.shl_reg_cl(d_reg);
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::Lsr(dst, lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg_x86(lhs, asm, Reg::R10);
                    let (r_reg, _) = self.get_src_reg_x86(rhs, asm, Reg::R11);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if r_reg != Reg::Rcx {
                        asm.mov_reg_reg(Reg::Rcx, r_reg);
                    }
                    if d_reg != l_reg {
                        asm.mov_reg_reg(d_reg, l_reg);
                    }
                    asm.shr_reg_cl(d_reg);
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::AddImm(dst, src, imm) => {
                    let (s_reg, _) = self.get_src_reg_x86(src, asm, Reg::R10);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg != s_reg {
                        asm.mov_reg_reg(d_reg, s_reg);
                    }
                    if imm >= i32::MIN as i64 && imm <= i32::MAX as i64 {
                        asm.add_reg_imm32(d_reg, imm as i32);
                    } else {
                        asm.mov_reg_imm64(Reg::R11, imm as u64);
                        asm.add_reg_reg(d_reg, Reg::R11);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::SubImm(dst, src, imm) => {
                    let (s_reg, _) = self.get_src_reg_x86(src, asm, Reg::R10);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg != s_reg {
                        asm.mov_reg_reg(d_reg, s_reg);
                    }
                    if imm >= i32::MIN as i64 && imm <= i32::MAX as i64 {
                        asm.sub_reg_imm32(d_reg, imm as i32);
                    } else {
                        asm.mov_reg_imm64(Reg::R11, imm as u64);
                        asm.sub_reg_reg(d_reg, Reg::R11);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::BitAndImm(dst, src, imm) => {
                    let (s_reg, _) = self.get_src_reg_x86(src, asm, Reg::R10);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg != s_reg {
                        asm.mov_reg_reg(d_reg, s_reg);
                    }
                    if imm <= u32::MAX as u64 {
                        asm.and_reg_imm32(d_reg, imm as u32);
                    } else {
                        asm.mov_reg_imm64(Reg::R11, imm);
                        asm.and_reg_reg(d_reg, Reg::R11);
                    }
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::LsrImm(dst, src, shift) => {
                    let (s_reg, _) = self.get_src_reg_x86(src, asm, Reg::R10);
                    let d_reg = self.get_dst_reg_x86(dst, asm, Reg::R10);
                    if d_reg != s_reg {
                        asm.mov_reg_reg(d_reg, s_reg);
                    }
                    asm.shr_reg_imm8(d_reg, shift as u8);
                    self.store_if_spilled_x86(dst, d_reg, asm);
                }
                MicroOpKind::Cmp(lhs, rhs) => {
                    let (l_reg, _) = self.get_src_reg_x86(lhs, asm, Reg::R10);
                    let (r_reg, _) = self.get_src_reg_x86(rhs, asm, Reg::R11);
                    asm.cmp_reg_reg(l_reg, r_reg);
                }
                MicroOpKind::CmpImm(src, imm) => {
                    let (s_reg, _) = self.get_src_reg_x86(src, asm, Reg::R10);
                    if imm >= i32::MIN as i64 && imm <= i32::MAX as i64 {
                        asm.cmp_reg_imm32(s_reg, imm as i32);
                    } else {
                        asm.mov_reg_imm64(Reg::R11, imm as u64);
                        asm.cmp_reg_reg(s_reg, Reg::R11);
                    }
                }
                MicroOpKind::Jcc(cond, id) => {
                    let lbl = *label_map[id as usize].get_or_insert_with(|| asm.new_label());
                    asm.emit_jcc_to(cond.to_x86_64(), crate::x86_64::BranchTarget::Jump(lbl));
                }
                MicroOpKind::Jmp(id) => {
                    let lbl = *label_map[id as usize].get_or_insert_with(|| asm.new_label());
                    asm.emit_jmp_to(crate::x86_64::BranchTarget::Jump(lbl));
                }
                MicroOpKind::Call(ref payload) => {
                    let param_regs = [Reg::Rcx, Reg::Rdx, Reg::R8, Reg::R9];
                    let count = (payload.num_args as usize).min(param_regs.len());
                    asm.sub_rsp_imm(32);
                    let mut resolved_srcs = [Reg::Rax; 4];
                    for i in 0..count {
                        let (s_reg, _) = self.get_src_reg_x86(payload.args[i], asm, param_regs[i]);
                        resolved_srcs[i] = s_reg;
                    }
                    for i in 0..count {
                        if resolved_srcs[i] != param_regs[i] {
                            asm.mov_reg_reg(param_regs[i], resolved_srcs[i]);
                        }
                    }
                    asm.call_rel32(payload.func_id);
                    asm.add_rsp_imm(32);
                    if let Some(d) = payload.dst {
                        let d_reg = self.get_dst_reg_x86(d, asm, Reg::R10);
                        if d_reg != Reg::Rax {
                            asm.mov_reg_reg(d_reg, Reg::Rax);
                        }
                        self.store_if_spilled_x86(d, d_reg, asm);
                    }
                }
                MicroOpKind::Ret(val) => {
                    if let Some(src) = val {
                        let (s_reg, _) = self.get_src_reg_x86(src, asm, Reg::Rax);
                        if s_reg != Reg::Rax {
                            asm.mov_reg_reg(Reg::Rax, s_reg);
                        }
                    }
                    if mfunc.is_leaf && self.max_callee_regs == 0 && !self.has_spills() {
                        asm.ret();
                    } else {
                        asm.epilogue_shrink_wrapped(self.max_callee_regs);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn get_src_reg(&self, reg: VReg, asm: &mut Arm64Assembler, scratch: AReg) -> (AReg, bool) {
        match reg {
            VReg::Phys(r) => (r, false),
            VReg::PhysX86(_) => (scratch, false),
            VReg::Virt(id) => {
                if let Some(r) = self.virt_to_phys[id as usize] {
                    (r, false)
                } else if let Some(off) = self.virt_to_stack[id as usize] {
                    asm.mov_reg_mem(scratch, AReg::X29, -off);
                    (scratch, true)
                } else {
                    (scratch, false)
                }
            }
        }
    }

    #[inline(always)]
    fn get_dst_reg(&self, reg: VReg, _asm: &mut Arm64Assembler, scratch: AReg) -> AReg {
        match reg {
            VReg::Phys(r) => r,
            VReg::PhysX86(_) => scratch,
            VReg::Virt(id) => self.virt_to_phys[id as usize].unwrap_or(scratch),
        }
    }

    #[inline(always)]
    fn get_src_reg_x86(&self, reg: VReg, asm: &mut Assembler, scratch: Reg) -> (Reg, bool) {
        match reg {
            VReg::PhysX86(r) => (r, false),
            VReg::Phys(_) => (scratch, false),
            VReg::Virt(id) => {
                if let Some(r) = self.virt_to_phys_x86[id as usize] {
                    (r, false)
                } else if let Some(off) = self.virt_to_stack[id as usize] {
                    asm.mov_reg_mem(scratch, Reg::Rbp, -off);
                    (scratch, true)
                } else {
                    (scratch, false)
                }
            }
        }
    }

    #[inline(always)]
    fn get_dst_reg_x86(&self, reg: VReg, _asm: &mut Assembler, scratch: Reg) -> Reg {
        match reg {
            VReg::PhysX86(r) => r,
            VReg::Phys(_) => scratch,
            VReg::Virt(id) => self.virt_to_phys_x86[id as usize].unwrap_or(scratch),
        }
    }

    #[inline(always)]
    fn store_if_spilled_x86(&self, reg: VReg, src_reg: Reg, asm: &mut Assembler) {
        if let VReg::Virt(id) = reg {
            if self.virt_to_phys_x86[id as usize].is_none() {
                if let Some(off) = self.virt_to_stack[id as usize] {
                    asm.mov_mem_reg(Reg::Rbp, -off, src_reg);
                }
            }
        }
    }

    pub fn optimize_x86_64(&self, mfunc: &mut MicroFunction) {
        for op in mfunc.ops.iter_mut() {
            if let MicroOpKind::Mov(dst, src) = *op {
                if let (VReg::Virt(d_id), VReg::Virt(s_id)) = (dst, src) {
                    if let (Some(r1), Some(r2)) = (
                        self.virt_to_phys_x86[d_id as usize],
                        self.virt_to_phys_x86[s_id as usize],
                    ) {
                        if r1 == r2 {
                            *op = MicroOpKind::Nop;
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn store_if_spilled(&self, reg: VReg, src_reg: AReg, asm: &mut Arm64Assembler) {
        if let VReg::Virt(id) = reg {
            if self.virt_to_phys[id as usize].is_none() {
                if let Some(off) = self.virt_to_stack[id as usize] {
                    asm.mov_mem_reg(AReg::X29, -off, src_reg);
                }
            }
        }
    }

    /// Optimization Pass on MicroFunction:
    /// - Redundant move elimination (Mov dst, src where dst == src -> Nop)
    /// - Immediate combining
    pub fn optimize(&self, mfunc: &mut MicroFunction) {
        for op in mfunc.ops.iter_mut() {
            if let MicroOpKind::Mov(dst, src) = *op {
                if let (VReg::Virt(d_id), VReg::Virt(s_id)) = (dst, src) {
                    if let (Some(r1), Some(r2)) = (
                        self.virt_to_phys[d_id as usize],
                        self.virt_to_phys[s_id as usize],
                    ) {
                        if r1 == r2 {
                            *op = MicroOpKind::Nop;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_micro_ir_data_structure_sizes_and_cache_density() {
        // MicroOpKind footprint must remain exactly 24 bytes (reduced from 48 bytes)
        // to fit 2.67 instructions per 64-byte L1 cache line instead of 1.33.
        assert_eq!(
            std::mem::size_of::<MicroOpKind>(),
            24,
            "MicroOpKind should be 24 bytes"
        );
        assert_eq!(std::mem::size_of::<VReg>(), 4, "VReg should be 4 bytes");
        assert_eq!(
            std::mem::size_of::<MicroCond>(),
            1,
            "MicroCond should be 1 byte"
        );
    }

    #[test]
    fn test_micro_reverse_regalloc_allocation_and_reuse() {
        let mut mfunc = MicroFunction::new(true);
        let v0 = mfunc.alloc_vreg(false);
        let v1 = mfunc.alloc_vreg(false);
        let v2 = mfunc.alloc_vreg(false);

        mfunc.emit(MicroOpKind::MovImm(v0, 42));
        mfunc.emit(MicroOpKind::MovImm(v1, 58));
        mfunc.emit(MicroOpKind::Add(v2, v0, v1));
        mfunc.emit(MicroOpKind::Ret(Some(v2)));

        let mut regalloc = MicroReverseRegAlloc::new(mfunc.num_vregs);
        regalloc.run(&mfunc);

        assert!(
            !regalloc.has_spills(),
            "Simple 3-variable addition must have 0 stack spills"
        );
        assert!(
            regalloc.max_callee_pairs <= 2,
            "Should use at most 2 callee pairs (<= 4 regs)"
        );
    }
}
