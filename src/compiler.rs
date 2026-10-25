use rustc_hash::FxHashMap;
use crate::ast::*;
use crate::sema::Sema;
use crate::x86_64::{Assembler, Cond, Reg, RegAlloc, VarLoc};

pub struct CompiledModule {
    pub asm: Assembler,
    pub func_offsets: Vec<Option<usize>>,
    pub sys_offsets: Vec<Option<usize>>,
    pub entry_point: Option<usize>,
}

pub struct Compiler<'a> {
    pub arena: &'a AstArena,
    pub src: &'a str,
    pub sema: &'a Sema,
    pub asm: Assembler,
    pub func_offsets: Vec<Option<usize>>,
    pub sys_offsets: Vec<Option<usize>>,
    pub host_symbols: FxHashMap<String, usize>,
    var_map: FxHashMap<String, VarLoc>,
    reg_alloc: RegAlloc,
}

impl<'a> Compiler<'a> {
    pub fn new(arena: &'a AstArena, src: &'a str, sema: &'a Sema) -> Self {
        Self {
            arena,
            src,
            sema,
            asm: Assembler::new(),
            func_offsets: vec![None; sema.functions.len().max(16)],
            sys_offsets: vec![None; sema.sys_funcs.len().max(16)],
            host_symbols: crate::runtime::get_runtime_symbols(),
            var_map: FxHashMap::default(),
            reg_alloc: RegAlloc::new(),
        }
    }

    pub fn compile_program(&mut self, decls: List<DeclId>) -> CompiledModule {
        let decl_slice = self.arena.decl_slice(decls);

        for &decl_id in decl_slice {
            match self.arena.decls[decl_id.0 as usize] {
                DeclKind::Function { name, params, body, .. } => {
                    let fname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                    let func_id = *self.sema.fn_map.get(fname).unwrap_or(&0);
                    self.compile_function(func_id, params, body);
                }
                DeclKind::Sys { name, params, body } => {
                    let sname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                    let sys_id = *self.sema.sys_map.get(sname).unwrap_or(&0);
                    self.compile_sys(sys_id, params, body);
                }
                _ => {}
            }
        }

        self.asm.backpatch(&self.func_offsets);

        let entry = self.sema.fn_map.get("main").copied().and_then(|id| self.func_offsets[id as usize]);

        CompiledModule {
            asm: std::mem::replace(&mut self.asm, Assembler::new()),
            func_offsets: std::mem::take(&mut self.func_offsets),
            sys_offsets: std::mem::take(&mut self.sys_offsets),
            entry_point: entry,
        }
    }

    fn compile_function(&mut self, func_id: u32, params: List<Param>, body: List<StmtId>) {
        let offset = self.asm.code.len();
        if (func_id as usize) >= self.func_offsets.len() {
            self.func_offsets.resize(func_id as usize + 1, None);
        }
        self.func_offsets[func_id as usize] = Some(offset);

        self.var_map.clear();
        self.reg_alloc = RegAlloc::new();
        self.asm.prologue(128);
        self.asm.push_reg(Reg::Rbx);
        self.asm.push_reg(Reg::R12);
        self.asm.push_reg(Reg::R13);
        self.asm.push_reg(Reg::R14);
        self.asm.push_reg(Reg::R15);
        self.asm.push_reg(Reg::Rsi);

        let param_slice = self.arena.param_slice(params);
        let param_regs = [Reg::Rcx, Reg::Rdx, Reg::R8, Reg::R9];

        for (i, p) in param_slice.iter().enumerate() {
            let pname = self.src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize].to_string();
            let loc = self.reg_alloc.alloc_var();
            self.var_map.insert(pname, loc);

            if i < param_regs.len() {
                match loc {
                    VarLoc::Register(r) => {
                        if r != param_regs[i] {
                            self.asm.mov_reg_reg(r, param_regs[i]);
                        }
                    }
                    VarLoc::Stack(off) => {
                        self.asm.mov_mem_reg(Reg::Rbp, -off, param_regs[i]);
                    }
                }
            }
        }

        let stmts = self.arena.stmt_slice(body);
        for &s in stmts {
            self.compile_stmt(s);
        }

        self.asm.mov_reg_imm64(Reg::Rax, 0);
        self.emit_epilogue();
    }

    fn compile_sys(&mut self, sys_id: u32, params: List<Param>, body: List<StmtId>) {
        let offset = self.asm.code.len();
        if (sys_id as usize) >= self.sys_offsets.len() {
            self.sys_offsets.resize(sys_id as usize + 1, None);
        }
        self.sys_offsets[sys_id as usize] = Some(offset);

        self.asm.prologue(128);
        self.asm.push_reg(Reg::Rbx);
        self.asm.push_reg(Reg::R12);
        self.asm.push_reg(Reg::R13);
        self.asm.push_reg(Reg::R14);
        self.asm.push_reg(Reg::R15);
        self.asm.push_reg(Reg::Rsi);

        let sys_def = &self.sema.sys_funcs[sys_id as usize];
        let param_slice = self.arena.param_slice(params);
        let mut scalar_ymm = FxHashMap::default();
        let scalar_in_regs = [Reg::Rdx, Reg::R8, Reg::R9];

        for (i, p) in param_slice.iter().skip(1).enumerate() {
            let pname = self.src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize].to_string();
            let ymm_idx = (i + 1) as u8;
            let stack_off = 16 + (i as i32) * 8;
            if i < scalar_in_regs.len() {
                self.asm.mov_mem_reg(Reg::Rbp, -stack_off, scalar_in_regs[i]);
                self.asm.vbroadcastss_ymm_mem(ymm_idx, Reg::Rbp, -stack_off);
                scalar_ymm.insert(pname, ymm_idx);
            }
        }

        self.asm.mov_reg_mem32(Reg::Rax, Reg::Rcx, 0);
        self.asm.mov_mem_reg(Reg::Rbp, -8, Reg::Rax);
        self.asm.mov_reg_mem(Reg::Rdx, Reg::Rcx, 32);

        let mut used_cols: Vec<u8> = Vec::new();
        let mut stmt_queue = self.arena.stmt_slice(body).to_vec();
        let mut expr_queue = Vec::new();

        while let Some(sid) = stmt_queue.pop() {
            match self.arena.stmts[sid.0 as usize] {
                StmtKind::Assign { target, value, .. } => {
                    if let Some(c) = self.sema.extract_table_column(self.arena, self.src, &sys_def.table_param, target) {
                        if !used_cols.contains(&c) {
                            used_cols.push(c);
                        }
                    }
                    expr_queue.push(value);
                }
                StmtKind::Loop { where_cond, body: lbody, .. } => {
                    if let Some(wc) = where_cond {
                        expr_queue.push(wc);
                    }
                    stmt_queue.extend_from_slice(self.arena.stmt_slice(lbody));
                }
                _ => {}
            }
        }

        while let Some(eid) = expr_queue.pop() {
            if let Some(c) = self.sema.extract_table_column(self.arena, self.src, &sys_def.table_param, eid) {
                if !used_cols.contains(&c) {
                    used_cols.push(c);
                }
            } else {
                match self.arena.exprs[eid.0 as usize] {
                    ExprKind::Binary(_, lhs, rhs) => {
                        expr_queue.push(lhs);
                        expr_queue.push(rhs);
                    }
                    ExprKind::Unary(_, sub) => {
                        expr_queue.push(sub);
                    }
                    _ => {}
                }
            }
        }

        let gp_pool = [Reg::R8, Reg::R9, Reg::R10, Reg::R11, Reg::R12, Reg::R14, Reg::R15, Reg::Rbx];
        let mut col_reg_map: FxHashMap<u8, Reg> = FxHashMap::default();
        for (i, &col_bit) in used_cols.iter().enumerate() {
            if i < gp_pool.len() {
                let r = gp_pool[i];
                col_reg_map.insert(col_bit, r);
                self.asm.mov_reg_mem(r, Reg::Rdx, (col_bit as i32) * 8);
            }
        }

        self.asm.mov_reg_imm64(Reg::Rsi, 0);

        let loop_start = self.asm.code.len();
        self.asm.mov_reg_mem(Reg::Rax, Reg::Rbp, -8);
        self.asm.cmp_reg_reg(Reg::Rsi, Reg::Rax);
        let jge_offset = self.asm.code.len();
        self.asm.jcc_rel32(Cond::GtEq, 0);

        for &sid in self.arena.stmt_slice(body) {
            if let StmtKind::Loop { body: lbody, .. } = self.arena.stmts[sid.0 as usize] {
                for &lsid in self.arena.stmt_slice(lbody) {
                    if let StmtKind::Assign { target, op, value } = self.arena.stmts[lsid.0 as usize] {
                        if let Some(tgt_bit) = self.sema.extract_table_column(self.arena, self.src, &sys_def.table_param, target) {
                            if let Some(&tgt_reg) = col_reg_map.get(&tgt_bit) {
                                let mut ymm_idx = 3;
                                let res_ymm = self.compile_sys_expr(value, &sys_def.table_param, &col_reg_map, &scalar_ymm, &mut ymm_idx);
                                match op {
                                    Some(BinaryOp::Add) => {
                                        self.asm.vmovups_ymm_sib(7, tgt_reg, Reg::Rsi, 2, 0);
                                        self.asm.vaddps_ymm(7, 7, res_ymm);
                                        self.asm.vmovups_sib_ymm(tgt_reg, Reg::Rsi, 2, 0, 7);
                                    }
                                    Some(BinaryOp::Sub) => {
                                        self.asm.vmovups_ymm_sib(7, tgt_reg, Reg::Rsi, 2, 0);
                                        self.asm.vsubps_ymm(7, 7, res_ymm);
                                        self.asm.vmovups_sib_ymm(tgt_reg, Reg::Rsi, 2, 0, 7);
                                    }
                                    Some(BinaryOp::Mul) => {
                                        self.asm.vmovups_ymm_sib(7, tgt_reg, Reg::Rsi, 2, 0);
                                        self.asm.vmulps_ymm(7, 7, res_ymm);
                                        self.asm.vmovups_sib_ymm(tgt_reg, Reg::Rsi, 2, 0, 7);
                                    }
                                    None => {
                                        self.asm.vmovups_sib_ymm(tgt_reg, Reg::Rsi, 2, 0, res_ymm);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }

        self.asm.mov_reg_imm64(Reg::R13, 8);
        self.asm.add_reg_reg(Reg::Rsi, Reg::R13);

        let back_rel = loop_start as i64 - (self.asm.code.len() as i64 + 5);
        self.asm.jmp_rel32(back_rel as i32);

        let loop_end = self.asm.code.len();
        let exit_rel = (loop_end as i64 - (jge_offset as i64 + 6)) as i32;
        self.asm.code[jge_offset + 2..jge_offset + 6].copy_from_slice(&exit_rel.to_le_bytes());

        self.emit_epilogue();
    }

    fn compile_sys_expr(
        &mut self,
        expr_id: ExprId,
        table_param: &str,
        col_reg_map: &FxHashMap<u8, Reg>,
        scalar_ymm: &FxHashMap<String, u8>,
        ymm_idx: &mut u8,
    ) -> u8 {
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Binary(op, lhs, rhs) => {
                let l_ymm = self.compile_sys_expr(lhs, table_param, col_reg_map, scalar_ymm, ymm_idx);
                let r_ymm = self.compile_sys_expr(rhs, table_param, col_reg_map, scalar_ymm, ymm_idx);
                let dst = *ymm_idx;
                *ymm_idx += 1;
                if *ymm_idx >= 7 {
                    *ymm_idx = 3;
                }
                match op {
                    BinaryOp::Add => self.asm.vaddps_ymm(dst, l_ymm, r_ymm),
                    BinaryOp::Sub => self.asm.vsubps_ymm(dst, l_ymm, r_ymm),
                    BinaryOp::Mul => self.asm.vmulps_ymm(dst, l_ymm, r_ymm),
                    BinaryOp::Div => self.asm.vdivps_ymm(dst, l_ymm, r_ymm),
                    _ => {}
                }
                dst
            }
            ExprKind::Ident(s, l) => {
                let name = &self.src[s as usize..s as usize + l as usize];
                if let Some(&y) = scalar_ymm.get(name) {
                    y
                } else {
                    3
                }
            }
            ExprKind::FloatLit(f) => {
                let dst = *ymm_idx;
                *ymm_idx += 1;
                if *ymm_idx >= 7 {
                    *ymm_idx = 3;
                }
                let bits = (f as f32).to_bits();
                self.asm.mov_reg_imm64(Reg::R13, bits as u64);
                self.asm.mov_mem_reg(Reg::Rbp, -48, Reg::R13);
                self.asm.vbroadcastss_ymm_mem(dst, Reg::Rbp, -48);
                dst
            }
            _ => {
                if let Some(col_bit) = self.sema.extract_table_column(self.arena, self.src, table_param, expr_id) {
                    if let Some(&col_reg) = col_reg_map.get(&col_bit) {
                        let dst = *ymm_idx;
                        *ymm_idx += 1;
                        if *ymm_idx >= 7 {
                            *ymm_idx = 3;
                        }
                        self.asm.vmovups_ymm_sib(dst, col_reg, Reg::Rsi, 2, 0);
                        return dst;
                    }
                }
                3
            }
        }
    }

    fn emit_epilogue(&mut self) {
        self.asm.pop_reg(Reg::Rsi);
        self.asm.pop_reg(Reg::R15);
        self.asm.pop_reg(Reg::R14);
        self.asm.pop_reg(Reg::R13);
        self.asm.pop_reg(Reg::R12);
        self.asm.pop_reg(Reg::Rbx);
        self.asm.epilogue();
    }

    fn compile_stmt(&mut self, stmt_id: StmtId) {
        match self.arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { name, init, .. } => {
                let vname = self.src[name.0 as usize..name.0 as usize + name.1 as usize].to_string();
                let loc = self.reg_alloc.alloc_var();
                self.var_map.insert(vname, loc);

                if let Some(init_expr) = init {
                    let res_reg = self.compile_expr(init_expr);
                    match loc {
                        VarLoc::Register(r) => {
                            if r != res_reg {
                                self.asm.mov_reg_reg(r, res_reg);
                            }
                        }
                        VarLoc::Stack(off) => {
                            self.asm.mov_mem_reg(Reg::Rbp, -off, res_reg);
                        }
                    }
                }
            }
            StmtKind::Assign { target, op, value } => {
                let val_reg = self.compile_expr(value);
                if let ExprKind::Ident(s, l) = self.arena.exprs[target.0 as usize] {
                    let vname = &self.src[s as usize..s as usize + l as usize];
                    if let Some(&loc) = self.var_map.get(vname) {
                        match (loc, op) {
                            (VarLoc::Register(r), None) => {
                                self.asm.mov_reg_reg(r, val_reg);
                            }
                            (VarLoc::Register(r), Some(BinaryOp::Add)) => {
                                self.asm.add_reg_reg(r, val_reg);
                            }
                            (VarLoc::Register(r), Some(BinaryOp::Sub)) => {
                                self.asm.sub_reg_reg(r, val_reg);
                            }
                            (VarLoc::Register(r), Some(BinaryOp::Mul)) => {
                                self.asm.imul_reg_reg(r, val_reg);
                            }
                            (VarLoc::Stack(off), None) => {
                                self.asm.mov_mem_reg(Reg::Rbp, -off, val_reg);
                            }
                            (VarLoc::Stack(off), Some(BinaryOp::Add)) => {
                                self.asm.mov_reg_mem(Reg::R10, Reg::Rbp, -off);
                                self.asm.add_reg_reg(Reg::R10, val_reg);
                                self.asm.mov_mem_reg(Reg::Rbp, -off, Reg::R10);
                            }
                            (VarLoc::Stack(off), Some(BinaryOp::Sub)) => {
                                self.asm.mov_reg_mem(Reg::R10, Reg::Rbp, -off);
                                self.asm.sub_reg_reg(Reg::R10, val_reg);
                                self.asm.mov_mem_reg(Reg::Rbp, -off, Reg::R10);
                            }
                            (VarLoc::Stack(off), Some(BinaryOp::Mul)) => {
                                self.asm.mov_reg_mem(Reg::R10, Reg::Rbp, -off);
                                self.asm.imul_reg_reg(Reg::R10, val_reg);
                                self.asm.mov_mem_reg(Reg::Rbp, -off, Reg::R10);
                            }
                            _ => {}
                        }
                    }
                }
            }
            StmtKind::Return(opt_expr) => {
                if let Some(expr) = opt_expr {
                    let res_reg = self.compile_expr(expr);
                    if res_reg != Reg::Rax {
                        self.asm.mov_reg_reg(Reg::Rax, res_reg);
                    }
                } else {
                    self.asm.mov_reg_imm64(Reg::Rax, 0);
                }
                self.emit_epilogue();
            }
            StmtKind::Expr(expr_id) => {
                self.compile_expr(expr_id);
            }
            StmtKind::Loop { var, range, body, .. } => {
                let vname = self.src[var.0 as usize..var.0 as usize + var.1 as usize].to_string();
                let loc = self.reg_alloc.alloc_var();
                self.var_map.insert(vname, loc);

                if let ExprKind::Binary(BinaryOp::Range, start_expr, end_expr) = self.arena.exprs[range.0 as usize] {
                    let start_reg = self.compile_expr(start_expr);
                    match loc {
                        VarLoc::Register(r) => self.asm.mov_reg_reg(r, start_reg),
                        VarLoc::Stack(off) => self.asm.mov_mem_reg(Reg::Rbp, -off, start_reg),
                    }

                    let end_reg = self.compile_expr(end_expr);
                    let end_loc = self.reg_alloc.alloc_var();
                    match end_loc {
                        VarLoc::Register(r) => self.asm.mov_reg_reg(r, end_reg),
                        VarLoc::Stack(off) => self.asm.mov_mem_reg(Reg::Rbp, -off, end_reg),
                    }

                    let loop_start = self.asm.code.len();
                    match (loc, end_loc) {
                        (VarLoc::Register(r), VarLoc::Register(er)) => self.asm.cmp_reg_reg(r, er),
                        (VarLoc::Register(r), VarLoc::Stack(eoff)) => {
                            self.asm.mov_reg_mem(Reg::R10, Reg::Rbp, -eoff);
                            self.asm.cmp_reg_reg(r, Reg::R10);
                        }
                        (VarLoc::Stack(off), VarLoc::Register(er)) => {
                            self.asm.mov_reg_mem(Reg::R10, Reg::Rbp, -off);
                            self.asm.cmp_reg_reg(Reg::R10, er);
                        }
                        (VarLoc::Stack(off), VarLoc::Stack(eoff)) => {
                            self.asm.mov_reg_mem(Reg::R10, Reg::Rbp, -off);
                            self.asm.mov_reg_mem(Reg::R11, Reg::Rbp, -eoff);
                            self.asm.cmp_reg_reg(Reg::R10, Reg::R11);
                        }
                    }

                    let jge_offset = self.asm.code.len();
                    self.asm.jcc_rel32(Cond::GtEq, 0);

                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }

                    self.asm.mov_reg_imm64(Reg::R11, 1);
                    match loc {
                        VarLoc::Register(r) => self.asm.add_reg_reg(r, Reg::R11),
                        VarLoc::Stack(off) => {
                            self.asm.mov_reg_mem(Reg::R10, Reg::Rbp, -off);
                            self.asm.add_reg_reg(Reg::R10, Reg::R11);
                            self.asm.mov_mem_reg(Reg::Rbp, -off, Reg::R10);
                        }
                    }

                    let back_rel = loop_start as i64 - (self.asm.code.len() as i64 + 5);
                    self.asm.jmp_rel32(back_rel as i32);

                    let loop_end = self.asm.code.len();
                    let exit_rel = (loop_end as i64 - (jge_offset as i64 + 6)) as i32;
                    self.asm.code[jge_offset + 2..jge_offset + 6].copy_from_slice(&exit_rel.to_le_bytes());
                }
            }
            StmtKind::Scope { body } | StmtKind::Parallel { body } => {
                for &b in self.arena.stmt_slice(body) {
                    self.compile_stmt(b);
                }
            }
            _ => {}
        }
    }

    fn compile_expr(&mut self, expr_id: ExprId) -> Reg {
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::IntLit(val) => {
                self.asm.mov_reg_imm64(Reg::Rax, val as u64);
                Reg::Rax
            }
            ExprKind::BoolLit(b) => {
                self.asm.mov_reg_imm64(Reg::Rax, if b { 1 } else { 0 });
                Reg::Rax
            }
            ExprKind::Ident(s, l) => {
                let vname = &self.src[s as usize..s as usize + l as usize];
                if let Some(&loc) = self.var_map.get(vname) {
                    match loc {
                        VarLoc::Register(r) => r,
                        VarLoc::Stack(off) => {
                            self.asm.mov_reg_mem(Reg::Rax, Reg::Rbp, -off);
                            Reg::Rax
                        }
                    }
                } else {
                    self.asm.mov_reg_imm64(Reg::Rax, 0);
                    Reg::Rax
                }
            }
            ExprKind::Path(spans) => {
                let slice = self.arena.span_slice(spans);
                if slice.len() == 1 {
                    let s = slice[0].0;
                    let l = slice[0].1;
                    let vname = &self.src[s as usize..s as usize + l as usize];
                    if let Some(&loc) = self.var_map.get(vname) {
                        match loc {
                            VarLoc::Register(r) => r,
                            VarLoc::Stack(off) => {
                                self.asm.mov_reg_mem(Reg::Rax, Reg::Rbp, -off);
                                Reg::Rax
                            }
                        }
                    } else {
                        self.asm.mov_reg_imm64(Reg::Rax, 0);
                        Reg::Rax
                    }
                } else {
                    self.asm.mov_reg_imm64(Reg::Rax, 0);
                    Reg::Rax
                }
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let l_reg = self.compile_expr(lhs);
                self.asm.push_reg(l_reg);
                let r_reg = self.compile_expr(rhs);
                self.asm.pop_reg(Reg::Rdx);

                match op {
                    BinaryOp::Add => {
                        self.asm.add_reg_reg(Reg::Rdx, r_reg);
                        self.asm.mov_reg_reg(Reg::Rax, Reg::Rdx);
                    }
                    BinaryOp::Sub => {
                        self.asm.sub_reg_reg(Reg::Rdx, r_reg);
                        self.asm.mov_reg_reg(Reg::Rax, Reg::Rdx);
                    }
                    BinaryOp::Mul => {
                        self.asm.imul_reg_reg(Reg::Rdx, r_reg);
                        self.asm.mov_reg_reg(Reg::Rax, Reg::Rdx);
                    }
                    _ => {
                        self.asm.mov_reg_reg(Reg::Rax, Reg::Rdx);
                    }
                }
                Reg::Rax
            }
            ExprKind::Call(callee, args) => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[callee.0 as usize] {
                    let fname = &self.src[s as usize..s as usize + l as usize];
                    let arg_slice = self.arena.expr_list.as_slice();
                    let arg_list = args;
                    let args = &arg_slice[arg_list.start as usize..arg_list.start as usize + arg_list.len as usize];

                    let param_regs = [Reg::Rcx, Reg::Rdx, Reg::R8, Reg::R9];
                    for (i, &arg) in args.iter().enumerate() {
                        let r = self.compile_expr(arg);
                        if i < param_regs.len() && r != param_regs[i] {
                            self.asm.mov_reg_reg(param_regs[i], r);
                        }
                    }

                    if let Some(&fid) = self.sema.fn_map.get(fname) {
                        self.asm.emit_u8(0x48);
                        self.asm.emit_u8(0x83);
                        self.asm.emit_u8(0xEC);
                        self.asm.emit_u8(0x20);
                        self.asm.call_rel32(fid);
                        self.asm.emit_u8(0x48);
                        self.asm.emit_u8(0x83);
                        self.asm.emit_u8(0xC4);
                        self.asm.emit_u8(0x20);
                    } else if let Some(&host_addr) = self.host_symbols.get(fname) {
                        self.asm.mov_reg_imm64(Reg::R11, host_addr as u64);
                        self.asm.emit_u8(0x48);
                        self.asm.emit_u8(0x83);
                        self.asm.emit_u8(0xEC);
                        self.asm.emit_u8(0x20);
                        self.asm.call_reg(Reg::R11);
                        self.asm.emit_u8(0x48);
                        self.asm.emit_u8(0x83);
                        self.asm.emit_u8(0xC4);
                        self.asm.emit_u8(0x20);
                    }
                }
                Reg::Rax
            }
            ExprKind::MethodCall(base, method, args) => {
                let mname = &self.src[method.0 as usize..method.0 as usize + method.1 as usize];
                let b_reg = self.compile_expr(base);
                self.asm.mov_reg_reg(Reg::Rcx, b_reg);

                let arg_slice = self.arena.expr_list.as_slice();
                let actual_args = &arg_slice[args.start as usize..args.start as usize + args.len as usize];
                let param_regs = [Reg::Rdx, Reg::R8, Reg::R9];

                for (i, &arg) in actual_args.iter().enumerate() {
                    let r = self.compile_expr(arg);
                    if i < param_regs.len() && r != param_regs[i] {
                        self.asm.mov_reg_reg(param_regs[i], r);
                    }
                }

                if let Some(&fid) = self.sema.fn_map.get(mname) {
                    self.asm.emit_u8(0x48);
                    self.asm.emit_u8(0x83);
                    self.asm.emit_u8(0xEC);
                    self.asm.emit_u8(0x20);
                    self.asm.call_rel32(fid);
                    self.asm.emit_u8(0x48);
                    self.asm.emit_u8(0x83);
                    self.asm.emit_u8(0xC4);
                    self.asm.emit_u8(0x20);
                } else if let Some(&host_addr) = self.host_symbols.get(mname) {
                    self.asm.mov_reg_imm64(Reg::R11, host_addr as u64);
                    self.asm.emit_u8(0x48);
                    self.asm.emit_u8(0x83);
                    self.asm.emit_u8(0xEC);
                    self.asm.emit_u8(0x20);
                    self.asm.call_reg(Reg::R11);
                    self.asm.emit_u8(0x48);
                    self.asm.emit_u8(0x83);
                    self.asm.emit_u8(0xC4);
                    self.asm.emit_u8(0x20);
                }
                Reg::Rax
            }
            _ => {
                self.asm.mov_reg_imm64(Reg::Rax, 0);
                Reg::Rax
            }
        }
    }
}
