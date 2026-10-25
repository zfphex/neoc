use rustc_hash::FxHashMap;
use crate::ast::*;
use crate::sema::Sema;
use crate::x86_64::{Assembler, Cond, Reg, RegAlloc, VarLoc};

pub struct CompiledModule {
    pub asm: Assembler,
    pub func_offsets: Vec<Option<usize>>,
    pub entry_point: Option<usize>,
}

pub struct Compiler<'a> {
    pub arena: &'a AstArena,
    pub src: &'a str,
    pub sema: &'a Sema,
    pub asm: Assembler,
    pub func_offsets: Vec<Option<usize>>,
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
            var_map: FxHashMap::default(),
            reg_alloc: RegAlloc::new(),
        }
    }

    pub fn compile_program(&mut self, decls: List<DeclId>) -> CompiledModule {
        let decl_slice = self.arena.decl_slice(decls);

        for &decl_id in decl_slice {
            if let DeclKind::Function { name, params, body, .. } = self.arena.decls[decl_id.0 as usize] {
                let fname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                let func_id = *self.sema.fn_map.get(fname).unwrap_or(&0);
                self.compile_function(func_id, params, body);
            }
        }

        self.asm.backpatch(&self.func_offsets);

        let entry = self.sema.fn_map.get("main").copied().and_then(|id| self.func_offsets[id as usize]);

        CompiledModule {
            asm: std::mem::replace(&mut self.asm, Assembler::new()),
            func_offsets: std::mem::take(&mut self.func_offsets),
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
