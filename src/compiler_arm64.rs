use rustc_hash::FxHashMap;
use crate::aarch64::{AReg, Arm64Assembler, Arm64RegAlloc, ArmCond, ArmVarLoc};
use crate::ast::*;
use crate::compiler::CompiledModule;
use crate::lexer::Lexer;
use crate::parser::{Parser, ParserScratch};
use crate::sema::{Sema, TableAccessMask};
use crate::token::Tokens;
use crate::x86_64::Assembler;

struct LoopContext {
    break_patches: Vec<usize>,
    continue_target: Option<usize>,
    continue_patches: Vec<usize>,
}

pub struct Arm64Compiler<'a> {
    pub arena: &'a AstArena,
    arena_mut: *mut AstArena,
    pub src: &'a str,
    pub sema: &'a Sema,
    pub asm: Arm64Assembler,
    pub func_offsets: Vec<Option<usize>>,
    pub sys_offsets: Vec<Option<usize>>,
    pub host_symbols: FxHashMap<String, usize>,
    var_map: FxHashMap<&'a str, ArmVarLoc>,
    reg_alloc: Arm64RegAlloc,
    loop_stack: Vec<LoopContext>,
    scope_tasks: Vec<i32>,
    scratch_tokens: Tokens,
    scratch_scratch: ParserScratch,
}

enum ArmSetCallRoot {
    Direct(List<ExprId>),
    Method(ExprId, List<ExprId>),
}

impl<'a> Arm64Compiler<'a> {
    pub fn new(arena: &'a mut AstArena, src: &'a str, sema: &'a Sema) -> Self {
        let arena_mut = arena as *mut AstArena;
        Self {
            arena,
            arena_mut,
            src,
            sema,
            asm: Arm64Assembler::new(),
            func_offsets: Vec::new(),
            sys_offsets: Vec::new(),
            host_symbols: crate::runtime::get_runtime_symbols(),
            var_map: FxHashMap::default(),
            reg_alloc: Arm64RegAlloc::new(),
            loop_stack: Vec::new(),
            scope_tasks: Vec::new(),
            scratch_tokens: Tokens::with_capacity(256),
            scratch_scratch: ParserScratch::new(),
        }
    }

    fn parse_lazy_body(&mut self, start_byte: u32, len_bytes: u32) -> List<StmtId> {
        if len_bytes == 0 {
            return List::empty();
        }
        let body_src = &self.src[start_byte as usize..(start_byte + len_bytes) as usize];
        let mut lexer = Lexer::new_with_offset(body_src, start_byte);
        lexer.lex(&mut self.scratch_tokens);

        let scratch = std::mem::take(&mut self.scratch_scratch);
        let mut parser = Parser::new_with_scratch(&self.scratch_tokens, self.src, scratch);
        let arena = unsafe { &mut *self.arena_mut };
        let body = parser.parse_block(arena);
        self.scratch_scratch = parser.take_scratch();
        body
    }

    pub fn compile_program(&mut self, decls: List<DeclId>) -> CompiledModule {
        let decl_slice = self.arena.decl_slice(decls);
        let est_code = (decl_slice.len() * 256).max(4096);
        if self.asm.code.capacity() < est_code {
            self.asm.code.reserve(est_code - self.asm.code.capacity());
        }

        let num_decls = decls.len as usize;
        let decl_start = decls.start as usize;
        for i in 0..num_decls {
            let decl_id = self.arena.decl_list[decl_start + i];
            match self.arena.decls[decl_id.0 as usize] {
                DeclKind::Function { name, params, body, .. } => {
                    let fname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                    let func_id = *self.sema.fn_map.get(fname).unwrap_or(&0);
                    match body {
                        crate::ast::FunctionBody::Parsed(stmts) => {
                            self.compile_function(func_id, params, stmts);
                        }
                        crate::ast::FunctionBody::Lazy((start_byte, len_bytes)) => {
                            let cp = self.arena.checkpoint();
                            let body_stmts = self.parse_lazy_body(start_byte, len_bytes);
                            self.compile_function(func_id, params, body_stmts);
                            unsafe { (&mut *self.arena_mut).restore(&cp); }
                        }
                    }
                }
                DeclKind::Sys { name, params, body } => {
                    let sname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                    let sys_id = *self.sema.sys_map.get(sname).unwrap_or(&0);
                    match body {
                        crate::ast::FunctionBody::Parsed(stmts) => {
                            self.compile_sys(sys_id, params, stmts, None);
                        }
                        crate::ast::FunctionBody::Lazy((start_byte, len_bytes)) => {
                            let cp = self.arena.checkpoint();
                            let body_stmts = self.parse_lazy_body(start_byte, len_bytes);
                            let table_param = self.sema.sys_funcs[sys_id as usize].table_param.clone();
                            let table_id = self.sema.sys_funcs[sys_id as usize].table_id;
                            let mask = self.sema.compute_sys_mask(self.arena, self.src, table_id, &table_param, body_stmts);
                            self.compile_sys(sys_id, params, body_stmts, Some(mask));
                            unsafe { (&mut *self.arena_mut).restore(&cp); }
                        }
                    }
                }
                _ => {}
            }
        }

        self.asm.backpatch(&self.func_offsets);

        let entry = self.sema.fn_map.get("main").copied().and_then(|id| self.func_offsets[id as usize]);

        CompiledModule {
            asm: Assembler {
                code: std::mem::take(&mut self.asm.code),
                relocs: Vec::new(),
            },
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
        self.loop_stack.clear();
        self.scope_tasks.clear();
        self.reg_alloc = Arm64RegAlloc::new();
        self.asm.prologue(4096);

        let param_slice = self.arena.param_slice(params);
        let param_regs = [
            AReg::X0, AReg::X1, AReg::X2, AReg::X3,
            AReg::X4, AReg::X5, AReg::X6, AReg::X7,
        ];

        for (i, p) in param_slice.iter().enumerate() {
            let pname = &self.src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize];
            let loc = self.reg_alloc.alloc_var();
            self.var_map.insert(pname, loc);

            if i < param_regs.len() {
                match loc {
                    ArmVarLoc::Register(r) => {
                        if r != param_regs[i] {
                            self.asm.mov_reg_reg(r, param_regs[i]);
                        }
                    }
                    ArmVarLoc::Stack(off) => {
                        self.asm.mov_mem_reg(AReg::X29, -off, param_regs[i]);
                    }
                }
            }
        }

        let set_params = &self.sema.functions[func_id as usize].set_params;
        if !set_params.is_empty() {
            let cfg_reg = if param_slice.len() < param_regs.len() {
                param_regs[param_slice.len()]
            } else {
                AReg::X10
            };
            for sp in set_params {
                let loc = self.reg_alloc.alloc_var();
                let sp_name = &self.src[sp.span.0 as usize..sp.span.0 as usize + sp.span.1 as usize];
                self.var_map.insert(sp_name, loc);
                match loc {
                    ArmVarLoc::Register(r) => {
                        self.asm.mov_reg_mem(r, cfg_reg, sp.offset as i32);
                    }
                    ArmVarLoc::Stack(off) => {
                        self.asm.mov_reg_mem(AReg::X9, cfg_reg, sp.offset as i32);
                        self.asm.mov_mem_reg(AReg::X29, -off, AReg::X9);
                    }
                }
            }
        }

        let stmts = self.arena.stmt_slice(body);
        let mut returned = false;
        for &s in stmts {
            if matches!(self.arena.stmts[s.0 as usize], StmtKind::Return(_)) {
                returned = true;
            }
            self.compile_stmt(s);
        }

        if !returned {
            self.emit_epilogue();
        }
    }

    fn emit_epilogue(&mut self) {
        self.asm.epilogue(4096);
    }

    fn compile_sys(&mut self, sys_id: u32, params: List<Param>, body: List<StmtId>, opt_mask: Option<TableAccessMask>) {
        let offset = self.asm.code.len();
        if (sys_id as usize) >= self.sys_offsets.len() {
            self.sys_offsets.resize(sys_id as usize + 1, None);
        }
        self.sys_offsets[sys_id as usize] = Some(offset);

        self.asm.prologue(512);

        let sys_def = &self.sema.sys_funcs[sys_id as usize];
        let param_slice = self.arena.param_slice(params);
        let mut scalar_neon = FxHashMap::default();
        let scalar_in_regs = [AReg::X1, AReg::X2, AReg::X3, AReg::X4, AReg::X5];

        for (i, p) in param_slice.iter().skip(1).enumerate() {
            let pname = self.src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize].to_string();
            let neon_idx = (i + 1) as u8;
            if i < scalar_in_regs.len() {
                self.asm.neon_dup_scalar(neon_idx, scalar_in_regs[i]);
                scalar_neon.insert(pname, neon_idx);
            }
        }

        // Table row count from X0 (TableHeader.count at offset 0)
        self.asm.mov_reg_mem32(AReg::X10, AReg::X0, 0);
        self.asm.mov_mem_reg(AReg::X29, -8, AReg::X10);
        // Table columns array pointer from X0 (TableHeader.columns at offset 32)
        self.asm.mov_reg_mem(AReg::X1, AReg::X0, 32);

        let mask_def = opt_mask.unwrap_or(sys_def.access_mask);
        let mask = mask_def.read_mask | mask_def.write_mask;
        let mut used_cols: Vec<u8> = Vec::new();
        for bit in 0..64 {
            if (mask & (1u64 << bit)) != 0 {
                used_cols.push(bit as u8);
            }
        }

        let gp_pool = [AReg::X19, AReg::X20, AReg::X21, AReg::X22, AReg::X23, AReg::X24];
        let mut col_reg_map: FxHashMap<u8, AReg> = FxHashMap::default();
        for (i, &col_bit) in used_cols.iter().enumerate() {
            if i < gp_pool.len() {
                let r = gp_pool[i];
                col_reg_map.insert(col_bit, r);
                self.asm.mov_reg_mem(r, AReg::X1, (col_bit as i32) * 8);
            }
        }

        // Loop counter in X25 = 0, byte offset in X26 = 0
        self.asm.mov_reg_imm64(AReg::X25, 0);
        self.asm.mov_reg_imm64(AReg::X26, 0);

        let loop_start = self.asm.code.len();
        self.asm.mov_reg_mem(AReg::X10, AReg::X29, -8);
        self.asm.cmp_reg_reg(AReg::X25, AReg::X10);
        let bge_offset = self.asm.code.len();
        self.asm.jcc_rel32(ArmCond::Ge, 0);

        let mut stmts = self.arena.stmt_slice(body).to_vec();
        while let Some(sid) = stmts.pop() {
            if let StmtKind::Loop { where_cond, body: lbody, .. } = self.arena.stmts[sid.0 as usize] {
                let mut v_idx = 3u8;
                let mask_v = if let Some(wc) = where_cond {
                    let m = self.compile_sys_expr(wc, &sys_def.table_param, &col_reg_map, &scalar_neon, &mut v_idx);
                    self.asm.neon_zero(0);
                    self.asm.neon_fcmgt(31, m, 0);
                    Some(31u8)
                } else {
                    None
                };

                for &lsid in self.arena.stmt_slice(lbody) {
                    if let StmtKind::Assign { target, op, value } = self.arena.stmts[lsid.0 as usize] {
                        if let Some(tgt_bit) = self.sema.extract_table_column(self.arena, self.src, &sys_def.table_param, target) {
                            if let Some(&tgt_reg) = col_reg_map.get(&tgt_bit) {
                                let mut v_calc = 3u8;
                                let res_v = self.compile_sys_expr(value, &sys_def.table_param, &col_reg_map, &scalar_neon, &mut v_calc);
                                match op {
                                    Some(BinaryOp::Add) => {
                                        self.asm.neon_load_128_indexed(2, tgt_reg, AReg::X26);
                                        self.asm.neon_fadd(7, 2, res_v);
                                        if let Some(mask) = mask_v {
                                            self.asm.neon_mov(30, mask);
                                            self.asm.neon_bsl(30, 7, 2);
                                            self.asm.neon_store_128_indexed(30, tgt_reg, AReg::X26);
                                        } else {
                                            self.asm.neon_store_128_indexed(7, tgt_reg, AReg::X26);
                                        }
                                    }
                                    Some(BinaryOp::Sub) => {
                                        self.asm.neon_load_128_indexed(2, tgt_reg, AReg::X26);
                                        self.asm.neon_fsub(7, 2, res_v);
                                        if let Some(mask) = mask_v {
                                            self.asm.neon_mov(30, mask);
                                            self.asm.neon_bsl(30, 7, 2);
                                            self.asm.neon_store_128_indexed(30, tgt_reg, AReg::X26);
                                        } else {
                                            self.asm.neon_store_128_indexed(7, tgt_reg, AReg::X26);
                                        }
                                    }
                                    Some(BinaryOp::Mul) => {
                                        self.asm.neon_load_128_indexed(2, tgt_reg, AReg::X26);
                                        self.asm.neon_fmul(7, 2, res_v);
                                        if let Some(mask) = mask_v {
                                            self.asm.neon_mov(30, mask);
                                            self.asm.neon_bsl(30, 7, 2);
                                            self.asm.neon_store_128_indexed(30, tgt_reg, AReg::X26);
                                        } else {
                                            self.asm.neon_store_128_indexed(7, tgt_reg, AReg::X26);
                                        }
                                    }
                                    None => {
                                        if let Some(mask) = mask_v {
                                            self.asm.neon_load_128_indexed(2, tgt_reg, AReg::X26);
                                            self.asm.neon_mov(30, mask);
                                            self.asm.neon_bsl(30, res_v, 2);
                                            self.asm.neon_store_128_indexed(30, tgt_reg, AReg::X26);
                                        } else {
                                            self.asm.neon_store_128_indexed(res_v, tgt_reg, AReg::X26);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }

        // Advance row counter by 4, byte offset by 16
        self.asm.mov_reg_imm64(AReg::X9, 4);
        self.asm.add_reg_reg(AReg::X25, AReg::X9);
        self.asm.mov_reg_imm64(AReg::X9, 16);
        self.asm.add_reg_reg(AReg::X26, AReg::X9);

        let back_diff = (loop_start as i64) - (self.asm.code.len() as i64);
        self.asm.jmp_rel32(back_diff as i32);

        let loop_end = self.asm.code.len();
        self.asm.patch_b_cond(bge_offset, loop_end, ArmCond::Ge);

        self.asm.epilogue(512);
    }

    fn compile_sys_expr(
        &mut self,
        expr_id: ExprId,
        table_param: &str,
        col_reg_map: &FxHashMap<u8, AReg>,
        scalar_neon: &FxHashMap<String, u8>,
        v_idx: &mut u8,
    ) -> u8 {
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Binary(op, lhs, rhs) => {
                let l_v = self.compile_sys_expr(lhs, table_param, col_reg_map, scalar_neon, v_idx);
                let r_v = self.compile_sys_expr(rhs, table_param, col_reg_map, scalar_neon, v_idx);
                let dst = *v_idx;
                *v_idx += 1;
                if *v_idx >= 7 {
                    *v_idx = 3;
                }
                match op {
                    BinaryOp::Add => self.asm.neon_fadd(dst, l_v, r_v),
                    BinaryOp::Sub => self.asm.neon_fsub(dst, l_v, r_v),
                    BinaryOp::Mul => self.asm.neon_fmul(dst, l_v, r_v),
                    BinaryOp::Div => self.asm.neon_fdiv(dst, l_v, r_v),
                    _ => {}
                }
                dst
            }
            ExprKind::Ident(s, l) => {
                let name = &self.src[s as usize..s as usize + l as usize];
                if let Some(&v) = scalar_neon.get(name) {
                    v
                } else {
                    0
                }
            }
            ExprKind::FloatLit(f) => {
                let dst = *v_idx;
                *v_idx += 1;
                if *v_idx >= 7 {
                    *v_idx = 3;
                }
                let bits = (f as f32).to_bits();
                self.asm.mov_reg_imm64(AReg::X9, bits as u64);
                self.asm.neon_dup_scalar(dst, AReg::X9);
                dst
            }
            _ => {
                if let Some(col_bit) = self.sema.extract_table_column(self.arena, self.src, table_param, expr_id) {
                    if let Some(&col_reg) = col_reg_map.get(&col_bit) {
                        let dst = *v_idx;
                        *v_idx += 1;
                        if *v_idx >= 7 {
                            *v_idx = 3;
                        }
                        self.asm.neon_load_128_indexed(dst, col_reg, AReg::X26);
                        dst
                    } else {
                        0
                    }
                } else {
                    0
                }
            }
        }
    }

    fn compile_stmt(&mut self, stmt_id: StmtId) {
        match self.arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { name, init, .. } => {
                let vname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                let loc = self.reg_alloc.alloc_var();
                self.var_map.insert(vname, loc);

                if let Some(init_expr) = init {
                    let res_reg = self.compile_expr(init_expr);
                    match loc {
                        ArmVarLoc::Register(r) => {
                            if r != res_reg {
                                self.asm.mov_reg_reg(r, res_reg);
                            }
                        }
                        ArmVarLoc::Stack(off) => {
                            self.asm.mov_mem_reg(AReg::X29, -off, res_reg);
                        }
                    }
                }
            }
            StmtKind::Assign { target, op, value } => {
                let val_reg = self.compile_expr(value);
                if let ExprKind::Ident(s, l) = self.arena.exprs[target.0 as usize] {
                    let vname = &self.src[s as usize..s as usize + l as usize];
                    let loc = if let Some(&loc) = self.var_map.get(vname) {
                        loc
                    } else {
                        let loc = self.reg_alloc.alloc_var();
                        self.var_map.insert(vname, loc);
                        loc
                    };
                    match (loc, op) {
                        (ArmVarLoc::Register(r), None) => {
                            self.asm.mov_reg_reg(r, val_reg);
                        }
                        (ArmVarLoc::Register(r), Some(BinaryOp::Add)) => {
                            self.asm.add_reg_reg(r, val_reg);
                        }
                        (ArmVarLoc::Register(r), Some(BinaryOp::Sub)) => {
                            self.asm.sub_reg_reg(r, val_reg);
                        }
                        (ArmVarLoc::Register(r), Some(BinaryOp::Mul)) => {
                            self.asm.imul_reg_reg(r, val_reg);
                        }
                        (ArmVarLoc::Stack(off), None) => {
                            self.asm.mov_mem_reg(AReg::X29, -off, val_reg);
                        }
                        (ArmVarLoc::Stack(off), Some(BinaryOp::Add)) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off);
                            self.asm.add_reg_reg(AReg::X10, val_reg);
                            self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10);
                        }
                        (ArmVarLoc::Stack(off), Some(BinaryOp::Sub)) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off);
                            self.asm.sub_reg_reg(AReg::X10, val_reg);
                            self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10);
                        }
                        (ArmVarLoc::Stack(off), Some(BinaryOp::Mul)) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off);
                            self.asm.imul_reg_reg(AReg::X10, val_reg);
                            self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10);
                        }
                        _ => {}
                    }
                } else if let ExprKind::Path(spans) = self.arena.exprs[target.0 as usize] {
                    let slice = self.arena.span_slice(spans);
                    if slice.len() == 2 {
                        let bname = &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                        let fname = &self.src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                        let (offset, size) = self.sema.find_field(None, fname);
                        let b_reg = if let Some(&loc) = self.var_map.get(bname) {
                            match loc {
                                ArmVarLoc::Register(r) => r,
                                ArmVarLoc::Stack(off) => {
                                    self.asm.mov_reg_mem(AReg::X11, AReg::X29, -off);
                                    AReg::X11
                                }
                            }
                        } else {
                            AReg::X11
                        };
                        match op {
                            Some(BinaryOp::Add) => {
                                if size <= 4 {
                                    self.asm.mov_reg_mem32(AReg::X10, b_reg, offset as i32);
                                    self.asm.add_reg_reg(AReg::X10, val_reg);
                                    self.asm.mov_mem_reg32(b_reg, offset as i32, AReg::X10);
                                } else {
                                    self.asm.mov_reg_mem(AReg::X10, b_reg, offset as i32);
                                    self.asm.add_reg_reg(AReg::X10, val_reg);
                                    self.asm.mov_mem_reg(b_reg, offset as i32, AReg::X10);
                                }
                            }
                            Some(BinaryOp::Sub) => {
                                if size <= 4 {
                                    self.asm.mov_reg_mem32(AReg::X10, b_reg, offset as i32);
                                    self.asm.sub_reg_reg(AReg::X10, val_reg);
                                    self.asm.mov_mem_reg32(b_reg, offset as i32, AReg::X10);
                                } else {
                                    self.asm.mov_reg_mem(AReg::X10, b_reg, offset as i32);
                                    self.asm.sub_reg_reg(AReg::X10, val_reg);
                                    self.asm.mov_mem_reg(b_reg, offset as i32, AReg::X10);
                                }
                            }
                            _ => {
                                if size <= 4 {
                                    self.asm.mov_mem_reg32(b_reg, offset as i32, val_reg);
                                } else {
                                    self.asm.mov_mem_reg(b_reg, offset as i32, val_reg);
                                }
                            }
                        }
                    }
                } else if let ExprKind::FieldAccess(base, field_span) = self.arena.exprs[target.0 as usize] {
                    let fname = &self.src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                    let (offset, size) = self.sema.find_field(None, fname);
                    self.asm.push_reg(val_reg);
                    let b_reg = self.compile_expr(base);
                    self.asm.pop_reg(AReg::X10);
                    match op {
                        Some(BinaryOp::Add) => {
                            if size <= 4 {
                                self.asm.mov_reg_mem32(AReg::X11, b_reg, offset as i32);
                                self.asm.add_reg_reg(AReg::X11, AReg::X10);
                                self.asm.mov_mem_reg32(b_reg, offset as i32, AReg::X11);
                            } else {
                                self.asm.mov_reg_mem(AReg::X11, b_reg, offset as i32);
                                self.asm.add_reg_reg(AReg::X11, AReg::X10);
                                self.asm.mov_mem_reg(b_reg, offset as i32, AReg::X11);
                            }
                        }
                        Some(BinaryOp::Sub) => {
                            if size <= 4 {
                                self.asm.mov_reg_mem32(AReg::X11, b_reg, offset as i32);
                                self.asm.sub_reg_reg(AReg::X11, AReg::X10);
                                self.asm.mov_mem_reg32(b_reg, offset as i32, AReg::X11);
                            } else {
                                self.asm.mov_reg_mem(AReg::X11, b_reg, offset as i32);
                                self.asm.sub_reg_reg(AReg::X11, AReg::X10);
                                self.asm.mov_mem_reg(b_reg, offset as i32, AReg::X11);
                            }
                        }
                        _ => {
                            if size <= 4 {
                                self.asm.mov_mem_reg32(b_reg, offset as i32, AReg::X10);
                            } else {
                                self.asm.mov_mem_reg(b_reg, offset as i32, AReg::X10);
                            }
                        }
                    }
                } else if let ExprKind::IndexAccess(base, idx) = self.arena.exprs[target.0 as usize] {
                    self.asm.push_reg(val_reg);
                    let b_reg = self.compile_expr(base);
                    self.asm.push_reg(b_reg);
                    let i_reg = self.compile_expr(idx);
                    if i_reg != AReg::X3 {
                        self.asm.mov_reg_reg(AReg::X3, i_reg);
                    }
                    self.asm.pop_reg(AReg::X1); // b_reg
                    self.asm.pop_reg(AReg::X10); // val_reg
                    // buffer ptr from b_reg at offset 0
                    self.asm.mov_reg_mem(AReg::X2, AReg::X1, 0);
                    // i_reg * 4 (float/int element size)
                    self.asm.mov_reg_imm64(AReg::X9, 4);
                    self.asm.imul_reg_reg(AReg::X9, AReg::X3);
                    self.asm.add_reg_reg(AReg::X2, AReg::X9);
                    self.asm.mov_mem_reg32(AReg::X2, 0, AReg::X10);
                }
            }
            StmtKind::Return(expr_opt) => {
                if let Some(e) = expr_opt {
                    let res_reg = self.compile_expr(e);
                    if res_reg != AReg::X0 {
                        self.asm.mov_reg_reg(AReg::X0, res_reg);
                    }
                } else {
                    self.asm.mov_reg_imm64(AReg::X0, 0);
                }
                self.emit_epilogue();
            }
            StmtKind::Expr(expr_id) => {
                let r = self.compile_expr(expr_id);
                if r != AReg::X0 {
                    self.asm.mov_reg_reg(AReg::X0, r);
                }
            }
            StmtKind::Break => {
                let patch = self.asm.code.len();
                self.asm.jmp_rel32(0);
                if let Some(ctx) = self.loop_stack.last_mut() {
                    ctx.break_patches.push(patch);
                }
            }
            StmtKind::Continue => {
                if let Some(ctx) = self.loop_stack.last_mut() {
                    if let Some(target) = ctx.continue_target {
                        let rel = (target as i64 - self.asm.code.len() as i64) as i32;
                        self.asm.jmp_rel32(rel);
                    } else {
                        let patch = self.asm.code.len();
                        self.asm.jmp_rel32(0);
                        ctx.continue_patches.push(patch);
                    }
                }
            }
            StmtKind::Loop { var, range, body, .. } => {
                if var.1 == 0 && range.0 == u32::MAX {
                    let loop_start = self.asm.code.len();
                    self.loop_stack.push(LoopContext {
                        break_patches: Vec::new(),
                        continue_target: Some(loop_start),
                        continue_patches: Vec::new(),
                    });

                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }

                    let back_diff = (loop_start as i64) - (self.asm.code.len() as i64);
                    self.asm.jmp_rel32(back_diff as i32);
                    let loop_end = self.asm.code.len();
                    if let Some(ctx) = self.loop_stack.pop() {
                        for p in ctx.break_patches {
                            self.asm.patch_b(p, loop_end);
                        }
                    }
                } else if var.1 == 0 && range.0 != u32::MAX {
                    let loop_start = self.asm.code.len();
                    let cond_reg = self.compile_expr(range);
                    self.asm.test_reg_reg(cond_reg, cond_reg);
                    let exit_jcc = self.asm.code.len();
                    self.asm.jcc_rel32(ArmCond::Eq, 0);

                    self.loop_stack.push(LoopContext {
                        break_patches: vec![exit_jcc],
                        continue_target: Some(loop_start),
                        continue_patches: Vec::new(),
                    });

                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }

                    let back_diff = (loop_start as i64) - (self.asm.code.len() as i64);
                    self.asm.jmp_rel32(back_diff as i32);
                    let loop_end = self.asm.code.len();
                    if let Some(ctx) = self.loop_stack.pop() {
                        for p in ctx.break_patches {
                            self.asm.patch_b_cond(p, loop_end, ArmCond::Eq);
                        }
                    }
                } else {
                    let vname = &self.src[var.0 as usize..var.0 as usize + var.1 as usize];
                    let loc = self.reg_alloc.alloc_var();
                    self.var_map.insert(vname, loc);

                    if let ExprKind::Binary(BinaryOp::Range, start_expr, end_expr) = self.arena.exprs[range.0 as usize] {
                        let start_reg = self.compile_expr(start_expr);
                        match loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, start_reg),
                            ArmVarLoc::Stack(off) => self.asm.mov_mem_reg(AReg::X29, -off, start_reg),
                        }

                        let end_reg = self.compile_expr(end_expr);
                        let end_loc = self.reg_alloc.alloc_var();
                        match end_loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, end_reg),
                            ArmVarLoc::Stack(off) => self.asm.mov_mem_reg(AReg::X29, -off, end_reg),
                        }

                        let loop_start = self.asm.code.len();
                        match (loc, end_loc) {
                            (ArmVarLoc::Register(r), ArmVarLoc::Register(er)) => self.asm.cmp_reg_reg(r, er),
                            (ArmVarLoc::Register(r), ArmVarLoc::Stack(eoff)) => {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -eoff);
                                self.asm.cmp_reg_reg(r, AReg::X10);
                            }
                            (ArmVarLoc::Stack(off), ArmVarLoc::Register(er)) => {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off);
                                self.asm.cmp_reg_reg(AReg::X10, er);
                            }
                            (ArmVarLoc::Stack(off), ArmVarLoc::Stack(eoff)) => {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off);
                                self.asm.mov_reg_mem(AReg::X11, AReg::X29, -eoff);
                                self.asm.cmp_reg_reg(AReg::X10, AReg::X11);
                            }
                        }

                        let jge_offset = self.asm.code.len();
                        self.asm.jcc_rel32(ArmCond::Ge, 0);

                        self.loop_stack.push(LoopContext {
                            break_patches: vec![jge_offset],
                            continue_target: None,
                            continue_patches: Vec::new(),
                        });

                        for &b in self.arena.stmt_slice(body) {
                            self.compile_stmt(b);
                        }

                        let cont_target = self.asm.code.len();
                        self.asm.mov_reg_imm64(AReg::X11, 1);
                        match loc {
                            ArmVarLoc::Register(r) => self.asm.add_reg_reg(r, AReg::X11),
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off);
                                self.asm.add_reg_reg(AReg::X10, AReg::X11);
                                self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10);
                            }
                        }

                        let back_diff = (loop_start as i64) - (self.asm.code.len() as i64);
                        self.asm.jmp_rel32(back_diff as i32);

                        let loop_end = self.asm.code.len();
                        if let Some(ctx) = self.loop_stack.pop() {
                            for p in ctx.break_patches {
                                self.asm.patch_b_cond(p, loop_end, ArmCond::Ge);
                            }
                            for p in ctx.continue_patches {
                                self.asm.patch_b(p, cont_target);
                            }
                        }
                    }
                }
            }
            StmtKind::Scope { body } => {
                let prev_tasks = self.scope_tasks.len();
                for &b in self.arena.stmt_slice(body) {
                    self.compile_stmt(b);
                }
                let host_join = *self.host_symbols.get("neolang_join_task").unwrap_or(&0);
                for i in prev_tasks..self.scope_tasks.len() {
                    let off = self.scope_tasks[i];
                    self.asm.mov_reg_mem(AReg::X0, AReg::X29, -off);
                    self.asm.mov_reg_imm64(AReg::X11, host_join as u64);
                    self.asm.call_reg(AReg::X11);
                }
                self.scope_tasks.truncate(prev_tasks);
            }
            StmtKind::Parallel { body } => {
                let prev_tasks = self.scope_tasks.len();
                let stmts = self.arena.stmt_slice(body);
                for &b in stmts {
                    match self.arena.stmts[b.0 as usize] {
                        StmtKind::Expr(e) if matches!(self.arena.exprs[e.0 as usize], ExprKind::Call(..)) => {
                            self.compile_spawn(e);
                        }
                        _ => self.compile_stmt(b),
                    }
                }
                let host_join = *self.host_symbols.get("neolang_join_task").unwrap_or(&0);
                for i in prev_tasks..self.scope_tasks.len() {
                    let off = self.scope_tasks[i];
                    self.asm.mov_reg_mem(AReg::X0, AReg::X29, -off);
                    self.asm.mov_reg_imm64(AReg::X11, host_join as u64);
                    self.asm.call_reg(AReg::X11);
                }
                self.scope_tasks.truncate(prev_tasks);
            }
            StmtKind::ParallelLoop { var, range, body, .. } => {
                let vname = &self.src[var.0 as usize..var.0 as usize + var.1 as usize];
                let loc = self.reg_alloc.alloc_var();
                self.var_map.insert(vname, loc);

                if let ExprKind::Binary(BinaryOp::Range, start_expr, end_expr) = self.arena.exprs[range.0 as usize] {
                    let start_reg = self.compile_expr(start_expr);
                    match loc {
                        ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, start_reg),
                        ArmVarLoc::Stack(off) => self.asm.mov_mem_reg(AReg::X29, -off, start_reg),
                    }

                    let end_reg = self.compile_expr(end_expr);
                    let end_loc = self.reg_alloc.alloc_var();
                    match end_loc {
                        ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, end_reg),
                        ArmVarLoc::Stack(off) => self.asm.mov_mem_reg(AReg::X29, -off, end_reg),
                    }

                    let loop_start = self.asm.code.len();
                    match (loc, end_loc) {
                        (ArmVarLoc::Register(r), ArmVarLoc::Register(er)) => self.asm.cmp_reg_reg(r, er),
                        (ArmVarLoc::Register(r), ArmVarLoc::Stack(eoff)) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -eoff);
                            self.asm.cmp_reg_reg(r, AReg::X10);
                        }
                        (ArmVarLoc::Stack(off), ArmVarLoc::Register(er)) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off);
                            self.asm.cmp_reg_reg(AReg::X10, er);
                        }
                        (ArmVarLoc::Stack(off), ArmVarLoc::Stack(eoff)) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off);
                            self.asm.mov_reg_mem(AReg::X11, AReg::X29, -eoff);
                            self.asm.cmp_reg_reg(AReg::X10, AReg::X11);
                        }
                    }

                    let jge_offset = self.asm.code.len();
                    self.asm.jcc_rel32(ArmCond::Ge, 0);

                    self.loop_stack.push(LoopContext {
                        break_patches: vec![jge_offset],
                        continue_target: None,
                        continue_patches: Vec::new(),
                    });

                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }

                    let cont_target = self.asm.code.len();
                    self.asm.mov_reg_imm64(AReg::X11, 1);
                    match loc {
                        ArmVarLoc::Register(r) => self.asm.add_reg_reg(r, AReg::X11),
                        ArmVarLoc::Stack(off) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off);
                            self.asm.add_reg_reg(AReg::X10, AReg::X11);
                            self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10);
                        }
                    }

                    let back_diff = (loop_start as i64) - (self.asm.code.len() as i64);
                    self.asm.jmp_rel32(back_diff as i32);

                    let loop_end = self.asm.code.len();
                    if let Some(ctx) = self.loop_stack.pop() {
                        for p in ctx.break_patches {
                            self.asm.patch_b_cond(p, loop_end, ArmCond::Ge);
                        }
                        for p in ctx.continue_patches {
                            self.asm.patch_b(p, cont_target);
                        }
                    }
                }
            }
            StmtKind::With { body, .. } => {
                for &b in self.arena.stmt_slice(body) {
                    self.compile_stmt(b);
                }
            }
        }
    }

    fn try_unravel_set_call(&self, expr_id: ExprId) -> Option<(ArmSetCallRoot, u32, Vec<(&'a str, ExprId)>)> {
        let mut curr = expr_id;
        let mut setters = Vec::new();

        loop {
            match self.arena.exprs[curr.0 as usize] {
                ExprKind::MethodCall(base, mspan, margs) => {
                    let mname = &self.src[mspan.0 as usize..mspan.0 as usize + mspan.1 as usize];

                    if let Some(&fid) = self.sema.fn_map.get(mname) {
                        let fdef = &self.sema.functions[fid as usize];
                        if !fdef.set_params.is_empty() {
                            let all_match = setters.iter().all(|(s, _)| fdef.set_params.iter().any(|p| p.name == *s));
                            if all_match {
                                setters.reverse();
                                return Some((ArmSetCallRoot::Method(base, margs), fid, setters));
                            }
                        }
                    }

                    let arg_slice = self.arena.expr_slice(margs);
                    if arg_slice.len() == 1 {
                        setters.push((mname, arg_slice[0]));
                        curr = base;
                    } else {
                        return None;
                    }
                }
                ExprKind::Call(callee, args) => {
                    if let ExprKind::Ident(s, l) = self.arena.exprs[callee.0 as usize] {
                        let fname = &self.src[s as usize..s as usize + l as usize];
                        if let Some(&fid) = self.sema.fn_map.get(fname) {
                            let fdef = &self.sema.functions[fid as usize];
                            if !fdef.set_params.is_empty() {
                                let all_match = setters.iter().all(|(s, _)| fdef.set_params.iter().any(|p| p.name == *s));
                                if all_match {
                                    setters.reverse();
                                    return Some((ArmSetCallRoot::Direct(args), fid, setters));
                                }
                            }
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
    }

    fn compile_set_call(&mut self, root: ArmSetCallRoot, fid: u32, setters: &[(&str, ExprId)]) -> AReg {
        let (desc_size, set_params) = {
            let f = &self.sema.functions[fid as usize];
            (f.set_block_size.max(16), f.set_params.clone())
        };
        let desc_off = self.reg_alloc.alloc_stack_bytes(desc_size);

        // 1. Emit defaults
        for sp in &set_params {
            let val_reg = self.compile_expr(sp.default_expr);
            let off_in_frame = -desc_off + (sp.offset as i32);
            self.asm.mov_mem_reg(AReg::X29, off_in_frame, val_reg);
        }

        // 2. Emit setters (overrides)
        for (s_name, arg_expr) in setters {
            if let Some(sp) = set_params.iter().find(|p| p.name == *s_name) {
                let val_reg = self.compile_expr(*arg_expr);
                let off_in_frame = -desc_off + (sp.offset as i32);
                self.asm.mov_mem_reg(AReg::X29, off_in_frame, val_reg);
            }
        }

        // 3. Evaluate positional arguments
        let param_regs = [
            AReg::X0, AReg::X1, AReg::X2, AReg::X3,
            AReg::X4, AReg::X5, AReg::X6, AReg::X7,
        ];
        let mut pos_count = 0;

        match root {
            ArmSetCallRoot::Direct(args) => {
                let actual_args = self.arena.expr_slice(args);
                for &arg in actual_args {
                    let r = self.compile_expr(arg);
                    self.asm.push_reg(r);
                    pos_count += 1;
                }
                for i in (0..pos_count).rev() {
                    if i < param_regs.len() {
                        self.asm.pop_reg(param_regs[i]);
                    } else {
                        self.asm.pop_reg(AReg::X10);
                    }
                }
            }
            ArmSetCallRoot::Method(base, args) => {
                let b_reg = self.compile_expr(base);
                self.asm.push_reg(b_reg);
                pos_count += 1;

                let actual_args = self.arena.expr_slice(args);
                for &arg in actual_args {
                    let r = self.compile_expr(arg);
                    self.asm.push_reg(r);
                    pos_count += 1;
                }
                for i in (0..pos_count).rev() {
                    if i < param_regs.len() {
                        self.asm.pop_reg(param_regs[i]);
                    } else {
                        self.asm.pop_reg(AReg::X10);
                    }
                }
            }
        }

        // 4. Pass the config descriptor pointer in param_regs[pos_count]
        if pos_count < param_regs.len() {
            self.asm.lea_reg_mem(param_regs[pos_count], AReg::X29, -desc_off);
        }

        // 5. Emit call
        self.asm.call_rel32(fid);

        AReg::X0
    }

    fn compile_expr(&mut self, expr_id: ExprId) -> AReg {
        if let Some((root, fid, setters)) = self.try_unravel_set_call(expr_id) {
            return self.compile_set_call(root, fid, &setters);
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::IntLit(val) => {
                self.asm.mov_reg_imm64(AReg::X0, val as u64);
                AReg::X0
            }
            ExprKind::FloatLit(f) => {
                let bits = (f as f64).to_bits();
                self.asm.mov_reg_imm64(AReg::X0, bits);
                AReg::X0
            }
            ExprKind::BoolLit(b) => {
                self.asm.mov_reg_imm64(AReg::X0, if b { 1 } else { 0 });
                AReg::X0
            }
            ExprKind::Ident(s, l) => {
                let vname = &self.src[s as usize..s as usize + l as usize];
                if let Some(&loc) = self.var_map.get(vname) {
                    match loc {
                        ArmVarLoc::Register(r) => r,
                        ArmVarLoc::Stack(off) => {
                            self.asm.mov_reg_mem(AReg::X0, AReg::X29, -off);
                            AReg::X0
                        }
                    }
                } else {
                    self.asm.mov_reg_imm64(AReg::X0, 0);
                    AReg::X0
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
                            ArmVarLoc::Register(r) => r,
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_reg_mem(AReg::X0, AReg::X29, -off);
                                AReg::X0
                            }
                        }
                    } else {
                        self.asm.mov_reg_imm64(AReg::X0, 0);
                        AReg::X0
                    }
                } else if slice.len() == 2 {
                    let ename = &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                    let vname = &self.src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                    if let Some(&eid) = self.sema.enum_map.get(ename) {
                        let edef = &self.sema.enums[eid as usize];
                        if let Some(&disc) = edef.variant_map.get(vname) {
                            let off = self.reg_alloc.alloc_stack_bytes(16);
                            self.asm.mov_reg_imm64(AReg::X10, disc as u64);
                            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -off);
                            self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                            self.asm.mov_reg_imm64(AReg::X10, 0);
                            self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                            self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                            return AReg::X0;
                        }
                    } else if let Some(&loc) = self.var_map.get(ename) {
                        let b_reg = match loc {
                            ArmVarLoc::Register(r) => r,
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_reg_mem(AReg::X11, AReg::X29, -off);
                                AReg::X11
                            }
                        };
                        let (offset, size) = self.sema.find_field(None, vname);
                        if size <= 4 {
                            self.asm.mov_reg_mem32(AReg::X0, b_reg, offset as i32);
                        } else {
                            self.asm.mov_reg_mem(AReg::X0, b_reg, offset as i32);
                        }
                        return AReg::X0;
                    }
                    self.asm.mov_reg_imm64(AReg::X0, 0);
                    AReg::X0
                } else {
                    self.asm.mov_reg_imm64(AReg::X0, 0);
                    AReg::X0
                }
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let l_reg = self.compile_expr(lhs);
                self.asm.push_reg(l_reg);
                let r_reg = self.compile_expr(rhs);
                self.asm.pop_reg(AReg::X10);

                match op {
                    BinaryOp::Add => {
                        self.asm.add_reg_reg_3(AReg::X0, AReg::X10, r_reg);
                    }
                    BinaryOp::Sub => {
                        self.asm.sub_reg_reg_3(AReg::X0, AReg::X10, r_reg);
                    }
                    BinaryOp::Mul => {
                        self.asm.imul_reg_reg(AReg::X10, r_reg);
                        self.asm.mov_reg_reg(AReg::X0, AReg::X10);
                    }
                    BinaryOp::Div => {
                        self.asm.sdiv_reg_reg(AReg::X0, AReg::X10, r_reg);
                    }
                    BinaryOp::Mod => {
                        // X9 = X10 / r_reg
                        self.asm.sdiv_reg_reg(AReg::X9, AReg::X10, r_reg);
                        // X0 = X10 - (X9 * r_reg)
                        self.asm.msub_reg_reg(AReg::X0, AReg::X9, r_reg, AReg::X10);
                    }
                    BinaryOp::Eq => {
                        self.asm.cmp_reg_reg(AReg::X10, r_reg);
                        self.asm.cset_reg(AReg::X0, ArmCond::Eq);
                    }
                    BinaryOp::NotEq => {
                        self.asm.cmp_reg_reg(AReg::X10, r_reg);
                        self.asm.cset_reg(AReg::X0, ArmCond::Ne);
                    }
                    BinaryOp::Lt => {
                        self.asm.cmp_reg_reg(AReg::X10, r_reg);
                        self.asm.cset_reg(AReg::X0, ArmCond::Lt);
                    }
                    BinaryOp::LtEq => {
                        self.asm.cmp_reg_reg(AReg::X10, r_reg);
                        self.asm.cset_reg(AReg::X0, ArmCond::Le);
                    }
                    BinaryOp::Gt => {
                        self.asm.cmp_reg_reg(AReg::X10, r_reg);
                        self.asm.cset_reg(AReg::X0, ArmCond::Gt);
                    }
                    BinaryOp::GtEq => {
                        self.asm.cmp_reg_reg(AReg::X10, r_reg);
                        self.asm.cset_reg(AReg::X0, ArmCond::Ge);
                    }
                    _ => {
                        self.asm.mov_reg_reg(AReg::X0, AReg::X10);
                    }
                }
                AReg::X0
            }
            ExprKind::Unary(op, sub) => {
                let r = self.compile_expr(sub);
                match op {
                    UnaryOp::Neg => {
                        self.asm.neg_reg(r);
                        r
                    }
                    UnaryOp::Not => {
                        self.asm.cmp_reg_imm32(r, 0);
                        self.asm.cset_reg(AReg::X0, ArmCond::Eq);
                        AReg::X0
                    }
                    UnaryOp::Ref | UnaryOp::Mut => r,
                }
            }
            ExprKind::Try(sub) => {
                let r = self.compile_expr(sub);
                self.asm.mov_reg_mem(AReg::X10, r, 0);
                self.asm.test_reg_reg(AReg::X10, AReg::X10);
                let ok_jcc = self.asm.code.len();
                self.asm.jcc_rel32(ArmCond::Eq, 0);

                self.asm.mov_reg_reg(AReg::X0, r);
                self.emit_epilogue();

                let ok_target = self.asm.code.len();
                self.asm.patch_b_cond(ok_jcc, ok_target, ArmCond::Eq);

                self.asm.mov_reg_mem(AReg::X0, r, 8);
                AReg::X0
            }
            ExprKind::If(cond_expr, then_stmts, else_stmts) => {
                let cond_reg = self.compile_expr(cond_expr);
                self.asm.test_reg_reg(cond_reg, cond_reg);
                let else_jcc = self.asm.code.len();
                self.asm.jcc_rel32(ArmCond::Eq, 0);

                for &s in self.arena.stmt_slice(then_stmts) {
                    self.compile_stmt(s);
                }

                let else_slice = self.arena.stmt_slice(else_stmts);
                if !else_slice.is_empty() {
                    let end_jmp = self.asm.code.len();
                    self.asm.jmp_rel32(0);

                    let else_start = self.asm.code.len();
                    self.asm.patch_b_cond(else_jcc, else_start, ArmCond::Eq);

                    for &s in else_slice {
                        self.compile_stmt(s);
                    }

                    let end_target = self.asm.code.len();
                    self.asm.patch_b(end_jmp, end_target);
                } else {
                    let end_target = self.asm.code.len();
                    self.asm.patch_b_cond(else_jcc, end_target, ArmCond::Eq);
                }
                AReg::X0
            }
            ExprKind::IfLet(pat, expr, then_branch, else_branch) => {
                if let ExprKind::IndexAccess(tbl_expr, h_expr) = self.arena.exprs[expr.0 as usize] {
                    let t_reg = self.compile_expr(tbl_expr);
                    let temp_off = self.reg_alloc.alloc_stack_bytes(8);
                    self.asm.mov_mem_reg(AReg::X29, -temp_off, t_reg);
                    let h_reg = self.compile_expr(h_expr);
                    self.asm.mov_reg_mem(AReg::X1, AReg::X29, -temp_off);

                    self.asm.mov_reg_reg(AReg::X2, h_reg);
                    self.asm.and_reg_imm32(AReg::X2, 0xFFFFFFFF);
                    self.asm.mov_reg_reg(AReg::X3, h_reg);
                    self.asm.shr_reg_imm8(AReg::X3, 32);

                    self.asm.mov_reg_mem(AReg::X4, AReg::X1, 16);
                    self.asm.mov_reg_imm64(AReg::X9, 8);
                    self.asm.imul_reg_reg(AReg::X2, AReg::X9);
                    self.asm.add_reg_reg(AReg::X4, AReg::X2);

                    self.asm.mov_reg_mem32(AReg::X5, AReg::X4, 4);
                    self.asm.cmp_reg_reg(AReg::X3, AReg::X5);
                    let jne_off = self.asm.code.len();
                    self.asm.jcc_rel32(ArmCond::Ne, 0);

                    self.asm.mov_reg_mem32(AReg::X0, AReg::X4, 0);
                    if let PatternKind::Ident(span) = self.arena.patterns[pat.0 as usize] {
                        let vname = &self.src[span.0 as usize..span.0 as usize + span.1 as usize];
                        let loc = self.reg_alloc.alloc_var();
                        self.var_map.insert(vname, loc);
                        match loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X0),
                            ArmVarLoc::Stack(off) => self.asm.mov_mem_reg(AReg::X29, -off, AReg::X0),
                        }
                    }

                    for &s in self.arena.stmt_slice(then_branch) {
                        self.compile_stmt(s);
                    }

                    let else_slice = self.arena.stmt_slice(else_branch);
                    if !else_slice.is_empty() {
                        let end_jmp = self.asm.code.len();
                        self.asm.jmp_rel32(0);

                        let else_start = self.asm.code.len();
                        self.asm.patch_b_cond(jne_off, else_start, ArmCond::Ne);

                        for &s in else_slice {
                            self.compile_stmt(s);
                        }

                        let end_target = self.asm.code.len();
                        self.asm.patch_b(end_jmp, end_target);
                    } else {
                        let end_target = self.asm.code.len();
                        self.asm.patch_b_cond(jne_off, end_target, ArmCond::Ne);
                    }
                } else {
                    let is_bool = if let PatternKind::Ident(ispan) = self.arena.patterns[pat.0 as usize] {
                        let iname = &self.src[ispan.0 as usize..ispan.0 as usize + ispan.1 as usize];
                        iname == "true" || iname == "false"
                    } else {
                        false
                    };

                    if is_bool {
                    let cond_reg = self.compile_expr(expr);
                    self.asm.test_reg_reg(cond_reg, cond_reg);
                    let else_jcc = self.asm.code.len();
                    self.asm.jcc_rel32(ArmCond::Eq, 0);

                    for &s in self.arena.stmt_slice(then_branch) {
                        self.compile_stmt(s);
                    }

                    let else_slice = self.arena.stmt_slice(else_branch);
                    if !else_slice.is_empty() {
                        let end_jmp = self.asm.code.len();
                        self.asm.jmp_rel32(0);

                        let else_start = self.asm.code.len();
                        self.asm.patch_b_cond(else_jcc, else_start, ArmCond::Eq);

                        for &s in else_slice {
                            self.compile_stmt(s);
                        }

                        let end_target = self.asm.code.len();
                        self.asm.patch_b(end_jmp, end_target);
                    } else {
                        let end_target = self.asm.code.len();
                        self.asm.patch_b_cond(else_jcc, end_target, ArmCond::Eq);
                    }
                } else {
                    let val_reg = self.compile_expr(expr);
                    let mut expected_disc = 0u32;
                    let mut bind_var = None;

                    match self.arena.patterns[pat.0 as usize] {
                        PatternKind::Path(first, second) => {
                            let ename = &self.src[first.0 as usize..first.0 as usize + first.1 as usize];
                            let vname = &self.src[second.0 as usize..second.0 as usize + second.1 as usize];
                            if let Some(&eid) = self.sema.enum_map.get(ename) {
                                if let Some(&d) = self.sema.enums[eid as usize].variant_map.get(vname) {
                                    expected_disc = d;
                                }
                            } else {
                                for e in &self.sema.enums {
                                    if let Some(&d) = e.variant_map.get(vname) {
                                        expected_disc = d;
                                        break;
                                    }
                                }
                            }
                        }
                        PatternKind::TupleOrCall(vname_span, sub_pats) => {
                            let vname = &self.src[vname_span.0 as usize..vname_span.0 as usize + vname_span.1 as usize];
                            for e in &self.sema.enums {
                                if let Some(&d) = e.variant_map.get(vname) {
                                    expected_disc = d;
                                    break;
                                }
                            }
                            let subs = self.arena.pattern_slice(sub_pats);
                            if !subs.is_empty() {
                                if let PatternKind::Ident(ispan) = self.arena.patterns[subs[0].0 as usize] {
                                    bind_var = Some(&self.src[ispan.0 as usize..ispan.0 as usize + ispan.1 as usize]);
                                }
                            }
                        }
                        PatternKind::Ident(span) => {
                            let vname = &self.src[span.0 as usize..span.0 as usize + span.1 as usize];
                            for e in &self.sema.enums {
                                if let Some(&d) = e.variant_map.get(vname) {
                                    expected_disc = d;
                                    break;
                                }
                            }
                        }
                        _ => {}
                    }

                    self.asm.mov_reg_mem(AReg::X10, val_reg, 0);
                    self.asm.cmp_reg_imm32(AReg::X10, expected_disc as i32);
                    let jne_off = self.asm.code.len();
                    self.asm.jcc_rel32(ArmCond::Ne, 0);

                    if let Some(bv) = bind_var {
                        self.asm.mov_reg_mem(AReg::X0, val_reg, 8);
                        let loc = self.reg_alloc.alloc_var();
                        self.var_map.insert(bv, loc);
                        match loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X0),
                            ArmVarLoc::Stack(off) => self.asm.mov_mem_reg(AReg::X29, -off, AReg::X0),
                        }
                    }

                    for &s in self.arena.stmt_slice(then_branch) {
                        self.compile_stmt(s);
                    }

                    let else_slice = self.arena.stmt_slice(else_branch);
                    if !else_slice.is_empty() {
                        let jmp_off = self.asm.code.len();
                        self.asm.jmp_rel32(0);

                        let else_start = self.asm.code.len();
                        self.asm.patch_b_cond(jne_off, else_start, ArmCond::Ne);

                        for &s in else_slice {
                            self.compile_stmt(s);
                        }

                        let end_target = self.asm.code.len();
                        self.asm.patch_b(jmp_off, end_target);
                    } else {
                        let end_target = self.asm.code.len();
                        self.asm.patch_b_cond(jne_off, end_target, ArmCond::Ne);
                    }
                }
                }
                AReg::X0
            }
            ExprKind::Match(expr, arms) => {
                let val_reg = self.compile_expr(expr);
                let temp_off = self.reg_alloc.alloc_stack_bytes(16);
                self.asm.mov_mem_reg(AReg::X29, -temp_off, val_reg);

                let arm_slice = self.arena.match_arm_slice(arms);
                let mut end_patches = Vec::new();

                for arm in arm_slice {
                    match self.arena.patterns[arm.pat.0 as usize] {
                        PatternKind::Path(first, second) => {
                            let ename = &self.src[first.0 as usize..first.0 as usize + first.1 as usize];
                            let vname = &self.src[second.0 as usize..second.0 as usize + second.1 as usize];
                            let mut disc = 0u32;
                            if let Some(&eid) = self.sema.enum_map.get(ename) {
                                if let Some(&d) = self.sema.enums[eid as usize].variant_map.get(vname) {
                                    disc = d;
                                }
                            } else {
                                for e in &self.sema.enums {
                                    if let Some(&d) = e.variant_map.get(vname) {
                                        disc = d;
                                        break;
                                    }
                                }
                            }
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                            self.asm.mov_reg_mem(AReg::X11, AReg::X10, 0);
                            self.asm.cmp_reg_imm32(AReg::X11, disc as i32);
                            let jne_off = self.asm.code.len();
                            self.asm.jcc_rel32(ArmCond::Ne, 0);

                            for &s in self.arena.stmt_slice(arm.body) {
                                self.compile_stmt(s);
                            }
                            let end_jmp = self.asm.code.len();
                            self.asm.jmp_rel32(0);
                            end_patches.push(end_jmp);

                            let next_arm = self.asm.code.len();
                            self.asm.patch_b_cond(jne_off, next_arm, ArmCond::Ne);
                        }
                        PatternKind::TupleOrCall(vname_span, sub_pats) => {
                            let vname = &self.src[vname_span.0 as usize..vname_span.0 as usize + vname_span.1 as usize];
                            let mut disc = 0u32;
                            for e in &self.sema.enums {
                                if let Some(&d) = e.variant_map.get(vname) {
                                    disc = d;
                                    break;
                                }
                            }
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                            self.asm.mov_reg_mem(AReg::X11, AReg::X10, 0);
                            self.asm.cmp_reg_imm32(AReg::X11, disc as i32);
                            let jne_off = self.asm.code.len();
                            self.asm.jcc_rel32(ArmCond::Ne, 0);

                            let subs = self.arena.pattern_slice(sub_pats);
                            if !subs.is_empty() {
                                if let PatternKind::Ident(ispan) = self.arena.patterns[subs[0].0 as usize] {
                                    let iname = &self.src[ispan.0 as usize..ispan.0 as usize + ispan.1 as usize];
                                    self.asm.mov_reg_mem(AReg::X0, AReg::X10, 8);
                                    let loc = self.reg_alloc.alloc_var();
                                    self.var_map.insert(iname, loc);
                                    match loc {
                                        ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X0),
                                        ArmVarLoc::Stack(off) => self.asm.mov_mem_reg(AReg::X29, -off, AReg::X0),
                                    }
                                }
                            }

                            for &s in self.arena.stmt_slice(arm.body) {
                                self.compile_stmt(s);
                            }
                            let end_jmp = self.asm.code.len();
                            self.asm.jmp_rel32(0);
                            end_patches.push(end_jmp);

                            let next_arm = self.asm.code.len();
                            self.asm.patch_b_cond(jne_off, next_arm, ArmCond::Ne);
                        }
                        PatternKind::Ident(span) => {
                            let vname = &self.src[span.0 as usize..span.0 as usize + span.1 as usize];
                            let mut disc = None;
                            for e in &self.sema.enums {
                                if let Some(&d) = e.variant_map.get(vname) {
                                    disc = Some(d);
                                    break;
                                }
                            }
                            if let Some(d) = disc {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                                self.asm.mov_reg_mem(AReg::X11, AReg::X10, 0);
                                self.asm.cmp_reg_imm32(AReg::X11, d as i32);
                                let jne_off = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ne, 0);

                                for &s in self.arena.stmt_slice(arm.body) {
                                    self.compile_stmt(s);
                                }
                                let end_jmp = self.asm.code.len();
                                self.asm.jmp_rel32(0);
                                end_patches.push(end_jmp);

                                let next_arm = self.asm.code.len();
                                self.asm.patch_b_cond(jne_off, next_arm, ArmCond::Ne);
                            } else {
                                for &s in self.arena.stmt_slice(arm.body) {
                                    self.compile_stmt(s);
                                }
                            }
                        }
                        _ => {}
                    }
                }

                let end_target = self.asm.code.len();
                for p in end_patches {
                    self.asm.patch_b(p, end_target);
                }
                AReg::X0
            }
            ExprKind::FieldAccess(base, field_span) => {
                let fname = &self.src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                if let ExprKind::Ident(s, l) = self.arena.exprs[base.0 as usize] {
                    let bname = &self.src[s as usize..s as usize + l as usize];
                    if let Some(&eid) = self.sema.enum_map.get(bname) {
                        let edef = &self.sema.enums[eid as usize];
                        if let Some(&disc) = edef.variant_map.get(fname) {
                            self.asm.mov_reg_imm64(AReg::X0, disc as u64);
                            return AReg::X0;
                        }
                    }
                }
                let b_reg = self.compile_expr(base);
                let (offset, size) = self.sema.find_field(None, fname);
                if size <= 4 {
                    self.asm.mov_reg_mem32(AReg::X0, b_reg, offset as i32);
                } else {
                    self.asm.mov_reg_mem(AReg::X0, b_reg, offset as i32);
                }
                AReg::X0
            }
            ExprKind::IndexAccess(base, idx) => {
                if let ExprKind::Binary(BinaryOp::Range, start_expr, end_expr) = self.arena.exprs[idx.0 as usize] {
                    let b_reg = self.compile_expr(base);
                    self.asm.push_reg(b_reg);
                    let s_reg = self.compile_expr(start_expr);
                    self.asm.push_reg(s_reg);
                    let e_reg = self.compile_expr(end_expr);
                    if e_reg != AReg::X3 {
                        self.asm.mov_reg_reg(AReg::X3, e_reg);
                    }
                    self.asm.pop_reg(AReg::X1); // s_reg
                    self.asm.pop_reg(AReg::X2); // b_reg
                    self.asm.mov_reg_mem(AReg::X4, AReg::X2, 0); // buffer ptr
                    self.asm.sub_reg_reg(AReg::X3, AReg::X1); // len = end - start
                    self.asm.mov_reg_reg(AReg::X5, AReg::X1);
                    self.asm.mov_reg_imm64(AReg::X9, 4);
                    self.asm.imul_reg_reg(AReg::X5, AReg::X9); // start * 4
                    self.asm.add_reg_reg(AReg::X4, AReg::X5); // buffer + start * 4

                    let off = self.reg_alloc.alloc_stack_bytes(16);
                    self.asm.lea_reg_mem(AReg::X1, AReg::X29, -off);
                    self.asm.mov_mem_reg(AReg::X1, 0, AReg::X4);
                    self.asm.mov_mem_reg(AReg::X1, 8, AReg::X3);
                    self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                    AReg::X0
                } else {
                    let b_reg = self.compile_expr(base);
                    self.asm.push_reg(b_reg);
                    let i_reg = self.compile_expr(idx);
                    if i_reg != AReg::X3 {
                        self.asm.mov_reg_reg(AReg::X3, i_reg);
                    }
                    self.asm.pop_reg(AReg::X1); // b_reg
                    self.asm.mov_reg_mem(AReg::X2, AReg::X1, 0); // buffer ptr
                    self.asm.mov_reg_imm64(AReg::X9, 4);
                    self.asm.imul_reg_reg(AReg::X9, AReg::X3);
                    self.asm.add_reg_reg(AReg::X2, AReg::X9);
                    self.asm.mov_reg_mem32(AReg::X0, AReg::X2, 0);
                    AReg::X0
                }
            }
            ExprKind::MethodCall(base, method_span, args) => {
                let mname = &self.src[method_span.0 as usize..method_span.0 as usize + method_span.1 as usize];
                let bname = match self.arena.exprs[base.0 as usize] {
                    ExprKind::Ident(s, l) => Some(&self.src[s as usize..s as usize + l as usize]),
                    ExprKind::Path(spans) => {
                        let slice = self.arena.span_slice(spans);
                        if slice.len() == 1 {
                            Some(&self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize])
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                if let Some(bname) = bname {
                    if let Some(&eid) = self.sema.enum_map.get(bname) {
                        let edef = &self.sema.enums[eid as usize];
                        if let Some(&disc) = edef.variant_map.get(mname) {
                            let actual_args = self.arena.expr_slice(args);
                            let payload_reg = if !actual_args.is_empty() {
                                self.compile_expr(actual_args[0])
                            } else {
                                self.asm.mov_reg_imm64(AReg::X0, 0);
                                AReg::X0
                            };
                            let off = self.reg_alloc.alloc_stack_bytes(16);
                            self.asm.mov_reg_imm64(AReg::X10, disc as u64);
                            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -off);
                            self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                            self.asm.mov_mem_reg(AReg::X1, 8, payload_reg);
                            self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                            return AReg::X0;
                        }
                    }
                }

                if mname == "len" {
                    let b_reg = self.compile_expr(base);
                    self.asm.mov_reg_mem(AReg::X0, b_reg, 8);
                    return AReg::X0;
                }

                if mname == "sum" || mname == "min" || mname == "max" || mname == "any" {
                    let tbl_and_col = match self.arena.exprs[base.0 as usize] {
                        ExprKind::Path(spans) => {
                            let slice = self.arena.span_slice(spans);
                            if slice.len() == 2 {
                                let tname = &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                                let cname = &self.src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                                Some((tname, cname))
                            } else {
                                None
                            }
                        }
                        ExprKind::FieldAccess(tbl_expr, col_span) => {
                            let cname = &self.src[col_span.0 as usize..col_span.0 as usize + col_span.1 as usize];
                            if let ExprKind::Ident(s, l) = self.arena.exprs[tbl_expr.0 as usize] {
                                let tname = &self.src[s as usize..s as usize + l as usize];
                                Some((tname, cname))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };

                    if let Some((tbl_name, col_name)) = tbl_and_col {
                        let mut col_bit = 0u8;
                        for t in &self.sema.tables {
                            if let Some(&b) = t.column_map.get(col_name) {
                                col_bit = b;
                                break;
                            }
                        }
                        let tbl_reg = if let Some(&loc) = self.var_map.get(tbl_name) {
                            match loc {
                                ArmVarLoc::Register(r) => r,
                                ArmVarLoc::Stack(off) => {
                                    self.asm.mov_reg_mem(AReg::X7, AReg::X29, -off);
                                    AReg::X7
                                }
                            }
                        } else {
                            AReg::X7
                        };
                        self.asm.mov_reg_mem32(AReg::X1, tbl_reg, 0); // count
                        self.asm.mov_reg_mem(AReg::X2, tbl_reg, 32);  // columns
                        self.asm.mov_reg_mem(AReg::X2, AReg::X2, (col_bit as i32) * 8); // column buffer ptr
                        self.asm.mov_reg_imm64(AReg::X3, 0); // loop index i

                        match mname {
                            "sum" => {
                                self.asm.mov_reg_imm64(AReg::X0, 0);
                                let loop_s = self.asm.code.len();
                                self.asm.cmp_reg_reg(AReg::X3, AReg::X1);
                                let exit_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);

                                self.asm.mov_reg_mem32(AReg::X4, AReg::X2, 0);
                                self.asm.add_reg_reg(AReg::X0, AReg::X4);
                                self.asm.mov_reg_imm64(AReg::X9, 4);
                                self.asm.add_reg_reg(AReg::X2, AReg::X9);
                                self.asm.mov_reg_imm64(AReg::X9, 1);
                                self.asm.add_reg_reg(AReg::X3, AReg::X9);
                                let back_diff = (loop_s as i64) - (self.asm.code.len() as i64);
                                self.asm.jmp_rel32(back_diff as i32);

                                let end_pos = self.asm.code.len();
                                self.asm.patch_b_cond(exit_j, end_pos, ArmCond::Ge);
                                return AReg::X0;
                            }
                            "min" => {
                                self.asm.mov_reg_imm64(AReg::X0, 0x7FFFFFFF);
                                let loop_s = self.asm.code.len();
                                self.asm.cmp_reg_reg(AReg::X3, AReg::X1);
                                let exit_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);

                                self.asm.mov_reg_mem32(AReg::X4, AReg::X2, 0);
                                self.asm.cmp_reg_reg(AReg::X4, AReg::X0);
                                let skip_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);
                                self.asm.mov_reg_reg(AReg::X0, AReg::X4);
                                let skip_target = self.asm.code.len();
                                self.asm.patch_b_cond(skip_j, skip_target, ArmCond::Ge);

                                self.asm.mov_reg_imm64(AReg::X9, 4);
                                self.asm.add_reg_reg(AReg::X2, AReg::X9);
                                self.asm.mov_reg_imm64(AReg::X9, 1);
                                self.asm.add_reg_reg(AReg::X3, AReg::X9);
                                let back_diff = (loop_s as i64) - (self.asm.code.len() as i64);
                                self.asm.jmp_rel32(back_diff as i32);

                                let end_pos = self.asm.code.len();
                                self.asm.patch_b_cond(exit_j, end_pos, ArmCond::Ge);
                                return AReg::X0;
                            }
                            "max" => {
                                self.asm.mov_reg_imm64(AReg::X0, 0);
                                let loop_s = self.asm.code.len();
                                self.asm.cmp_reg_reg(AReg::X3, AReg::X1);
                                let exit_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);

                                self.asm.mov_reg_mem32(AReg::X4, AReg::X2, 0);
                                self.asm.cmp_reg_reg(AReg::X4, AReg::X0);
                                let skip_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Le, 0);
                                self.asm.mov_reg_reg(AReg::X0, AReg::X4);
                                let skip_target = self.asm.code.len();
                                self.asm.patch_b_cond(skip_j, skip_target, ArmCond::Le);

                                self.asm.mov_reg_imm64(AReg::X9, 4);
                                self.asm.add_reg_reg(AReg::X2, AReg::X9);
                                self.asm.mov_reg_imm64(AReg::X9, 1);
                                self.asm.add_reg_reg(AReg::X3, AReg::X9);
                                let back_diff = (loop_s as i64) - (self.asm.code.len() as i64);
                                self.asm.jmp_rel32(back_diff as i32);

                                let end_pos = self.asm.code.len();
                                self.asm.patch_b_cond(exit_j, end_pos, ArmCond::Ge);
                                return AReg::X0;
                            }
                            "any" => {
                                self.asm.mov_reg_imm64(AReg::X0, 0);
                                let loop_s = self.asm.code.len();
                                self.asm.cmp_reg_reg(AReg::X3, AReg::X1);
                                let exit_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);

                                self.asm.mov_reg_mem32(AReg::X4, AReg::X2, 0);
                                self.asm.test_reg_reg(AReg::X4, AReg::X4);
                                let found_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ne, 0);

                                self.asm.mov_reg_imm64(AReg::X9, 4);
                                self.asm.add_reg_reg(AReg::X2, AReg::X9);
                                self.asm.mov_reg_imm64(AReg::X9, 1);
                                self.asm.add_reg_reg(AReg::X3, AReg::X9);
                                let back_diff = (loop_s as i64) - (self.asm.code.len() as i64);
                                self.asm.jmp_rel32(back_diff as i32);

                                let found_pos = self.asm.code.len();
                                self.asm.patch_b_cond(found_j, found_pos, ArmCond::Ne);
                                self.asm.mov_reg_imm64(AReg::X0, 1);

                                let end_pos = self.asm.code.len();
                                self.asm.patch_b_cond(exit_j, end_pos, ArmCond::Ge);
                                return AReg::X0;
                            }
                            _ => {}
                        }
                    }
                }

                let b_reg = self.compile_expr(base);
                self.asm.push_reg(b_reg);

                let actual_args = self.arena.expr_slice(args);
                for &arg in actual_args {
                    let r = self.compile_expr(arg);
                    self.asm.push_reg(r);
                }

                let arg_count = actual_args.len() + 1;
                let param_regs = [
                    AReg::X0, AReg::X1, AReg::X2, AReg::X3,
                    AReg::X4, AReg::X5, AReg::X6, AReg::X7,
                ];

                for i in (0..arg_count).rev() {
                    if i < param_regs.len() {
                        self.asm.pop_reg(param_regs[i]);
                    } else {
                        self.asm.pop_reg(AReg::X10);
                    }
                }

                if let Some(&fid) = self.sema.fn_map.get(mname) {
                    self.asm.call_rel32(fid);
                } else if let Some(&host_addr) = self.host_symbols.get(mname) {
                    self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                    self.asm.call_reg(AReg::X11);
                }
                AReg::X0
            }
            ExprKind::Call(callee, args) => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[callee.0 as usize] {
                    let fname = &self.src[s as usize..s as usize + l as usize];

                    if let Some(&sid) = self.sema.struct_map.get(fname) {
                        let sdef = &self.sema.structs[sid as usize];
                        let struct_size = (sdef.total_size.max(8) + 15) as u32;
                        let struct_off = self.reg_alloc.alloc_stack_bytes(struct_size);
                        let actual_args = self.arena.expr_slice(args);
                        for (i, &arg) in actual_args.iter().enumerate() {
                            if i < sdef.fields.len() {
                                let f = &sdef.fields[i];
                                let size = f.ty.size_bytes(&self.sema);
                                let val_reg = self.compile_expr(arg);
                                self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                                if size <= 4 {
                                    self.asm.mov_mem_reg32(AReg::X1, f.offset as i32, val_reg);
                                } else {
                                    self.asm.mov_mem_reg(AReg::X1, f.offset as i32, val_reg);
                                }
                            }
                        }
                        self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                        return AReg::X0;
                    }

                    let arg_slice = self.arena.expr_list.as_slice();
                    let actual_args = &arg_slice[args.start as usize..args.start as usize + args.len as usize];

                    let param_regs = [
                        AReg::X0, AReg::X1, AReg::X2, AReg::X3,
                        AReg::X4, AReg::X5, AReg::X6, AReg::X7,
                    ];
                    let mut arg_count = 0;
                    for &arg in actual_args {
                        let r = self.compile_expr(arg);
                        self.asm.push_reg(r);
                        arg_count += 1;
                    }
                    for i in (0..arg_count).rev() {
                        if i < param_regs.len() {
                            self.asm.pop_reg(param_regs[i]);
                        } else {
                            self.asm.pop_reg(AReg::X10);
                        }
                    }

                    if let Some(&fid) = self.sema.fn_map.get(fname) {
                        self.asm.call_rel32(fid);
                    } else if let Some(&host_addr) = self.host_symbols.get(fname) {
                        self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                        self.asm.call_reg(AReg::X11);
                    }
                }
                AReg::X0
            }
            ExprKind::NamedCall(callee, named_args) => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[callee.0 as usize] {
                    let fname = &self.src[s as usize..s as usize + l as usize];
                    if let Some(&sid) = self.sema.struct_map.get(fname) {
                        let sdef = &self.sema.structs[sid as usize];
                        let struct_size = (sdef.total_size.max(8) + 15) as u32;
                        let struct_off = self.reg_alloc.alloc_stack_bytes(struct_size);
                        let args = self.arena.named_arg_slice(named_args);
                        for a in args {
                            let aname = &self.src[a.name.0 as usize..a.name.0 as usize + a.name.1 as usize];
                            if let Some(f) = sdef.fields.iter().find(|field| field.name == aname) {
                                let val_reg = self.compile_expr(a.value);
                                let size = f.ty.size_bytes(&self.sema);
                                self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                                if size <= 4 {
                                    self.asm.mov_mem_reg32(AReg::X1, f.offset as i32, val_reg);
                                } else {
                                    self.asm.mov_mem_reg(AReg::X1, f.offset as i32, val_reg);
                                }
                            }
                        }
                        self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                        return AReg::X0;
                    }
                }
                AReg::X0
            }
            ExprKind::GenericInst(base, _types) => {
                if let ExprKind::Path(spans) = self.arena.exprs[base.0 as usize] {
                    let slice = self.arena.span_slice(spans);
                    if slice.len() == 2 {
                        let ename = &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                        let vname = &self.src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                        if let Some(&eid) = self.sema.enum_map.get(ename) {
                            let edef = &self.sema.enums[eid as usize];
                            if let Some(&disc) = edef.variant_map.get(vname) {
                                let off = self.reg_alloc.alloc_stack_bytes(16);
                                self.asm.mov_reg_imm64(AReg::X10, disc as u64);
                                self.asm.lea_reg_mem(AReg::X1, AReg::X29, -off);
                                self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                                self.asm.mov_reg_imm64(AReg::X10, 0);
                                self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                                self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                                return AReg::X0;
                            }
                        }
                    }
                }
                AReg::X0
            }
            ExprKind::Spawn(call_expr) => {
                self.compile_spawn(call_expr)
            }
            _ => {
                self.asm.mov_reg_imm64(AReg::X0, 0);
                AReg::X0
            }
        }
    }

    fn compile_spawn(&mut self, call_expr: ExprId) -> AReg {
        let host_spawn = *self.host_symbols.get("neolang_spawn_task").unwrap_or(&0);
        if let ExprKind::Call(callee, args) = self.arena.exprs[call_expr.0 as usize] {
            let arg_slice = self.arena.expr_slice(args);
            let mut arg_count = 0;
            for &a in arg_slice {
                let r = self.compile_expr(a);
                self.asm.push_reg(r);
                arg_count += 1;
            }

            // Args passed to task entry: arg0 in X1, arg1 in X2
            let param_regs = [AReg::X1, AReg::X2];
            for i in (0..arg_count).rev() {
                if i < param_regs.len() {
                    self.asm.pop_reg(param_regs[i]);
                } else {
                    self.asm.pop_reg(AReg::X10);
                }
            }
            if arg_count == 0 {
                self.asm.mov_reg_imm64(AReg::X1, 0);
                self.asm.mov_reg_imm64(AReg::X2, 0);
            } else if arg_count == 1 {
                self.asm.mov_reg_imm64(AReg::X2, 0);
            }

            let fname = match self.arena.exprs[callee.0 as usize] {
                ExprKind::Ident(s, l) => Some(&self.src[s as usize..s as usize + l as usize]),
                ExprKind::Path(spans) => {
                    let slice = self.arena.span_slice(spans);
                    slice.last().map(|sp| &self.src[sp.0 as usize..sp.0 as usize + sp.1 as usize])
                }
                _ => None,
            };

            // Task fn pointer in X0
            if let Some(name) = fname {
                if let Some(&fid) = self.sema.fn_map.get(name) {
                    self.asm.adr_reg_rel21(AReg::X0, fid);
                } else {
                    self.asm.mov_reg_imm64(AReg::X0, 0);
                }
            } else {
                self.asm.mov_reg_imm64(AReg::X0, 0);
            }

            // Call neolang_spawn_task(X0, X1, X2) -> result in X0
            self.asm.mov_reg_imm64(AReg::X11, host_spawn as u64);
            self.asm.call_reg(AReg::X11);

            let off = self.reg_alloc.alloc_stack_bytes(16);
            self.asm.mov_mem_reg(AReg::X29, -off, AReg::X0);
            self.scope_tasks.push(off);
        }
        AReg::X0
    }
}
